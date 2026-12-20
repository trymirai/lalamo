"""Concrete routing interventions (see `RoutingIntervention` in mlp.py for the interface)."""

from dataclasses import dataclass
from enum import StrEnum

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from lalamo.utils.sharding import with_sharding

from .mlp import RoutingFunction, RoutingIntervention, RoutingMap, SoftmaxRouting
from .token_mixer import StateLayerBase

__all__ = [
    "AllowedSetRouting",
    "AllowedSetState",
    "BlockObjective",
    "BlockSetRouting",
    "BlockState",
    "CacheConditionalRouting",
    "CachePriority",
    "ExpertCacheState",
    "ScoredCacheRouting",
    "ScoredCacheState",
    "TreeBatchRouting",
    "TreeMassRouting",
    "TreeOwnRouting",
    "TreeSetRouting",
    "TreeWeightState",
    "TreeWeightedMassFloorRouting",
    "TreeWeightedMassRouting",
    "WindowState",
    "WindowedRouting",
]


def _like(array: Array, reference: Array) -> Array:
    """`array` resharded like `reference` (same rank).

    State-derived and logit-derived values are combined element-wise, and under explicit sharding both sides
    of a select must agree. Outside a mesh (plain single-device arrays) there is nothing to align.
    """
    try:
        sharding = reference.sharding
    except AttributeError:
        sharding = jax.typeof(reference).sharding
    if not isinstance(sharding, NamedSharding) or sharding.mesh.empty:
        return array
    return with_sharding(array, sharding)


class ExpertCacheState(StateLayerBase):
    """Per-sequence LRU cache of one MoE layer plus the running logit-range statistic of Cache-Conditional Experts.

    `last_used[e]` is the recency stamp of expert e (-1 = never used); the cache holds the `capacity` experts
    with the largest stamps. `range_sum / range_count` is the running mean of `max(z) - min(z)` over the tokens
    seen so far, the per-layer normaliser of the bias.
    """

    last_used: Int[Array, "*batch experts"]
    clock: Int[Array, "*batch"]
    range_sum: Float[Array, "*batch"]
    range_count: Int[Array, "*batch"]


@dataclass(frozen=True)
class CacheConditionalRouting(RoutingIntervention):
    """Cache-Prior re-ranking of Mixture of Cache-Conditional Experts (Skliar et al., arXiv:2412.00099, Eq. 9-10).

    Router logits of the experts resident in a per-layer LRU cache (and of the `forced_top` highest-ranked
    experts, so they are never displaced) are boosted by `bias * logit_range`, the top-k is taken over the
    boosted logits, and the mixing weights are the softmax of the ORIGINAL logits over the selected set. The
    cache is updated with the experts actually dispatched on every token, whether the bias was active on it
    or not: it mirrors what is resident on the device.

    Under another routing function the same rule runs in that function's own terms: "logits" are the scores it
    takes its top-k over (`RoutingFunction.gating_scores`: for SigmoidRouting the sigmoid scores, with the
    gating bias when there is one), `logit_range` is the range of those scores, and the mixing weights are the
    ones it gives the selected set (`RoutingFunction.weights_of`).

    `logit_range` is the paper's Delta_avg. None means the running mean of the per-token logit range over the
    tokens of the sequence seen so far (the paper's running estimate, kept per sequence here); a number pins
    it, e.g. from a calibration pass. Within one token the paper evicts the experts with the higher router
    weights first; the recency stamps encode that order.
    """

    bias: float
    forced_top: int = 2
    cache_capacity: int | None = None
    logit_range: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.bias <= 1.0:
            raise ValueError(f"bias (lambda) must be in [0, 1], got {self.bias}")
        if self.forced_top < 0:
            raise ValueError(f"forced_top (J) must be non-negative, got {self.forced_top}")
        if self.cache_capacity is not None and self.cache_capacity < 1:
            raise ValueError(f"cache_capacity must be positive, got {self.cache_capacity}")
        if self.logit_range is not None and self.logit_range <= 0.0:
            raise ValueError(f"logit_range must be positive, got {self.logit_range}")

    @property
    def weighs_by_softmax_over_selection(self) -> bool:
        # Paper: z' re-ranks only; the weights are those of the routing function over the selected set. Under
        # SoftmaxRouting that is the softmax of the original logits, which is the case this property names;
        # the MoE checks the routing function before relying on it.
        return True

    def capacity(self, num_experts: int) -> int:
        if self.cache_capacity is None:
            return max(num_experts // 2, 1)
        if self.cache_capacity > num_experts:
            raise ValueError(f"cache_capacity {self.cache_capacity} exceeds the {num_experts} experts of the layer")
        return self.cache_capacity

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return ExpertCacheState(
            last_used=jnp.full((num_experts,), -1, dtype=jnp.int32),
            clock=jnp.zeros((), dtype=jnp.int32),
            range_sum=jnp.zeros((), dtype=jnp.float32),
            range_count=jnp.zeros((), dtype=jnp.int32),
        )

    def route(
        self,
        router_logits: Float[Array, "batch experts"],
        active: Bool[Array, " batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        if not isinstance(state, ExpertCacheState):
            raise TypeError(f"CacheConditionalRouting needs an ExpertCacheState, got {type(state).__name__}")
        if self.forced_top >= num_active:
            # With J >= k every slot is pinned to the router's own ranking, the cache prior can never
            # change the selection, and the rule silently becomes the base routing -- a spec that looks
            # like an intervention and measures like a control.
            raise ValueError(
                f"forced_top (J) = {self.forced_top} leaves no slot to the cache prior at top-{num_active};"
                " the rule would degrade to the base routing"
            )
        batch_size, num_experts = router_logits.shape
        # The rule works in the scores the routing function ranks experts by: the logits themselves under
        # softmax routing, the (biased) sigmoid scores under sigmoid routing. The names keep the paper's.
        # Asked for first, so that a routing function the rule cannot act on is refused before anything runs.
        logits = routing_function.gating_scores(router_logits, biases)
        base = routing_function(router_logits, biases, num_active=num_active)

        token_range = logits.max(axis=-1) - logits.min(axis=-1)
        if self.logit_range is None:
            has_history = _like(state.range_count > 0, token_range)
            running_mean = _like(state.range_sum / jnp.maximum(state.range_count, 1).astype(jnp.float32), token_range)
            delta = jnp.where(has_history, running_mean, token_range)
        else:
            delta = jnp.full((batch_size,), self.logit_range, dtype=jnp.float32)

        cached = _like(self._cache_mask(state.last_used, num_experts), logits)
        forced = self._forced_mask(logits)
        boosted = logits + self.bias * delta[:, None] * (cached | forced).astype(jnp.float32)
        _, selected = jax.lax.top_k(boosted, num_active)
        # Selection by the boosted scores, weights by the original ones (paper: z' is used only for re-ranking):
        # the weights are those the routing function gives the selected set, in the model's dtype.
        weights = routing_function.weights_of(router_logits, selected, biases)
        intervened = RoutingMap(
            active_expert_indices=_like(selected, base.active_expert_indices),
            active_expert_weights=_like(weights, base.active_expert_weights),
        )
        routing = RoutingMap(
            active_expert_indices=jnp.where(
                active[:, None], intervened.active_expert_indices, base.active_expert_indices
            ),
            active_expert_weights=jnp.where(
                active[:, None], intervened.active_expert_weights, base.active_expert_weights
            ),
            # The logits the selection was taken over, exactly as top_k saw them: boosted where the rule was
            # active, the plain float32 logits elsewhere. A consumer that needs the selection margins (the
            # traffic surrogate of routing-lab) reads them from here instead of re-deriving the boost.
            effective_logits=jnp.where(active[:, None], boosted, logits),
        )
        return routing, self._updated_state(state, routing, token_range, num_active)

    def _cache_mask(self, last_used: Int[Array, "batch experts"], num_experts: int) -> Bool[Array, "batch experts"]:
        # The `capacity` most recently used experts; unused ones (stamp -1) are never resident. A threshold
        # at the capacity-th largest stamp is exact: stamps of used experts are unique (clock * k + rank),
        # and when fewer than `capacity` experts have been used the threshold is -1, which the second
        # condition removes -- the same set a full ranking selects, at the price of one top_k instead of
        # two sorts per step.
        threshold = jax.lax.top_k(last_used, self.capacity(num_experts))[0][:, -1]
        return (last_used >= threshold[:, None]) & (last_used >= 0)

    def _forced_mask(self, logits: Float[Array, "batch experts"]) -> Bool[Array, "batch experts"]:
        # The J highest-ranked experts by their own logits. Taken as top_k INDICES rather than a value
        # threshold so that an exact tie at the boundary is resolved as a stable descending sort would:
        # the lower index wins in both.
        num_experts = logits.shape[-1]
        if self.forced_top == 0:
            return jnp.zeros(logits.shape, dtype=jnp.bool_)
        return _one_hot(jax.lax.top_k(logits, self.forced_top)[1], num_experts).any(axis=1)

    @staticmethod
    def _updated_state(
        state: ExpertCacheState,
        routing: RoutingMap,
        token_range: Float[Array, " batch"],
        num_active: int,
    ) -> ExpertCacheState:
        # Recency stamps of this token: the k dispatched experts get distinct stamps within the step, the one
        # with the highest weight the smallest, so that it is evicted first (the paper's imposed LRU order).
        num_experts = state.last_used.shape[-1]
        clock = _like(state.clock, routing.active_expert_weights[:, 0])
        stamps = clock[:, None] * num_active + _rank(routing.active_expert_weights)
        dispatched = _one_hot(routing.active_expert_indices, num_experts)  # [batch, active, experts]
        stamp_per_expert = (dispatched.astype(stamps.dtype) * stamps[:, :, None]).sum(axis=1).astype(jnp.int32)
        was_dispatched = dispatched.any(axis=1)
        return ExpertCacheState(
            last_used=jnp.where(
                _like(was_dispatched, state.last_used),
                _like(stamp_per_expert, state.last_used),
                state.last_used,
            ),
            clock=state.clock + 1,
            range_sum=state.range_sum + _like(token_range, state.range_sum),
            range_count=state.range_count + 1,
        )


class CachePriority(StrEnum):
    """What orders the residents of the cache: the one with the lowest priority leaves first."""

    # Recency of dispatch: the LRU cache of Cache-Prior.
    RECENCY = "recency"
    # How often the router's OWN top-k held the expert lately, whatever was dispatched in the end.
    ROUTER_PREFERENCE = "router_preference"


class ScoredCacheState(StateLayerBase):
    """Per-sequence cache of one MoE layer kept as an explicit set, with what its priorities are computed from.

    `resident[e]` says whether expert e is in the cache. `last_used[e]` is its recency stamp (-1 = never
    dispatched), `preference_fast` and `preference_slow` are exponential moving averages of the indicator
    "the router's own top-k contains e". `range_sum / range_count` is the running mean of the per-token range
    of the gating scores, as in `ExpertCacheState`.
    """

    resident: Bool[Array, "*batch experts"]
    last_used: Int[Array, "*batch experts"]
    preference_fast: Float[Array, "*batch experts"]
    preference_slow: Float[Array, "*batch experts"]
    clock: Int[Array, "*batch"]
    range_sum: Float[Array, "*batch"]
    range_count: Int[Array, "*batch"]


@dataclass(frozen=True)
class ScoredCacheRouting(RoutingIntervention):
    """Cache-Prior re-ranking with a scored cache: four extensions of `CacheConditionalRouting`, each off by default.

    With the defaults the rule is `CacheConditionalRouting`: the same selection, weights and cache on every
    token. The extensions come from two follow-ups of Cache-Prior, restated for a logical cache (no transfer
    timing is modelled, so the router's own scores of the current token stand in for any prediction of them):

    * `priority` (Prefetch-Steered Routing, arXiv:2610.34721, the "A priority" without its token prior): with
      ROUTER_PREFERENCE the resident that leaves first is the one the router itself has ranked in its top-k
      least often lately -- the sum of two exponential moving averages (decay 0.5 and 0.98) of that indicator
      -- instead of the least recently dispatched one. The averages follow the router's choice, not the
      dispatched set, so the bias does not keep an expert resident by dispatching it.
    * `admission_budget` (the steering budget of the same paper): before the selection, up to that many of
      the highest-ranked experts of the router's own top-k that are not resident enter the cache and receive
      the bonus. An admission never evicts an expert of the router's own top-k.
    * `graded_bonus` (CECAR, arXiv:2611.20119, with the eviction order in place of its learned score): the
      bonus of a resident expert is scaled by its place in the eviction order, from 1 / |cache| for the next
      one to leave to 1 for the last one. The `forced_top` experts keep the full bonus.
    * `prune_below_rank` (cache-conditioned pruning of the same paper): a selected expert that is neither
      resident nor forced and whose rank in the boosted order is that number or lower is not dispatched. The
      weights of the dispatched experts are rescaled to the sum the routing function gave the whole selection.
      In the routing map a dropped expert keeps its slot with weight zero and `dispatched` cleared.

    The cache is updated on every token with the experts dispatched on it, whether the rule was active or not.
    When it overflows, the residents with the lowest priority among those not dispatched on the token leave,
    ties going to the lower expert index.

    With `cold_start` the state follows only the tokens the rule is active on: the cache is empty and the
    range statistic has no history when the first active token of a sequence arrives. That is the rule a
    server runs when only its decode steps route through the cache.
    """

    bias: float
    forced_top: int = 2
    cache_capacity: int | None = None
    logit_range: float | None = None
    priority: CachePriority = CachePriority.RECENCY
    admission_budget: int = 0
    graded_bonus: bool = False
    prune_below_rank: int | None = None
    cold_start: bool = False

    FAST_DECAY = 0.5
    SLOW_DECAY = 0.98

    def __post_init__(self) -> None:
        if not 0.0 <= self.bias <= 1.0:
            raise ValueError(f"bias (lambda) must be in [0, 1], got {self.bias}")
        if self.forced_top < 0:
            raise ValueError(f"forced_top (J) must be non-negative, got {self.forced_top}")
        if self.cache_capacity is not None and self.cache_capacity < 1:
            raise ValueError(f"cache_capacity must be positive, got {self.cache_capacity}")
        if self.logit_range is not None and self.logit_range <= 0.0:
            raise ValueError(f"logit_range must be positive, got {self.logit_range}")
        if self.admission_budget < 0:
            raise ValueError(f"admission_budget must be non-negative, got {self.admission_budget}")
        if self.prune_below_rank is not None and self.prune_below_rank < 1:
            raise ValueError(f"prune_below_rank must keep at least the first expert, got {self.prune_below_rank}")

    @property
    def weighs_by_softmax_over_selection(self) -> bool:
        # True of every configuration but pruning: a softmax over the selected logits would give the dropped
        # slots their weight back.
        return self.prune_below_rank is None

    @property
    def may_drop_experts(self) -> bool:
        return self.prune_below_rank is not None

    def capacity(self, num_experts: int) -> int:
        if self.cache_capacity is None:
            return max(num_experts // 2, 1)
        if self.cache_capacity > num_experts:
            raise ValueError(f"cache_capacity {self.cache_capacity} exceeds the {num_experts} experts of the layer")
        return self.cache_capacity

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return ScoredCacheState(
            resident=jnp.zeros((num_experts,), dtype=jnp.bool_),
            last_used=jnp.full((num_experts,), -1, dtype=jnp.int32),
            preference_fast=jnp.zeros((num_experts,), dtype=jnp.float32),
            preference_slow=jnp.zeros((num_experts,), dtype=jnp.float32),
            clock=jnp.zeros((), dtype=jnp.int32),
            range_sum=jnp.zeros((), dtype=jnp.float32),
            range_count=jnp.zeros((), dtype=jnp.int32),
        )

    def route(
        self,
        router_logits: Float[Array, "batch experts"],
        active: Bool[Array, " batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        if not isinstance(state, ScoredCacheState):
            raise TypeError(f"ScoredCacheRouting needs a ScoredCacheState, got {type(state).__name__}")
        if self.forced_top >= num_active:
            raise ValueError(
                f"forced_top (J) = {self.forced_top} leaves no slot to the cache prior at top-{num_active};"
                " the rule would degrade to the base routing"
            )
        batch_size, num_experts = router_logits.shape
        capacity = self.capacity(num_experts)
        if capacity < num_active:
            raise ValueError(f"a cache of {capacity} experts cannot hold the {num_active} experts of one token")
        # As in CacheConditionalRouting, the rule works in the scores the routing function ranks experts by.
        logits = routing_function.gating_scores(router_logits, biases)
        base = routing_function(router_logits, biases, num_active=num_active)

        token_range = logits.max(axis=-1) - logits.min(axis=-1)
        if self.logit_range is None:
            has_history = _like(state.range_count > 0, token_range)
            running_mean = _like(state.range_sum / jnp.maximum(state.range_count, 1).astype(jnp.float32), token_range)
            delta = jnp.where(has_history, running_mean, token_range)
        else:
            delta = jnp.full((batch_size,), self.logit_range, dtype=jnp.float32)

        resident = _like(state.resident, logits)
        # Priorities of the whole step are those the state held before this token.
        priority = _like(self._priority(state), logits)
        own_ranking = jax.lax.top_k(logits, num_active)[1]
        own_top = _one_hot(own_ranking, num_experts)  # [batch, rank, experts]
        own_set = own_top.any(axis=1)

        if self.admission_budget > 0:
            missing = ~(own_top & resident[:, None, :]).any(axis=-1)  # [batch, rank]
            admitted_ranks = missing & (jnp.cumsum(missing, axis=-1) <= self.admission_budget)
            admitted = (own_top & admitted_ranks[:, :, None]).any(axis=1)
            resident = _inserted(resident, admitted, priority, own_set, capacity)

        # The first J ranks of the router's own top-k, with the tie-breaking of top_k itself.
        forced = own_top[:, : self.forced_top].any(axis=1)
        grade = _retention_grade(resident, priority) if self.graded_bonus else jnp.ones_like(logits)
        prior = jnp.where(forced, 1.0, jnp.where(resident, grade, 0.0))
        boosted = logits + self.bias * delta[:, None] * prior
        _, selected = jax.lax.top_k(boosted, num_active)
        weights = routing_function.weights_of(router_logits, selected, biases)
        if self.prune_below_rank is not None:
            in_cache = (_one_hot(selected, num_experts) & (resident | forced)[:, None, :]).any(axis=-1)
            kept = in_cache | (jnp.arange(num_active) < self.prune_below_rank)[None, :]
            wide = weights.astype(jnp.float32)
            kept_mass = jnp.where(kept, wide, 0.0).sum(axis=-1, keepdims=True)
            rescaled = jnp.where(kept, wide, 0.0) * (wide.sum(axis=-1, keepdims=True) / kept_mass)
            weights = rescaled.astype(weights.dtype)
        else:
            kept = jnp.ones(selected.shape, dtype=jnp.bool_)

        routing = RoutingMap(
            active_expert_indices=jnp.where(
                active[:, None], _like(selected, base.active_expert_indices), base.active_expert_indices
            ),
            active_expert_weights=jnp.where(
                active[:, None], _like(weights, base.active_expert_weights), base.active_expert_weights
            ),
            effective_logits=jnp.where(active[:, None], boosted, logits),
            dispatched=_like(kept, base.active_expert_indices) | ~active[:, None],
        )
        updated = self._updated_state(state, routing, resident, priority, own_set, token_range, capacity)
        if self.cold_start:
            updated = jax.tree.map(
                lambda new, old: jnp.where(
                    _like(jnp.broadcast_to(active.reshape((-1, *([1] * (old.ndim - 1)))), old.shape), old), new, old
                ),
                updated,
                state,
            )
        return routing, updated

    def _priority(self, state: ScoredCacheState) -> Float[Array, "batch experts"]:
        match self.priority:
            case CachePriority.RECENCY:
                return state.last_used.astype(jnp.float32)
            case CachePriority.ROUTER_PREFERENCE:
                return state.preference_fast + state.preference_slow

    def _updated_state(
        self,
        state: ScoredCacheState,
        routing: RoutingMap,
        resident: Bool[Array, "batch experts"],
        priority: Float[Array, "batch experts"],
        own_set: Bool[Array, "batch experts"],
        token_range: Float[Array, " batch"],
        capacity: int,
    ) -> ScoredCacheState:
        num_experts = state.last_used.shape[-1]
        num_active = routing.active_expert_indices.shape[-1]
        # Recency stamps as in CacheConditionalRouting: distinct within the step, the highest weight the
        # smallest. A dropped slot has weight zero, ranks after every dispatched one and stamps nothing.
        clock = _like(state.clock, routing.active_expert_weights[:, 0])
        stamps = clock[:, None] * num_active + _rank(routing.active_expert_weights)
        assert routing.dispatched is not None
        slots = _one_hot(routing.active_expert_indices, num_experts) & routing.dispatched[:, :, None]
        stamp_per_expert = (slots.astype(stamps.dtype) * stamps[:, :, None]).sum(axis=1).astype(jnp.int32)
        dispatched = slots.any(axis=1)
        preferred = own_set.astype(jnp.float32)
        return ScoredCacheState(
            resident=_like(_inserted(resident, dispatched, priority, dispatched, capacity), state.resident),
            last_used=jnp.where(
                _like(dispatched, state.last_used), _like(stamp_per_expert, state.last_used), state.last_used
            ),
            preference_fast=self.FAST_DECAY * state.preference_fast
            + (1.0 - self.FAST_DECAY) * _like(preferred, state.preference_fast),
            preference_slow=self.SLOW_DECAY * state.preference_slow
            + (1.0 - self.SLOW_DECAY) * _like(preferred, state.preference_slow),
            clock=state.clock + 1,
            range_sum=state.range_sum + _like(token_range, state.range_sum),
            range_count=state.range_count + 1,
        )


class WindowState(StateLayerBase):
    """State of a windowed rule: the state of the rule it restarts and the active tokens seen so far."""

    inner: StateLayerBase | None
    active_tokens: Int[Array, "*batch"]


@dataclass(frozen=True)
class WindowedRouting(RoutingIntervention):
    """A rule restarted at the start of every window of `window` active tokens.

    The active tokens of a sequence are cut into consecutive windows of `window` tokens, the first window
    starting at the first active token. Inside a window `rule` runs as on a sequence that begins with the
    window: at the first token of every window its state is the initial one, whatever it had accumulated
    before -- over earlier windows or over the tokens the rule was not active on. Tokens the rule is not
    active on are routed by `rule` as inactive ones and belong to no window.

    This is the rule of a verification pass that scores a block of `window` drafted tokens at once and keeps
    nothing between passes: the experts a block reads depend on the block alone, and its first token is
    routed by the model's own routing whenever `rule` starts from an empty history.
    """

    rule: RoutingIntervention
    window: int

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be positive, got {self.window}")
        if self.phases != self.rule.phases:
            raise ValueError(f"the window is cut over the phases of its rule: {self.phases} != {self.rule.phases}")

    @property
    def weighs_by_softmax_over_selection(self) -> bool:
        return self.rule.weighs_by_softmax_over_selection

    @property
    def may_drop_experts(self) -> bool:
        return self.rule.may_drop_experts

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:
        return WindowState(
            inner=self.rule.init_state(num_experts, dtype),
            active_tokens=jnp.zeros((), dtype=jnp.int32),
        )

    def route(
        self,
        router_logits: Float[Array, "batch experts"],
        active: Bool[Array, " batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        if not isinstance(state, WindowState):
            raise TypeError(f"WindowedRouting needs a WindowState, got {type(state).__name__}")
        counted = _like(active, state.active_tokens)
        opens_window = counted & (state.active_tokens % self.window == 0)
        inner = state.inner
        if inner is not None:
            fresh = self.rule.init_state(router_logits.shape[-1], router_logits.dtype)
            inner = jax.tree.map(
                lambda initial, current: jnp.where(
                    _like(
                        jnp.broadcast_to(
                            opens_window.reshape((-1, *([1] * (current.ndim - 1)))),
                            current.shape,
                        ),
                        current,
                    ),
                    jnp.broadcast_to(initial, current.shape).astype(current.dtype),
                    current,
                ),
                fresh,
                inner,
            )
        routing, updated = self.rule.route(router_logits, active, inner, routing_function, num_active, biases)
        return routing, WindowState(inner=updated, active_tokens=state.active_tokens + counted.astype(jnp.int32))


class BlockObjective(StrEnum):
    """What the set of a block is chosen to keep."""

    # The share of the model's own mixture: the experts the tokens themselves select, by their mixing weight.
    MASS = "mass"
    # The summed ranking score of the experts the tokens end up with inside the set, substitutes included.
    SCORE = "score"
    # The same greedy with the value of an expert being its share of the token's softmax mixture.
    SHARE = "share"
    # The experts of MASS, and no substitutes: a token dispatches only its own experts inside the set.
    OWN = "own"


class BlockState(StateLayerBase):
    """State of a block rule: the active tokens a sequence has seen, which fixes where its blocks begin."""

    active_tokens: Int[Array, "*batch"]


@dataclass(frozen=True)
class BlockSetRouting(RoutingIntervention):
    """One set of experts for every block of `window` active tokens, chosen from the whole block at once.

    The active tokens of a sequence are cut into consecutive blocks of `window` tokens, the first block
    starting at the first active token. A block gets one set of experts and every token of the block is
    routed to the experts the routing function ranks highest INSIDE that set, with the mixing weights the
    routing function gives them. Tokens the rule is not active on keep the model's own routing.

    The set keeps as much of the model's own mixture as its size allows. The mass of an expert in a block is
    the sum, over the tokens of the block, of the share of the mixing weight the model's own routing gives
    it (zero for the tokens that do not select it). With `size` the set is the `size` experts of the largest
    mass, which maximises the total share the tokens keep: that total is the sum of the masses of the set.
    With `threshold` the set is every expert whose mass is at least `threshold`, and never fewer than the
    experts one token needs (those of the largest mass): the size then follows the block, small where the
    tokens agree and large where they do not. Ties go to the lower expert index.

    With `objective` SCORE the set is chosen for what the tokens end up with, substitutes included. The value
    of an expert at a token is its ranking score (`RoutingFunction.gating_scores`) above the lowest score of
    that token, divided by the sum of that quantity over the token's own experts; a token that keeps its own
    experts therefore scores one, and a token that has to take a substitute loses only the difference
    between the two. The score of a set is the sum over the tokens of the values of the experts each token
    selects inside it, and the set grows greedily: at every step the expert that raises that score most is
    added (ties to the lower index). With `size` it stops at that many experts; with `threshold` it stops
    when the best gain falls below `threshold`, but not before the set holds the experts one token needs,
    and never beyond `max_size` experts.

    With `objective` SHARE the set is chosen by the greedy of SCORE over another value: the weight a softmax
    over all the scores of a token gives an expert, divided by the sum of those weights over the token's own
    experts. The own experts of a token are then worth their mixing weights, and a substitute the weight it
    would enter the token's mixture with. This is the value for a routing function that mixes experts by a
    softmax of their scores: there the weight of an expert falls off exponentially down the ranking while its
    score falls off linearly. Under any other routing function the value is still the softmax of its ranking
    scores, which is then not its mixture. `TreeMassRouting` is this objective on a tree.

    With `objective` OWN the set is the one MASS chooses by `threshold` (every expert whose mass is at least
    `threshold`, and the floor), but a token is not given substitutes: it dispatches those of its own experts
    that lie in the set, and the weights of these are rescaled to the sum the routing function gave the whole
    selection. An expert that few tokens want is then simply not run for them, instead of being replaced by an
    expert they did not select. The first expert of a token is dispatched always, so `forced_top` must be at
    least one for the set to hold everything the block reads.

    `forced_top` is a floor: the experts the routing function ranks first, second, ... up to `forced_top` at
    any token of the block are in the set of the block whatever their mass or gain. Under MASS and OWN they are
    added to the set the rule would choose anyway. Under SCORE and SHARE the greedy takes them first (in the order of
    their gain) and then goes on as before, so with `size` they count towards the size and a `size` smaller
    than their number leaves some of them out.

    The rule is not causal inside a block: the set depends on all its tokens, so a token is routed with
    knowledge of the tokens after it. It stands for a verification pass that scores a block of drafted
    tokens in parallel, where the router scores of the whole block are known before any expert runs. A block
    is chosen from the tokens of it that one call holds: when a call ends inside a block, the rest of the
    block is chosen on its own in the next call.
    """

    window: int
    size: int | None = None
    threshold: float | None = None
    objective: BlockObjective = BlockObjective.MASS
    max_size: int = 48
    forced_top: int = 0

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be positive, got {self.window}")
        if (self.size is None) == (self.threshold is None):
            raise ValueError("exactly one of size and threshold chooses the set of a block")
        if self.size is not None and self.size < 1:
            raise ValueError(f"size must be positive, got {self.size}")
        if self.threshold is not None and self.threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {self.threshold}")
        if self.max_size < 1:
            raise ValueError(f"max_size must be positive, got {self.max_size}")
        if self.forced_top < 0:
            raise ValueError(f"forced_top must be non-negative, got {self.forced_top}")
        if self.objective is BlockObjective.OWN and (self.threshold is None or self.forced_top < 1):
            raise ValueError("the OWN objective chooses its set by a threshold and needs a floor of at least one")

    @property
    def routes_blocks(self) -> bool:
        return True

    @property
    def may_drop_experts(self) -> bool:
        return self.objective is BlockObjective.OWN

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return BlockState(active_tokens=jnp.zeros((), dtype=jnp.int32))

    def route(
        self,
        router_logits: Float[Array, "batch experts"],  # noqa: ARG002
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,  # noqa: ARG002
        routing_function: RoutingFunction,  # noqa: ARG002
        num_active: int,  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        raise TypeError("BlockSetRouting chooses experts for a block of tokens at once; it has no single-token step")

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        if not isinstance(state, BlockState):
            raise TypeError(f"BlockSetRouting needs a BlockState, got {type(state).__name__}")
        num_tokens, batch_size, num_experts = router_logits.shape
        if self.size is not None and not num_active <= self.size <= num_experts:
            raise ValueError(
                f"the set of a block must hold between the {num_active} experts of one token and the"
                f" {num_experts} experts of the layer, got size {self.size}"
            )
        # Everything stays in the [tokens, batch, ...] layout of the call: the routing function is applied to
        # one time step at a time, as the scan of a causal rule applies it, and no axis is merged with the
        # (possibly sharded) batch axis.
        scores = jax.vmap(lambda step: routing_function.gating_scores(step, biases))(router_logits)
        base = jax.vmap(lambda step: routing_function(step, biases, num_active=num_active))(router_logits)
        # The phase mask is built outside any mesh; everything below combines it with values derived from
        # the logits, so it takes their sharding first.
        active = _like(active, scores[..., 0])

        # The share of the model's own mixture every expert carries at every token, as a dense table.
        own_weights = base.active_expert_weights.astype(jnp.float32)
        shares = own_weights / own_weights.sum(axis=-1, keepdims=True)
        own = base.active_expert_indices[..., None] == jnp.arange(num_experts)  # [tokens, batch, active, experts]
        share_table = (own.astype(jnp.float32) * shares[..., None]).sum(axis=2)

        # Blocks: the n-th active token of a sequence lies in block n // window. Inside one call a sequence
        # touches at most num_tokens // window + 2 blocks (a started one, whole ones, an unfinished one).
        seen_before = _like(jnp.broadcast_to(state.active_tokens, (num_tokens, batch_size)), active)
        counted = active.astype(jnp.int32)
        position = seen_before + jnp.cumsum(counted, axis=0) - counted
        slot = position // self.window - seen_before // self.window
        num_slots = num_tokens // self.window + 2
        member = active[:, :, None] & (slot[:, :, None] == jnp.arange(num_slots)[None, None, :])
        mass = jnp.einsum("tbw,tbe->wbe", member.astype(jnp.float32), share_table)

        # The floor: the experts ranked in the first `forced_top` places at any token of the block.
        if self.forced_top > 0:
            _, first = jax.lax.top_k(scores, min(self.forced_top, num_experts))
            ranked_first = (first[..., None] == jnp.arange(num_experts)).any(axis=2)
            forced = jnp.einsum("tbw,tbe->wbe", member.astype(jnp.float32), ranked_first.astype(jnp.float32)) > 0.5
        else:
            forced = mass < 0.0  # nothing: masses are non-negative
        match self.objective:
            case BlockObjective.MASS:
                # Experts in the order of their mass, ties to the lower index (a stable sort of the negated mass).
                order = jnp.argsort(-mass, axis=-1, stable=True)
                rank = jnp.argsort(order, axis=-1, stable=True)
                if self.size is not None:
                    in_set = (rank < self.size) | forced
                else:
                    assert self.threshold is not None  # exactly one of the two is set
                    in_set = (mass >= self.threshold) | (rank < num_active) | forced
            case BlockObjective.SCORE:
                above_lowest = scores - scores.min(axis=-1, keepdims=True)
                own_total = jnp.where(own.any(axis=2), above_lowest, 0.0).sum(axis=-1, keepdims=True)
                in_set = self._greedy_score_set(
                    member.astype(jnp.float32), above_lowest / own_total, forced, num_active
                )
            case BlockObjective.SHARE:
                share = jax.nn.softmax(scores, axis=-1)
                own_total = jnp.where(own.any(axis=2), share, 0.0).sum(axis=-1, keepdims=True)
                in_set = self._greedy_score_set(member.astype(jnp.float32), share / own_total, forced, num_active)
            case BlockObjective.OWN:
                assert self.threshold is not None  # checked at construction
                in_set = (mass >= self.threshold) | forced
        token_set = jnp.einsum("tbw,wbe->tbe", member.astype(jnp.float32), in_set.astype(jnp.float32)) > 0.5
        seen_after = state.active_tokens + _like(counted.sum(axis=0), state.active_tokens)
        if self.objective is BlockObjective.OWN:
            routing = _own_experts_inside(base, own, token_set, active, scores)
            return routing, BlockState(active_tokens=seen_after)

        restricted = jnp.where(token_set, scores, -jnp.inf)
        _, selected = jax.lax.top_k(restricted, num_active)
        selected = _like(selected, base.active_expert_indices)
        weights = jax.vmap(lambda step, chosen: routing_function.weights_of(step, chosen, biases))(
            router_logits, selected
        )
        routing = RoutingMap(
            active_expert_indices=jnp.where(active[:, :, None], selected, base.active_expert_indices),
            active_expert_weights=jnp.where(
                active[:, :, None], _like(weights, base.active_expert_weights), base.active_expert_weights
            ),
            effective_logits=jnp.where(active[:, :, None], restricted, scores),
        )
        return routing, BlockState(active_tokens=seen_after)

    def _greedy_score_set(
        self,
        member: Float[Array, "tokens batch blocks"],
        values: Float[Array, "tokens batch experts"],
        forced: Bool[Array, "blocks batch experts"],
        num_active: int,
    ) -> Bool[Array, "blocks batch experts"]:
        """The set of every block under the SCORE objective (see the class docstring)."""
        num_experts = values.shape[-1]
        steps = self.size if self.size is not None else min(self.max_size, num_experts)
        zeros = jnp.einsum("tbw,tbe->wbe", member, values) * 0.0  # [blocks, batch, experts], sharded like a result
        expert_ids = jnp.arange(num_experts)

        def add_expert(
            carry: tuple[Array, Array, Array, Array], _: None
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            taken, best_values, count, growing = carry
            # A new expert enters the `num_active` best of a token by pushing out the weakest of them.
            token_gain = jnp.maximum(values - best_values[..., :1], 0.0)
            gain = jnp.where(taken, -jnp.inf, jnp.einsum("tbw,tbe->wbe", member, token_gain))
            # The floor is laid first: while a forced expert is still out, the best of them is taken, whatever
            # the threshold says.
            floor_left = forced & ~taken
            lays_floor = floor_left.any(axis=-1)
            best = jnp.argmax(jnp.where(lays_floor[..., None] & ~floor_left, -jnp.inf, gain), axis=-1)
            if self.threshold is None:
                adds = growing
            else:
                adds = growing & (lays_floor | (count < num_active) | (gain.max(axis=-1) >= self.threshold))
            added = (best[..., None] == expert_ids) & adds[..., None]
            token_added = jnp.einsum("tbw,wbe->tbe", member, added.astype(jnp.float32))
            candidate = (values * token_added).sum(axis=-1, keepdims=True)
            best_values = jnp.sort(jnp.concatenate([best_values, candidate], axis=-1), axis=-1)[..., 1:]
            return (taken | added, best_values, count + adds.astype(jnp.int32), adds), None

        initial = (
            zeros > 1.0,
            values[..., :num_active] * 0.0,
            zeros[..., 0].astype(jnp.int32),
            zeros[..., 0] < 1.0,
        )
        (taken, _, _, _), _ = jax.lax.scan(add_expert, initial, None, length=steps)
        return taken


class TreeWeightState(StateLayerBase):
    """State of a weighted tree rule: the weight of the node every sequence of the next call stands for.

    The caller writes it before a call; the rule reads it and leaves it as it is.
    """

    node_weight: Float[Array, "*batch"]


@dataclass(frozen=True)
class TreeSetRouting(RoutingIntervention):
    """One set of experts for a draft tree that a call verifies as a batch of root-to-node paths.

    Every sequence of the batch holds the path from the root of the tree to one of its nodes: its active tokens
    are that path and the LAST active token is the node the sequence stands for. The tokens before it repeat
    nodes that other sequences stand for. A sequence without active tokens stands for nothing.

    The whole call gets one set of experts. It is chosen from the nodes alone, so that a node repeated on several
    paths counts once, by the greedy of `BlockSetRouting` under its SCORE objective with all the nodes as one
    block: the value of an expert at a node is its ranking score above the lowest score of the node, divided by
    the sum of that quantity over the node's own experts; the set grows by the expert that raises the summed value
    of what the nodes select inside it most (ties to the lower index) and stops when the best gain falls below
    `threshold`, but not before it holds the experts one token needs and never beyond `max_size`. `forced_top` is
    the same floor: the experts ranked in the first `forced_top` places at any node are in the set and are taken
    first.

    Every active token, repeated or not, is routed to the experts the routing function ranks highest inside the
    set. Two copies of a node have the same ancestors and the same set, hence the same routing, so the batch
    computes what a tree-structured pass over the distinct nodes would. Tokens the rule is not active on keep the
    model's own routing.

    With `substitutes` a token instead keeps those of its own experts that lie in the set, with their own mixing
    weights, and every other slot of its selection is filled, in the order of rank, by a stand-in for the expert
    it held: the first expert of that expert's list in `substitutes` (one list per expert, most fitting first)
    that lies in the set and that the token does not run yet; when none does, the expert of the set the routing
    function ranks highest among those still free. A stand-in takes the mixing weight of the expert it replaces,
    so the weights of a token still sum as the routing function made them.

    With `own_normalization` (softmax routing only) every expert a token runs gets the weight a softmax over the
    token's OWN selection gives it: exp(score) over the sum of exp over the token's own top-k. Its own experts
    inside the set keep their weights, and an expert of the set it did not select enters with the weight it would
    have had among them, instead of the weights being renormalized over what runs; the weights then sum to less
    than one when the token runs experts it did not select. Not together with `substitutes`.
    """

    threshold: float
    max_size: int = 48
    forced_top: int = 0
    substitutes: tuple[tuple[int, ...], ...] | None = None
    own_normalization: bool = False

    def __post_init__(self) -> None:
        if self.substitutes is not None and self.own_normalization:
            raise ValueError("stand-ins keep the weights of the experts they replace; own_normalization has no say")
        if self.threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {self.threshold}")
        if self.max_size < 1:
            raise ValueError(f"max_size must be positive, got {self.max_size}")
        if self.forced_top < 0:
            raise ValueError(f"forced_top must be non-negative, got {self.forced_top}")
        if self.substitutes is not None:
            experts = len(self.substitutes)
            for expert, listed in enumerate(self.substitutes):
                if len(set(listed)) != len(listed) or any(not 0 <= other < experts for other in listed):
                    raise ValueError(f"the stand-ins of expert {expert} must be distinct experts, got {listed}")
                if expert in listed:
                    raise ValueError(f"expert {expert} cannot stand in for itself")

    @property
    def routes_blocks(self) -> bool:
        return True

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return None

    def route(
        self,
        router_logits: Float[Array, "batch experts"],  # noqa: ARG002
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,  # noqa: ARG002
        routing_function: RoutingFunction,  # noqa: ARG002
        num_active: int,  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        raise TypeError("TreeSetRouting chooses experts for a whole tree at once; it has no single-token step")

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        num_experts = router_logits.shape[-1]
        scores = jax.vmap(lambda step: routing_function.gating_scores(step, biases))(router_logits)
        base = jax.vmap(lambda step: routing_function(step, biases, num_active=num_active))(router_logits)
        active = _like(active, scores[..., 0])

        # The node of a sequence is its last active token: the one with no active token after it.
        counted = active.astype(jnp.int32)
        active_from_here = jnp.cumsum(counted[::-1], axis=0)[::-1]
        node = (active & (active_from_here == 1)).astype(jnp.float32)

        node_weight = self._node_weights(node, state)

        own = base.active_expert_indices[..., None] == jnp.arange(num_experts)  # [tokens, batch, active, experts]
        values = self._values(scores, own.any(axis=2), routing_function)
        if self.forced_top > 0:
            _, first = jax.lax.top_k(scores, min(self.forced_top, num_experts))
            ranked_first = (first[..., None] == jnp.arange(num_experts)).any(axis=2)
            forced = jnp.einsum("tb,tbe->e", node, ranked_first.astype(jnp.float32)) > 0.5
        else:
            forced = jnp.zeros((num_experts,), dtype=jnp.bool_)
        in_set = self._greedy_set(node_weight, values, forced, num_active)
        token_set = jnp.broadcast_to(in_set, scores.shape)
        routing = _routed_inside(
            token_set,
            active,
            router_logits,
            scores,
            base,
            routing_function,
            num_active,
            biases,
            self.substitutes,
            own_normalization=self.own_normalization,
            drop_outside=self._routes_below_selection,
        )
        return routing, state

    @property
    def _routes_below_selection(self) -> bool:
        """Whether the set may hold fewer experts than a token selects (the other slots are then not dispatched)."""
        return False

    def _set_floor(self, num_active: int) -> int:
        """The experts the set holds before the threshold may stop it: those one token needs."""
        return num_active

    def _short_of_mass(
        self,
        node: Float[Array, "tokens batch"],  # noqa: ARG002
        best_values: Float[Array, "tokens batch active"],  # noqa: ARG002
    ) -> Bool[Array, ""] | None:
        """Whether the nodes keep too little of their mixtures for the set to stop; None: no such floor."""
        return None

    def _node_weights(
        self,
        node: Float[Array, "tokens batch"],
        state: StateLayerBase | None,  # noqa: ARG002
    ) -> Float[Array, "tokens batch"]:
        """The weight of every token in the gain of an expert: one at the nodes (`node`), zero elsewhere."""
        return node

    def _token_gain(
        self,
        values: Float[Array, "tokens batch experts"],
        best_values: Float[Array, "tokens batch active"],
    ) -> Float[Array, "tokens batch experts"]:
        """What each expert adds to what a token keeps, given the token's best values inside the set (ascending).

        A new expert enters the best of a token by pushing out the weakest of them, so it adds the excess of its value
        over that weakest one.
        """
        return jnp.maximum(values - best_values[..., :1], 0.0)

    def _values(
        self,
        scores: Float[Array, "tokens batch experts"],
        own: Bool[Array, "tokens batch experts"],
        routing_function: RoutingFunction,  # noqa: ARG002
    ) -> Float[Array, "tokens batch experts"]:
        """The value of every expert at every token; the values of a token's own experts (`own`) sum to one."""
        above_lowest = scores - scores.min(axis=-1, keepdims=True)
        own_total = jnp.where(own, above_lowest, 0.0).sum(axis=-1, keepdims=True)
        return above_lowest / own_total

    def _greedy_set(
        self,
        node: Float[Array, "tokens batch"],
        values: Float[Array, "tokens batch experts"],
        forced: Bool[Array, " experts"],
        num_active: int,
    ) -> Bool[Array, " experts"]:
        """The set of the call: the greedy of the class docstring over the tokens that `node` marks.

        `node` is the weight of every token in the gain: zero off the nodes, one at a node of the unweighted rule.
        """
        num_experts = values.shape[-1]
        expert_ids = jnp.arange(num_experts)
        floor = self._set_floor(num_active)

        def add_expert(
            carry: tuple[Array, Array, Array, Array], _: None
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            taken, best_values, count, growing = carry
            token_gain = self._token_gain(values, best_values)
            gain = jnp.where(taken, -jnp.inf, jnp.einsum("tb,tbe->e", node, token_gain))
            floor_left = forced & ~taken
            lays_floor = floor_left.any()
            best = jnp.argmax(jnp.where(lays_floor & ~floor_left, -jnp.inf, gain))
            grows = lays_floor | (count < floor) | (gain.max() >= self.threshold)
            short = self._short_of_mass(node, best_values)
            if short is not None:
                grows = grows | short
            adds = growing & grows
            added = (best == expert_ids) & adds
            candidate = (values * added.astype(values.dtype)).sum(axis=-1, keepdims=True)
            best_values = jnp.sort(jnp.concatenate([best_values, candidate], axis=-1), axis=-1)[..., 1:]
            return (taken | added, best_values, count + adds.astype(jnp.int32), adds), None

        initial = (
            jnp.zeros((num_experts,), dtype=jnp.bool_),
            values[..., :num_active] * 0.0,
            jnp.zeros((), dtype=jnp.int32),
            jnp.ones((), dtype=jnp.bool_),
        )
        (taken, _, _, _), _ = jax.lax.scan(add_expert, initial, None, length=min(self.max_size, num_experts))
        return taken


def _stand_ins(
    own: Int[Array, "tokens batch active"],
    members: Bool[Array, "tokens batch experts"],
    scores: Float[Array, "tokens batch experts"],
    substitutes: tuple[tuple[int, ...], ...],
) -> Int[Array, "tokens batch active"]:
    """The experts a token runs under `TreeSetRouting.substitutes` (see its docstring), slot by slot."""
    num_experts = members.shape[-1]
    if len(substitutes) != num_experts:
        raise ValueError(f"stand-in lists for {len(substitutes)} experts, the layer has {num_experts}")
    listed = max((len(entry) for entry in substitutes), default=0)
    position = np.full((num_experts, num_experts), listed, dtype=np.int32)
    for expert, entry in enumerate(substitutes):
        position[expert, list(entry)] = np.arange(len(entry), dtype=np.int32)
    position_table = jnp.asarray(position)
    # Free experts not on the list come after every listed one, in the order the routing function ranks them.
    score_rank = jnp.argsort(jnp.argsort(-scores, axis=-1, stable=True), axis=-1, stable=True)
    kept = jnp.take_along_axis(members, own, axis=-1)
    kept_table = ((own[..., None] == jnp.arange(num_experts)) & kept[..., None]).any(axis=-2)

    def fill(available: Array, slot: Array) -> tuple[Array, Array]:
        expert = jnp.take(own, slot, axis=-1)
        on_list = position_table[expert]
        cost = jnp.where(on_list < listed, on_list, listed + score_rank).astype(jnp.float32)
        choice = jnp.argmin(jnp.where(available, cost, jnp.inf), axis=-1).astype(own.dtype)
        need = ~jnp.take(kept, slot, axis=-1)
        taken = (choice[..., None] == jnp.arange(num_experts)) & need[..., None]
        return available & ~taken, jnp.where(need, choice, expert)

    _, chosen = jax.lax.scan(fill, members & ~kept_table, jnp.arange(own.shape[-1]))
    return jnp.moveaxis(chosen, 0, -1)


def _routed_inside(
    token_set: Bool[Array, "tokens batch experts"],
    active: Bool[Array, "tokens batch"],
    router_logits: Float[Array, "tokens batch experts"],
    scores: Float[Array, "tokens batch experts"],
    base: RoutingMap,
    routing_function: RoutingFunction,
    num_active: int,
    biases: Float[Array, " experts"] | None,
    substitutes: tuple[tuple[int, ...], ...] | None,
    *,
    own_normalization: bool = False,
    drop_outside: bool = False,
) -> RoutingMap:
    """The routing of the active tokens inside their sets: the routing function's best inside the set with its
    weights (over the selection, or with `own_normalization` over the token's own selection), or, with
    `substitutes`, the own experts inside the set and stand-ins with the own weights.

    With `drop_outside` a set may hold fewer experts than a token selects: the slots its best inside the set leaves
    over (they fall outside the set) are not dispatched, and the weights of the dispatched experts are rescaled to
    the sum the routing function gave the whole selection. Only without `substitutes` and `own_normalization`."""
    restricted = jnp.where(token_set, scores, -jnp.inf)
    dispatched = None
    if drop_outside and (substitutes is not None or own_normalization):
        raise ValueError("a set smaller than the selection is routed without stand-ins and own normalization")
    if substitutes is None:
        _, selected = jax.lax.top_k(restricted, num_active)
        selected = _like(selected, base.active_expert_indices)
        if own_normalization:
            if not isinstance(routing_function, SoftmaxRouting):
                raise TypeError(
                    f"own_normalization needs a softmax routing function, got {type(routing_function).__name__}"
                )
            logits = router_logits.astype(jnp.float32)
            own_total = jax.nn.logsumexp(jnp.take_along_axis(logits, base.active_expert_indices, axis=-1), axis=-1)
            weights = jnp.exp(jnp.take_along_axis(logits, selected, axis=-1) - own_total[..., None])
        else:
            weights = jax.vmap(lambda step, chosen: routing_function.weights_of(step, chosen, biases))(
                router_logits, selected
            )
        if drop_outside:
            inside = jnp.take_along_axis(token_set, selected, axis=-1)
            wide = weights.astype(jnp.float32)
            kept = jnp.where(inside, wide, 0.0)
            weights = (kept * (wide.sum(axis=-1, keepdims=True) / kept.sum(axis=-1, keepdims=True))).astype(
                weights.dtype
            )
            dispatched = _like(inside, base.active_expert_indices) | ~active[:, :, None]
        effective = restricted
    else:
        selected = _like(
            _stand_ins(base.active_expert_indices, token_set, scores, substitutes), base.active_expert_indices
        )
        weights = base.active_expert_weights
        # The run experts are lifted above every other expert of the set, so that the top-k of the effective
        # logits is what runs, and the finite entries are still the set.
        run = (selected[..., None] == jnp.arange(scores.shape[-1])).any(axis=-2)
        span = scores.max(axis=-1, keepdims=True) - scores.min(axis=-1, keepdims=True) + 1.0
        effective = jnp.where(run, restricted + span, restricted)
    return RoutingMap(
        active_expert_indices=jnp.where(active[:, :, None], selected, base.active_expert_indices),
        active_expert_weights=jnp.where(
            active[:, :, None], _like(weights, base.active_expert_weights), base.active_expert_weights
        ),
        effective_logits=jnp.where(active[:, :, None], effective, scores),
        dispatched=dispatched,
    )


def _own_experts_inside(
    base: RoutingMap,
    own: Bool[Array, "tokens batch active experts"],
    token_set: Bool[Array, "tokens batch experts"],
    active: Bool[Array, "tokens batch"],
    scores: Float[Array, "tokens batch experts"],
) -> RoutingMap:
    """The model's own routing with, at every active token, the experts outside `token_set` not dispatched.

    The weights of the dispatched experts are rescaled to the sum the routing function gave the whole
    selection. The first expert of a token is dispatched whatever the set holds.
    """
    first = jnp.arange(own.shape[2]) == 0
    kept = (own & token_set[:, :, None, :]).any(axis=-1) | first
    wide = base.active_expert_weights.astype(jnp.float32)
    kept_mass = jnp.where(kept, wide, 0.0).sum(axis=-1, keepdims=True)
    rescaled = (jnp.where(kept, wide, 0.0) * (wide.sum(axis=-1, keepdims=True) / kept_mass)).astype(
        base.active_expert_weights.dtype
    )
    return RoutingMap(
        active_expert_indices=base.active_expert_indices,
        active_expert_weights=jnp.where(
            active[:, :, None], _like(rescaled, base.active_expert_weights), base.active_expert_weights
        ),
        effective_logits=scores,
        dispatched=_like(kept, base.active_expert_indices) | ~active[:, :, None],
    )


@dataclass(frozen=True)
class TreeOwnRouting(RoutingIntervention):
    """One set of experts for a draft tree verified as a batch of root-to-node paths, without substitutes.

    The layout of a call is that of `TreeSetRouting`: every sequence holds the path from the root to one node,
    and the node is its last active token. The mass of an expert is the sum, over the nodes, of the share of
    the mixing weight the model's own routing gives it at the node (zero where the node does not select it). The
    set of the call is every expert whose mass is at least `threshold`, together with the experts ranked in the
    first `forced_top` places at any node.

    Every active token dispatches those of its own experts that lie in the set, with weights rescaled to the
    sum the routing function gave its whole selection; its other experts are not run and nothing replaces them.
    The first expert of a token is dispatched always, which the floor (`forced_top` of at least one) already
    puts into the set for every node. Tokens the rule is not active on keep the model's own routing.

    Against `TreeSetRouting`, a node that loses an expert here loses that expert's part of its mixture and no
    more, where there it also takes in an expert it did not select.
    """

    threshold: float
    forced_top: int = 1

    def __post_init__(self) -> None:
        if self.threshold < 0.0:
            raise ValueError(f"threshold must be non-negative, got {self.threshold}")
        if self.forced_top < 1:
            raise ValueError(f"forced_top must be at least one, got {self.forced_top}")

    @property
    def routes_blocks(self) -> bool:
        return True

    @property
    def may_drop_experts(self) -> bool:
        return True

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return None

    def route(
        self,
        router_logits: Float[Array, "batch experts"],  # noqa: ARG002
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,  # noqa: ARG002
        routing_function: RoutingFunction,  # noqa: ARG002
        num_active: int,  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        raise TypeError("TreeOwnRouting chooses experts for a whole tree at once; it has no single-token step")

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        num_experts = router_logits.shape[-1]
        scores = jax.vmap(lambda step: routing_function.gating_scores(step, biases))(router_logits)
        base = jax.vmap(lambda step: routing_function(step, biases, num_active=num_active))(router_logits)
        active = _like(active, scores[..., 0])

        # The node of a sequence is its last active token: the one with no active token after it.
        counted = active.astype(jnp.int32)
        active_from_here = jnp.cumsum(counted[::-1], axis=0)[::-1]
        node = (active & (active_from_here == 1)).astype(jnp.float32)

        own = base.active_expert_indices[..., None] == jnp.arange(num_experts)  # [tokens, batch, active, experts]
        own_weights = base.active_expert_weights.astype(jnp.float32)
        shares = own_weights / own_weights.sum(axis=-1, keepdims=True)
        share_table = (own.astype(jnp.float32) * shares[..., None]).sum(axis=2)
        mass = jnp.einsum("tb,tbe->e", node, share_table)
        _, first = jax.lax.top_k(scores, min(self.forced_top, num_experts))
        ranked_first = (first[..., None] == jnp.arange(num_experts)).any(axis=2)
        forced = jnp.einsum("tb,tbe->e", node, ranked_first.astype(jnp.float32)) > 0.5
        in_set = (mass >= self.threshold) | forced
        token_set = jnp.broadcast_to(in_set, scores.shape)
        return _own_experts_inside(base, own, token_set, active, scores), state


@dataclass(frozen=True)
class TreeMassRouting(TreeSetRouting):
    """`TreeSetRouting` whose value of an expert is its share of the node's mixture.

    A softmax routing function mixes the experts of a token with the softmax of their scores, so what a token
    loses with an expert is that expert's mixing weight, which falls off exponentially down the ranking, while
    the score itself falls off linearly. Here the value of an expert at a node is the weight a softmax over all
    the scores of the node gives it, divided by the sum of those weights over the node's own experts: the own
    experts of a node are worth their mixing weights, which sum to one, and an expert outside them is worth the
    weight it would enter the node's mixture with, relative to that mixture. The set grows by the expert that
    raises the summed value of what the nodes select inside it most and stops when the best gain falls below
    `threshold`: an expert that carries less than `threshold` of the mixtures of all the nodes together is left
    out. Everything else -- which tokens are nodes, the floor `forced_top`, `max_size`, the routing of every
    active token inside the set -- is `TreeSetRouting`.

    The rule is meant for a softmax routing function. Under any other the value is still the softmax of its
    ranking scores, which is then not its mixture.

    With `expert_scale` (one positive number per expert) the value of an expert is its mixing weight times its
    scale, again divided by the sum of that product over the node's own experts: with the typical size of an
    expert's output as its scale, an expert is worth the size of its contribution to the node's output rather
    than its weight alone.

    With `value_power` p the mixing weight enters the value as its p-th power (times the scale), again normalized
    over the node's own experts: with p = 2 and the experts' mean output energies as scales an expert is worth the
    second-order cost of leaving it out, which is what a divergence between the outputs responds to.

    With `loss_power` a > 1 a node is worth a concave function of what it keeps instead of the kept value itself:
    1 - (1 - kept)^a, where kept is the sum of the node's best values inside the set (one when it keeps all its own
    experts). A lost share costs more the more of its mixture a node has already lost, so the set spreads the
    losses over the nodes rather than leaving a few of them with little. The gain of an expert is the rise in that
    utility, weighted as before; a = 1 is the linear rule.
    """

    expert_scale: tuple[float, ...] | None = None
    value_power: float = 1.0
    loss_power: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.expert_scale is not None and not all(scale > 0.0 for scale in self.expert_scale):
            raise ValueError("the scale of every expert must be positive")
        if not self.value_power > 0.0:
            raise ValueError(f"value_power must be positive, got {self.value_power}")
        if not self.loss_power >= 1.0:
            raise ValueError(f"loss_power must be at least one (a concave utility), got {self.loss_power}")

    def _token_gain(
        self,
        values: Float[Array, "tokens batch experts"],
        best_values: Float[Array, "tokens batch active"],
    ) -> Float[Array, "tokens batch experts"]:
        excess = super()._token_gain(values, best_values)
        if self.loss_power == 1.0:
            return excess
        # What a node has not kept, before and after the expert enters its best.
        lost = jnp.clip(1.0 - best_values.sum(axis=-1, keepdims=True), 0.0, 1.0)
        return lost**self.loss_power - jnp.clip(lost - excess, 0.0, 1.0) ** self.loss_power

    def _values(
        self,
        scores: Float[Array, "tokens batch experts"],
        own: Bool[Array, "tokens batch experts"],
        routing_function: RoutingFunction,  # noqa: ARG002
    ) -> Float[Array, "tokens batch experts"]:
        mass = jax.nn.softmax(scores, axis=-1)
        if self.value_power != 1.0:
            mass = mass**self.value_power
        if self.expert_scale is not None:
            if len(self.expert_scale) != scores.shape[-1]:
                raise ValueError(f"{len(self.expert_scale)} expert scales for {scores.shape[-1]} experts")
            mass = mass * jnp.asarray(self.expert_scale, dtype=jnp.float32)
        own_total = jnp.where(own, mass, 0.0).sum(axis=-1, keepdims=True)
        return mass / own_total


@dataclass(frozen=True)
class TreeWeightedMassRouting(TreeMassRouting):
    """`TreeMassRouting` in which the nodes do not count equally.

    The output of a node is used only when the node is accepted, and the caller, who knows how likely that is,
    gives every sequence the weight of its node through the rule's state (`TreeWeightState`, one weight per
    sequence, written before the call). The gain of an expert is the sum over the nodes of weight times the rise
    in value, and `threshold` is compared with that weighted gain: with the acceptance probability as the
    weight, the set keeps the largest expected value of the nodes that end up used. The floor `forced_top` and
    the routing of the tokens inside the set take no weights. Equal weights of one give `TreeMassRouting`.
    """

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return TreeWeightState(node_weight=jnp.ones((), dtype=jnp.float32))

    def _node_weights(
        self,
        node: Float[Array, "tokens batch"],
        state: StateLayerBase | None,
    ) -> Float[Array, "tokens batch"]:
        if not isinstance(state, TreeWeightState):
            raise TypeError(
                "a weighted tree rule reads the weights of the nodes from its state (TreeWeightState),"
                f" got {type(state).__name__}"
            )
        return node * state.node_weight.astype(jnp.float32)[None, :]


LOG_UTILITY_FLOOR = 1e-3
"""The least kept share `TreeWeightedMassFloorRouting` takes the logarithm of under `log_utility`."""


@dataclass(frozen=True)
class TreeWeightedMassFloorRouting(TreeWeightedMassRouting):
    """`TreeWeightedMassRouting` whose set may hold fewer experts than a token selects.

    The set stops when the best gain falls below `threshold`, but not before it holds `min_size` experts and not
    while the nodes keep less than `mass_floor` of their mixtures: what a node keeps is the sum of its best values
    inside the set (one when the set holds all its own experts), averaged over the nodes with the weights of the
    gain. A token is routed to the experts the routing function ranks highest inside the set, at most as many as
    it selects; when the set holds fewer, its other slots are not dispatched and the weights of the dispatched
    experts are rescaled to the sum the routing function gave the selection. With `min_size` equal to the experts a
    token selects and no mass floor this is `TreeWeightedMassRouting`. Stand-ins and own normalization are not
    defined for a set smaller than the selection.

    With `log_utility` a node is worth the logarithm of what it keeps (counted as at least `LOG_UTILITY_FLOOR`, so
    that a node which keeps nothing yet is worth a finite amount): a lost share costs about its own size while the
    node keeps most of its mixture and more the more the node has already lost, with no parameter. It replaces
    `loss_power`, which must then be one.
    """

    min_size: int = 1
    mass_floor: float = 0.0
    log_utility: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.min_size < 1:
            raise ValueError(f"min_size must be at least one, got {self.min_size}")
        if not 0.0 <= self.mass_floor <= 1.0:
            raise ValueError(f"mass_floor is a share of the mixtures, between zero and one, got {self.mass_floor}")
        if self.substitutes is not None or self.own_normalization:
            raise ValueError("a set smaller than the selection is routed without stand-ins and own normalization")
        if self.log_utility and self.loss_power != 1.0:
            raise ValueError(f"log_utility replaces loss_power, which must then be one, got {self.loss_power}")

    def _token_gain(
        self,
        values: Float[Array, "tokens batch experts"],
        best_values: Float[Array, "tokens batch active"],
    ) -> Float[Array, "tokens batch experts"]:
        excess = super()._token_gain(values, best_values)
        if not self.log_utility:
            return excess
        kept = jnp.maximum(best_values.sum(axis=-1, keepdims=True), LOG_UTILITY_FLOOR)
        return jnp.log1p(excess / kept)

    @property
    def _routes_below_selection(self) -> bool:
        return True

    def _set_floor(self, num_active: int) -> int:  # noqa: ARG002
        return self.min_size

    def _short_of_mass(
        self,
        node: Float[Array, "tokens batch"],
        best_values: Float[Array, "tokens batch active"],
    ) -> Bool[Array, ""] | None:
        if self.mass_floor == 0.0:
            return None
        kept = jnp.einsum("tb,tb->", node, best_values.sum(axis=-1))
        return kept < self.mass_floor * node.sum()


@dataclass(frozen=True)
class TreeBatchRouting(TreeWeightedMassRouting):
    """`TreeWeightedMassRouting` for several trees verified in one call, every tree with a set of its own.

    The batch holds the trees one after another, `nodes` sequences each: sequences 0 .. nodes - 1 are the paths
    of the first tree, the next `nodes` those of the second, and so on. A tree with fewer nodes leaves the rest
    of its sequences without active tokens. Every tree gets the set `TreeWeightedMassRouting` would choose for
    it alone, from its own nodes and their weights, and every active token is routed inside the set of its
    sequence's tree. One tree of `nodes` sequences is `TreeWeightedMassRouting` itself.
    """

    nodes: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.nodes < 1:
            raise ValueError(f"a tree holds at least one node, got {self.nodes}")

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        _, batch_size, num_experts = router_logits.shape
        if batch_size % self.nodes != 0:
            raise ValueError(f"a batch of {batch_size} sequences is not a whole number of trees of {self.nodes}")
        scores = jax.vmap(lambda step: routing_function.gating_scores(step, biases))(router_logits)
        base = jax.vmap(lambda step: routing_function(step, biases, num_active=num_active))(router_logits)
        active = _like(active, scores[..., 0])

        counted = active.astype(jnp.int32)
        active_from_here = jnp.cumsum(counted[::-1], axis=0)[::-1]
        node = (active & (active_from_here == 1)).astype(jnp.float32)
        node_weight = self._node_weights(node, state)

        own = base.active_expert_indices[..., None] == jnp.arange(num_experts)  # [tokens, batch, active, experts]
        values = self._values(scores, own.any(axis=2), routing_function)
        # member[b, g]: sequence b is a path of tree g.
        member = (jnp.arange(batch_size)[:, None] // self.nodes == jnp.arange(batch_size // self.nodes)).astype(
            jnp.float32
        )
        if self.forced_top > 0:
            _, first = jax.lax.top_k(scores, min(self.forced_top, num_experts))
            ranked_first = (first[..., None] == jnp.arange(num_experts)).any(axis=2)
            forced = jnp.einsum("tb,bg,tbe->ge", node, member, ranked_first.astype(jnp.float32)) > 0.5
        else:
            forced = jnp.zeros((batch_size // self.nodes, num_experts), dtype=jnp.bool_)
        in_set = self._greedy_sets(node_weight, values, forced, member, num_active)
        sequence_set = jnp.einsum("bg,ge->be", member, in_set.astype(jnp.float32)) > 0.5
        token_set = jnp.broadcast_to(sequence_set[None], scores.shape)
        return (
            _routed_inside(
                token_set,
                active,
                router_logits,
                scores,
                base,
                routing_function,
                num_active,
                biases,
                self.substitutes,
                own_normalization=self.own_normalization,
            ),
            state,
        )

    def _greedy_sets(
        self,
        node: Float[Array, "tokens batch"],
        values: Float[Array, "tokens batch experts"],
        forced: Bool[Array, "trees experts"],
        member: Float[Array, "batch trees"],
        num_active: int,
    ) -> Bool[Array, "trees experts"]:
        """The set of every tree: `TreeSetRouting._greedy_set` run for all the trees at once, each on the tokens
        of its own sequences."""
        num_experts = values.shape[-1]
        expert_ids = jnp.arange(num_experts)
        weight = node[:, :, None] * member[None, :, :]  # [tokens, batch, trees]: the token's weight in its tree
        # A token that is no node weighs nothing in any gain. Its values are dropped as well: the rows of a tree
        # with fewer nodes are padding, and whatever a padded row holds must not reach the sums of the others.
        values = jnp.where(node[:, :, None] > 0.0, values, 0.0)

        def add_expert(
            carry: tuple[Array, Array, Array, Array], _: None
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            taken, best_values, count, growing = carry
            token_gain = self._token_gain(values, best_values)
            gain = jnp.where(taken, -jnp.inf, jnp.einsum("tbg,tbe->ge", weight, token_gain))
            floor_left = forced & ~taken
            lays_floor = floor_left.any(axis=-1)
            best = jnp.argmax(jnp.where(lays_floor[:, None] & ~floor_left, -jnp.inf, gain), axis=-1)
            adds = growing & (lays_floor | (count < num_active) | (gain.max(axis=-1) >= self.threshold))
            added = (best[:, None] == expert_ids) & adds[:, None]
            sequence_added = jnp.einsum("bg,ge->be", member, added.astype(values.dtype))
            candidate = (values * sequence_added[None]).sum(axis=-1, keepdims=True)
            best_values = jnp.sort(jnp.concatenate([best_values, candidate], axis=-1), axis=-1)[..., 1:]
            return (taken | added, best_values, count + adds.astype(jnp.int32), adds), None

        trees = member.shape[1]
        initial = (
            jnp.zeros((trees, num_experts), dtype=jnp.bool_),
            values[..., :num_active] * 0.0,
            jnp.zeros((trees,), dtype=jnp.int32),
            jnp.ones((trees,), dtype=jnp.bool_),
        )
        (taken, _, _, _), _ = jax.lax.scan(add_expert, initial, None, length=min(self.max_size, num_experts))
        return taken


class AllowedSetState(StateLayerBase):
    """What `AllowedSetRouting` reads: for every token of every sequence, the experts it may dispatch.

    The caller writes it before a call; the rule reads it and leaves it as it is.
    """

    allowed: Bool[Array, "*batch tokens experts"]


@dataclass(frozen=True)
class AllowedSetRouting(RoutingIntervention):
    """Every token routed inside a set of experts the caller gives it.

    The sets come through the rule's state (`AllowedSetState`): `allowed[b, t, e]` says whether token t of
    sequence b may dispatch expert e. A token whose set holds at least as many experts as a token dispatches is
    routed to the experts the routing function ranks highest inside its set, with the mixing weights the routing
    function gives that selection. Any other token (a set with fewer experts, or none: the caller's way to leave
    a token alone) keeps the model's own routing.

    The rule chooses nothing itself. It replays, in a pass over a whole row, the sets another pass chose: a
    verification pass under a tree rule gives every node of a tree the tree's set, and a later pass over the
    accepted tokens, each with the set of its tree, routes them as that verification did.

    The selection inside a set carries no gradient; the mixing weights are those of the live router logits.
    """

    @property
    def routes_blocks(self) -> bool:
        return True

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        # No token and no set: a call must bring its own sets, and a mixture without them refuses the call.
        return AllowedSetState(allowed=jnp.zeros((0, num_experts), dtype=jnp.bool_))

    def route(
        self,
        router_logits: Float[Array, "batch experts"],  # noqa: ARG002
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,  # noqa: ARG002
        routing_function: RoutingFunction,  # noqa: ARG002
        num_active: int,  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        raise TypeError("AllowedSetRouting routes the tokens of a call from their given sets; it has no single step")

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        if not isinstance(state, AllowedSetState):
            raise TypeError(f"AllowedSetRouting reads the sets from its state (AllowedSetState), got {state!r}")
        num_tokens, batch_size, num_experts = router_logits.shape
        if state.allowed.shape != (batch_size, num_tokens, num_experts):
            raise ValueError(
                f"the sets of a call of {batch_size} sequences of {num_tokens} tokens have the shape"
                f" {(batch_size, num_tokens, num_experts)}, got {state.allowed.shape}"
            )
        scores = jax.vmap(lambda step: routing_function.gating_scores(step, biases))(router_logits)
        base = jax.vmap(lambda step: routing_function(step, biases, num_active=num_active))(router_logits)
        active = _like(active, scores[..., 0])
        allowed = _like(jnp.swapaxes(state.allowed, 0, 1), scores > 0.0)  # [tokens, batch, experts]
        ruled = active & (allowed.sum(axis=-1) >= num_active)

        restricted = jnp.where(allowed, jax.lax.stop_gradient(scores), -jnp.inf)
        _, selected = jax.lax.top_k(restricted, num_active)
        selected = _like(selected, base.active_expert_indices)
        weights = jax.vmap(lambda step, chosen: routing_function.weights_of(step, chosen, biases))(
            router_logits, selected
        )
        routing = RoutingMap(
            active_expert_indices=jnp.where(ruled[:, :, None], selected, base.active_expert_indices),
            active_expert_weights=jnp.where(
                ruled[:, :, None], _like(weights, base.active_expert_weights), base.active_expert_weights
            ),
            effective_logits=jnp.where(ruled[:, :, None], restricted, scores),
        )
        return routing, state


def _eviction_position(
    priority: Float[Array, "batch experts"], eligible: Bool[Array, "batch experts"]
) -> Int[Array, "batch experts"]:
    """Place of every eligible expert in the eviction order (0 leaves first); the others come after them all.

    The order is ascending priority with ties going to the lower index, which a stable sort gives.
    """
    order = jnp.argsort(jnp.where(eligible, priority, jnp.inf), axis=-1, stable=True)
    return jnp.argsort(order, axis=-1)


def _inserted(
    resident: Bool[Array, "batch experts"],
    incoming: Bool[Array, "batch experts"],
    priority: Float[Array, "batch experts"],
    shielded: Bool[Array, "batch experts"],
    capacity: int,
) -> Bool[Array, "batch experts"]:
    """The cache after `incoming` entered it: the lowest-priority unshielded residents make room."""
    eligible = resident & ~shielded
    overflow = jnp.maximum((resident | incoming).sum(axis=-1) - capacity, 0)
    victims = eligible & (_eviction_position(priority, eligible) < overflow[:, None])
    return (resident & ~victims) | incoming


def _retention_grade(
    resident: Bool[Array, "batch experts"], priority: Float[Array, "batch experts"]
) -> Float[Array, "batch experts"]:
    """Place of a resident in the eviction order as a share of the cache: 1 / |cache| leaves first, 1 last."""
    position = _eviction_position(priority, resident)
    count = jnp.maximum(resident.sum(axis=-1, keepdims=True), 1)
    return (position + 1).astype(jnp.float32) / count.astype(jnp.float32)


def _rank(values: Array) -> Int[Array, "batch items"]:
    """Descending rank of every item within its row (0 = largest), by a double argsort."""
    return jnp.argsort(jnp.argsort(-values, axis=-1), axis=-1)


def _one_hot(indices: Int[Array, "batch active"], num_experts: int) -> Bool[Array, "batch active experts"]:
    return indices[:, :, None] == jnp.arange(num_experts)[None, None, :]
