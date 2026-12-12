import hashlib
import json
import math
from abc import abstractmethod
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from enum import StrEnum
from functools import partial
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from jax.ad_checkpoint import checkpoint_name
from jax.lax import DotAlgorithmPreset
from jax.sharding import NamedSharding
from jaxtyping import Array, Bool, DTypeLike, Float, Int, Key

from lalamo.initializer import Initializer
from lalamo.module import (
    ForwardPassMode,
    Keychain,
    KeychainBroadcastMode,
    LalamoConfig,
    LalamoModule,
    LogicalAxis,
    ShardingConfig,
)
from lalamo.utils.registry_abc import RegistryABC
from lalamo.utils.sharding import is_sharded, sharding_of, with_sharding
from lalamo.weight_matrix import FullPrecisionMatrix, GradientEstimator, MatmulConfig

from .activations import Activation
from .linear import Linear, LinearConfig
from .token_mixer import StateLayerBase
from .utils import apply_soft_capping, call_vmapped, call_vmapped_twice

__all__ = [
    "ROUTING_RESIDUAL",
    "DenseMLP",
    "DenseMLPConfig",
    "IdentityRoutingIntervention",
    "LayerwiseRouting",
    "MLPBase",
    "MLPConfig",
    "MLPForwardPassConfig",
    "MLPResult",
    "MixtureOfExperts",
    "MixtureOfExpertsConfig",
    "MoERoutingTrace",
    "RoutingBias",
    "RoutingFunction",
    "RoutingIntervention",
    "RoutingMap",
    "RoutingPhase",
    "SigmoidRouting",
    "SoftmaxRouting",
    "UngatedMLP",
    "UngatedMLPConfig",
    "with_routing_intervention",
]


_SENTINEL = 2**31 - 1


def _take_moe_chunk_inputs(
    flattened_inputs: Float[Array, "tokens channels"],
    indices: Int[Array, " tokens_per_chunk"],
    out_sharding: NamedSharding,
) -> Float[Array, "tokens_per_chunk channels"]:
    return flattened_inputs.at[indices].get(
        mode="fill",
        fill_value=0.0,
        out_sharding=out_sharding,
    )


def _collapse_keychain(keychain: Keychain) -> Keychain:
    """Collapse per-sequence vmapped keys down to a scalar keychain.

    The ContinuousBatchScheduler hands MoE prefill a keychain with one key per sequence; axes that
    do not correspond to sequences (the chunk scan over flattened tokens, the shared-expert fan-out)
    cannot absorb that structure, so it is reduced to a single key first. Inference consumes no
    randomness, and for stochastic passes the reduction is deterministic.
    """
    if keychain.vmapped_keys.ndim == 0:
        return keychain
    return Keychain(
        vmapped_keys=jnp.reshape(keychain.vmapped_keys, (-1,))[0],
        batch_key=keychain.batch_key,
        sharding_config=keychain.sharding_config,
    )


def _take_moe_expert_leaf(
    leaf: object,
    index: Int[Array, ""] | Int[Array, " experts"],
    sharding_config: ShardingConfig,
) -> object:
    if not isinstance(leaf, jax.Array):
        return leaf

    return leaf.at[jnp.expand_dims(index, 0)].get(out_sharding=sharding_config.make_sharding(()))[0]


@dataclass(frozen=True)
class MLPForwardPassConfig:
    mode: ForwardPassMode = ForwardPassMode.MULTI_TOKEN
    moe_chunk_size_ratio: float = 0.2
    matmul_config: MatmulConfig = dataclass_field(default_factory=MatmulConfig)
    # Rematerialise each chunk of the chunked MoE dispatch in the backward pass. The scan over chunks would
    # otherwise keep every chunk's gathered inputs, hidden activations and dequantised expert weights alive
    # until the backward pass reaches them -- on a 256-expert layer that is tens of gigabytes per layer.
    remat_expert_chunks: bool = False
    # Iterations of the routing scan unrolled into one loop body. The scan runs one small step per position
    # and is bound by kernel launches, not arithmetic; unrolling lets XLA fuse neighbouring steps. Purely a
    # speed knob: the operations and their order are unchanged, so the results are bit-identical.
    routing_scan_unroll: int = 1

    @classmethod
    def for_tracer_tests(cls) -> Self:
        return cls(
            matmul_config=MatmulConfig.for_tracer_tests(),
        )

    @classmethod
    def for_inference(
        cls,
        mode: ForwardPassMode = ForwardPassMode.MULTI_TOKEN,
        precision: DotAlgorithmPreset = DotAlgorithmPreset.DEFAULT,
    ) -> Self:
        return cls(
            mode=mode,
            matmul_config=MatmulConfig.for_inference(precision),
        )

    @classmethod
    def for_training(
        cls,
        gradient_estimator: GradientEstimator = GradientEstimator.DETERMINISTIC_ROUNDING,
        precision: DotAlgorithmPreset = DotAlgorithmPreset.DEFAULT,
    ) -> Self:
        return cls(
            matmul_config=MatmulConfig.for_training(gradient_estimator, precision),
        )


@dataclass(frozen=True)
class MLPConfig(LalamoConfig, RegistryABC):
    @abstractmethod
    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int) -> "MLPBase": ...


class MLPBase[ConfigT: MLPConfig](LalamoModule[ConfigT]):
    @property
    @abstractmethod
    def model_dim(self) -> int: ...

    @property
    @abstractmethod
    def hidden_dim(self) -> int: ...

    @abstractmethod
    def __call__(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, "batch suffix_tokens channels"]: ...

    def call_with_routing(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        generation_mask: Bool[Array, "batch suffix_tokens"] | None = None,  # noqa: ARG002
        routing_state: StateLayerBase | None = None,  # noqa: ARG002
        *,
        keychain: Keychain,
    ) -> "MLPResult":
        """`__call__` plus what a routed MLP has to report: its routing trace and its updated routing state.

        The transformer layer calls this entry point. An MLP without routing has nothing to add, so the
        default wraps the plain outputs; `MixtureOfExperts` overrides it.
        """
        return MLPResult(outputs=self(inputs, lengths_without_padding, forward_pass_config, keychain=keychain))

    def init_routing_state(self, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return None

    @property
    def keeps_routing_state(self) -> bool:
        return self.init_routing_state(jnp.float32) is not None


@dataclass(frozen=True)
class DenseMLPConfig(MLPConfig):
    linear_config: LinearConfig
    activation: Activation
    has_up_biases: bool
    has_down_biases: bool
    gate_clipping: tuple[float | None, float | None] | None
    up_clipping: tuple[float | None, float | None] | None
    up_soft_cap: float | None = None

    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int) -> "DenseMLP":
        return DenseMLP(
            config=self,
            sharding_config=initializer.sharding_config,
            up_projection=self.linear_config.init(
                initializer,
                model_dim,
                (hidden_dim, hidden_dim),
                has_biases=self.has_up_biases,
            ),
            down_projection=self.linear_config.init(
                initializer,
                hidden_dim,
                (model_dim,),
                has_biases=self.has_down_biases,
            ),
        )

    def init_mixture(
        self,
        initializer: Initializer,
        mixture_size: int,
        model_dim: int,
        hidden_dim: int,
        *,
        is_sharded: bool = True,
    ) -> "DenseMLP":
        return DenseMLP(
            config=self,
            sharding_config=initializer.sharding_config,
            up_projection=self.linear_config.init_mixture(
                initializer,
                mixture_size,
                model_dim,
                (hidden_dim, hidden_dim),
                has_biases=self.has_up_biases,
                is_sharded=is_sharded,
            ),
            down_projection=self.linear_config.init_mixture(
                initializer,
                mixture_size,
                hidden_dim,
                (model_dim,),
                has_biases=self.has_down_biases,
                is_sharded=is_sharded,
            ),
        )


@dataclass(frozen=True)
class UngatedMLPConfig(LalamoConfig):
    linear_config: LinearConfig
    activation: Activation
    has_up_biases: bool
    has_down_biases: bool

    def init(
        self,
        initializer: Initializer,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> "UngatedMLP":
        return UngatedMLP(
            config=self,
            sharding_config=initializer.sharding_config,
            up_projection=self.linear_config.init(
                initializer,
                input_dim,
                (hidden_dim,),
                has_biases=self.has_up_biases,
            ),
            down_projection=self.linear_config.init(
                initializer,
                hidden_dim,
                (output_dim,),
                has_biases=self.has_down_biases,
            ),
        )


class UngatedMLP(LalamoModule[UngatedMLPConfig]):
    up_projection: Linear
    down_projection: Linear

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, " in_channels"],
        forward_pass_config: MatmulConfig = MatmulConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, " out_channels"]:
        up_keychain, down_keychain = keychain.split()
        (up_proj,) = self.up_projection(
            inputs,
            keychain=up_keychain,
            forward_pass_config=forward_pass_config,
        )
        (result,) = self.down_projection(
            self.config.activation(up_proj),
            keychain=down_keychain,
            forward_pass_config=forward_pass_config,
        )
        return result


class DenseMLP(MLPBase[DenseMLPConfig]):
    up_projection: Linear
    down_projection: Linear

    @property
    def model_dim(self) -> int:
        return self.up_projection.input_dim

    @property
    def hidden_dim(self) -> int:
        return self.down_projection.input_dim

    @property
    def mixture_size(self) -> int | None:
        return self.up_projection.mixture_size

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,  # noqa: ARG002
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, "batch suffix_tokens channels"]:
        return call_vmapped_twice(
            self.call_unbatched,
            inputs,
            forward_pass_config=forward_pass_config,
            keychain=keychain,
            added_sharding_axes=(self.sharding_config.resolve_axis(LogicalAxis.BATCH), None),
        )

    def _hidden_activations(
        self,
        up_proj: Float[Array, "*tokens hidden_channels"],
        gate: Float[Array, "*tokens hidden_channels"],
    ) -> Float[Array, "*tokens hidden_channels"]:
        if self.config.gate_clipping is not None:
            gate = jnp.clip(gate, *self.config.gate_clipping)
        if self.config.up_clipping is not None:
            up_proj = jnp.clip(up_proj, *self.config.up_clipping)
        if self.config.up_soft_cap is not None:
            up_proj = apply_soft_capping(up_proj, self.config.up_soft_cap)
        return up_proj * self.config.activation(gate)

    @eqx.filter_jit
    def call_unbatched(
        self,
        inputs: Float[Array, " channels"],
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, " channels"]:
        if self.mixture_size is not None:
            raise ValueError(
                "Mixtures of linear layers cannot be called directly."
                " They are intended to be used with methods eqx.filter_vmap or lax.scan instead.",
            )
        up_keychain, down_keychain = keychain.split()
        up_proj, gate = self.up_projection(
            inputs,
            keychain=up_keychain,
            forward_pass_config=forward_pass_config.matmul_config,
        )
        (result,) = self.down_projection(
            self._hidden_activations(up_proj, gate),
            keychain=down_keychain,
            forward_pass_config=forward_pass_config.matmul_config,
        )
        return result

    def call_ragged_mixture(
        self,
        inputs: Float[Array, "tokens channels"],
        expert_indices: Int[Array, " tokens"],
        group_sizes: Int[Array, " experts"],
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
    ) -> Float[Array, "tokens channels"]:
        if self.mixture_size is None:
            raise ValueError("DenseMLP.call_ragged_mixture() requires a mixture DenseMLP.")

        up_proj, gate = self.up_projection.call_ragged(
            inputs,
            expert_indices,
            group_sizes,
            forward_pass_config=forward_pass_config.matmul_config,
        )
        (result,) = self.down_projection.call_ragged(
            self._hidden_activations(up_proj, gate),
            expert_indices,
            group_sizes,
            forward_pass_config=forward_pass_config.matmul_config,
        )
        return result


# Checkpoint name of the routing scan's outputs. A layer rematerialised under a policy that saves this name
# keeps the scan's (tiny) results across the backward pass instead of running the whole scan a second time.
ROUTING_RESIDUAL = "moe_routing_scan"


class RoutingMap(eqx.Module):
    active_expert_indices: Int[Array, "*batch_and_tokens active_experts"]
    active_expert_weights: Float[Array, "*batch_and_tokens active_experts"]
    # The logits the selection was taken over when a rule modified them (None: the router logits as they are).
    # Keyword-only, as `dispatched` is: a subclass may then add fields of its own without defaults.
    effective_logits: Float[Array, "*batch_and_tokens experts"] | None = eqx.field(default=None, kw_only=True)
    # Which slots are dispatched (None: all of them). A rule that drops an expert keeps its index, so that the
    # indices of a token stay distinct for the dispatch, gives it weight zero and clears its slot here.
    dispatched: Bool[Array, "*batch_and_tokens active_experts"] | None = eqx.field(default=None, kw_only=True)

    def dispatched_indices(self) -> Int[Array, "*batch_and_tokens active_experts"]:
        """The indices with every slot that is not dispatched repeating the first expert of its token.

        The distinct indices of a token are then the experts it dispatches, which is what a routing trace
        reports. The first slot is always dispatched.
        """
        if self.dispatched is None:
            return self.active_expert_indices
        return jnp.where(self.dispatched, self.active_expert_indices, self.active_expert_indices[..., :1])


class MoERoutingTrace(eqx.Module):
    router_logits: Float[Array, "batch suffix_tokens experts"]
    # What the top-k was taken over: the router logits plus whatever bias the routing intervention applied,
    # so that top_k(effective_logits) is the dispatched set. Equal to `router_logits` without an intervention.
    effective_logits: Float[Array, "batch suffix_tokens experts"]
    # The activations the router read, in the activation dtype (before the float32 widening): a consumer
    # can apply another router to them, e.g. a frozen reference router for a trust region.
    router_inputs: Float[Array, "batch suffix_tokens channels"]
    # The dispatched experts: a slot whose expert a rule dropped repeats the first expert of the token.
    active_expert_indices: Int[Array, "batch suffix_tokens active_experts"]
    shared_expert_gate: Float[Array, "batch suffix_tokens shared_experts"] | None


class MLPResult(eqx.Module):
    outputs: Float[Array, "batch suffix_tokens channels"]
    updated_routing_state: StateLayerBase | None = None
    routing_trace: MoERoutingTrace | None = None


class RoutingPhase(StrEnum):
    """The semantic phase of a token: context whose state is being built, or a token the model generated.

    It is independent of the kernel path (`ForwardPassMode`): a teacher-forced pass may decode context
    tokens one by one or prefill generated ones, so callers that know the phase pass it explicitly.
    """

    CONTEXT = "context"
    GENERATION = "generation"


@dataclass(frozen=True)
class RoutingFunction(LalamoConfig, RegistryABC):
    def init_biases(
        self,
        initializer: Initializer,  # noqa: ARG002
        num_experts: int,  # noqa: ARG002
    ) -> Float[Array, " experts"] | None:
        return None

    def __call__(
        self,
        logits: Float[Array, "batch_tokens experts"],
        biases: Float[Array, " experts"] | None = None,
        *,
        num_active: int,
    ) -> RoutingMap:
        return call_vmapped(partial(self.call_unbatched, biases=biases, num_active=num_active), logits)

    @abstractmethod
    def call_unbatched(
        self,
        logits: Float[Array, " experts"],
        biases: Float[Array, " experts"] | None = None,
        *,
        num_active: int,
    ) -> RoutingMap: ...

    def gating_scores(
        self,
        logits: Float[Array, "batch experts"],  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> Float[Array, "batch experts"]:
        """What the top-k is taken over, in float32. A rule that re-ranks experts adds its prior to these.

        Together with `weights_of` this is what a re-ranking rule needs from a routing function. A function
        that defines neither is refused by such a rule rather than weighed by a guess.
        """
        raise TypeError(self._no_reranking())

    def weights_of(
        self,
        logits: Float[Array, "batch experts"],  # noqa: ARG002
        selected: Int[Array, "batch active"],  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> Float[Array, "batch active"]:
        """The mixing weights of a given selection: what `__call__` returns had it selected these experts."""
        raise TypeError(self._no_reranking())

    def _no_reranking(self) -> str:
        return (
            f"{type(self).__name__} defines neither its gating scores nor the weights of a selection, so a"
            " re-ranking rule cannot act on it; SoftmaxRouting and SigmoidRouting do"
        )


@dataclass(frozen=True)
class SoftmaxRouting(RoutingFunction):
    def gating_scores(
        self,
        logits: Float[Array, "batch experts"],
        biases: Float[Array, " experts"] | None = None,
    ) -> Float[Array, "batch experts"]:
        assert biases is None
        return logits.astype(jnp.float32)

    def weights_of(
        self,
        logits: Float[Array, "batch experts"],
        selected: Int[Array, "batch active"],
        biases: Float[Array, " experts"] | None = None,
    ) -> Float[Array, "batch active"]:
        assert biases is None
        # The gather is a one-hot contraction (exact: all but one term are zero) in the dtype of the logits.
        one_hot = (selected[..., None] == jnp.arange(logits.shape[-1])).astype(logits.dtype)
        return jax.nn.softmax((one_hot * logits[:, None, :]).sum(axis=-1))

    def call_unbatched(
        self,
        logits: Float[Array, " experts"],
        biases: Float[Array, " experts"] | None = None,
        *,
        num_active: int,
    ) -> RoutingMap:
        assert biases is None
        active_logits, active_indices = jax.lax.top_k(logits, num_active)
        active_weights = jax.nn.softmax(active_logits)
        return RoutingMap(
            active_expert_indices=active_indices,
            active_expert_weights=active_weights,
        )


class RoutingBias(StrEnum):
    GATING = "gating"
    WEIGHTS = "weights"
    BOTH = "both"


@dataclass(frozen=True)
class SigmoidRouting(RoutingFunction):
    bias_mode: RoutingBias | None = None
    weight_scale: float = 1.0

    def init_biases(self, initializer: Initializer, num_experts: int) -> Float[Array, " experts"] | None:
        if self.bias_mode is None:
            return None
        return initializer.zeros((num_experts,), dtype=jnp.float32)

    def _scores(
        self,
        logits: Float[Array, "batch experts"],
        biases: Float[Array, " experts"] | None,
    ) -> tuple[Float[Array, "batch experts"], Float[Array, "batch experts"]]:
        """(scores the top-k is taken over, scores the weights are taken from), as in `call_unbatched`."""
        if (self.bias_mode is None) != (biases is None):
            raise ValueError("Biases must be present exactly when a routing bias mode is configured.")
        scores = jax.nn.sigmoid(logits)
        if biases is None:
            return scores, scores
        biased_scores = scores.astype(biases.dtype) + biases
        gating = biased_scores if self.bias_mode in (RoutingBias.GATING, RoutingBias.BOTH) else scores
        weighting = biased_scores if self.bias_mode in (RoutingBias.WEIGHTS, RoutingBias.BOTH) else scores
        return gating, weighting

    def gating_scores(
        self,
        logits: Float[Array, "batch experts"],
        biases: Float[Array, " experts"] | None = None,
    ) -> Float[Array, "batch experts"]:
        return self._scores(logits, biases)[0].astype(jnp.float32)

    def weights_of(
        self,
        logits: Float[Array, "batch experts"],
        selected: Int[Array, "batch active"],
        biases: Float[Array, " experts"] | None = None,
    ) -> Float[Array, "batch active"]:
        chosen = jnp.take_along_axis(self._scores(logits, biases)[1], selected, axis=-1)
        weights = chosen / (chosen.sum(axis=-1, keepdims=True) + 1e-6) * self.weight_scale
        return weights.astype(logits.dtype)

    def call_unbatched(
        self,
        logits: Float[Array, " experts"],
        biases: Float[Array, " experts"] | None = None,
        *,
        num_active: int,
    ) -> RoutingMap:
        if (self.bias_mode is None) != (biases is None):
            raise ValueError("Biases must be present exactly when a routing bias mode is configured.")
        scores = jax.nn.sigmoid(logits)
        gating_scores = scores
        if biases is not None:
            biased_scores = scores.astype(biases.dtype) + biases
            if self.bias_mode in (RoutingBias.GATING, RoutingBias.BOTH):
                gating_scores = biased_scores
            if self.bias_mode in (RoutingBias.WEIGHTS, RoutingBias.BOTH):
                scores = biased_scores
        _, active_indices = jax.lax.top_k(gating_scores, num_active)
        active_weights = scores[active_indices]
        active_weights = active_weights / (active_weights.sum() + 1e-6) * self.weight_scale
        return RoutingMap(
            active_expert_indices=active_indices,
            active_expert_weights=active_weights.astype(logits.dtype),
        )


@dataclass(frozen=True)
class RoutingIntervention(LalamoConfig, RegistryABC):
    """A causal modification of expert routing, active on the tokens whose phase is in `phases`.

    `route` runs one time step over the batch: it sees the router logits of the current token, the
    per-sequence state accumulated over the previous tokens, and returns the routing map together with
    the updated state. It may therefore depend on the past of the sequence but never on its future,
    which is what makes a chunked or fully parallel prefill equivalent to token-by-token decoding.
    Stateless rules leave `init_state` at its default (None). `biases` are the per-expert biases of the
    routing function (None for a routing function without them).
    """

    phases: tuple[RoutingPhase, ...]

    @property
    def weighs_by_softmax_over_selection(self) -> bool:
        """Whether the mixing weights are the softmax of the router logits over the selected experts.

        A rule that answers True lets the MoE run its routing scan on detached logits and recompute the
        weights outside it with the gradient attached (see `MixtureOfExperts._route_tokens`); the forward
        values are the same either way. A rule with any other weighting keeps the default and the scan runs
        on the live logits.
        """
        return False

    @property
    def may_drop_experts(self) -> bool:
        """Whether a token may dispatch fewer experts than the routing function selects.

        A routing trace then repeats the first expert of the token in the dropped slots (`RoutingMap.dispatched`),
        so a consumer that expects distinct indices at every token must ask first.
        """
        return False

    @property
    def routes_blocks(self) -> bool:
        """Whether the rule routes all the tokens of a call at once (`route_block`) instead of step by step.

        Such a rule may let the routing of a token depend on the tokens that follow it in the same call, so it
        is not causal: it stands for a pass that scores a block of already drafted tokens in parallel, and a
        token-by-token decode cannot run it.
        """
        return False

    def init_state(self, num_experts: int, dtype: DTypeLike) -> StateLayerBase | None:  # noqa: ARG002
        return None

    @abstractmethod
    def route(
        self,
        router_logits: Float[Array, "batch experts"],
        active: Bool[Array, " batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]: ...

    def route_block(
        self,
        router_logits: Float[Array, "tokens batch experts"],
        active: Bool[Array, "tokens batch"],
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        """All the time steps of a call at once: the routing map with leaves [tokens, batch, ...] and the state.

        Only rules that answer True to `routes_blocks` implement it. `active` is already False on padding.
        """
        raise NotImplementedError(f"{type(self).__name__} routes one time step at a time")

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class IdentityRoutingIntervention(RoutingIntervention):
    """The neutral element: the base routing on every token and no state."""

    phases: tuple[RoutingPhase, ...] = ()

    def route(
        self,
        router_logits: Float[Array, "batch experts"],
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,
        routing_function: RoutingFunction,
        num_active: int,
        biases: Float[Array, " experts"] | None = None,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        return routing_function(router_logits, biases, num_active=num_active), state


@dataclass(frozen=True)
class LayerwiseRouting(RoutingIntervention):
    """A rule of its own for every mixture of a model, in the order the model holds them (None: base routing).

    Not a rule itself: `with_routing_intervention` hands every mixture its entry, so the mixtures never see
    this container. A layer that a transformer applies several times (`layer_order`) keeps one rule for all
    its applications, each application with a state of its own as under any rule.
    """

    phases: tuple[RoutingPhase, ...] = ()
    rules: tuple[RoutingIntervention | None, ...] = ()

    def route(
        self,
        router_logits: Float[Array, "batch experts"],  # noqa: ARG002
        active: Bool[Array, " batch"],  # noqa: ARG002
        state: StateLayerBase | None,  # noqa: ARG002
        routing_function: RoutingFunction,  # noqa: ARG002
        num_active: int,  # noqa: ARG002
        biases: Float[Array, " experts"] | None = None,  # noqa: ARG002
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        raise TypeError("LayerwiseRouting holds the rules of the layers; apply it with with_routing_intervention")


@dataclass(frozen=True)
class MixtureOfExpertsConfig(MLPConfig):
    expert_config: DenseMLPConfig
    router_config: LinearConfig
    routing_function: RoutingFunction

    num_routed_experts: int
    num_active_routed_experts: int
    router_has_biases: bool

    num_shared_experts: int
    expert_hidden_dim: int
    gate_config: LinearConfig | None = None
    routing_intervention: RoutingIntervention | None = None

    @property
    def mixture_size(self) -> int:
        return self.num_routed_experts + self.num_shared_experts

    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int) -> "MixtureOfExperts":  # noqa: ARG002
        router = self.router_config.init(
            initializer,
            model_dim,
            (self.num_routed_experts,),
            has_biases=self.router_has_biases,
            is_sharded=False,
        )
        routed_experts = self.expert_config.init_mixture(
            initializer,
            self.num_routed_experts,
            model_dim,
            self.expert_hidden_dim,
        )
        if self.num_shared_experts > 0:
            shared_experts = self.expert_config.init_mixture(
                initializer,
                self.num_shared_experts,
                model_dim,
                self.expert_hidden_dim,
                is_sharded=False,
            )
        else:
            shared_experts = None

        if self.gate_config is not None:
            gate = self.gate_config.init(
                initializer,
                model_dim,
                (1,),
                has_biases=False,
                is_sharded=False,
            )
        else:
            gate = None

        return MixtureOfExperts(
            config=self,
            sharding_config=initializer.sharding_config,
            router=router,
            routed_experts=routed_experts,
            shared_experts=shared_experts,
            gate=gate,
            expert_bias=self.routing_function.init_biases(initializer, self.num_routed_experts),
        )


class MixtureOfExperts(MLPBase[MixtureOfExpertsConfig]):
    router: Linear
    routed_experts: DenseMLP
    shared_experts: DenseMLP | None
    gate: Linear | None
    expert_bias: Float[Array, " experts"] | None = None

    @property
    def model_dim(self) -> int:
        return self.routed_experts.model_dim

    @property
    def hidden_dim(self) -> int:
        return self.routed_experts.hidden_dim

    def init_routing_state(self, dtype: DTypeLike) -> StateLayerBase | None:
        if self.config.routing_intervention is None:
            return None
        return self.config.routing_intervention.init_state(self.config.num_routed_experts, dtype)

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, "batch suffix_tokens channels"]:
        return self.call_with_routing(inputs, lengths_without_padding, forward_pass_config, keychain=keychain).outputs

    @eqx.filter_jit
    def call_with_routing(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        generation_mask: Bool[Array, "batch suffix_tokens"] | None = None,
        routing_state: StateLayerBase | None = None,
        *,
        keychain: Keychain,
    ) -> MLPResult:
        if routing_state is None and self.keeps_routing_state:
            raise ValueError(
                "The routing intervention keeps a per-sequence state: pass the routing state initialised by"
                " init_routing_state (TransformerLayer.init_static_state does it for whole models).",
            )
        match forward_pass_config.mode:
            case ForwardPassMode.MULTI_TOKEN:
                return self.call_prefill_mode(
                    inputs,
                    lengths_without_padding,
                    forward_pass_config,
                    generation_mask,
                    routing_state,
                    keychain=keychain,
                )
            case ForwardPassMode.SINGLE_TOKEN:
                return self.call_decode_mode(
                    inputs,
                    forward_pass_config,
                    generation_mask,
                    routing_state,
                    keychain=keychain,
                )
            case _:
                raise ValueError(f"Unsupported forward pass mode: {forward_pass_config.mode}")

    def _active_tokens(
        self,
        intervention: RoutingIntervention,
        generation_mask: Bool[Array, "batch suffix_tokens"] | None,
        shape: tuple[int, int],
        mode: ForwardPassMode,
    ) -> Bool[Array, "batch suffix_tokens"]:
        # Without an explicit phase mask the kernel path decides: a prefill builds context, a decode
        # step generates. Teacher-forced callers know better and pass the mask.
        if generation_mask is None:
            generation_mask = jnp.full(shape, mode == ForwardPassMode.SINGLE_TOKEN, dtype=jnp.bool_)
        applies_to_generation = RoutingPhase.GENERATION in intervention.phases
        applies_to_context = RoutingPhase.CONTEXT in intervention.phases
        return jnp.where(generation_mask, applies_to_generation, applies_to_context)

    def _route_tokens(
        self,
        router_logits: Float[Array, "batch_tokens experts"],
        batch_size: int,
        padding_mask: Bool[Array, "batch suffix_tokens"] | None,
        generation_mask: Bool[Array, "batch suffix_tokens"] | None,
        mode: ForwardPassMode,
        routing_state: StateLayerBase | None,
        unroll: int = 1,
    ) -> tuple[RoutingMap, StateLayerBase | None]:
        """Routing of every (batch, token) slot in flattened order, plus the routing state after the last token.

        Without an intervention this is the plain routing function. With one, the tokens of each sequence
        are routed in time order by a scan whose carry is the intervention state, so the rule at token t
        sees exactly the tokens before t -- the same computation a token-by-token decode performs.
        """
        num_active = self.config.num_active_routed_experts
        routing_function = self.config.routing_function
        intervention = self.config.routing_intervention
        if intervention is None:
            routing = call_vmapped(
                partial(routing_function.call_unbatched, biases=self.expert_bias, num_active=num_active),
                router_logits,
                added_sharding_axis=self.sharding_config.resolve_axis(LogicalAxis.BATCH),
            )
            return routing, None

        logits_by_time = rearrange(
            router_logits,
            "(batch suffix_tokens) experts -> suffix_tokens batch experts",
            batch=batch_size,
        )
        sequence_length = logits_by_time.shape[0]
        active = self._active_tokens(intervention, generation_mask, (batch_size, sequence_length), mode)
        if padding_mask is None:
            padding_mask = jnp.ones((batch_size, sequence_length), dtype=jnp.bool_)

        if intervention.routes_blocks:
            if mode == ForwardPassMode.SINGLE_TOKEN:
                raise ValueError(
                    f"{type(intervention).__name__} routes a block of tokens at once and cannot run in a"
                    " token-by-token decode; score the block in a multi-token pass"
                )
            block_routing, block_state = intervention.route_block(
                logits_by_time,
                rearrange(active, "batch suffix_tokens -> suffix_tokens batch")
                & rearrange(padding_mask, "batch suffix_tokens -> suffix_tokens batch"),
                routing_state,
                routing_function,
                num_active,
                self.expert_bias,
            )
            block_routing = jax.tree.map(lambda leaf: checkpoint_name(leaf, ROUTING_RESIDUAL), block_routing)
            return (
                jax.tree.map(
                    lambda leaf: rearrange(leaf, "suffix_tokens batch active -> (batch suffix_tokens) active"),
                    block_routing,
                ),
                block_state,
            )

        def route_step(
            state: StateLayerBase | None,
            step_inputs: tuple[Float[Array, "batch experts"], Bool[Array, " batch"], Bool[Array, " batch"]],
        ) -> tuple[StateLayerBase | None, RoutingMap]:
            step_logits, step_active, step_valid = step_inputs
            routing, updated = intervention.route(
                step_logits,
                step_active,
                state,
                routing_function,
                num_active,
                self.expert_bias,
            )
            if state is not None:
                # Padding slots are routed like any other (their outputs are discarded downstream) but
                # must not advance the state of their sequence.
                updated = jax.tree.map(
                    lambda new, old: jnp.where(step_valid.reshape((-1, *([1] * (old.ndim - 1)))), new, old),
                    updated,
                    state,
                )
            return updated, routing

        # For a rule whose weights are the softmax of the logits over the selected set, the scan only ever
        # SELECTS: which experts, in which order they are evicted, the running logit range. None of that is
        # differentiable in a useful way, so the scan runs on detached logits and the weights are recomputed
        # below on the live ones. The forward values are unchanged; what changes is that reverse mode never
        # has to transpose a sequence-long scan whose float carry (the range statistic) would otherwise drag
        # it in. A rule with any other weighting keeps the scan on the live logits, weights and all.
        detach_scan = intervention.weighs_by_softmax_over_selection and isinstance(
            self.config.routing_function, SoftmaxRouting
        )
        final_state, routing_by_time = jax.lax.scan(
            route_step,
            routing_state,
            (
                jax.lax.stop_gradient(logits_by_time) if detach_scan else logits_by_time,
                rearrange(active, "batch suffix_tokens -> suffix_tokens batch"),
                rearrange(padding_mask, "batch suffix_tokens -> suffix_tokens batch"),
            ),
            unroll=unroll,
        )
        # Named for the remat policy of the transformer (see ROUTING_RESIDUAL): what the scan produced is a
        # few bytes per token, what it costs is a sequential pass over the sequence.
        routing_by_time = jax.tree.map(lambda leaf: checkpoint_name(leaf, ROUTING_RESIDUAL), routing_by_time)
        routing = jax.tree.map(
            lambda leaf: rearrange(leaf, "suffix_tokens batch active -> (batch suffix_tokens) active"),
            routing_by_time,
        )
        if not detach_scan:
            return routing, final_state
        selected_logits = jnp.take_along_axis(router_logits, routing.active_expert_indices, axis=-1)
        live_weights = with_sharding(jax.nn.softmax(selected_logits), sharding_of(routing.active_expert_weights))
        return replace(routing, active_expert_weights=live_weights), final_state

    def _shared_expert_weight(
        self,
        inputs: Float[Array, " channels"],
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, " one"]:
        if self.gate is not None:
            (gate_value,) = self.gate(
                inputs.astype(jnp.float32),
                keychain=keychain,
                forward_pass_config=forward_pass_config.matmul_config,
            )
            return jax.nn.sigmoid(gate_value)
        return jnp.ones((1,), dtype=jnp.float32)

    def _router_logits(
        self,
        token_input: Float[Array, " channels"],
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> Float[Array, " experts"]:
        (router_logits,) = self.router(
            token_input.astype(jnp.float32),
            keychain=keychain,
            forward_pass_config=forward_pass_config.matmul_config,
        )
        # reshard keeps the vmapped token axis sharded, unlike device_put.
        return jax.sharding.reshard(router_logits, self.sharding_config.make_sharding((None,)))

    def _call_decode_token(
        self,
        token_input: Float[Array, " channels"],
        routing: RoutingMap,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, " channels"], Float[Array, " one"] | None]:
        expert_keychain, shared_weight_keychain, shared_expert_keychain = keychain.split(3)
        active_experts = jax.tree_util.tree_map(
            lambda leaf: _take_moe_expert_leaf(leaf, routing.active_expert_indices, self.sharding_config),
            self.routed_experts,
        )
        expert_outputs = call_vmapped(
            DenseMLP.call_unbatched,
            active_experts,
            token_input,
            forward_pass_config=forward_pass_config,
            keychain=expert_keychain,
            in_axes=(0, None),
        )
        weighted_outputs = expert_outputs.astype(jnp.float32) * routing.active_expert_weights[:, None]
        result = weighted_outputs.sum(axis=0)
        shared_weight = None
        if self.shared_experts is not None:
            shared_weight = self._shared_expert_weight(
                token_input,
                forward_pass_config,
                keychain=shared_weight_keychain,
            )
            shared_outputs = call_vmapped(
                DenseMLP.call_unbatched,
                self.shared_experts,
                token_input,
                forward_pass_config=forward_pass_config,
                keychain=shared_expert_keychain,
                in_axes=(0, None),
            )
            result = result + shared_weight * shared_outputs.astype(jnp.float32).sum(axis=0)
        return result.astype(token_input.dtype), shared_weight

    @eqx.filter_jit
    def call_decode_mode(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        generation_mask: Bool[Array, "batch suffix_tokens"] | None = None,
        routing_state: StateLayerBase | None = None,
        *,
        keychain: Keychain,
    ) -> MLPResult:
        batch_size, _, _ = inputs.shape
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        routing_keychain, token_keychain = keychain.split(2)
        router_logits = call_vmapped_twice(
            self._router_logits,
            inputs,
            forward_pass_config=forward_pass_config,
            keychain=routing_keychain,
            added_sharding_axes=(batch_axis, None),
        )
        flat_logits = with_sharding(
            rearrange(router_logits, "batch suffix_tokens experts -> (batch suffix_tokens) experts"),
            self.sharding_config.resolve_sharding((LogicalAxis.BATCH, None)),
        )
        flat_routing, updated_routing_state = self._route_tokens(
            flat_logits,
            batch_size,
            None,
            generation_mask,
            forward_pass_config.mode,
            routing_state,
            unroll=forward_pass_config.routing_scan_unroll,
        )
        routing_map = jax.tree.map(
            lambda leaf: rearrange(leaf, "(batch suffix_tokens) items -> batch suffix_tokens items", batch=batch_size),
            flat_routing,
        )
        outputs, shared_gate = call_vmapped_twice(
            self._call_decode_token,
            inputs,
            routing_map,
            forward_pass_config=forward_pass_config,
            keychain=token_keychain,
            added_sharding_axes=(batch_axis, None),
        )
        routing_trace = MoERoutingTrace(
            router_logits=router_logits,
            effective_logits=(router_logits if routing_map.effective_logits is None else routing_map.effective_logits),
            router_inputs=inputs,
            active_expert_indices=routing_map.dispatched_indices(),
            shared_expert_gate=shared_gate,
        )
        return MLPResult(outputs=outputs, updated_routing_state=updated_routing_state, routing_trace=routing_trace)

    def _call_ragged_routed_experts(
        self,
        flattened_inputs: Float[Array, "tokens channels"],
        flattened_padding_mask: Bool[Array, " tokens"],
        routing_map: RoutingMap,
        forward_pass_config: MLPForwardPassConfig,
    ) -> Float[Array, "tokens channels"]:
        num_experts = self.config.num_routed_experts
        replicated_vector_sharding = self.sharding_config.make_sharding((None,))
        replicated_matrix_sharding = self.sharding_config.make_sharding((None, None))
        active_expert_indices = with_sharding(routing_map.active_expert_indices, replicated_matrix_sharding)
        active_expert_weights = with_sharding(routing_map.active_expert_weights, replicated_matrix_sharding)
        _, num_active = active_expert_indices.shape

        # Padded tokens are assigned to a sentinel expert that sorts after all real ones.
        expert_indices = with_sharding(
            jnp.where(flattened_padding_mask[:, None], active_expert_indices, num_experts).ravel(),
            replicated_vector_sharding,
        )
        assignment_order = jnp.argsort(expert_indices)
        sorted_expert_indices = expert_indices[assignment_order]
        valid_assignments = sorted_expert_indices < num_experts
        group_sizes = with_sharding(
            jnp.bincount(expert_indices, length=num_experts).astype(jnp.int32),
            replicated_vector_sharding,
        )
        token_indices = assignment_order // num_active
        safe_expert_indices = jnp.where(valid_assignments, sorted_expert_indices, 0)
        expert_weights = active_expert_weights.ravel()[assignment_order]

        replicated_inputs = with_sharding(flattened_inputs, replicated_matrix_sharding)
        expert_inputs = replicated_inputs.at[token_indices].get(out_sharding=replicated_matrix_sharding)
        expert_outputs = self.routed_experts.call_ragged_mixture(
            expert_inputs,
            safe_expert_indices,
            group_sizes,
            forward_pass_config,
        )
        # ragged_dot leaves the ungrouped padded tail unspecified.
        weighted_outputs = jnp.where(
            valid_assignments[:, None],
            expert_outputs.astype(jnp.float32) * expert_weights[:, None],
            0.0,
        )
        # Gather back into token order instead of scatter-adding, which is non-deterministic on GPU.
        token_major_outputs = weighted_outputs.at[jnp.argsort(assignment_order)].get(
            out_sharding=replicated_matrix_sharding,
        )
        result = rearrange(
            token_major_outputs,
            "(tokens active_experts) channels -> tokens active_experts channels",
            active_experts=num_active,
        ).sum(axis=1)
        return with_sharding(
            result,
            self.sharding_config.resolve_sharding((LogicalAxis.BATCH, None)),
        )

    def _call_chunked_routed_experts(
        self,
        flattened_inputs: Float[Array, "tokens channels"],
        flattened_padding_mask: Bool[Array, " tokens"],
        routing_map: RoutingMap,
        forward_pass_config: MLPForwardPassConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "tokens channels"]:
        num_tokens = flattened_inputs.shape[0]
        batch_sharding = self.sharding_config.resolve_sharding((LogicalAxis.BATCH, None))
        mixture_sharding = self.sharding_config.resolve_sharding((LogicalAxis.MIXTURE, None))
        mixture_vector_sharding = self.sharding_config.resolve_sharding((LogicalAxis.MIXTURE,))

        active_selection = jax.nn.one_hot(
            routing_map.active_expert_indices,
            self.config.num_routed_experts,
            dtype=routing_map.active_expert_weights.dtype,
        )
        token_mask: Bool[Array, "experts tokens"] = rearrange(
            jnp.any(active_selection != 0, axis=-2) & flattened_padding_mask[:, None],
            "tokens experts -> experts tokens",
        )
        token_mask = with_sharding(token_mask, mixture_sharding)
        token_positions = jnp.cumsum(token_mask, axis=1) - 1
        active_token_positions = token_positions.at[
            routing_map.active_expert_indices,
            jnp.arange(num_tokens)[:, None],
        ].get(out_sharding=batch_sharding)
        expert_weights: Float[Array, "experts tokens"] = rearrange(
            jnp.sum(active_selection * routing_map.active_expert_weights[..., None], axis=-2),
            "tokens experts -> experts tokens",
        )
        expert_weights = jnp.where(token_mask, expert_weights, 0.0)
        expert_weights = with_sharding(expert_weights, mixture_sharding)
        expert_indices = with_sharding(jnp.arange(self.config.num_routed_experts), mixture_vector_sharding)

        chunk_size = math.ceil(num_tokens * forward_pass_config.moe_chunk_size_ratio)
        num_padded_tokens = math.ceil(num_tokens / chunk_size) * chunk_size
        token_indices = call_vmapped(
            lambda mask: jnp.flatnonzero(mask, size=num_padded_tokens, fill_value=_SENTINEL),
            token_mask,
            added_sharding_axis=self.sharding_config.resolve_axis(LogicalAxis.MIXTURE),
        )
        chunked_token_indices = rearrange(
            token_indices,
            "experts (chunks chunk_tokens) -> chunks experts chunk_tokens",
            chunk_tokens=chunk_size,
        )

        num_chunks = chunked_token_indices.shape[0]
        keychain = _collapse_keychain(keychain)
        chunk_vmapped_keys = keychain.broadcast((num_chunks,)).vmapped_keys
        chunk_batch_keys = jax.random.split(keychain.batch_key, num_chunks)
        chunk_batch_keys = with_sharding(
            chunk_batch_keys,
            self.sharding_config.make_sharding((None,)),
        )

        def loop_iteration(
            expert_accumulator: Float[Array, "tokens channels"],
            chunk_inputs: tuple[Int[Array, ""], Int[Array, "experts chunk_tokens"], Key[Array, ""], Key[Array, ""]],
        ) -> tuple[Float[Array, "tokens channels"], None]:
            chunk_index, token_indices_for_chunk, chunk_vmapped_key, chunk_batch_key = chunk_inputs
            current_chunk_keychain = Keychain(
                vmapped_keys=chunk_vmapped_key,
                batch_key=chunk_batch_key,
                sharding_config=keychain.sharding_config,
            )

            weights_for_chunk = jnp.take_along_axis(
                expert_weights,
                token_indices_for_chunk,
                axis=1,
                mode="fill",
                fill_value=0.0,
            )

            expert_vmapped_keys = current_chunk_keychain.broadcast(
                (self.config.num_routed_experts,),
            ).vmapped_keys
            expert_vmapped_keys = with_sharding(expert_vmapped_keys, mixture_vector_sharding)
            expert_batch_keys = jax.random.split(
                current_chunk_keychain.batch_key,
                self.config.num_routed_experts,
            )
            expert_batch_keys = with_sharding(expert_batch_keys, mixture_vector_sharding)

            def run_expert(
                expert_index: Int[Array, ""],
                indices: Int[Array, " tokens_per_chunk"],
                weights: Float[Array, " tokens_per_chunk"],
                expert_vmapped_key: Key[Array, ""],
                expert_batch_key: Key[Array, ""],
            ) -> Float[Array, "tokens_per_chunk channels"]:
                expert_keychain = Keychain(
                    vmapped_keys=expert_vmapped_key,
                    batch_key=expert_batch_key,
                    sharding_config=current_chunk_keychain.sharding_config,
                )
                expert = jax.tree_util.tree_map(
                    lambda leaf: _take_moe_expert_leaf(leaf, expert_index, self.sharding_config),
                    self.routed_experts,
                )
                chunk_inputs = _take_moe_chunk_inputs(
                    flattened_inputs,
                    indices,
                    self.sharding_config.make_sharding((None, None)),
                )
                expert_outputs = call_vmapped(
                    expert.call_unbatched,
                    chunk_inputs,
                    forward_pass_config=forward_pass_config,
                    keychain=expert_keychain,
                )
                return expert_outputs.astype(jnp.float32) * weights[:, None]

            expert_outputs = call_vmapped(
                lambda expert_inputs: run_expert(*expert_inputs),
                (
                    expert_indices,
                    token_indices_for_chunk,
                    weights_for_chunk,
                    expert_vmapped_keys,
                    expert_batch_keys,
                ),
                added_sharding_axis=self.sharding_config.resolve_axis(LogicalAxis.MIXTURE),
            )
            positions_for_chunk = jnp.where(
                flattened_padding_mask[:, None],
                active_token_positions - chunk_index * chunk_size,
                _SENTINEL,
            )
            # Gather in active-expert order; conflicting scatter-adds are non-deterministic on GPU.
            token_outputs = expert_outputs.at[routing_map.active_expert_indices, positions_for_chunk].get(
                mode="fill",
                fill_value=0.0,
                wrap_negative_indices=False,
                out_sharding=self.sharding_config.resolve_sharding((LogicalAxis.BATCH, None, None)),
            )
            return expert_accumulator + token_outputs.sum(axis=1), None

        routed_accumulator = jnp.zeros(
            flattened_inputs.shape,
            dtype=jnp.float32,
            out_sharding=batch_sharding,
        )
        chunk_body = jax.checkpoint(loop_iteration) if forward_pass_config.remat_expert_chunks else loop_iteration
        routed_expert_result, _ = jax.lax.scan(
            chunk_body,
            routed_accumulator,
            (jnp.arange(num_chunks), chunked_token_indices, chunk_vmapped_keys, chunk_batch_keys),
        )
        return routed_expert_result

    @eqx.filter_jit
    def call_prefill_mode(
        self,
        inputs: Float[Array, "batch suffix_tokens channels"],
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: MLPForwardPassConfig = MLPForwardPassConfig(),
        generation_mask: Bool[Array, "batch suffix_tokens"] | None = None,
        routing_state: StateLayerBase | None = None,
        *,
        keychain: Keychain,
    ) -> MLPResult:
        batch_size, sequence_length, _ = inputs.shape
        if lengths_without_padding is None:
            lengths_without_padding = jnp.ones(batch_size, dtype=jnp.int32) * sequence_length
        padding_mask = jnp.arange(sequence_length)[None, :] < lengths_without_padding[:, None]

        flattened_inputs = rearrange(inputs, "batch suffix_tokens channels -> (batch suffix_tokens) channels")
        flattened_padding_mask = rearrange(padding_mask, "batch suffix_tokens -> (batch suffix_tokens)")

        def flatten_token_keychain(token_keychain: Keychain) -> Keychain:
            # A scalar keychain (single-shot prefill) is expanded over (batch, tokens) wholesale; a
            # keychain already carrying per-sequence keys (the ContinuousBatchScheduler path) only
            # gains the token axis.
            broadcast_mode = (
                KeychainBroadcastMode.PREFIX if token_keychain.vmapped_keys.ndim == 0 else KeychainBroadcastMode.SUFFIX
            )
            token_keychain = token_keychain.broadcast(
                (batch_size, sequence_length),
                mode=broadcast_mode,
            )
            return Keychain(
                vmapped_keys=rearrange(token_keychain.vmapped_keys, "batch suffix_tokens -> (batch suffix_tokens)"),
                batch_key=token_keychain.batch_key,
                sharding_config=token_keychain.sharding_config,
            )

        routing_keychain, expert_keychain, shared_weight_keychain, shared_expert_keychain = keychain.split(4)
        router_logits = call_vmapped(
            self._router_logits,
            flattened_inputs,
            forward_pass_config=forward_pass_config,
            keychain=flatten_token_keychain(routing_keychain),
            added_sharding_axis=self.sharding_config.resolve_axis(LogicalAxis.BATCH),
        )
        routing_map, updated_routing_state = self._route_tokens(
            router_logits,
            batch_size,
            padding_mask,
            generation_mask,
            forward_pass_config.mode,
            routing_state,
            unroll=forward_pass_config.routing_scan_unroll,
        )

        up_weights = self.routed_experts.up_projection.weights
        down_weights = self.routed_experts.down_projection.weights
        use_ragged = (
            isinstance(up_weights, FullPrecisionMatrix)
            and isinstance(down_weights, FullPrecisionMatrix)
            and not is_sharded(sharding_of(up_weights.weights))
            and not is_sharded(sharding_of(down_weights.weights))
        )
        if use_ragged:
            expert_result = self._call_ragged_routed_experts(
                flattened_inputs,
                flattened_padding_mask,
                routing_map,
                forward_pass_config,
            )
        else:
            expert_result = self._call_chunked_routed_experts(
                flattened_inputs,
                flattened_padding_mask,
                routing_map,
                forward_pass_config,
                keychain=expert_keychain,
            )

        shared_gate = None
        if self.shared_experts is not None:
            shared_gate = call_vmapped(
                self._shared_expert_weight,
                flattened_inputs,
                forward_pass_config=forward_pass_config,
                keychain=flatten_token_keychain(shared_weight_keychain),
                added_sharding_axis=self.sharding_config.resolve_axis(LogicalAxis.BATCH),
            )
            shared_weights = jnp.where(flattened_padding_mask[:, None], shared_gate, 0.0)
            shared_outputs = call_vmapped_twice(
                DenseMLP.call_unbatched,
                self.shared_experts,
                flattened_inputs,
                forward_pass_config=forward_pass_config,
                keychain=_collapse_keychain(shared_expert_keychain),
                in_axes=((0, None), (None, 0)),
                added_sharding_axes=(None, self.sharding_config.resolve_axis(LogicalAxis.BATCH)),
            )
            expert_result = expert_result + shared_weights * shared_outputs.astype(jnp.float32).sum(axis=0)

        def by_token(flat: Array) -> Array:
            return rearrange(flat, "(batch suffix_tokens) items -> batch suffix_tokens items", batch=batch_size)

        # The trace is a view of the routing that was dispatched, not a second router pass.
        flat_effective_logits = router_logits if routing_map.effective_logits is None else routing_map.effective_logits
        routing_trace = MoERoutingTrace(
            router_logits=by_token(router_logits),
            effective_logits=by_token(flat_effective_logits),
            router_inputs=by_token(flattened_inputs),
            active_expert_indices=by_token(routing_map.dispatched_indices()),
            shared_expert_gate=by_token(shared_gate) if shared_gate is not None else None,
        )
        return MLPResult(
            outputs=by_token(expert_result.astype(inputs.dtype)),
            updated_routing_state=updated_routing_state,
            routing_trace=routing_trace,
        )


def with_routing_intervention[TreeT](tree: TreeT, intervention: RoutingIntervention | None) -> TreeT:
    """`tree` with every MixtureOfExperts routing under `intervention` (None removes it); weights untouched.

    A runtime overlay: the configs of the mixture modules change, the checkpoint configuration a model was
    loaded from does not -- the intervention is recorded by the caller next to the results it produced.
    """
    from lalamo.utils.surgery import map_nodes_of_type  # noqa: PLC0415

    if not isinstance(intervention, LayerwiseRouting):

        def overlay(mixture: MixtureOfExperts) -> MixtureOfExperts:
            return replace(mixture, config=replace(mixture.config, routing_intervention=intervention))

        return map_nodes_of_type(MixtureOfExperts, overlay, tree)

    # The mixtures are visited in the order the tree holds them, which is the order of the layers.
    remaining = list(intervention.rules)
    visited = 0

    def overlay_next(mixture: MixtureOfExperts) -> MixtureOfExperts:
        nonlocal visited
        visited += 1
        rule = remaining.pop(0) if remaining else None
        return replace(mixture, config=replace(mixture.config, routing_intervention=rule))

    result = map_nodes_of_type(MixtureOfExperts, overlay_next, tree)
    if visited != len(intervention.rules):
        raise ValueError(f"LayerwiseRouting has {len(intervention.rules)} rules, the model {visited} mixtures")
    return result
