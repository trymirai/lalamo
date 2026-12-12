"""Tests for `AllowedSetRouting`: every token routed inside a set of experts the caller gives it.

Expected routings are written from the docstring in plain Python: the best experts of a token inside its set by
router logit, mixed by the softmax of their logits; the model's own routing for a token whose set is too small.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import SoftmaxRouting
from lalamo.modules.routing_interventions import AllowedSetRouting, AllowedSetState
from tests.unit.modules.test_scored_cache_routing import BOTH_PHASES, NUM_ACTIVE, NUM_EXPERTS, _logits

SOFTMAX = SoftmaxRouting()
TOKENS, BATCH = 6, 3
RULE = AllowedSetRouting(phases=BOTH_PHASES)


def sets(seed: int) -> np.ndarray:
    """allowed [batch, tokens, experts]: sets of 0 .. experts members, among them some too small to route in."""
    rng = np.random.default_rng(seed)
    allowed = np.zeros((BATCH, TOKENS, NUM_EXPERTS), dtype=bool)
    for b in range(BATCH):
        for t in range(TOKENS):
            size = int(rng.choice([0, NUM_ACTIVE - 1, NUM_ACTIVE, NUM_ACTIVE + 2, NUM_EXPERTS]))
            allowed[b, t, rng.permutation(NUM_EXPERTS)[:size]] = True
    return allowed


def run(logits: np.ndarray, active: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    routing, state = RULE.route_block(
        jnp.asarray(logits), jnp.asarray(active), AllowedSetState(allowed=jnp.asarray(allowed)), SOFTMAX, NUM_ACTIVE
    )
    assert isinstance(state, AllowedSetState) and np.array_equal(np.asarray(state.allowed), allowed)
    return np.asarray(routing.active_expert_indices), np.asarray(routing.active_expert_weights)


def expected_routing(row: np.ndarray, members: list[int]) -> dict[int, float]:
    """expert -> mixing weight: the best experts of `members` by logit, softmax of their logits (float64)."""
    best = sorted(members, key=lambda e: (-row[e], e))[:NUM_ACTIVE]
    mass = [float(np.exp(np.float64(row[e]) - np.float64(row[best[0]]))) for e in best]
    return {e: m / sum(mass) for e, m in zip(best, mass, strict=True)}


@pytest.mark.parametrize("seed", range(4))
def test_a_token_is_routed_to_its_best_experts_inside_its_set(seed: int) -> None:
    # Spec (docstring): inside the set when it holds enough experts, the model's own routing otherwise.
    logits = _logits((TOKENS, BATCH, NUM_EXPERTS), seed)
    active = np.ones((TOKENS, BATCH), dtype=bool)
    allowed = sets(seed)
    indices, weights = run(logits, active, allowed)
    for t in range(TOKENS):
        for b in range(BATCH):
            members = np.flatnonzero(allowed[b, t]).tolist()
            pool = members if len(members) >= NUM_ACTIVE else list(range(NUM_EXPERTS))
            expected = expected_routing(logits[t, b], pool)
            got = dict(zip(indices[t, b].tolist(), weights[t, b].tolist(), strict=True))
            assert set(got) == set(expected)
            for expert, weight in expected.items():
                assert got[expert] == pytest.approx(weight, rel=2e-6)  # float32 softmax against float64


def test_a_token_the_rule_is_not_active_on_keeps_its_own_routing() -> None:
    # Spec: an inactive token (padding, or a phase the rule does not cover) is not touched, whatever its set.
    logits = _logits((TOKENS, BATCH, NUM_EXPERTS), 7)
    allowed = np.zeros((BATCH, TOKENS, NUM_EXPERTS), dtype=bool)
    allowed[:, :, :NUM_ACTIVE] = True
    active = np.zeros((TOKENS, BATCH), dtype=bool)
    active[::2] = True
    indices, _ = run(logits, active, allowed)
    for t in range(TOKENS):
        for b in range(BATCH):
            pool = list(range(NUM_ACTIVE)) if active[t, b] else list(range(NUM_EXPERTS))
            assert set(indices[t, b].tolist()) == set(expected_routing(logits[t, b], pool))


def test_the_weights_follow_the_logits_and_the_selection_does_not() -> None:
    # Spec: "the selection inside a set carries no gradient; the mixing weights are those of the live logits".
    # The gradient of a weight in the logits is the softmax's over the selected experts and zero elsewhere.
    logits = jnp.asarray(_logits((1, 1, NUM_EXPERTS), 3))
    allowed = np.zeros((1, 1, NUM_EXPERTS), dtype=bool)
    allowed[0, 0, [1, 3, 4, 6, 9, 12]] = True

    def first_weight(values: jax.Array) -> jax.Array:
        routing, _ = RULE.route_block(
            values, jnp.ones((1, 1), dtype=bool), AllowedSetState(allowed=jnp.asarray(allowed)), SOFTMAX, NUM_ACTIVE
        )
        return routing.active_expert_weights[0, 0, 0]

    gradient = np.asarray(jax.grad(first_weight)(logits))[0, 0]
    expected = expected_routing(np.asarray(logits)[0, 0], np.flatnonzero(allowed[0, 0]).tolist())
    first = max(expected, key=expected.get)
    for expert in range(NUM_EXPERTS):
        if expert not in expected:
            assert gradient[expert] == 0.0
        elif expert == first:
            assert gradient[expert] == pytest.approx(expected[first] * (1 - expected[first]), rel=1e-5)
        else:
            assert gradient[expert] == pytest.approx(-expected[first] * expected[expert], rel=1e-5)


def test_sets_of_another_shape_and_a_missing_state_are_refused() -> None:
    logits = jnp.asarray(_logits((TOKENS, BATCH, NUM_EXPERTS), 0))
    active = jnp.ones((TOKENS, BATCH), dtype=bool)
    with pytest.raises(TypeError, match="AllowedSetState"):
        RULE.route_block(logits, active, None, SOFTMAX, NUM_ACTIVE)
    swapped = AllowedSetState(allowed=jnp.zeros((TOKENS, BATCH, NUM_EXPERTS), dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        RULE.route_block(logits, active, swapped, SOFTMAX, NUM_ACTIVE)


def test_the_rule_asks_for_a_state_and_routes_blocks() -> None:
    # A mixture refuses a call without the state of a rule that keeps one: the sets cannot be forgotten silently.
    assert RULE.routes_blocks
    assert isinstance(RULE.init_state(NUM_EXPERTS, jnp.float32), AllowedSetState)
    assert type(RULE).from_json(RULE.to_json()) == RULE
