"""Tests for `TreeOwnRouting` and the OWN objective of `BlockSetRouting`: one set of experts without substitutes.

The set and what every token dispatches are checked against a plain-Python computation written from the
docstring (dicts, loops, float64; the mixture of a node is exp of its scores over its own experts, with no
routing function of the library). The block rule is checked against the tree rule in the layout where the two
describe the same problem.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import RoutingFunction, RoutingIntervention, SoftmaxRouting
from lalamo.modules.routing_interventions import BlockObjective, BlockSetRouting, BlockState, TreeOwnRouting
from tests.unit.modules.test_block_set_routing import own_routing
from tests.unit.modules.test_scored_cache_routing import (
    BOTH_PHASES,
    NUM_ACTIVE,
    NUM_EXPERTS,
    ROUTING_FUNCTIONS,
    _biases,
    _logits,
)
from tests.unit.modules.test_tree_set_routing import BATCH, TOKENS, paths

SOFTMAX = SoftmaxRouting()


def run(
    rule: RoutingIntervention, routing_function: RoutingFunction, logits: np.ndarray, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(indices, weights, dispatched) of a call of a stateless tree rule."""
    biases = _biases(routing_function)
    routing, state = rule.route_block(
        jnp.asarray(logits),
        jnp.asarray(active),
        None,
        routing_function,
        NUM_ACTIVE,
        None if biases is None else jnp.asarray(biases),
    )
    assert state is None and routing.dispatched is not None
    return (
        np.asarray(routing.active_expert_indices),
        np.asarray(routing.active_expert_weights),
        np.asarray(routing.dispatched),
    )


def own_mixture(scores: np.ndarray) -> dict[int, float]:
    """The own experts of a token under softmax routing and their mixing weights, from the definition."""
    own = sorted(range(len(scores)), key=lambda expert: (-scores[expert], expert))[:NUM_ACTIVE]
    top = float(scores[own[0]])
    total = sum(math.exp(float(scores[expert]) - top) for expert in own)
    return {expert: math.exp(float(scores[expert]) - top) / total for expert in own}


def reference_set(rule: TreeOwnRouting, logits: np.ndarray, active: np.ndarray) -> set[int]:
    """Every expert whose mass over the nodes reaches the threshold, and the first experts of every node."""
    nodes = [(int(np.flatnonzero(active[:, b])[-1]), b) for b in range(active.shape[1]) if active[:, b].any()]
    mass: dict[int, float] = {}
    chosen: set[int] = set()
    for t, b in nodes:
        mixture = own_mixture(logits[t, b].astype(np.float64))
        for expert, share in mixture.items():
            mass[expert] = mass.get(expert, 0.0) + share
        chosen.update(list(mixture)[: rule.forced_top])
    return chosen | {expert for expert, total in mass.items() if total >= rule.threshold}


@pytest.mark.parametrize(("threshold", "forced_top"), [(0.05, 1), (0.15, 1), (0.3, 1), (0.3, 3), (5.0, 2)])
def test_a_token_dispatches_its_own_experts_inside_the_set_with_rescaled_weights(
    threshold: float, forced_top: int
) -> None:
    # Reference: the docstring in plain Python. Under test: the set, the slots dispatched and the weights of
    # every active token; tokens the rule is not active on are routed as the model routes them.
    rule = TreeOwnRouting(phases=BOTH_PHASES, threshold=threshold, forced_top=forced_top)
    for seed in range(4):
        logits, active = paths(seed)
        indices, weights, dispatched = run(rule, SOFTMAX, logits, active)
        chosen = reference_set(rule, logits, active)
        for t in range(TOKENS):
            for b in range(BATCH):
                mixture = own_mixture(logits[t, b].astype(np.float64))
                assert indices[t, b].tolist() == list(mixture)
                if not active[t, b]:
                    assert dispatched[t, b].all()
                    np.testing.assert_allclose(weights[t, b], list(mixture.values()), rtol=1e-5)
                    continue
                kept = [expert in chosen or slot == 0 for slot, expert in enumerate(mixture)]
                assert dispatched[t, b].tolist() == kept
                kept_total = sum(share for share, keep in zip(mixture.values(), kept, strict=True) if keep)
                expected = [
                    share / kept_total if keep else 0.0 for share, keep in zip(mixture.values(), kept, strict=True)
                ]
                # float32 weights of a softmax over eight experts: a few units of 1e-7 each.
                np.testing.assert_allclose(weights[t, b], expected, rtol=1e-5, atol=1e-7)


def test_the_weights_of_a_token_keep_their_sum_and_a_dropped_expert_weighs_nothing() -> None:
    # Spec: weights rescaled to the sum the routing function gave the whole selection (one, for a softmax).
    rule = TreeOwnRouting(phases=BOTH_PHASES, threshold=0.3)
    logits, active = paths(2)
    _, weights, dispatched = run(rule, SOFTMAX, logits, active)
    assert not dispatched.all(), "the fixture must drop something for the test to say anything"
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-5)
    assert bool((weights[~dispatched] == 0.0).all())
    assert bool(dispatched[..., 0].all())


def test_an_expert_enters_the_set_when_the_nodes_together_give_it_the_threshold() -> None:
    # Two nodes. Each has strong own experts of its own and one weak own expert, `shared`, common to both; the
    # first node has a second weak one, `private`. The masses are computed from the definition below: the shared
    # expert collects a share from both nodes and reaches the threshold, the private one does not.
    shared, private, threshold = 1, 2, 0.015
    strong = [[0, *range(3, NUM_ACTIVE)], [*range(8, 7 + NUM_ACTIVE)]]
    assert len(strong[0]) == NUM_ACTIVE - 2 and len(strong[1]) == NUM_ACTIVE - 1
    logits = np.full((1, 2, NUM_EXPERTS), -30.0, dtype=np.float32)
    for b in range(2):
        logits[0, b, strong[b]] = 4.0
        logits[0, b, shared] = 0.3
    logits[0, 0, private] = 0.3
    mixtures = [own_mixture(logits[0, b].astype(np.float64)) for b in range(2)]
    assert mixtures[0][shared] + mixtures[1][shared] >= threshold > mixtures[0][private]
    assert max(mixtures[0][shared], mixtures[1][shared]) < threshold, "neither node alone would keep it"
    active = np.ones((1, 2), dtype=bool)

    indices, _, dispatched = run(TreeOwnRouting(phases=BOTH_PHASES, threshold=threshold), SOFTMAX, logits, active)

    kept = [{int(e) for e, keep in zip(indices[0, b], dispatched[0, b], strict=True) if keep} for b in range(2)]
    assert kept[0] == {*strong[0], shared}
    assert kept[1] == {*strong[1], shared}


def test_at_threshold_zero_nothing_is_dropped() -> None:
    # Neutral element: every own expert of a node has a positive mass.
    logits, active = paths(1)
    indices, weights, dispatched = run(TreeOwnRouting(phases=BOTH_PHASES, threshold=0.0), SOFTMAX, logits, active)
    own_indices, own_weights, _ = own_routing(SOFTMAX, logits.reshape(-1, NUM_EXPERTS))
    assert dispatched.all()
    np.testing.assert_array_equal(indices.reshape(-1, NUM_ACTIVE), own_indices)
    np.testing.assert_array_equal(weights.reshape(-1, NUM_ACTIVE), own_weights)


@pytest.mark.parametrize("routing_function", ROUTING_FUNCTIONS)
def test_a_floor_of_every_expert_a_node_selects_is_the_model_routing(routing_function: RoutingFunction) -> None:
    # Neutral element under every routing function: with all own experts forced nothing can be dropped.
    rule = TreeOwnRouting(phases=BOTH_PHASES, threshold=1e6, forced_top=NUM_ACTIVE)
    logits = _logits((1, BATCH, NUM_EXPERTS), 7)
    indices, weights, dispatched = run(rule, routing_function, logits, np.ones((1, BATCH), dtype=bool))
    own_indices, own_weights, _ = own_routing(routing_function, logits[0])
    assert dispatched.all()
    np.testing.assert_array_equal(indices[0], own_indices)
    np.testing.assert_array_equal(weights[0], own_weights)


@pytest.mark.parametrize(("threshold", "forced_top"), [(0.05, 1), (0.2, 1), (0.2, 2)])
def test_single_token_paths_are_one_block_of_the_block_rule_under_its_own_objective(
    threshold: float, forced_top: int
) -> None:
    # Differential: with one active token per sequence the nodes of the tree are exactly the tokens, and the
    # block rule with the OWN objective over the same tokens as one sequence and one block routes them the same.
    rule = TreeOwnRouting(phases=BOTH_PHASES, threshold=threshold, forced_top=forced_top)
    block = BlockSetRouting(
        phases=BOTH_PHASES, window=BATCH, threshold=threshold, objective=BlockObjective.OWN, forced_top=forced_top
    )
    logits = _logits((1, BATCH, NUM_EXPERTS), 11)
    indices, weights, dispatched = run(rule, SOFTMAX, logits, np.ones((1, BATCH), dtype=bool))
    routing, _ = block.route_block(
        jnp.asarray(logits.reshape(BATCH, 1, NUM_EXPERTS)),
        jnp.ones((BATCH, 1), dtype=bool),
        BlockState(active_tokens=jnp.zeros((1,), dtype=jnp.int32)),
        SOFTMAX,
        NUM_ACTIVE,
        None,
    )
    assert routing.dispatched is not None
    assert not dispatched.all() or threshold < 0.1
    np.testing.assert_array_equal(indices[0], np.asarray(routing.active_expert_indices)[:, 0])
    np.testing.assert_array_equal(weights[0], np.asarray(routing.active_expert_weights)[:, 0])
    np.testing.assert_array_equal(dispatched[0], np.asarray(routing.dispatched)[:, 0])


def test_the_rules_validate_their_parameters_and_say_that_they_drop_experts() -> None:
    rule = TreeOwnRouting(phases=BOTH_PHASES, threshold=0.1, forced_top=2)
    spec = rule.to_json()
    assert isinstance(spec, dict) and spec["type"] == "TreeOwnRouting"
    assert RoutingIntervention.from_json(spec) == rule
    assert rule.routes_blocks and rule.may_drop_experts
    with pytest.raises(ValueError, match="at least one"):
        TreeOwnRouting(phases=BOTH_PHASES, threshold=0.1, forced_top=0)
    with pytest.raises(ValueError, match="non-negative"):
        TreeOwnRouting(phases=BOTH_PHASES, threshold=-0.1)
    with pytest.raises(TypeError, match="no single-token step"):
        rule.route(jnp.zeros((1, NUM_EXPERTS)), jnp.ones((1,), dtype=bool), None, SOFTMAX, NUM_ACTIVE)
    block = BlockSetRouting(phases=BOTH_PHASES, window=4, threshold=0.1, objective=BlockObjective.OWN, forced_top=1)
    assert block.may_drop_experts
    assert not BlockSetRouting(
        phases=BOTH_PHASES, window=4, threshold=0.1, objective=BlockObjective.SHARE
    ).may_drop_experts
    with pytest.raises(ValueError, match="floor of at least one"):
        BlockSetRouting(phases=BOTH_PHASES, window=4, threshold=0.1, objective=BlockObjective.OWN)
    with pytest.raises(ValueError, match="floor of at least one"):
        BlockSetRouting(phases=BOTH_PHASES, window=4, size=9, objective=BlockObjective.OWN, forced_top=1)
