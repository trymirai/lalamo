"""Tests for `loss_power` of the tree rule: a node is worth 1 - (1 - kept)^a instead of what it keeps.

kept is the sum of the node's best values inside the set (one when it keeps all its own experts). The set is checked
against a plain-Python greedy written from the docstring (sets, loops, float64, values from the definition of a
softmax mixture), and the relations that follow from the definition: a = 1 is the linear rule, the utility of every
node is bounded by its weight, scaling weights and threshold together keeps the set.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.routing_interventions import TreeBatchRouting, TreeWeightedMassRouting, TreeWeightState
from tests.unit.modules.test_scored_cache_routing import BOTH_PHASES, NUM_ACTIVE, NUM_EXPERTS
from tests.unit.modules.test_tree_mass_routing import chosen_set, mixture_shares
from tests.unit.modules.test_tree_set_routing import BATCH, paths
from tests.unit.modules.test_tree_weighted_routing import SOFTMAX, random_weights, run_weighted


def reference_set(
    threshold: float, power: float, logits: np.ndarray, active: np.ndarray, weights: np.ndarray
) -> set[int]:
    """The greedy of the docstring with the concave utility, over the last active token of every sequence."""
    nodes = [(int(np.flatnonzero(active[:, b])[-1]), b) for b in range(active.shape[1]) if active[:, b].any()]
    values = [mixture_shares(logits[t, b].astype(np.float64)) for t, b in nodes]
    node_weights = [float(weights[b]) for _, b in nodes]
    chosen: set[int] = set()

    def total(candidate: set[int]) -> float:
        utility = 0.0
        for weight, row in zip(node_weights, values, strict=True):
            kept = sum(sorted((row[e] for e in candidate), reverse=True)[:NUM_ACTIVE])
            utility += weight * (1.0 - (1.0 - min(kept, 1.0)) ** power)
        return utility

    while len(chosen) < NUM_EXPERTS:
        gains = {e: total(chosen | {e}) - total(chosen) for e in range(NUM_EXPERTS) if e not in chosen}
        best = min(gains, key=lambda e: (-gains[e], e))
        if len(chosen) >= NUM_ACTIVE and max(gains.values()) < threshold:
            break
        chosen.add(best)
    return chosen


def rule(threshold: float, power: float) -> TreeWeightedMassRouting:
    return TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS, loss_power=power)


@pytest.mark.parametrize("power", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("threshold", [0.005, 0.02, 0.05])
def test_the_set_is_the_greedy_of_the_concave_utility(power: float, threshold: float) -> None:
    # Reference: the docstring's utility evaluated from scratch for every candidate, float64.
    for seed in range(5):
        logits, active = paths(seed)
        weights = random_weights(seed)
        effective = run_weighted(rule(threshold, power), logits, active, weights)[2]
        assert chosen_set(effective, active) == reference_set(threshold, power, logits, active, weights)


def test_power_one_is_the_linear_rule() -> None:
    # MR from the docstring: a = 1 is the linear rule, exactly (the same code path).
    for seed in range(4):
        logits, active = paths(seed)
        weights = random_weights(seed)
        linear = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.02, max_size=NUM_EXPERTS)
        for ours, theirs in zip(
            run_weighted(rule(0.02, 1.0), logits, active, weights),
            run_weighted(linear, logits, active, weights),
            strict=True,
        ):
            assert np.array_equal(ours, theirs)


def test_scaling_weights_and_threshold_together_keeps_the_set() -> None:
    # MR: the utility is linear in the weights, so weights × c with threshold × c choose the same set (c = 4 is exact).
    for seed in range(4):
        logits, active = paths(seed)
        weights = random_weights(seed)
        plain = run_weighted(rule(0.01, 2.0), logits, active, weights)[2]
        scaled = run_weighted(rule(0.04, 2.0), logits, active, weights * 4.0)[2]
        assert chosen_set(plain, active) == chosen_set(scaled, active)


def test_an_unreachable_threshold_takes_the_same_first_experts_as_the_linear_rule() -> None:
    # Spec: before k experts are in, no node keeps anything, the utility gain of an expert is 1 - (1 - v)^a per node,
    # monotone in v but not linear, so only the first expert (the largest weighted gain) must agree when one node
    # dominates. With a single node of weight one, both rules take that node's own k experts.
    logits, active = paths(0)
    single = np.zeros_like(active)
    column = next(b for b in range(BATCH) if active[:, b].any())
    single[:, column] = active[:, column]
    weights = np.ones(BATCH, dtype=np.float32)
    for power in (1.0, 2.0, 3.0):
        effective = run_weighted(rule(1e9, power), logits, single, weights)[2]
        node = int(np.flatnonzero(single[:, column])[-1])
        own = set(np.argsort(-logits[node, column], kind="stable")[:NUM_ACTIVE].tolist())
        assert chosen_set(effective, single) == own


def test_the_batch_rule_with_one_tree_is_the_single_tree_rule() -> None:
    # MR: TreeBatchRouting with one tree of all the sequences is the single-tree rule (shared gain code path).
    for seed in range(3):
        logits, active = paths(seed)
        weights = random_weights(seed)
        given = TreeWeightState(node_weight=jnp.asarray(weights, dtype=jnp.float32))
        batch = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.01, max_size=NUM_EXPERTS, loss_power=2.0, nodes=BATCH)
        routing, _ = batch.route_block(jnp.asarray(logits), jnp.asarray(active), given, SOFTMAX, NUM_ACTIVE, None)
        single = run_weighted(rule(0.01, 2.0), logits, active, weights)[2]
        assert chosen_set(np.asarray(routing.effective_logits), active) == chosen_set(single, active)


def test_a_power_below_one_is_rejected() -> None:
    # Spec: the utility must be concave.
    with pytest.raises(ValueError, match="loss_power"):
        rule(0.01, 0.5)
