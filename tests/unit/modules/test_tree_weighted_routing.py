"""Tests for `TreeWeightedMassRouting`: the tree rule whose nodes count by a weight the caller gives.

The caller gives every sequence the weight of its node through the rule's state; the gain of an expert is the
sum over the nodes of weight times the rise in value. The set is checked against a plain-Python greedy written
from that sentence (sets, loops, float64), with the values of the experts from the definition of a softmax
mixture and no softmax of the library. What the weighted rule shares with the unweighted one (which tokens are
nodes, the routing inside the set) is covered by that rule's tests and enters here through the relation
"weights of one give the unweighted rule".
"""

import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import SoftmaxRouting
from lalamo.modules.routing_interventions import TreeMassRouting, TreeWeightedMassRouting, TreeWeightState
from tests.unit.modules.test_scored_cache_routing import BOTH_PHASES, NUM_ACTIVE, NUM_EXPERTS
from tests.unit.modules.test_tree_mass_routing import chosen_set, mixture_shares
from tests.unit.modules.test_tree_set_routing import BATCH, TOKENS, paths, run

SOFTMAX = SoftmaxRouting()


def run_weighted(
    rule: TreeWeightedMassRouting, logits: np.ndarray, active: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    given = TreeWeightState(node_weight=jnp.asarray(weights, dtype=jnp.float32))
    routing, state = rule.route_block(jnp.asarray(logits), jnp.asarray(active), given, SOFTMAX, NUM_ACTIVE, None)
    # Spec: the rule reads the state and leaves it as it is.
    assert isinstance(state, TreeWeightState)
    assert np.array_equal(np.asarray(state.node_weight), np.asarray(given.node_weight))
    assert routing.effective_logits is not None
    return (
        np.asarray(routing.active_expert_indices),
        np.asarray(routing.active_expert_weights),
        np.asarray(routing.effective_logits),
    )


def reference_set(
    rule: TreeWeightedMassRouting, logits: np.ndarray, active: np.ndarray, weights: np.ndarray
) -> set[int]:
    """The weighted greedy of the docstring over the last active token of every sequence, in plain Python."""
    nodes = [(int(np.flatnonzero(active[:, b])[-1]), b) for b in range(active.shape[1]) if active[:, b].any()]
    values = [mixture_shares(logits[t, b].astype(np.float64)) for t, b in nodes]
    node_weights = [float(weights[b]) for _, b in nodes]
    chosen: set[int] = set()

    def total(candidate: set[int]) -> float:
        return sum(
            weight * sum(sorted((row[e] for e in candidate), reverse=True)[:NUM_ACTIVE])
            for weight, row in zip(node_weights, values, strict=True)
        )

    while len(chosen) < min(rule.max_size, NUM_EXPERTS):
        gains = {e: total(chosen | {e}) - total(chosen) for e in range(NUM_EXPERTS) if e not in chosen}
        best = min(gains, key=lambda e: (-gains[e], e))
        if len(chosen) >= NUM_ACTIVE and max(gains.values()) < rule.threshold:
            break
        chosen.add(best)
    return chosen


def random_weights(seed: int) -> np.ndarray:
    """Weights like acceptance probabilities: one sequence certain, the others anywhere in (0.02, 1)."""
    rng = np.random.default_rng(1000 + seed)
    weights = rng.uniform(0.02, 1.0, size=BATCH).astype(np.float32)
    weights[int(rng.integers(0, BATCH))] = 1.0
    return weights


@pytest.mark.parametrize("threshold", [0.005, 0.02, 0.05, 0.2])
def test_the_set_is_the_greedy_over_the_nodes_by_weight_times_mixture_share(threshold: float) -> None:
    # Reference: the docstring's greedy, gains weighted by the node, values from the definition, float64.
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS)
    for seed in range(5):
        logits, active = paths(seed)
        weights = random_weights(seed)
        indices, _, effective = run_weighted(rule, logits, active, weights)
        expected = reference_set(rule, logits, active, weights)
        assert chosen_set(effective, active) == expected
        for t in range(TOKENS):
            for b in range(BATCH):
                if active[t, b]:
                    # Spec: the routing inside the set takes no weights.
                    best = sorted(expected, key=lambda e: (-logits[t, b][e], e))[:NUM_ACTIVE]
                    assert set(indices[t, b].tolist()) == set(best)


@pytest.mark.parametrize("forced_top", [0, 2])
def test_weights_of_one_give_the_unweighted_rule(forced_top: int) -> None:
    # MR from the docstring: "equal weights of one give `TreeMassRouting`". Catches a weight that enters
    # anything but the gain as a factor.
    for seed in range(3):
        logits, active = paths(seed)
        settings = {"phases": BOTH_PHASES, "threshold": 0.05, "max_size": NUM_EXPERTS, "forced_top": forced_top}
        plain = run(TreeMassRouting(**settings), SOFTMAX, logits, active)
        weighted = run_weighted(TreeWeightedMassRouting(**settings), logits, active, np.ones(BATCH))
        for ours, theirs in zip(weighted, plain, strict=True):
            assert np.array_equal(ours, theirs)


def test_a_node_of_weight_zero_has_no_say_in_the_set() -> None:
    # MR: a term with weight zero drops out of every gain, so the set is the one chosen without that node.
    # (The node is still routed inside the set, which is why only the sets are compared.) Catches weights that
    # are ignored and weights attached to the wrong sequence.
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.03, max_size=NUM_EXPERTS)
    for seed in range(4):
        logits, active = paths(seed)
        occupied = [b for b in range(BATCH) if active[:, b].any()]
        silenced = occupied[seed % len(occupied)]
        witness = next(b for b in occupied if b != silenced)
        weights = random_weights(seed)
        muted = weights.copy()
        muted[silenced] = 0.0
        without = active.copy()
        without[:, silenced] = False
        with_zero = run_weighted(rule, logits, active, muted)[2]
        absent = run_weighted(rule, logits, without, weights)[2]
        node = int(np.flatnonzero(active[:, witness])[-1])
        assert np.array_equal(np.isfinite(with_zero[node, witness]), np.isfinite(absent[node, witness]))


def test_weights_and_threshold_scaled_together_give_the_same_set() -> None:
    # MR: every gain is linear in the weights, and the set changes only through comparisons of gains with one
    # another and with the threshold. Scaling by a power of two is exact in floating point.
    for seed in range(4):
        logits, active = paths(seed)
        weights = random_weights(seed)
        full = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.04, max_size=NUM_EXPERTS)
        half = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.02, max_size=NUM_EXPERTS)
        for ours, theirs in zip(
            run_weighted(full, logits, active, weights), run_weighted(half, logits, active, weights / 2), strict=True
        ):
            assert np.array_equal(ours, theirs)


def test_the_set_does_not_depend_on_the_order_of_the_sequences() -> None:
    # MR: the gain is a sum over the nodes; reordering the sequences with their weights reorders its terms.
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.03, max_size=NUM_EXPERTS)
    logits, active = paths(2)
    weights = random_weights(2)
    order = np.asarray([3, 0, 5, 1, 4, 2])
    straight = run_weighted(rule, logits, active, weights)[2]
    shuffled = run_weighted(rule, logits[:, order], active[:, order], weights[order])[2]
    assert chosen_set(straight, active) == chosen_set(shuffled, active[:, order])


def two_nodes() -> tuple[np.ndarray, np.ndarray]:
    """Two nodes with disjoint own experts and equal scores inside each: every own expert carries 1/NUM_ACTIVE
    of its node's mixture. Node A owns experts 0..NUM_ACTIVE-1, node B the next NUM_ACTIVE."""
    logits = np.full((1, 2, NUM_EXPERTS), -30.0, dtype=np.float32)
    logits[0, 0, :NUM_ACTIVE] = 5.0
    logits[0, 1, NUM_ACTIVE : 2 * NUM_ACTIVE] = 5.0
    return logits, np.ones((1, 2), dtype=bool)


def test_an_unlikely_node_loses_its_private_experts_and_a_likely_one_keeps_them() -> None:
    # Analytic case. Each own expert adds weight / NUM_ACTIVE to the gain. With weights (1, 0.1) and a threshold
    # between 0.1 / NUM_ACTIVE and 1 / NUM_ACTIVE the set is exactly the experts of node A: those of node B fall
    # below the threshold. Unweighted, both nodes add 1 / NUM_ACTIVE per expert and both are kept.
    logits, active = two_nodes()
    threshold = 0.5 / NUM_ACTIVE
    settings = {"phases": BOTH_PHASES, "threshold": threshold, "max_size": NUM_EXPERTS}
    weighted = run_weighted(TreeWeightedMassRouting(**settings), logits, active, np.asarray([1.0, 0.1]))
    plain = run(TreeMassRouting(**settings), SOFTMAX, logits, active)
    assert chosen_set(weighted[2], active) == set(range(NUM_ACTIVE))
    assert chosen_set(plain[2], active) == set(range(2 * NUM_ACTIVE))
    # The likely node is routed as the model routes it.
    assert set(weighted[0][0, 0].tolist()) == set(range(NUM_ACTIVE))


def test_swapping_the_weights_swaps_which_node_is_kept() -> None:
    # Same case with the weights exchanged: catches a weight read from the wrong sequence.
    logits, active = two_nodes()
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.5 / NUM_ACTIVE, max_size=NUM_EXPERTS)
    effective = run_weighted(rule, logits, active, np.asarray([0.1, 1.0]))[2]
    assert chosen_set(effective, active) == set(range(NUM_ACTIVE, 2 * NUM_ACTIVE))


def test_the_floor_takes_no_weights() -> None:
    # Spec: "the floor `forced_top` ... take no weights". The first expert of every node is in the set however
    # small the node's weight, here far below a threshold that leaves the node nothing else of its own.
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.5, max_size=NUM_EXPERTS, forced_top=1)
    for seed in range(3):
        logits, active = paths(seed)
        weights = np.full(BATCH, 0.01, dtype=np.float32)
        weights[0] = 1.0
        chosen = chosen_set(run_weighted(rule, logits, active, weights)[2], active)
        for b in range(BATCH):
            if active[:, b].any():
                node = int(np.flatnonzero(active[:, b])[-1])
                assert int(np.argmax(logits[node, b])) in chosen


def test_a_weighted_rule_keeps_one_weight_per_sequence_and_an_unweighted_one_no_state() -> None:
    weighted = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1).init_state(NUM_EXPERTS, jnp.float32)
    assert isinstance(weighted, TreeWeightState)
    assert weighted.node_weight.shape == () and float(weighted.node_weight) == 1.0
    assert TreeMassRouting(phases=BOTH_PHASES, threshold=0.1).init_state(NUM_EXPERTS, jnp.float32) is None


def test_a_weighted_rule_without_its_weights_is_refused() -> None:
    logits, active = paths(0)
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1)
    with pytest.raises(TypeError, match="TreeWeightState"):
        rule.route_block(jnp.asarray(logits), jnp.asarray(active), None, SOFTMAX, NUM_ACTIVE, None)
