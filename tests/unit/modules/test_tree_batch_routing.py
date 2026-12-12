"""Tests for `TreeBatchRouting`: several trees verified in one call, every tree with a set of its own.

The set of every tree is checked against the plain-Python weighted greedy of `test_tree_weighted_routing`
(sets, loops, float64) run on that tree's sequences alone, and the routing of every token against the definition
(the best experts of the token inside its tree's set). The relation "one tree in the call is
`TreeWeightedMassRouting`" ties the rule to the single-tree rule and its tests.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import SoftmaxRouting
from lalamo.modules.routing_interventions import TreeBatchRouting, TreeWeightedMassRouting, TreeWeightState
from tests.unit.modules.test_scored_cache_routing import BOTH_PHASES, NUM_ACTIVE, NUM_EXPERTS, _logits
from tests.unit.modules.test_tree_weighted_routing import reference_set, run_weighted

SOFTMAX = SoftmaxRouting()
TOKENS, NODES, TREES = 5, 4, 3


def trees(seed: int, count: int = TREES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random logits [tokens, trees * nodes, experts], paths and weights; the last sequence of a tree is empty in
    some trees (a tree with fewer nodes), and the first sequence of every tree has weight one."""
    rng = np.random.default_rng(seed)
    batch = count * NODES
    logits = _logits((TOKENS, batch, NUM_EXPERTS), seed)
    active = np.zeros((TOKENS, batch), dtype=bool)
    for b in range(batch):
        if b % NODES == NODES - 1 and rng.random() < 0.5:
            continue
        end = int(rng.integers(1, TOKENS + 1))
        active[int(rng.integers(0, end)) : end, b] = True
    weights = rng.uniform(0.02, 1.0, size=batch).astype(np.float32)
    weights[::NODES] = 1.0
    return logits, active, weights


def run_batch(rule: TreeBatchRouting, logits: np.ndarray, active: np.ndarray, weights: np.ndarray) -> np.ndarray:
    given = TreeWeightState(node_weight=jnp.asarray(weights, dtype=jnp.float32))
    routing, _ = rule.route_block(jnp.asarray(logits), jnp.asarray(active), given, SOFTMAX, NUM_ACTIVE, None)
    return np.asarray(routing.active_expert_indices)


@pytest.mark.parametrize("threshold", [0.005, 0.02, 0.05, 0.2])
def test_every_tree_gets_the_greedy_set_of_its_own_nodes(threshold: float) -> None:
    # Reference: the docstring's weighted greedy in plain Python on the sequences of one tree, float64.
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS, nodes=NODES)
    single = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS)
    for seed in range(5):
        logits, active, weights = trees(seed)
        indices = run_batch(rule, logits, active, weights)
        for tree in range(TREES):
            own = slice(tree * NODES, (tree + 1) * NODES)
            expected = reference_set(single, logits[:, own], active[:, own], weights[own])
            for t in range(TOKENS):
                for b in range(tree * NODES, (tree + 1) * NODES):
                    if active[t, b]:
                        best = sorted(expected, key=lambda e: (-logits[t, b][e], e))[:NUM_ACTIVE]
                        assert set(indices[t, b].tolist()) == set(best), (seed, tree, t, b)


def test_a_tree_does_not_see_the_other_trees() -> None:
    # MR: the set of a tree is a function of its own sequences. Replacing every other tree changes nothing for it.
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.03, max_size=NUM_EXPERTS, nodes=NODES)
    logits, active, weights = trees(0)
    other_logits, other_active, other_weights = trees(1)
    mixed_logits, mixed_active, mixed_weights = other_logits.copy(), other_active.copy(), other_weights.copy()
    own = slice(NODES, 2 * NODES)
    mixed_logits[:, own], mixed_active[:, own], mixed_weights[own] = logits[:, own], active[:, own], weights[own]
    first = run_batch(rule, logits, active, weights)[:, own]
    second = run_batch(rule, mixed_logits, mixed_active, mixed_weights)[:, own]
    assert np.array_equal(first[active[:, own]], second[active[:, own]])


def test_one_tree_is_the_single_tree_rule() -> None:
    # MR from the docstring: "one tree of `nodes` sequences is `TreeWeightedMassRouting` itself".
    settings = {"phases": BOTH_PHASES, "threshold": 0.04, "max_size": NUM_EXPERTS}
    for seed in range(4):
        logits, active, weights = trees(seed, count=1)
        batched = run_batch(TreeBatchRouting(**settings, nodes=NODES), logits, active, weights)
        plain, _, _ = run_weighted(TreeWeightedMassRouting(**settings), logits, active, weights)
        assert np.array_equal(batched[active], plain[active])


def test_tokens_off_the_rule_keep_the_models_own_routing() -> None:
    # Spec: "tokens the rule is not active on keep the model's own routing" (inherited): top-k of the logits.
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.5, max_size=NUM_ACTIVE, nodes=NODES)
    logits, active, weights = trees(2)
    indices = run_batch(rule, logits, active, weights)
    for t in range(TOKENS):
        for b in range(active.shape[1]):
            if not active[t, b]:
                own = sorted(range(NUM_EXPERTS), key=lambda e: (-logits[t, b][e], e))[:NUM_ACTIVE]
                assert set(indices[t, b].tolist()) == set(own)


def test_a_batch_that_is_not_whole_trees_is_refused() -> None:
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.05, nodes=NODES)
    logits, active, weights = trees(0)
    with pytest.raises(ValueError, match="whole number of trees"):
        run_batch(rule, logits[:, :-1], active[:, :-1], weights[:-1])


def test_the_rule_survives_a_json_round_trip() -> None:
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.01, max_size=64, nodes=12)
    assert type(rule).from_json(rule.to_json()) == rule


def test_what_a_sequence_without_a_node_holds_reaches_no_set() -> None:
    # Spec: a tree with fewer nodes leaves the rest of its sequences without active tokens, and those are padding.
    # Non-finite logits there (what a padded row may hold) change no set, of its own tree or of another.
    rule = TreeBatchRouting(phases=BOTH_PHASES, threshold=0.03, max_size=NUM_EXPERTS, nodes=NODES)
    logits, active, weights = trees(3)
    empty = 2 * NODES - 1
    active[:, empty] = False
    poisoned = logits.copy()
    poisoned[:, empty] = np.nan
    clean = run_batch(rule, logits, active, weights)
    dirty = run_batch(rule, poisoned, active, weights)
    assert np.array_equal(clean[active], dirty[active])
