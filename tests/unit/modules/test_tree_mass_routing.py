"""Tests for `TreeMassRouting`: the tree rule that values an expert by its share of a node's softmax mixture.

The set is checked against a plain-Python greedy written from the docstring (sets, loops, float64). The value
of an expert there is computed from the definition, exp of the scores normalised over the node's own experts,
with no softmax of the library. What the rule shares with `TreeSetRouting` (which tokens are nodes, the routing
of the active tokens inside the set) is covered by that rule's tests and only spot-checked here.
"""

import math
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import RoutingFunction, RoutingIntervention, SoftmaxRouting
from lalamo.modules.routing_interventions import (
    BlockObjective,
    BlockSetRouting,
    BlockState,
    TreeMassRouting,
    TreeSetRouting,
)
from tests.unit.modules.test_block_set_routing import own_routing
from tests.unit.modules.test_scored_cache_routing import (
    BOTH_PHASES,
    NUM_ACTIVE,
    NUM_EXPERTS,
    ROUTING_FUNCTIONS,
    _logits,
)
from tests.unit.modules.test_tree_set_routing import BATCH, TOKENS, paths, run

SOFTMAX = SoftmaxRouting()


def mixture_shares(scores: np.ndarray) -> list[float]:
    """The value of every expert at one node, from the definition: exp(score) over the sum of exp over the
    node's own experts, the NUM_ACTIVE with the highest scores (ties to the lower index)."""
    own = sorted(range(len(scores)), key=lambda expert: (-scores[expert], expert))[:NUM_ACTIVE]
    top = max(float(value) for value in scores)
    own_total = sum(math.exp(float(scores[expert]) - top) for expert in own)
    return [math.exp(float(value) - top) / own_total for value in scores]


def reference_set(rule: TreeMassRouting, logits: np.ndarray, active: np.ndarray) -> set[int]:
    """The greedy of the docstring over the last active token of every sequence, in plain Python."""
    nodes = [(int(np.flatnonzero(active[:, b])[-1]), b) for b in range(active.shape[1]) if active[:, b].any()]
    values = [mixture_shares(logits[t, b].astype(np.float64)) for t, b in nodes]
    forced: set[int] = set()
    for t, b in nodes:
        forced.update(sorted(range(NUM_EXPERTS), key=lambda e: (-logits[t, b][e], e))[: rule.forced_top])
    chosen: set[int] = set()

    def total(candidate: set[int]) -> float:
        return sum(sum(sorted((row[e] for e in candidate), reverse=True)[:NUM_ACTIVE]) for row in values)

    while len(chosen) < min(rule.max_size, NUM_EXPERTS):
        gains = {e: total(chosen | {e}) - total(chosen) for e in range(NUM_EXPERTS) if e not in chosen}
        floor_left = forced - chosen
        pool = floor_left or set(gains)
        best = min(pool, key=lambda e: (-gains[e], e))
        if not floor_left and len(chosen) >= NUM_ACTIVE and max(gains.values()) < rule.threshold:
            break
        chosen.add(best)
    return chosen


def chosen_set(effective: np.ndarray, active: np.ndarray) -> set[int]:
    """The set of a call, read off the effective logits of any active token."""
    t, b = (int(index[0]) for index in np.nonzero(active))
    return set(np.flatnonzero(np.isfinite(effective[t, b])).tolist())


@pytest.mark.parametrize(("threshold", "forced_top"), [(0.01, 0), (0.05, 0), (0.2, 0), (0.2, 2), (0.6, 1)])
def test_the_set_is_the_greedy_over_the_nodes_by_their_mixture_shares(threshold: float, forced_top: int) -> None:
    # Reference: the docstring's greedy with values from the definition of a softmax mixture, float64.
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS, forced_top=forced_top)
    for seed in range(4):
        logits, active = paths(seed)
        indices, _, effective = run(rule, SOFTMAX, logits, active)
        expected = reference_set(rule, logits, active)
        assert chosen_set(effective, active) == expected
        for t in range(TOKENS):
            for b in range(BATCH):
                if active[t, b]:
                    # Spec: every active token is routed to its best experts inside the set.
                    best = sorted(expected, key=lambda e: (-logits[t, b][e], e))[:NUM_ACTIVE]
                    assert set(indices[t, b].tolist()) == set(best)


def test_a_threshold_nothing_falls_below_keeps_every_expert_a_node_selects() -> None:
    # Spec: the set stops growing when the best gain falls below the threshold. Every own expert of a node adds
    # its mixing weight, which is positive, so at threshold 0 no own expert of any node is left out and the
    # nodes are routed as the model routes them.
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=0.0, max_size=NUM_EXPERTS)
    logits, active = paths(1)
    indices, weights, _ = run(rule, SOFTMAX, logits, active)
    for b in range(BATCH):
        if not active[:, b].any():
            continue
        node = int(np.flatnonzero(active[:, b])[-1])
        own = sorted(range(NUM_EXPERTS), key=lambda e: (-logits[node, b][e], e))[:NUM_ACTIVE]
        assert set(indices[node, b].tolist()) == set(own)
        assert float(weights[node, b].sum()) == pytest.approx(1.0, abs=1e-5)


def test_an_expert_with_a_negligible_share_is_left_out_while_the_score_rule_takes_it() -> None:
    # The case the rule exists for. One node; its own experts have scores 10, 9.9, ..., and the last of them
    # 3.0: a mixing weight of e^-7 against the first, about 0.0004 of the mixture, but 0.35 of the first one's
    # score above the lowest. At threshold 0.01 the mixture rule leaves it out; the score rule keeps it.
    scores = np.full((1, 1, NUM_EXPERTS), -1.0, dtype=np.float32)
    scores[0, 0, :NUM_ACTIVE] = [10.0 - 0.1 * rank for rank in range(NUM_ACTIVE - 1)] + [3.0]
    scores[0, 0, NUM_ACTIVE] = 2.9  # the expert a restricted node falls back to
    active = np.ones((1, 1), dtype=bool)

    by_mass = chosen_set(
        run(TreeMassRouting(phases=BOTH_PHASES, threshold=0.01, max_size=NUM_ACTIVE), SOFTMAX, scores, active)[2],
        active,
    )
    by_score = chosen_set(
        run(TreeSetRouting(phases=BOTH_PHASES, threshold=0.01, max_size=NUM_EXPERTS), SOFTMAX, scores, active)[2],
        active,
    )

    # One token needs NUM_ACTIVE experts whatever their gain, so the set holds that many; the last own expert
    # enters only as the best of what is left, at a gain below the threshold, and nothing follows it.
    assert by_mass == set(range(NUM_ACTIVE))
    assert set(range(NUM_ACTIVE)) <= by_score


def test_a_shared_low_weight_expert_is_dropped_before_a_private_high_weight_one() -> None:
    # Two nodes. Expert 0 is the top of node A only (weight about 0.5 of A's mixture); expert 1 is the last own
    # expert of both nodes (weight about 0.001 of each). A threshold between twice 0.001 and 0.5 keeps the
    # first and drops the second, although the second serves two nodes.
    logits = np.full((1, 2, NUM_EXPERTS), -20.0, dtype=np.float32)
    private = {0: [0, 2, 3, 4, 5, 6, 7], 1: [8, 9, 10, 11, 12, 13, 14]}
    for b, experts in private.items():
        logits[0, b, experts[0]] = 6.0
        logits[0, b, experts[1:]] = 4.0
        logits[0, b, 1] = -1.0
        logits[0, b, 15] = -1.5
    active = np.ones((1, 2), dtype=bool)

    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS)
    chosen = chosen_set(run(rule, SOFTMAX, logits, active)[2], active)

    assert 0 in chosen and 8 in chosen
    assert 1 not in chosen and 15 not in chosen


def test_adding_a_constant_to_the_scores_of_a_token_changes_nothing() -> None:
    # MR: a softmax mixture does not change when a constant is added to all the scores of a token, so neither
    # do the values nor the set.
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS)
    logits, active = paths(2)
    shift = np.random.default_rng(0).normal(scale=3.0, size=(TOKENS, BATCH, 1)).astype(np.float32)

    plain = run(rule, SOFTMAX, logits, active)
    shifted = run(rule, SOFTMAX, logits + shift, active)

    assert chosen_set(plain[2], active) == chosen_set(shifted[2], active)
    np.testing.assert_array_equal(np.sort(plain[0], axis=-1), np.sort(shifted[0], axis=-1))


def test_a_higher_threshold_never_takes_more_experts() -> None:
    # MR: the greedy adds experts in the same order whatever the threshold and only stops earlier at a higher
    # one, so the sets are nested.
    logits, active = paths(3)
    sets = [
        chosen_set(
            run(
                TreeMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS), SOFTMAX, logits, active
            )[2],
            active,
        )
        for threshold in (0.0, 0.02, 0.1, 0.4)
    ]
    for larger, smaller in pairwise(sets):
        assert smaller <= larger


@pytest.mark.parametrize("routing_function", ROUTING_FUNCTIONS)
def test_a_floor_of_every_expert_a_node_selects_is_the_model_routing_at_the_nodes(
    routing_function: RoutingFunction,
) -> None:
    # Neutral element, under every routing function: forcing all the experts each node selects leaves nothing
    # to take away, whatever the threshold asks for.
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=1e6, max_size=NUM_EXPERTS, forced_top=NUM_ACTIVE)
    logits, active = paths(4)
    indices, weights, _ = run(rule, routing_function, logits, active)
    for b in range(BATCH):
        if not active[:, b].any():
            continue
        node = int(np.flatnonzero(active[:, b])[-1])
        own_indices, own_weights, _ = own_routing(routing_function, logits[node : node + 1, b])
        assert set(indices[node, b].tolist()) == set(own_indices[0].tolist())
        np.testing.assert_allclose(np.sort(weights[node, b]), np.sort(own_weights[0]), rtol=1e-6)


def test_the_rule_round_trips_through_json_under_its_own_name() -> None:
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=0.03, max_size=64, forced_top=1)
    spec = rule.to_json()
    assert isinstance(spec, dict) and spec["type"] == "TreeMassRouting"
    assert RoutingIntervention.from_json(spec) == rule
    assert rule.routes_blocks
    assert _logits((1, NUM_EXPERTS), 0).shape == (1, NUM_EXPERTS)


@pytest.mark.parametrize(("threshold", "forced_top"), [(0.02, 0), (0.1, 0), (0.1, 2), (0.4, 1)])
def test_single_token_paths_are_one_block_of_the_block_rule_under_its_share_objective(
    threshold: float, forced_top: int
) -> None:
    # Differential: with one active token per sequence the nodes of the tree are exactly the tokens, and the
    # block rule with the SHARE objective over the same tokens laid out as one sequence and one block must
    # choose the same routing. The tree rule is checked against a plain-Python greedy above.
    rule = TreeMassRouting(phases=BOTH_PHASES, threshold=threshold, max_size=20, forced_top=forced_top)
    block = BlockSetRouting(
        phases=BOTH_PHASES,
        window=BATCH,
        threshold=threshold,
        objective=BlockObjective.SHARE,
        max_size=20,
        forced_top=forced_top,
    )
    logits = _logits((1, BATCH, NUM_EXPERTS), 11)
    indices, weights, effective = run(rule, SOFTMAX, logits, np.ones((1, BATCH), dtype=bool))
    routing, _ = block.route_block(
        jnp.asarray(logits.reshape(BATCH, 1, NUM_EXPERTS)),
        jnp.ones((BATCH, 1), dtype=bool),
        BlockState(active_tokens=jnp.zeros((1,), dtype=jnp.int32)),
        SOFTMAX,
        NUM_ACTIVE,
        None,
    )
    np.testing.assert_array_equal(indices[0], np.asarray(routing.active_expert_indices)[:, 0])
    np.testing.assert_array_equal(weights[0], np.asarray(routing.active_expert_weights)[:, 0])
    np.testing.assert_array_equal(effective[0], np.asarray(routing.effective_logits)[:, 0])


def test_the_share_objective_of_the_block_rule_cuts_a_sequence_into_blocks_of_its_own() -> None:
    # Spec of the block rule, which the objective does not change: the active tokens of a sequence are cut into
    # consecutive blocks of `window` tokens, and every block gets its own set. Two blocks of three tokens are
    # each routed as a tree whose nodes are those three tokens.
    window = 3
    block = BlockSetRouting(
        phases=BOTH_PHASES, window=window, threshold=0.08, objective=BlockObjective.SHARE, max_size=NUM_EXPERTS
    )
    tree = TreeMassRouting(phases=BOTH_PHASES, threshold=0.08, max_size=NUM_EXPERTS)
    logits = _logits((2 * window, 1, NUM_EXPERTS), 5)
    routing, state = block.route_block(
        jnp.asarray(logits),
        jnp.ones((2 * window, 1), dtype=bool),
        BlockState(active_tokens=jnp.zeros((1,), dtype=jnp.int32)),
        SOFTMAX,
        NUM_ACTIVE,
        None,
    )
    assert int(np.asarray(state.active_tokens)[0]) == 2 * window
    for start in (0, window):
        nodes = logits[start : start + window, 0][None]  # one token per sequence: [1, window, experts]
        indices, _, _ = run(tree, SOFTMAX, nodes, np.ones((1, window), dtype=bool))
        np.testing.assert_array_equal(
            np.sort(np.asarray(routing.active_expert_indices)[start : start + window, 0], axis=-1),
            np.sort(indices[0], axis=-1),
        )
