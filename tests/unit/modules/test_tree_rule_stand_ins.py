"""Tests for the stand-in lists (`TreeSetRouting.substitutes`) and the expert scales (`TreeMassRouting.expert_scale`).

The routing under stand-in lists is checked against a plain-Python reading of the docstring (lists, sets, loops)
on top of the plain-Python set of `test_tree_weighted_routing`; the set under expert scales against the same greedy
with scaled values, written out here. Relations tie the new fields to the rule without them: scales of one, or one
common scale, change nothing; stand-in lists change the routing but never the set; several trees in one call are
the single-tree rule.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lalamo.modules.mlp import LayerwiseRouting, RoutingIntervention, SoftmaxRouting
from lalamo.modules.routing_interventions import (
    TreeBatchRouting,
    TreeWeightedMassRouting,
    TreeWeightState,
)
from tests.unit.modules.test_scored_cache_routing import BOTH_PHASES, NUM_ACTIVE, NUM_EXPERTS
from tests.unit.modules.test_tree_batch_routing import NODES, TOKENS, trees
from tests.unit.modules.test_tree_mass_routing import chosen_set
from tests.unit.modules.test_tree_set_routing import BATCH, paths
from tests.unit.modules.test_tree_weighted_routing import random_weights, reference_set, run_weighted

SOFTMAX = SoftmaxRouting()


def stand_in_lists(seed: int, length: int = 3) -> tuple[tuple[int, ...], ...]:
    """A random list of `length` distinct other experts for every expert."""
    rng = np.random.default_rng(500 + seed)
    return tuple(
        tuple(int(other) for other in rng.permutation([o for o in range(NUM_EXPERTS) if o != expert])[:length])
        for expert in range(NUM_EXPERTS)
    )


def own_top(scores: np.ndarray) -> list[int]:
    """The routing function's own selection, best first (ties to the lower index)."""
    return sorted(range(NUM_EXPERTS), key=lambda expert: (-float(scores[expert]), expert))[:NUM_ACTIVE]


def reference_routing(
    scores: np.ndarray, chosen: set[int], substitutes: tuple[tuple[int, ...], ...]
) -> tuple[list[int], list[float]]:
    """The docstring's routing of one token under stand-in lists, in plain Python."""
    own = own_top(scores)
    top = max(float(scores[e]) for e in own)
    total = sum(math.exp(float(scores[e]) - top) for e in own)
    weights = [math.exp(float(scores[e]) - top) / total for e in own]
    running = {expert for expert in own if expert in chosen}
    experts = []
    for expert in own:
        if expert in chosen:
            experts.append(expert)
            continue
        listed = [other for other in substitutes[expert] if other in chosen and other not in running]
        free = sorted((e for e in chosen if e not in running), key=lambda e: (-float(scores[e]), e))
        stand_in = listed[0] if listed else free[0]
        running.add(stand_in)
        experts.append(stand_in)
    return experts, weights


@pytest.mark.parametrize("threshold", [0.02, 0.05, 0.2])
def test_stand_ins_follow_the_lists_and_keep_the_own_weights(threshold: float) -> None:
    # Reference: the docstring read in plain Python (own experts inside the set kept; every other slot, in rank
    # order, the first listed expert of the set not yet run, else the best-ranked free expert of the set; the
    # own weights unchanged), on the set of the plain-Python greedy. Weights: float32 softmax, rtol 1e-5.
    for seed in range(5):
        substitutes = stand_in_lists(seed)
        rule = TreeWeightedMassRouting(
            phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS, substitutes=substitutes
        )
        logits, active = paths(seed)
        weights = random_weights(seed)
        indices, mixing, effective = run_weighted(rule, logits, active, weights)
        expected_set = reference_set(rule, logits, active, weights)
        assert chosen_set(effective, active) == expected_set
        for t in range(TOKENS):
            for b in range(BATCH):
                if active[t, b]:
                    experts, own_weights = reference_routing(logits[t, b], expected_set, substitutes)
                    assert indices[t, b].tolist() == experts, (seed, t, b)
                    assert np.allclose(mixing[t, b], own_weights, rtol=1e-5)


def test_the_effective_logits_hold_the_set_and_rank_the_run_experts_first() -> None:
    # Spec (RoutingMap.effective_logits): the finite entries are the set, and the top-k of the effective logits is
    # the set of experts that run.
    substitutes = stand_in_lists(0)
    rule = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS, substitutes=substitutes)
    logits, active = paths(1)
    indices, _, effective = run_weighted(rule, logits, active, random_weights(1))
    _, top = jax.lax.top_k(jnp.asarray(effective), NUM_ACTIVE)
    top = np.asarray(top)
    for t in range(TOKENS):
        for b in range(BATCH):
            if active[t, b]:
                assert set(top[t, b].tolist()) == set(indices[t, b].tolist())
                assert len(set(indices[t, b].tolist())) == NUM_ACTIVE


def test_stand_in_lists_change_the_routing_but_not_the_set() -> None:
    # MR: the lists act after the set is chosen. With and without them the set is the same; with lists the own
    # experts of the set keep their slots and weights.
    plain = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS)
    listed = TreeWeightedMassRouting(
        phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS, substitutes=stand_in_lists(2)
    )
    changed = 0
    for seed in range(4):
        logits, active = paths(seed)
        weights = random_weights(seed)
        plain_indices, _, plain_effective = run_weighted(plain, logits, active, weights)
        listed_indices, _, listed_effective = run_weighted(listed, logits, active, weights)
        assert np.array_equal(np.isfinite(plain_effective)[active], np.isfinite(listed_effective)[active])
        changed += int(np.any(plain_indices[active] != listed_indices[active]))
    assert changed > 0


def test_empty_lists_fall_back_to_the_best_ranked_free_expert() -> None:
    # Spec: with no list the stand-in is the expert of the set the routing function ranks highest among the free
    # ones: the same experts the rule without lists runs (as a set), now in the own slots with the own weights.
    empty = tuple(() for _ in range(NUM_EXPERTS))
    plain = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS)
    listed = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS, substitutes=empty)
    logits, active = paths(3)
    weights = random_weights(3)
    plain_indices, _, _ = run_weighted(plain, logits, active, weights)
    listed_indices, _, _ = run_weighted(listed, logits, active, weights)
    for t in range(TOKENS):
        for b in range(BATCH):
            if active[t, b]:
                assert set(plain_indices[t, b].tolist()) == set(listed_indices[t, b].tolist())


def scaled_reference_set(
    rule: TreeWeightedMassRouting,
    logits: np.ndarray,
    active: np.ndarray,
    weights: np.ndarray,
    scale: np.ndarray,
    power: float = 1.0,
) -> set[int]:
    """The weighted greedy with the value of an expert = softmax weight ** power x scale over the same over the own
    experts."""
    nodes = [(int(np.flatnonzero(active[:, b])[-1]), b) for b in range(active.shape[1]) if active[:, b].any()]

    def values_at(scores: np.ndarray) -> list[float]:
        own = own_top(scores)
        top = max(float(value) for value in scores)
        shares = [math.exp(float(value) - top) for value in scores]
        total_share = sum(shares)
        raw = [(share / total_share) ** power * float(scale[e]) for e, share in enumerate(shares)]
        own_total = sum(raw[e] for e in own)
        return [value / own_total for value in raw]

    values = [values_at(logits[t, b].astype(np.float64)) for t, b in nodes]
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


@pytest.mark.parametrize("threshold", [0.02, 0.05, 0.2])
def test_scaled_values_give_the_greedy_over_weight_times_scale(threshold: float) -> None:
    # Reference: the docstring's greedy with scaled values, in plain Python, float64.
    scale = np.random.default_rng(7).uniform(0.3, 3.0, size=NUM_EXPERTS)
    rule = TreeWeightedMassRouting(
        phases=BOTH_PHASES, threshold=threshold, max_size=NUM_EXPERTS, expert_scale=tuple(float(s) for s in scale)
    )
    differs = 0
    for seed in range(5):
        logits, active = paths(seed)
        weights = random_weights(seed)
        _, _, effective = run_weighted(rule, logits, active, weights)
        expected = scaled_reference_set(rule, logits, active, weights, scale)
        assert chosen_set(effective, active) == expected
        differs += int(expected != reference_set(rule, logits, active, weights))
    assert differs > 0  # the scales do change some sets


@pytest.mark.parametrize("common", [1.0, 3.7])
def test_a_common_scale_changes_nothing(common: float) -> None:
    # MR: the values are normalized by the own experts' total, so one scale for every expert cancels.
    plain = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS)
    scaled = TreeWeightedMassRouting(
        phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS, expert_scale=(common,) * NUM_EXPERTS
    )
    for seed in range(3):
        logits, active = paths(seed)
        weights = random_weights(seed)
        first = run_weighted(plain, logits, active, weights)
        second = run_weighted(scaled, logits, active, weights)
        assert np.array_equal(first[0][active], second[0][active])
        assert np.array_equal(np.isfinite(first[2][active]), np.isfinite(second[2][active]))


def test_several_trees_with_lists_and_scales_are_the_single_tree_rule() -> None:
    # MR from the TreeBatchRouting docstring: every tree gets what the single-tree rule gives it alone.
    settings = {
        "phases": BOTH_PHASES,
        "threshold": 0.04,
        "max_size": NUM_EXPERTS,
        "substitutes": stand_in_lists(4),
        "expert_scale": tuple(float(s) for s in np.random.default_rng(8).uniform(0.5, 2.0, size=NUM_EXPERTS)),
    }
    batch_rule = TreeBatchRouting(**settings, nodes=NODES)  # type: ignore[arg-type]
    single = TreeWeightedMassRouting(**settings)  # type: ignore[arg-type]
    logits, active, weights = trees(5)
    given = TreeWeightState(node_weight=jnp.asarray(weights, dtype=jnp.float32))
    routing, _ = batch_rule.route_block(jnp.asarray(logits), jnp.asarray(active), given, SOFTMAX, NUM_ACTIVE, None)
    indices = np.asarray(routing.active_expert_indices)
    for tree in range(logits.shape[1] // NODES):
        own = slice(tree * NODES, (tree + 1) * NODES)
        alone, _, _ = run_weighted(single, logits[:, own], active[:, own], weights[own])
        assert np.array_equal(indices[:, own][active[:, own]], alone[active[:, own]])


def test_the_new_fields_survive_a_json_round_trip() -> None:
    # Spec: a rule is stored as JSON (LalamoConfig); the lists and scales must come back as they were.
    rule = TreeWeightedMassRouting(
        phases=BOTH_PHASES,
        threshold=0.01,
        max_size=64,
        substitutes=stand_in_lists(6),
        expert_scale=tuple(float(s) for s in np.linspace(0.5, 2.0, NUM_EXPERTS)),
        value_power=2.0,
    )
    second = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.01, own_normalization=True)
    assert RoutingIntervention.from_json(second.to_json()) == second
    table = LayerwiseRouting(phases=(), rules=(rule, None))
    assert RoutingIntervention.from_json(rule.to_json()) == rule
    assert RoutingIntervention.from_json(table.to_json()) == table


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("substitutes", tuple((expert,) for expert in range(NUM_EXPERTS))),
        ("substitutes", tuple((1, 1) if expert == 0 else () for expert in range(NUM_EXPERTS))),
        ("substitutes", tuple((NUM_EXPERTS,) if expert == 0 else () for expert in range(NUM_EXPERTS))),
        ("expert_scale", (0.0,) * NUM_EXPERTS),
    ],
)
def test_invalid_lists_and_scales_are_refused(field: str, value: object) -> None:
    # Spec: a stand-in list holds distinct other experts of the layer; a scale is positive.
    with pytest.raises(ValueError):
        TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.01, **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("threshold", [0.02, 0.05, 0.2])
def test_a_weight_power_gives_the_greedy_over_powered_values(threshold: float) -> None:
    # Reference: the docstring's greedy with value = (softmax weight) ** 2 x scale over the own experts, float64.
    scale = np.random.default_rng(9).uniform(0.3, 3.0, size=NUM_EXPERTS)
    rule = TreeWeightedMassRouting(
        phases=BOTH_PHASES,
        threshold=threshold,
        max_size=NUM_EXPERTS,
        expert_scale=tuple(float(s) for s in scale),
        value_power=2.0,
    )
    differs = 0
    for seed in range(5):
        logits, active = paths(seed)
        weights = random_weights(seed)
        _, _, effective = run_weighted(rule, logits, active, weights)
        expected = scaled_reference_set(rule, logits, active, weights, scale, power=2.0)
        assert chosen_set(effective, active) == expected
        differs += int(expected != scaled_reference_set(rule, logits, active, weights, scale))
    assert differs > 0


def test_a_power_of_one_changes_nothing() -> None:
    # MR (neutral element): value_power 1 is the rule without it.
    plain = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS)
    powered = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.05, max_size=NUM_EXPERTS, value_power=1.0)
    logits, active = paths(0)
    weights = random_weights(0)
    first, second = run_weighted(plain, logits, active, weights), run_weighted(powered, logits, active, weights)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def test_own_normalization_keeps_own_weights_and_weighs_others_over_the_own_selection() -> None:
    # Reference: the docstring in plain Python: the experts run are the rule's (best inside the set); the weight of
    # each is exp(logit) over the sum of exp over the token's own top-k. float32 softmax: rtol 1e-5.
    plain = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS)
    owned = TreeWeightedMassRouting(phases=BOTH_PHASES, threshold=0.1, max_size=NUM_EXPERTS, own_normalization=True)
    below_one = 0
    for seed in range(4):
        logits, active = paths(seed)
        weights = random_weights(seed)
        plain_indices, _, _ = run_weighted(plain, logits, active, weights)
        indices, mixing, _ = run_weighted(owned, logits, active, weights)
        for t in range(TOKENS):
            for b in range(BATCH):
                if not active[t, b]:
                    continue
                assert indices[t, b].tolist() == plain_indices[t, b].tolist()
                scores = logits[t, b].astype(np.float64)
                own = own_top(scores)
                denominator = sum(math.exp(scores[e]) for e in own)
                expected = [math.exp(scores[e]) / denominator for e in indices[t, b]]
                assert np.allclose(mixing[t, b], expected, rtol=1e-5)
                below_one += int(sum(expected) < 1.0 - 1e-6)
    assert below_one > 0  # some tokens run experts they did not select


def test_stand_ins_and_own_normalization_are_not_combined() -> None:
    # Spec: the two weightings exclude each other.
    with pytest.raises(ValueError):
        TreeWeightedMassRouting(
            phases=BOTH_PHASES, threshold=0.01, substitutes=stand_in_lists(0), own_normalization=True
        )
