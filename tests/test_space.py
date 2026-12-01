"""Module contract and failure-mode tests for `salbo.space`."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from salbo import (
    ChoiceParam,
    CompoundParam,
    FinitePool,
    FloatParam,
    IntParam,
    SearchSpace,
    canonical_key,
)


def test_parameter_validation_rejects_invalid_definitions() -> None:
    with pytest.raises(ValueError):
        IntParam("x", low=10, high=5)
    with pytest.raises(ValueError):
        IntParam("x", low=1, high=5, step=0)
    with pytest.raises(ValueError):
        FloatParam("y", low=1.0, high=0.5)
    with pytest.raises(ValueError):
        FloatParam("y", low=-1.0, high=2.0, log=True)
    with pytest.raises(ValueError):
        ChoiceParam("c", choices=[])
    with pytest.raises(ValueError):
        CompoundParam("m", bundles=[])


def test_sample_stratified_zero_discrepancy_across_discrete_and_continuous_axes() -> None:
    space = SearchSpace(
        [
            ChoiceParam("tile", [16, 32, 64, 128]),
            IntParam("stages", low=1, high=4),
            FloatParam("alpha", low=0.0, high=4.0),
            CompoundParam(
                "mi",
                [{"m": 16, "n": 16}, {"m": 32, "n": 16}, {"m": 16, "n": 32}, {"m": 32, "n": 32}],
            ),
        ]
    )
    rng = np.random.default_rng(7)
    samples = space.sample_stratified(16, rng)
    assert len(samples) == 16

    # Exact zero discrepancy on every 4-level discrete axis (each level appears 4 times).
    assert set(Counter(s["tile"] for s in samples).values()) == {4}
    assert set(Counter(s["stages"] for s in samples).values()) == {4}
    assert set(Counter((s["mi"]["m"], s["mi"]["n"]) for s in samples).values()) == {4}

    # Latin-hypercube invariant on continuous axis: 1 sample per 1/16 bin.
    bins = sorted(int(np.floor(s["alpha"] / 4.0 * 16.0)) for s in samples)
    assert bins == list(range(16))


def test_finite_pool_membership_guard_and_exhaustion() -> None:
    pool_cfgs = [{"a": a, "b": b} for a in (1, 2, 4) for b in (8, 16)]
    space = FinitePool(pool_cfgs)

    assert len(space.enumerate() or []) == 6
    assert space.is_valid({"a": 2, "b": 16})
    assert not space.is_valid({"a": 2, "b": 32})
    assert not space.is_valid({"a": 3, "b": 8})

    rng = np.random.default_rng(11)
    first = space.sample_stratified(4, rng)
    assert len(first) == 4
    excluded = {canonical_key(c) for c in first}
    rest = space.sample_stratified(10, rng, exclude=excluded)
    assert len(rest) == 2
    assert excluded.isdisjoint({canonical_key(c) for c in rest})
    # Exhausted pool returns empty rather than looping forever.
    assert space.sample(4, rng, exclude=excluded | {canonical_key(c) for c in rest}) == []


def test_validator_rejections_and_exceptions_are_handled_safely() -> None:
    def flaky_validator(cfg: dict) -> bool:
        if cfg["a"] == 3:
            raise RuntimeError("simulated validator crash")
        return cfg["a"] + cfg["b"] <= 4

    space = SearchSpace(
        [IntParam("a", low=0, high=4), IntParam("b", low=0, high=4)],
        validator=flaky_validator,
    )
    assert not space.is_valid({"a": 3, "b": 0})
    assert not space.is_valid({"a": 4, "b": 1})
    assert space.is_valid({"a": 2, "b": 2})

    rng = np.random.default_rng(3)
    picked = space.sample(12, rng, validate=True)
    assert picked and all(c["a"] != 3 and c["a"] + c["b"] <= 4 for c in picked)

    # Impossible constraint space must terminate cleanly with an empty list.
    impossible = SearchSpace([IntParam("a", low=0, high=2)], validator=lambda _: False)
    assert impossible.sample(5, rng, validate=True) == []
    assert impossible.sample_stratified(5, rng, validate=True) == []


def test_mutation_crossover_and_local_neighbors_preserve_domain_invariants() -> None:
    space = SearchSpace(
        [
            IntParam("k", low=1, high=8),
            FloatParam("lr", low=1e-3, high=1.0, log=True),
            ChoiceParam("sched", ["a", "b", "c"]),
            CompoundParam(
                "wg",
                [{"wm": 8, "wn": 8}, {"wm": 16, "wn": 8}, {"wm": 8, "wn": 16}],
            ),
        ]
    )
    rng = np.random.default_rng(19)
    p1, p2 = space.sample(2, rng)
    for _ in range(30):
        child = space.crossover(p1, p2, rng)
        mut = space.mutate(child, rng, mut_rate=0.5)
        assert 1 <= mut["k"] <= 8
        assert 1e-3 <= mut["lr"] <= 1.0
        assert mut["sched"] in ("a", "b", "c")
        assert mut["wg"] in ({"wm": 8, "wn": 8}, {"wm": 16, "wn": 8}, {"wm": 8, "wn": 16})

    nbs = space.local_neighbors(p1, rng)
    assert len(nbs) >= 5
    for nb in nbs:
        diffs = sum(1 for k in p1 if canonical_key({k: nb[k]}) != canonical_key({k: p1[k]}))
        assert diffs == 1

    # Numeric-vector ChoiceParam should step along immediate 1-coordinate neighbors (>= 50% of mutations).
    grid = [[m, n] for m in range(1, 7) for n in range(1, 7)]
    vec_param = ChoiceParam("tile_vec", grid)
    cur = [3, 3]
    expected_nbs = {(2, 3), (4, 3), (3, 2), (3, 4)}
    assert {tuple(v) for v in (vec_param.neighbor_values(cur) or [])} == expected_nbs
    local_hits = sum(1 for _ in range(200) if tuple(vec_param.mutate(cur, rng)) in expected_nbs)
    assert local_hits >= 95 and local_hits < 200


def test_high_dim_sparse_default_anchored_sampling_and_weighted_mutation() -> None:
    """In >15-knob spaces with defaults, sparse sampling preserves feasibility and covers all knobs."""
    params = [ChoiceParam(f"k{i}", [0, 1, 2]) for i in range(24)]
    defaults = {f"k{i}": 0 for i in range(24)}
    # Simulate realistic pairwise incompatibility: flipping >6 knobs simultaneously almost always fails.
    space = SearchSpace(
        params,
        validator=lambda cfg: sum(1 for v in cfg.values() if v != 0) <= 5,
        defaults=defaults,
    )
    rng = np.random.default_rng(17)
    samples = space.sample_stratified(16, rng, validate=True)
    assert len(samples) == 16
    # Every sample must be valid (sparse perturbation around defaults) and collectively cover 100% of knobs.
    touched = {k for cfg in samples for k, v in cfg.items() if v != 0}
    assert len(touched) == 24

    # Even on 52-knob spaces with n_init=16, covering sparse warmup leaves 0/52 knobs constant.
    params52 = [ChoiceParam("tile", list(range(32)))] + [
        ChoiceParam(f"p{i}", [0, 1, 2]) for i in range(51)
    ]
    space52 = SearchSpace(params52, defaults={f"p{i}": 0 for i in range(51)})
    s52 = space52.sample_stratified(16, np.random.default_rng(42), validate=True)
    assert len(s52) == 16
    varied52 = {p.name for p in params52 if len({c[p.name] for c in s52}) >= 2}
    assert len(varied52) == 52

    # Importance-weighted mutation should strongly favor high-weight knobs while keeping a floor.
    weights = {f"k{i}": (10.0 if i == 0 else 0.1) for i in range(24)}
    flips_k0 = sum(1 for _ in range(200) if space.mutate(defaults, rng, 0.15, param_weights=weights)["k0"] != 0)
    flips_k1 = sum(1 for _ in range(200) if space.mutate(defaults, rng, 0.15, param_weights=weights)["k1"] != 0)
    assert flips_k0 > 3 * max(1, flips_k1)
