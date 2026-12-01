"""Module contract and failure-mode tests for `salbo.search` and `salbo.batch`."""

from __future__ import annotations

from collections import Counter

import numpy as np

from salbo import (
    BatchSelector,
    ChoiceParam,
    ExactSearch,
    FinitePool,
    Infeasible,
    IntParam,
    Optimizer,
    SAEASearch,
    SearchSpace,
    canonical_key,
)
from salbo.search import active_subspace_log_ratio, sample_sparse_mtpe


def test_exact_search_argmax_uniform_tie_breaking_and_exhaustion() -> None:
    space = SearchSpace([IntParam("x", low=0, high=5)])
    search = ExactSearch()
    rng = np.random.default_rng(7)

    ranked = search.propose(
        space,
        score_fn=lambda cfgs: np.array([float(c["x"]) for c in cfgs]),
        n_return=2,
        exclude={canonical_key({"x": 5})},
        elites=[],
        rng=rng,
    )
    assert [c["x"] for c, _ in ranked] == [4, 3]

    # Constant RF leaf scores must break ties uniformly rather than deterministically picking index 0.
    counts: Counter[int] = Counter()
    for seed in range(180):
        pick = search.propose(
            space,
            score_fn=lambda cfgs: np.ones(len(cfgs)),
            n_return=1,
            exclude=set(),
            elites=[],
            rng=np.random.default_rng(seed),
        )
        counts[pick[0][0]["x"]] += 1
    assert len(counts) == 6
    assert min(counts.values()) >= 12 and max(counts.values()) <= 50

    all_keys = {canonical_key({"x": i}) for i in range(6)}
    assert search.propose(space, lambda cfgs: np.ones(len(cfgs)), n_return=3, exclude=all_keys, elites=[], rng=rng) == []


def test_saea_search_refines_high_dim_space_and_respects_lazy_validation() -> None:
    params = [IntParam(f"x{i}", low=0, high=7) for i in range(10)]
    space = SearchSpace(params, validator=lambda c: c["x0"] != 7)
    saea = SAEASearch(pop_size=128, n_gens=6, mut_rate=0.2, random_pool=64)
    rng = np.random.default_rng(42)

    elites = [{f"x{i}": 3 for i in range(10)}]
    ranked = saea.propose(
        space,
        score_fn=lambda cfgs: np.array([-sum(c.values()) for c in cfgs], dtype=np.float64),
        n_return=5,
        exclude={canonical_key(elites[0])},
        elites=elites,
        rng=rng,
    )
    assert len(ranked) == 5
    assert all(c["x0"] != 7 for c, _ in ranked)
    best_sum = min(sum(c.values()) for c, _ in ranked)
    assert best_sum < 18

    dead = SearchSpace([IntParam("a", low=0, high=10), IntParam("b", low=0, high=10)], validator=lambda _: False)
    assert saea.propose(dead, lambda cfgs: np.ones(len(cfgs)), n_return=2, exclude=set(), elites=[], rng=rng) == []


def test_batch_thompson_and_async_pending_enforce_diversity_without_fantasies() -> None:
    pool = [{"a": a, "b": b, "c": c} for a in range(6) for b in range(6) for c in range(4)]
    space = FinitePool(pool)

    for strategy in ("thompson", "auto"):
        opt = Optimizer(
            space,
            minimize=True,
            batch=BatchSelector(strategy=strategy, explore_frac=0.25),
            n_init=8,
            seed=9,
        )
        init_cfgs = [{"a": a, "b": b, "c": 0} for a in range(4) for b in range(2)]
        init_cfgs += [{"a": 4, "b": 0, "c": 0}, {"a": 5, "b": 0, "c": 0}]
        init_out = [5.0] * 8 + [Infeasible("spill"), Infeasible("spill")]
        opt.tell(init_cfgs, init_out)

        batch = opt.ask(8)
        assert len(batch) == 8
        keys = [canonical_key(c) for c in batch]
        assert len(set(keys)) == 8
        assert set(keys).isdisjoint({canonical_key(c) for c in init_cfgs})
        # Exploration slice should include diversity across multiple `a` values.
        assert len({c["a"] for c in batch}) >= 3

        # Async 1-in, 1-out call while pending items are in flight must avoid pending duplicates
        # and must not refit the surrogate with hallucinated fantasy labels.
        fit_before = opt._fit_step
        async_next = opt.ask(1)
        assert len(async_next) == 1
        assert canonical_key(async_next[0]) not in set(keys)
        assert opt._fit_step == fit_before


def test_sparse_mtpe_active_subspace_ratio_and_co_split_coupling() -> None:
    """Active-subspace l(x)/g(x) preserves bimodal basins under 38 noise knobs & co-mutates coupled pairs."""
    params = [ChoiceParam("a", [0, 1, 2, 3]), ChoiceParam("b", [0, 1, 2, 3])] + [
        ChoiceParam(f"n{i}", [0, 1, 2]) for i in range(38)
    ]
    space = SearchSpace(params, defaults={f"n{i}": 0 for i in range(38)})
    rng = np.random.default_rng(42)

    # Bimodal good set: (a=0, b=0) and (a=3, b=3); bad set: middle values (1, 2).
    good = []
    for i in range(24):
        cfg = {f"n{j}": int(rng.integers(3)) for j in range(38)}
        cfg["a"], cfg["b"] = (0, 0) if i % 2 == 0 else (3, 3)
        good.append(cfg)
    bad = []
    for _ in range(48):
        cfg = {f"n{j}": int(rng.integers(3)) for j in range(38)}
        cfg["a"], cfg["b"] = int(rng.choice([1, 2])), int(rng.choice([1, 2]))
        bad.append(cfg)

    weights = {"a": 10.0, "b": 10.0, **{f"n{j}": 0.05 for j in range(38)}}
    test_cands = [
        {"a": 0, "b": 0, **{f"n{j}": 1 for j in range(38)}},  # mode 1
        {"a": 3, "b": 3, **{f"n{j}": 2 for j in range(38)}},  # mode 2
        {"a": 1, "b": 2, **{f"n{j}": 0 for j in range(38)}},  # bad basin
    ]
    ratios = active_subspace_log_ratio(test_cands, space, good, bad, param_weights=weights, max_active_dims=4)
    assert ratios[0] > ratios[2] + 1.0 and ratios[1] > ratios[2] + 1.0

    # Co-split matrix coupling (0, 1) must significantly elevate simultaneous (a, b) perturbations.
    co = np.zeros((40, 40), dtype=np.float64)
    co[0, 1] = co[1, 0] = 100.0
    base_good = [{"a": 0, "b": 0, **{f"n{j}": 0 for j in range(38)}}]
    cands_coupled = sample_sparse_mtpe(
        space, base_good, n_raw=200, n_keep=200, param_weights=weights, co_split=co, rng=rng
    )
    both_moved = sum(1 for c in cands_coupled if c["a"] != 0 and c["b"] != 0)
    assert both_moved >= 40, f"Co-split failed to co-mutate coupled pair (a, b): {both_moved}/200"
