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
    NicheSearch,
    Optimizer,
    SearchSpace,
    canonical_key,
)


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


def test_niche_search_refines_high_dim_space_and_respects_lazy_validation() -> None:
    params = [IntParam(f"x{i}", low=0, high=7) for i in range(10)]
    space = SearchSpace(params, validator=lambda c: c["x0"] != 7)
    search = NicheSearch(pool_size=256)
    rng = np.random.default_rng(42)

    elites = [{f"x{i}": 3 for i in range(10)}]
    ranked = search.propose(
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
    assert best_sum < 24

    dead = SearchSpace([IntParam("a", low=0, high=10), IntParam("b", low=0, high=10)], validator=lambda _: False)
    assert search.propose(dead, lambda cfgs: np.ones(len(cfgs)), n_return=2, exclude=set(), elites=[], rng=rng) == []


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
