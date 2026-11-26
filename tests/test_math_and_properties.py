"""Mathematical, invariance, convergence, and boundary property tests for salbo."""

from __future__ import annotations

import numpy as np
import pytest

from salbo import (
    AutoSearch,
    BatchSelector,
    ChoiceParam,
    CompoundParam,
    ExactSearch,
    ExpectedImprovement,
    FinitePool,
    FloatParam,
    Infeasible,
    IntParam,
    LaplaceFeasibility,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SAEASearch,
    SearchSpace,
    canonical_key,
)
from salbo.acquisition import gaussian_ei


class _StubSurrogate:
    """Deterministic surrogate stub for exact mathematical tests of acquisition functions."""

    def __init__(self, tree_preds: np.ndarray, min_std: float = 1e-6) -> None:
        # tree_preds shape: (T, N, K)
        self._trees = np.asarray(tree_preds, dtype=np.float64)
        self.min_std = float(min_std)

    def predict_trees(self, X: np.ndarray) -> np.ndarray:
        assert X.shape[0] == self._trees.shape[1]
        return self._trees

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        trees = self.predict_trees(X)
        mean = trees.mean(axis=0)
        std = np.maximum(trees.std(axis=0), self.min_std)
        return mean, std


# ---------------------------------------------------------------------------
# 1. Acquisition math: gaussian_ei, ExpectedImprovement, PortfolioEI
# ---------------------------------------------------------------------------


def test_gaussian_ei_matches_monte_carlo() -> None:
    """Closed-form gaussian_ei must match E[max(0, best - xi - Y)] numerically."""
    rng = np.random.default_rng(2026)
    best = np.array([1.0])
    cases = [
        # (mean, std, xi) covering positive, zero, and negative improvement regimes
        (0.7, 0.25, 0.0),
        (1.0, 0.25, 0.0),
        (1.3, 0.25, 0.0),
        (0.8, 0.40, 0.05),
        (1.1, 0.15, 0.02),
    ]
    for mean_val, std_val, xi in cases:
        analytic = float(
            gaussian_ei(np.array([mean_val]), np.array([std_val]), best, xi)[0]
        )
        samples = rng.normal(loc=mean_val, scale=std_val, size=400_000)
        mc = float(np.mean(np.maximum(0.0, best[0] - xi - samples)))
        assert np.isclose(analytic, mc, rtol=2e-2, atol=1e-3), (
            f"EI mismatch for mean={mean_val}, std={std_val}, xi={xi}: "
            f"analytic={analytic}, mc={mc}"
        )


def test_gaussian_ei_zero_std_limit_and_monotonicity() -> None:
    """Verify deterministic limit (std -> 0), non-negativity, and strict monotonicity."""
    best = np.array([2.0, 2.0, 2.0])
    means = np.array([1.5, 2.0, 2.5])
    tiny_std = np.array([1e-12, 1e-12, 1e-12])
    ei_det = gaussian_ei(means, tiny_std, best, xi=0.1)
    expected = np.maximum(0.0, best - 0.1 - means)
    assert np.allclose(ei_det, expected, atol=1e-9)

    # Monotonicity: lower mean -> higher EI; higher std -> higher EI; higher xi -> lower EI.
    grid_mean = np.linspace(1.0, 3.0, 15)
    ei_by_mean = gaussian_ei(grid_mean, np.full_like(grid_mean, 0.3), np.full_like(grid_mean, 2.0), xi=0.01)
    assert np.all(ei_by_mean >= 0.0)
    assert np.all(np.diff(ei_by_mean) < 0.0)

    grid_std = np.linspace(0.05, 1.0, 15)
    ei_by_std = gaussian_ei(np.full_like(grid_std, 2.0), grid_std, np.full_like(grid_std, 2.0), xi=0.0)
    assert np.all(np.diff(ei_by_std) > 0.0)

    grid_xi = np.linspace(0.0, 0.5, 15)
    ei_by_xi = np.array([
        float(gaussian_ei(np.array([1.8]), np.array([0.3]), np.array([2.0]), xi=float(x))[0])
        for x in grid_xi
    ])
    assert np.all(np.diff(ei_by_xi) < 0.0)


def test_portfolio_ei_k1_equivalence_and_cost_scaling() -> None:
    """For K == 1, all PortfolioEI modes must match ExpectedImprovement, and cost_fn scales EI/cost."""
    rng = np.random.default_rng(7)
    trees = rng.normal(loc=0.5, scale=0.2, size=(32, 6, 1))
    stub = _StubSurrogate(trees)
    X = np.zeros((6, 2), dtype=np.float64)
    best_loss = np.array([0.4])
    p_feas = np.array([0.9, 0.5, 0.2, 0.8, 1.0, 0.6])

    base = ExpectedImprovement(xi=0.02).score(stub, X, best_loss, p_feas)
    for mode in ("max", "mean", "min"):
        scores = PortfolioEI(xi=0.02, mode=mode).score(stub, X, best_loss, p_feas)
        assert np.allclose(scores, base, atol=1e-12), f"PortfolioEI(mode={mode}) diverged from EI at K=1"

    costs = np.array([1.0, 2.0, 4.0, 10.0, 0.5, 0.0])
    cfgs = [{"i": i} for i in range(6)]
    scaled = PortfolioEI(
        xi=0.02,
        mode="max",
        cost_fn=lambda c, _ctx: np.array([costs[x["i"]] for x in c]),
    ).score(stub, X, best_loss, p_feas, configs=cfgs)
    assert np.allclose(scaled, base / np.maximum(costs, 1e-12), rtol=1e-12)


def test_portfolio_ei_multicomponent_mode_semantics() -> None:
    """Verify max (specialist), mean (average), and min (worst-case robust) semantics for K=2."""
    # Incumbent per component: best_loss = [0.0, 0.0], best worst-case gap = 0.20.
    # Candidate 0 (specialist): strong gain on comp 0 (-0.5), bad on comp 1 (+0.5)
    # Candidate 1 (balanced):   solid gain on both (-0.15, -0.15) -> best worst-case gap!
    # Candidate 2 (mediocre):   slightly worse than incumbent on both (+0.25, +0.25)
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 0.03, size=(64, 3, 2))
    centers = np.array(
        [
            [-0.50, +0.50],
            [-0.15, -0.15],
            [+0.25, +0.25],
        ]
    )
    trees = centers[None, :, :] + noise
    stub = _StubSurrogate(trees)
    X = np.zeros((3, 1), dtype=np.float64)
    best_loss = np.array([0.0, 0.0])
    p_feas = np.ones(3, dtype=np.float64)

    s_max = PortfolioEI(xi=0.0, mode="max").score(stub, X, best_loss, p_feas)
    s_mean = PortfolioEI(xi=0.0, mode="mean").score(stub, X, best_loss, p_feas)
    s_min = PortfolioEI(xi=0.0, mode="min").score(
        stub, X, best_loss, p_feas, best_scalar=np.array([0.20])
    )

    # Specialist dominates mode="max" (0.5 gain on comp 0 vs 0.15 on balanced).
    assert int(np.argmax(s_max)) == 0
    # Specialist has mean EI ~0.25 vs balanced ~0.15, and both crush mediocre.
    assert s_mean[0] > s_mean[2] and s_mean[1] > s_mean[2]
    # Balanced strictly dominates mode="min" (worst gap -0.15 vs +0.50 for specialist).
    assert int(np.argmax(s_min)) == 1
    assert s_min[1] > s_min[0]


# ---------------------------------------------------------------------------
# 2. Surrogate & Laplace feasibility math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("minimize", [True, False])
@pytest.mark.parametrize("log_transform", [True, False])
def test_surrogate_loss_roundtrip(minimize: bool, log_transform: bool) -> None:
    """to_loss / from_loss must be exact inverses and orient loss toward minimization."""
    sur = RandomForestSurrogate(log_transform=log_transform)
    raw = np.array([0.5, 2.0, 10.0], dtype=np.float64)
    loss = sur.to_loss(raw, minimize=minimize)
    restored = sur.from_loss(loss, minimize=minimize)
    assert np.allclose(restored, raw, rtol=1e-12, atol=1e-12)
    if minimize:
        assert np.all(np.diff(loss) > 0.0)
    else:
        assert np.all(np.diff(loss) < 0.0)


def test_surrogate_log_transform_rejects_nonpositive() -> None:
    sur = RandomForestSurrogate(log_transform=True)
    with pytest.raises(ValueError):
        sur.to_loss(np.array([0.0]), minimize=True)
    with pytest.raises(ValueError):
        sur.to_loss(np.array([-1.5]), minimize=False)


def test_surrogate_per_output_vs_multi_output_shapes() -> None:
    """K <= threshold (per-output RFs) and K > threshold (multi-output RF) must both work cleanly."""
    rng = np.random.default_rng(19)
    X_train = rng.uniform(0.0, 1.0, size=(24, 4))
    X_test = rng.uniform(0.0, 1.0, size=(7, 4))

    for n_outputs, expected_multi in [(1, False), (3, False), (10, True)]:
        Y_train = np.column_stack([X_train[:, 0] + 0.1 * k for k in range(n_outputs)])
        sur = RandomForestSurrogate(n_estimators=16, per_output_threshold=8, min_std=1e-5)
        sur.fit(X_train, Y_train, seed=5)
        assert sur._multi_output is expected_multi

        trees = sur.predict_trees(X_test)
        mean, std = sur.predict(X_test)
        assert trees.shape == (16, 7, n_outputs)
        assert mean.shape == (7, n_outputs)
        assert std.shape == (7, n_outputs)
        assert np.all(std >= 1e-5)
        assert np.all(np.isfinite(mean))


def test_laplace_feasibility_bounds_and_degenerate_classes() -> None:
    """Laplace smoothing stays inactive (1.0) on single-class data and matches (T*p + prior)/(T + 2*prior)."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    prior = 1.5
    n_trees = 16

    # Single-class datasets (all 1s or all 0s) stay inactive (1.0) so EI is never zeroed out.
    for labels in (np.ones(4, dtype=np.int32), np.zeros(4, dtype=np.int32)):
        lf = LaplaceFeasibility(n_estimators=n_trees, prior=prior)
        lf.fit(X, labels, seed=0)
        assert lf._active is False
        assert np.allclose(lf.predict_proba(X), 1.0, atol=1e-12)

    # Mixed separable classes -> exact tree-level Laplace formula and strict (0, 1) bounds.
    X_mix = np.array([[0.0], [0.1], [0.2], [0.3], [5.0], [5.1], [5.2], [5.3]])
    y_mix = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    lf_mix = LaplaceFeasibility(n_estimators=n_trees, prior=prior)
    lf_mix.fit(X_mix, y_mix, seed=0)
    assert lf_mix._active is True

    probe = np.array([[0.15], [5.15]])
    p_mix = lf_mix.predict_proba(probe)
    pos_idx = list(lf_mix._clf.classes_).index(1)
    p_raw = lf_mix._clf.predict_proba(probe)[:, pos_idx]
    expected = (float(n_trees) * p_raw + prior) / (float(n_trees) + 2.0 * prior)
    assert np.allclose(p_mix, expected, atol=1e-12)

    lo = prior / (float(n_trees) + 2.0 * prior)
    hi = (float(n_trees) + prior) / (float(n_trees) + 2.0 * prior)
    assert np.all((p_mix >= lo - 1e-12) & (p_mix <= hi + 1e-12))
    assert p_mix[0] > p_mix[1]


# ---------------------------------------------------------------------------
# 3. Async _pending, Kriging Believer, and noisy multi-modal convergence
# ---------------------------------------------------------------------------


def test_async_fantasy_does_not_alter_feasibility_classifier() -> None:
    """Skipping feasibility refit during fantasy steps must preserve P(feasible) identically."""
    space = SearchSpace([IntParam("x", low=0, high=15), IntParam("y", low=0, high=15)])
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=24),
        feasibility=LaplaceFeasibility(n_estimators=24),
        n_init=4,
        seed=42,
    )
    seeds = [
        ({"x": 1, "y": 1}, 2.0),
        ({"x": 3, "y": 2}, 4.0),
        ({"x": 5, "y": 3}, 6.0),
        ({"x": 2, "y": 5}, 3.0),
        ({"x": 12, "y": 12}, Infeasible("spill")),
        ({"x": 14, "y": 13}, Infeasible("spill")),
    ]
    opt.tell([c for c, _ in seeds], [v for _, v in seeds])
    assert opt._model_ready()

    probe = [{"x": 2, "y": 2}, {"x": 14, "y": 14}, {"x": 7, "y": 7}]
    X_probe = opt.encoder.transform(probe)
    opt._fit_models()
    p_before = opt.feasibility.predict_proba(X_probe).copy()

    # Issue several async ask(1) calls (triggers fantasy refits with refit_feasibility=False).
    _ = opt.ask(1)
    _ = opt.ask(1)
    _ = opt.ask(1)
    p_after = opt.feasibility.predict_proba(X_probe)
    assert np.array_equal(p_before, p_after)


def test_pending_kriging_believer_spreads_across_two_basins() -> None:
    """With basin A pending via Kriging Believer, subsequent async ask(1) must explore distinct points."""
    space = SearchSpace([IntParam("x", low=0, high=20), IntParam("y", low=0, high=20)])
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=32, min_samples_leaf=1),
        batch=BatchSelector(strategy="constant_liar", liar="worst"),
        n_init=8,
        seed=9,
    )
    # Seed observations around two distinct optima: (3, 3) and (17, 17).
    seeds = [
        ({"x": 3, "y": 3}, 0.62),
        ({"x": 3, "y": 4}, 0.64),
        ({"x": 4, "y": 3}, 0.65),
        ({"x": 17, "y": 17}, 0.63),
        ({"x": 17, "y": 16}, 0.66),
        ({"x": 10, "y": 10}, 1.40),
        ({"x": 0, "y": 20}, 1.80),
        ({"x": 20, "y": 0}, 1.85),
    ]
    opt.tell([c for c, _ in seeds], [v for _, v in seeds])

    # Ask 4 points asynchronously without telling any results yet.
    in_flight = [opt.ask(1)[0] for _ in range(4)]
    assert len({canonical_key(c) for c in in_flight}) == 4
    # Proposals should not all collapse onto the same single corner.
    xs = [c["x"] for c in in_flight]
    ys = [c["y"] for c in in_flight]
    assert max(xs) - min(xs) >= 4 or max(ys) - min(ys) >= 4


@pytest.mark.parametrize(
    "mode",
    ["seq_exact", "seq_saea", "batch8_kb", "batch12_thompson", "async_q4"],
)
def test_multimodal_noisy_cliff_convergence(mode: str) -> None:
    """All execution modes must handle a GPU-like 2-basin noisy landscape with a sharp spill cliff."""
    space = SearchSpace(
        [
            IntParam("wm", [1, 2, 4, 8]),
            IntParam("wn", [1, 2, 4, 8]),
            IntParam("tm", [1, 2, 3, 4, 5, 6]),
            IntParam("tn", [1, 2, 3, 4, 5, 6]),
            ChoiceParam("buf", [0, 1]),
        ]
    )
    noise_rng = np.random.default_rng(100)

    def eval_one(cfg: dict) -> float | Infeasible:
        # Sharp register spill cliff on large warp tile areas.
        if cfg["tm"] * cfg["tn"] > 18:
            return Infeasible("register_spill")
        # Two symmetric fast basins: (wm=4, wn=1, tm=2, tn=6, buf=1) and (wm=1, wn=4, tm=6, tn=2, buf=1).
        d1 = (
            abs(np.log2(cfg["wm"]) - 2.0)
            + abs(np.log2(cfg["wn"]) - 0.0)
            + 0.4 * abs(cfg["tm"] - 2)
            + 0.4 * abs(cfg["tn"] - 6)
            + 0.5 * (1 - cfg["buf"])
        )
        d2 = (
            abs(np.log2(cfg["wm"]) - 0.0)
            + abs(np.log2(cfg["wn"]) - 2.0)
            + 0.4 * abs(cfg["tm"] - 6)
            + 0.4 * abs(cfg["tn"] - 2)
            + 0.5 * (1 - cfg["buf"])
        )
        true_ms = 0.060 + 0.018 * min(d1, d2)
        noisy_ms = true_ms * float(1.0 + noise_rng.normal(0.0, 0.02))
        return max(0.01, noisy_ms)

    search = ExactSearch() if mode == "seq_exact" else SAEASearch(pop_size=128, n_gens=2, random_pool=48)
    batch_sel = BatchSelector(strategy="thompson" if mode == "batch12_thompson" else "auto")

    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=32, min_samples_leaf=1, log_transform=True),
        feasibility=LaplaceFeasibility(n_estimators=32, min_samples_leaf=1, prior=1.0),
        acquisition=ExpectedImprovement(xi=0.0),
        search=search,
        batch=batch_sel,
        n_init=12,
        seed=42,
    )

    budget = 64
    if mode in ("seq_exact", "seq_saea"):
        opt.run(lambda b: [eval_one(c) for c in b], budget=budget, batch_size=1)
    elif mode == "batch8_kb":
        opt.run(lambda b: [eval_one(c) for c in b], budget=budget, batch_size=8)
    elif mode == "batch12_thompson":
        opt.run(lambda b: [eval_one(c) for c in b], budget=budget, batch_size=12)
    else:
        # Streaming async with Q=4 in-flight pending configs.
        queue = [opt.ask(1)[0] for _ in range(4)]
        while len(opt.observations) < budget and queue:
            cfg = queue.pop(0)
            opt.tell([cfg], [eval_one(cfg)])
            if len(opt.observations) + len(queue) < budget:
                nxt = opt.ask(1)
                if nxt:
                    queue.append(nxt[0])

    best = opt.best()
    assert best is not None and best.feasible
    assert float(best.raw_score[0]) <= 0.075, f"{mode} only reached {best.raw_score[0]:.4f}ms"

    # Feasibility classifier should distinguish safe tile area from spilling tile area.
    _, _, p_feas = opt.predict(
        [
            {"wm": 4, "wn": 1, "tm": 2, "tn": 6, "buf": 1},
            {"wm": 4, "wn": 1, "tm": 6, "tn": 6, "buf": 1},
        ]
    )
    assert p_feas[0] > p_feas[1]


# ---------------------------------------------------------------------------
# 4. Determinism & boundary cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_saea,batch_size", [(False, 1), (True, 1), (True, 4)])
def test_determinism_with_fixed_seed(use_saea: bool, batch_size: int) -> None:
    """Identical seeds and observations must produce bit-for-bit identical trajectories."""
    space = SearchSpace([IntParam("a", low=0, high=12), IntParam("b", low=0, high=12)])

    def run_once() -> list[tuple]:
        search = SAEASearch(pop_size=48, n_gens=2, random_pool=16) if use_saea else ExactSearch()
        opt = Optimizer(
            space,
            minimize=True,
            surrogate=RandomForestSurrogate(n_estimators=20),
            feasibility=LaplaceFeasibility(n_estimators=20),
            search=search,
            n_init=6,
            seed=123,
        )
        history: list[tuple] = []
        for _ in range(4):
            batch = opt.ask(batch_size)
            history.extend(canonical_key(c) for c in batch)
            opt.tell(batch, [1.0 + (c["a"] - 6) ** 2 + (c["b"] - 4) ** 2 for c in batch])
        return history

    assert run_once() == run_once()


def test_finite_space_exhaustion_and_all_infeasible_warmup() -> None:
    """Small spaces must exhaust cleanly, and 100%-infeasible initial batches must not crash."""
    pool = FinitePool([{"x": i} for i in range(6)])
    opt = Optimizer(
        pool,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=16),
        feasibility=LaplaceFeasibility(n_estimators=16),
        n_init=3,
        seed=5,
    )

    # First 3 evaluations are ALL infeasible.
    b1 = opt.ask(3)
    assert len(b1) == 3
    opt.tell(b1, [Infeasible("oom")] * 3)

    # Next ask must still propose valid unseen configs without crashing.
    b2 = opt.ask(4)
    assert len(b2) == 3  # Only 3 unseen points remain in the 6-point pool.
    assert {canonical_key(c) for c in b1}.isdisjoint({canonical_key(c) for c in b2})
    opt.tell(b2, [1.0 + float(c["x"]) for c in b2])

    # Pool is now exhausted -> ask() returns [].
    assert opt.ask(2) == []
    assert opt.best() is not None


# ---------------------------------------------------------------------------
# 5. Extended edge cases: validation, filters, continuous bounds, contexts, NaN/negatives
# ---------------------------------------------------------------------------


def test_error_paths_and_input_validation() -> None:
    """Invalid arguments and contract violations must fail fast with clear exceptions."""
    space = SearchSpace([IntParam("x", low=1, high=10)])
    opt = Optimizer(space, minimize=True, surrogate=RandomForestSurrogate(n_estimators=10), seed=0)

    assert opt.ask(0) == []
    assert opt.ask(-3) == []

    with pytest.raises(RuntimeError):
        opt.predict([{"x": 5}])

    with pytest.raises(ValueError):
        opt.tell([{"x": 1}, {"x": 2}], [1.0])

    with pytest.raises(ValueError):
        opt.tell([{"x": 1}], [1.0], contexts=[{"M": 1}, {"M": 2}])

    opt.tell([{"x": 1}], [1.0])
    with pytest.raises(ValueError):
        opt.tell([{"x": 2}], [[1.0, 2.0]])

    with pytest.raises(ValueError):
        BatchSelector(strategy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BatchSelector(liar="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PortfolioEI(mode="invalid")  # type: ignore[arg-type]

    cont_space = SearchSpace([FloatParam("lr", 1e-4, 1e-1, log=True)])
    with pytest.raises(ValueError):
        ExactSearch().propose(
            cont_space,
            lambda cfgs: np.zeros(len(cfgs)),
            n_return=1,
            exclude=set(),
            elites=[],
            rng=np.random.default_rng(0),
        )


def test_prefilter_short_circuits_validator() -> None:
    """pre_filter must reject invalid configs before the expensive validator is called."""
    validator_seen: list[dict] = []

    def pre_filter(cfg: dict) -> bool:
        return cfg["a"] <= cfg["b"]

    def validator(cfg: dict) -> bool:
        validator_seen.append(dict(cfg))
        return (cfg["a"] + cfg["b"]) % 2 == 0

    space = SearchSpace(
        [IntParam("a", low=0, high=10), IntParam("b", low=0, high=10)],
        pre_filter=pre_filter,
        validator=validator,
    )
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=16),
        search=SAEASearch(pop_size=48, n_gens=2, random_pool=16),
        n_init=6,
        seed=2,
    )
    init = opt.ask(6)
    opt.tell(init, [1.0 + float(c["a"] + c["b"]) for c in init])
    _ = opt.ask(2)

    assert len(validator_seen) > 0
    assert all(c["a"] <= c["b"] for c in validator_seen)


def test_continuous_log_float_bounds_and_convergence() -> None:
    """Log-scaled FloatParam must stay strictly inside [low, high] and converge under SAEA."""
    low, high = 1e-4, 1e-1
    target_lr = 3e-3
    space = SearchSpace(
        [
            FloatParam("lr", low, high, log=True),
            IntParam("k", low=1, high=8),
        ]
    )
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=24, min_samples_leaf=1),
        search=AutoSearch(pop_size=64, n_gens=2, random_pool=24),
        n_init=10,
        seed=17,
    )

    def eval_batch(batch: list[dict]) -> list[float]:
        out = []
        for c in batch:
            assert low <= c["lr"] <= high
            assert 1 <= c["k"] <= 8
            err = (np.log10(c["lr"]) - np.log10(target_lr)) ** 2 + 0.2 * (c["k"] - 4) ** 2
            out.append(0.1 + float(err))
        return out

    best = opt.run(eval_batch, budget=40, batch_size=2)
    assert best is not None and best.feasible
    assert float(best.raw_score[0]) <= 0.35


def test_encoder_sparse_compound_unseen_choice_and_dynamic_context() -> None:
    """MixedEncoder must handle sparse CompoundParam dicts, unseen choices, and dynamic contexts."""
    space = SearchSpace(
        [
            ChoiceParam("mode", ["a", "b"]),
            CompoundParam(
                "bundle",
                [
                    {"mt0": 64, "flag": True, "tag": "x"},
                    {"mt0": 128, "extra": 3},
                ],
            ),
        ]
    )
    enc = MixedEncoder(space, log_context_keys=["M"])
    X1 = enc.transform(
        [
            {"mode": "a", "bundle": {"mt0": 64, "flag": True, "tag": "x"}},
            {"mode": "unseen_choice", "bundle": {"mt0": 128, "extra": 3}},
        ]
    )
    assert np.all(np.isfinite(X1))
    # Unseen choice encodes as all-zeros on the mode one-hot columns.
    assert np.allclose(X1[1, :2], [0.0, 0.0])

    # Introducing context keys dynamically expands feature dimensionality cleanly.
    enc.ensure_context_keys({"M": 1024, "N": 2048})
    X2 = enc.transform(
        [{"mode": "b", "bundle": {"mt0": 64, "flag": True, "tag": "x"}}],
        [{"M": 1024, "N": 2048}],
    )
    assert X2.shape[1] == X1.shape[1] + 2
    assert len(enc.feature_names) == X2.shape[1]
    assert np.all(np.isfinite(X2))


def test_nonfinite_outcomes_and_negative_scores_without_log() -> None:
    """None/NaN/inf map to Infeasible; zero and negative objectives work with log_transform=False."""
    space = SearchSpace([IntParam("x", low=-5, high=5)])
    for minimize in (True, False):
        opt = Optimizer(
            space,
            minimize=minimize,
            surrogate=RandomForestSurrogate(n_estimators=16, log_transform=False),
            feasibility=LaplaceFeasibility(n_estimators=16),
            n_init=4,
            seed=4,
        )
        opt.tell(
            [{"x": -5}, {"x": -2}, {"x": 0}, {"x": 2}, {"x": 5}],
            [None, float("nan"), -3.5, 0.0, float("inf")],
        )
        assert len(opt.feasible_observations) == 2
        assert len(opt.observations) == 5

        opt.tell([{"x": 1}, {"x": 3}], [-1.0, 4.0])
        nxt = opt.ask(2)
        assert len(nxt) == 2
        best = opt.best()
        assert best is not None and best.raw_score is not None
        expected_best = -3.5 if minimize else 4.0
        assert np.isclose(float(best.raw_score[0]), expected_best)


def test_jsonl_store_blank_lines_and_vector_context_roundtrip(tmp_path) -> None:
    """JsonlStore must ignore blank lines and preserve vector scores, contexts, and reasons."""
    from salbo import JsonlStore

    path = tmp_path / "vec_ctx.jsonl"
    store = JsonlStore(path)
    store.append({"x": 1}, [10.5, 20.5], context={"M": 512}, feasible=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n   \n")
    store.append({"x": 2}, None, context={"M": 512}, feasible=False, reason="vgpr_spill")

    loaded = store.load()
    assert len(loaded) == 2
    assert loaded[0]["score"] == [10.5, 20.5]
    assert loaded[0]["context"] == {"M": 512}
    assert loaded[1]["feasible"] is False
    assert loaded[1]["reason"] == "vgpr_spill"


def test_multi_context_isolation_for_seen_and_pending() -> None:
    """A config seen or pending in context A must still be selectable in context B."""
    pool = FinitePool([{"tile": 64}, {"tile": 128}])
    ctx_a = {"M": 512}
    ctx_b = {"M": 4096}
    opt = Optimizer(
        pool,
        minimize=True,
        encoder=MixedEncoder(pool, context_keys=["M"], log_context_keys=["M"]),
        surrogate=RandomForestSurrogate(n_estimators=12),
        n_init=2,
        seed=0,
    )
    # Exhaust both configs in ctx_a (one told, one left pending).
    a1 = opt.ask(1, context=ctx_a)
    opt.tell(a1, [1.0], contexts=[ctx_a])
    a2 = opt.ask(1, context=ctx_a)
    assert len(a2) == 1
    assert opt.ask(1, context=ctx_a) == []

    # Both configs must still be available in ctx_b.
    b_all = opt.ask(2, context=ctx_b)
    assert len(b_all) == 2
    assert {canonical_key(c) for c in b_all} == {canonical_key({"tile": 64}), canonical_key({"tile": 128})}


def test_tell_clears_pending_and_accepts_unasked_warm_seeds() -> None:
    """Telling clears _pending entries, and telling external unasked seeds prevents re-proposal."""
    pool = FinitePool([{"x": i} for i in range(5)])
    opt = Optimizer(
        pool,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=12),
        n_init=2,
        seed=8,
    )
    # Tell external warm-start seeds that were never returned by ask().
    opt.tell([{"x": 0}, {"x": 1}], [2.0, 1.5])
    assert len(opt._pending) == 0

    asked = opt.ask(2)
    assert len(opt._pending) == 2
    assert all(c["x"] not in (0, 1) for c in asked)

    opt.tell([asked[0]], [1.2])
    assert len(opt._pending) == 1
    assert canonical_key(asked[0]) not in opt._pending
    assert canonical_key(asked[1]) in opt._pending


def test_thompson_batch_avoids_leaf_clone_collapse() -> None:
    """Thompson batching must break RF-leaf ties by feature distance, not pool index order."""
    # ExactSearch returns tied leaf candidates in lexicographic order (d1=0, d2=0, d3=0..7 first).
    # Naive np.argmax tie-breaking therefore pins d1==0 across all 8 tied picks instead of spreading.
    space = SearchSpace(
        [
            IntParam("active", [0, 1]),
            IntParam("d1", [0, 1, 2, 3, 4, 5, 6, 7]),
            IntParam("d2", [0, 1, 2, 3, 4, 5, 6, 7]),
            IntParam("d3", [0, 1, 2, 3, 4, 5, 6, 7]),
        ]
    )
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=24, min_samples_leaf=1),
        batch=BatchSelector(strategy="thompson"),
        search=ExactSearch(),
        n_init=4,
        seed=42,
    )
    # Every active==0 point has identical score 1.0 -> every RF tree gives identical predictions
    # across all 512 points with active==0 (pure tie).
    seeds = [
        ({"active": 0, "d1": 0, "d2": 0, "d3": 0}, 1.0),
        ({"active": 0, "d1": 7, "d2": 7, "d3": 7}, 1.0),
        ({"active": 1, "d1": 0, "d2": 0, "d3": 0}, 10.0),
        ({"active": 1, "d1": 7, "d2": 7, "d3": 7}, 10.0),
    ]
    opt.tell([c for c, _ in seeds], [v for _, v in seeds])

    batch = opt.ask(12)
    assert len(batch) == 12
    # Naive np.argmax pins d1 == 0 and d2 <= 1 for all 12 picks; farthest-point tie-breaking spreads.
    assert len({c["d1"] for c in batch}) >= 4, f"Collapsed on d1: {[c['d1'] for c in batch]}"
    assert len({c["d2"] for c in batch}) >= 4, f"Collapsed on d2: {[c['d2'] for c in batch]}"


def test_thompson_batch_reserves_exploration_outside_single_basin() -> None:
    """Large Thompson batches on SAEA spaces must reserve exploration outside the dominant elite basin."""
    space = SearchSpace(
        [
            ChoiceParam("basin", list(range(12))),
            IntParam("u", list(range(10))),
            IntParam("v", list(range(10))),
            IntParam("w", list(range(10))),
        ]
    )
    opt = Optimizer(
        space,
        minimize=False,
        surrogate=RandomForestSurrogate(n_estimators=32, min_samples_leaf=1),
        batch=BatchSelector(strategy="thompson"),
        search=AutoSearch(exact_threshold=4000, pop_size=128, n_gens=2, random_pool=32),
        n_init=8,
        seed=7,
    )
    # 12 observations strongly favoring basin 0 (so every RF tree ranks basin 0 far above others).
    seeds = [
        ({"basin": 0, "u": u, "v": v, "w": 0}, 200.0 + u)
        for u in (0, 1, 2, 3)
        for v in (0, 1)
    ] + [
        ({"basin": b, "u": 0, "v": 0, "w": 0}, 40.0)
        for b in (1, 2, 3, 4)
    ]
    opt.tell([c for c, _ in seeds], [v for _, v in seeds])

    batch = opt.ask(16)
    assert len(batch) == 16
    non_basin0 = [c for c in batch if c["basin"] != 0]
    assert len(non_basin0) >= 2, f"Expected >=2 exploration slots outside basin 0, got {len(non_basin0)}"


def test_mixed_encoder_unpacks_numeric_sequence_choice_param() -> None:
    """Top-level ChoiceParam of uniform-length numeric sequences must unpack into numeric columns."""
    space = SearchSpace(
        [
            ChoiceParam(
                "shape_vec",
                [
                    [16, 16, 4, 2],
                    [16, 16, 4, 4],
                    [32, 32, 2, 2],
                ],
            ),
            ChoiceParam("mixed_seq", [[1, "a"], [2, "b"]]),
        ]
    )
    enc = MixedEncoder(space)
    X = enc.transform(
        [
            {"shape_vec": [16, 16, 4, 2], "mixed_seq": [1, "a"]},
            {"shape_vec": [32, 32, 2, 2], "mixed_seq": [2, "b"]},
        ]
    )
    # 4 unpacked numeric columns for shape_vec + 2 one-hot columns for mixed_seq = 6 columns.
    assert X.shape == (2, 6)
    assert enc.feature_names[:4] == ["shape_vec[0]", "shape_vec[1]", "shape_vec[2]", "shape_vec[3]"]
    assert np.allclose(X[0, :4], [16.0, 16.0, 4.0, 2.0])
    assert np.allclose(X[1, :4], [32.0, 32.0, 2.0, 2.0])


def test_ask_multi_context_does_not_broadcast_unseen_config_across_contexts() -> None:
    """An untested config must be proposed on at most 1 context per ask_multi_context batch."""
    pool = FinitePool([{"tile": t, "du": d} for t in (32, 64, 128, 256) for d in (16, 32, 64)])
    contexts = [{"M": 512}, {"M": 1024}, {"M": 2048}, {"M": 4096}]
    opt = Optimizer(
        pool,
        minimize=False,
        encoder=MixedEncoder(pool, context_keys=["M"], log_context_keys=["M"]),
        surrogate=RandomForestSurrogate(n_estimators=16),
        n_init=4,
        seed=0,
    )
    # Warm up with 4 feasible observations on tile=32..64 so tile=128..256 are completely unseen.
    init_cfgs = [{"tile": 32, "du": 16}, {"tile": 64, "du": 16}, {"tile": 32, "du": 32}, {"tile": 64, "du": 32}]
    opt.tell(init_cfgs, [50.0, 90.0, 55.0, 95.0], contexts=contexts)
    seen_cfg_keys = {canonical_key(c) for c in init_cfgs}

    pairs = opt.ask_multi_context(contexts, n=10)
    unseen_counts: dict[tuple, int] = {}
    for cfg, _ in pairs:
        ck = canonical_key(cfg)
        if ck not in seen_cfg_keys:
            unseen_counts[ck] = unseen_counts.get(ck, 0) + 1
    assert all(cnt == 1 for cnt in unseen_counts.values()), (
        f"Unseen config was broadcast to multiple contexts in one batch: {unseen_counts}"
    )


