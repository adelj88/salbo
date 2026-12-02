"""Mathematical invariants and real-failure-mode tests for NicheArchive and correlated SCBO Thompson."""

from __future__ import annotations

import numpy as np

from salbo import (
    BatchSelector,
    ChoiceParam,
    Infeasible,
    IntParam,
    LaplaceFeasibility,
    MixedEncoder,
    NicheArchive,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    discover_niche_axes,
    select_scbo_thompson_index,
)
from salbo.surrogate import Observation


def test_scbo_thompson_selects_cliff_edge_optimum_over_safe_dud() -> None:
    """SCBO Constrained Thompson Sampling selects a 5.0ms boundary optimum (p=0.50) over a 7.5ms safe dud (p=0.99)."""
    rng = np.random.default_rng(19)
    gains = np.array([np.log(6.2 / 5.0), np.log(6.2 / 7.5), -np.log(100.0)], dtype=np.float64)
    p_feas = np.array([0.50, 0.99, 0.99], dtype=np.float64)
    costs = np.ones(3, dtype=np.float64)
    avail = np.ones(3, dtype=bool)
    min_dist = np.zeros(3, dtype=np.float64)

    picks = [select_scbo_thompson_index(gains, p_feas, costs, avail, min_dist, rng) for _ in range(2000)]
    rate_opt = sum(1 for i in picks if i == 0) / 2000.0
    assert 0.45 <= rate_opt <= 0.55, f"Expected ~50% cliff-edge selection rate, got {rate_opt:.3f}"
    assert sum(1 for i in picks if i == 2) < 25

    # Fallback when all candidates have p_feas near 0 picks highest p_feas.
    p_fb = np.array([0.0, 1e-6, 0.0], dtype=np.float64)
    assert select_scbo_thompson_index(gains, p_fb, costs, avail, min_dist, np.random.default_rng(1)) == 1


def test_regression_surrogate_is_strictly_invariant_to_infeasible_flooding() -> None:
    """Exact Gardner/Gelbart separation: adding 300 infeasible spills changes RF_reg predictions by 0.0."""
    space = SearchSpace([IntParam("a", [1, 2, 4, 8]), IntParam("b", [1, 2, 4, 8])])
    rng = np.random.default_rng(11)

    opt_clean = Optimizer(space, minimize=True, n_init=8, seed=3)
    opt_flood = Optimizer(space, minimize=True, n_init=8, seed=3)

    feas_cfgs = [{"a": a, "b": b} for a in (1, 2, 4) for b in (1, 2, 4)]
    scores = [float(a + 2 * b) for a in (1, 2, 4) for b in (1, 2, 4)]
    opt_clean.tell(feas_cfgs, scores)
    opt_flood.tell(feas_cfgs, scores)

    # Flood opt_flood with 300 infeasible spills.
    spills = [{"a": 8, "b": int(rng.choice([1, 2, 4, 8]))} for _ in range(300)]
    opt_flood.tell(spills, [Infeasible("vgpr_spill")] * 300)

    opt_clean._fit_models()
    opt_flood._fit_models()

    X_test = opt_clean.encoder.transform(feas_cfgs)
    mu_c, sig_c = opt_clean.surrogate.predict(X_test)
    mu_f, sig_f = opt_flood.surrogate.predict(X_test)
    assert np.allclose(mu_c, mu_f, atol=1e-12)
    assert np.allclose(sig_c, sig_f, atol=1e-12)


def test_per_output_rf_feature_importances_separate_shape_specific_knobs() -> None:
    """Per-output forests recover objective-specific knobs instead of masking them by averaging."""
    rng = np.random.default_rng(42)
    # 6 knobs: objective 0 depends purely on x0; objective 1 depends purely on x1.
    X = rng.integers(0, 4, size=(160, 6)).astype(np.float64)
    y0 = 1.0 + 3.0 * (X[:, 0] == 2).astype(np.float64) + 0.05 * rng.normal(size=160)
    y1 = 1.0 + 3.0 * (X[:, 1] == 3).astype(np.float64) + 0.05 * rng.normal(size=160)
    Y = np.column_stack([y0, y1])

    rf = RandomForestSurrogate(n_estimators=64, min_samples_leaf=1, log_transform=False)
    rf.fit(X, Y, seed=42)
    per_out = rf.per_output_feature_importances()
    assert len(per_out) == 2
    assert float(per_out[0][0]) > 0.60 and float(per_out[0][1]) < 0.10
    assert float(per_out[1][1]) > 0.60 and float(per_out[1][0]) < 0.10


def test_dynamic_niche_axis_discovery_1d_high_card_vs_2d_low_card() -> None:
    """High-cardinality top knob (>=12 levels) uses 1D niche; low-cardinality uses 2D MAP-Elites grid."""
    vec_choices = [[16, 16, i, j] for i in range(1, 7) for j in range(1, 7)]  # 36 choices >= 12
    space_hi = SearchSpace(
        [ChoiceParam("tile", vec_choices), IntParam("k", [16, 32, 64]), ChoiceParam("pad", [0, 4])]
    )
    axes_hi = discover_niche_axes(space_hi, [("tile", 0.65), ("k", 0.25), ("pad", 0.10)])
    assert axes_hi == ["tile"]

    space_lo = SearchSpace(
        [IntParam("wm", [1, 2, 4, 8]), IntParam("wn", [1, 2, 4, 8]), IntParam("tm", [1, 2, 4, 8])]
    )
    axes_lo = discover_niche_axes(space_lo, [("tm", 0.50), ("wn", 0.30), ("wm", 0.20)])
    assert axes_lo == ["tm", "wn"]


def test_niche_archive_vector_recombination_and_elite_context_probing() -> None:
    """NicheArchive preserves distinct basins, polishes secondary knobs, and recombines vector tiles."""
    vec_choices = [[16, 16, a, b] for a in (1, 2, 4, 8) for b in (1, 2, 4, 8)]  # 16 choices
    space = SearchSpace(
        [
            ChoiceParam("tile", vec_choices),
            ChoiceParam("pad", [-1, 0, 4, 8]),
            ChoiceParam("gsu", [1, 2, 4]),
        ]
    )
    # Two strong observed tiles sharing winning coordinates (a=4 or b=4) with winning pad=8.
    obs = [
        Observation({"tile": [16, 16, 4, 2], "pad": 8, "gsu": 2}, None, True, np.array([10.0]), np.array([-2.3])),
        Observation({"tile": [16, 16, 2, 4], "pad": 8, "gsu": 2}, None, True, np.array([10.0]), np.array([-2.3])),
        Observation({"tile": [16, 16, 1, 1], "pad": -1, "gsu": 1}, None, True, np.array([1.0]), np.array([0.0])),
    ]
    archive = NicheArchive(
        space,
        obs,
        avg_importances=[("tile", 0.7), ("pad", 0.2), ("gsu", 0.1)],
        n_objectives=1,
    )
    assert archive.niche_params == ["tile"]
    rng = np.random.default_rng(123)

    # Coordinate recombination must propose unseen [16, 16, 4, 4] well above uniform 1/16 (0.0625).
    draws = [
        tuple(archive.sample_niche_value("tile", archive.ranked_per_obj[0], rng, prefer_unseen=True))
        for _ in range(400)
    ]
    rate_44 = sum(1 for v in draws if v == (16, 16, 4, 4)) / 400.0
    assert rate_44 > 0.10, f"Expected coordinate recombination to enrich (16,16,4,4), got {rate_44:.3f}"

    # Generated pool must carry winning secondary knob (pad=8) onto unseen tiles.
    pool = archive.generate_pool(128, exclude=set(), progress=0.2, rng=rng)
    unseen_with_pad8 = [c for c in pool if c["tile"] not in ([16, 16, 4, 2], [16, 16, 2, 4]) and c["pad"] == 8]
    assert len(unseen_with_pad8) >= 10


def test_optimizer_escapes_mediocre_basin_under_hard_spill_cliff() -> None:
    """End-to-end 2D MAP-Elites + correlated SCBO escapes an acc=64 trap to an acc=128 cliff optimum."""
    space = SearchSpace(
        [
            IntParam("wm", [1, 2, 4, 8]),
            IntParam("wn", [1, 2, 4, 8]),
            IntParam("tm", [1, 2, 4, 8]),
            IntParam("tn", [1, 2, 4, 8]),
            IntParam("k", [8, 16, 32]),
            ChoiceParam("swz", [4, 8]),
        ]
    )

    def evaluate(cfg: dict) -> float | Infeasible:
        # Hard register-spill cliff at acc > 32 (mirrors rocm_sgemm acc > 128).
        acc = cfg["tm"] * cfg["tn"]
        if acc > 32:
            return Infeasible("vgpr_spill")
        # Mediocre local basin at acc == 8 (tm=2, tn=4 -> ~6.0ms),
        # global cliff-edge optimum at (tm=4, tn=8, wm=2, wn=2, k=16, swz=8 -> ~4.5ms).
        base = 12.0 / np.sqrt(float(acc))
        pen = 0.4 * abs(np.log2(cfg["wm"]) - 1.0) + 0.4 * abs(np.log2(cfg["wn"]) - 1.0)
        pen += 0.3 * (cfg["k"] != 16) + 0.2 * (cfg["swz"] != 8)
        return float(base + pen)

    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=48, min_samples_leaf=1),
        feasibility=LaplaceFeasibility(n_estimators=48, min_samples_leaf=1),
        batch=BatchSelector(strategy="thompson"),
        n_init=16,
        seed=0,
    )
    opt.run(lambda batch: [evaluate(c) for c in batch], budget=120, batch_size=8)
    best = opt.best()
    assert best is not None and best.raw_score is not None
    # True optimum is 12 / sqrt(32) = 2.121; mediocre acc=8 basin floor is 12 / sqrt(8) = 4.243.
    assert float(best.raw_score[0]) < 2.6, f"Stuck in mediocre basin: best={best.raw_score[0]:.3f} {best.config}"


def test_multi_context_niche_ga_converges_on_vector_tile_space() -> None:
    """Multi-context selective search exercises NicheArchive (>4000 space) + cached transfer."""
    tiles = [[16, 16, a, b, c] for a in (1, 2, 4, 8) for b in (1, 2, 4, 8) for c in (1, 2, 4, 8)]  # 64 tiles
    space = SearchSpace(
        [
            ChoiceParam("tile", tiles),
            ChoiceParam("pad", [-1, 0, 4, 8]),
            ChoiceParam("gsu", [1, 2, 4]),
            ChoiceParam("stag", [0, 16, 32]),
            ChoiceParam("pgr", [0, 1, 2]),
        ]
    )
    assert (space.total_cardinality() or 0) > 4000
    contexts = [{"M": m, "N": n} for m in (512, 1024, 4096) for n in (1024, 4096)]

    def score_pair(cfg: dict, ctx: dict) -> float:
        a, b, c = cfg["tile"][2], cfg["tile"][3], cfg["tile"][4]
        target_a = 4 if ctx["M"] >= 1024 else 2
        target_b = 4 if ctx["N"] >= 4096 else 2
        tile_eff = 1.0 / (1.0 + 0.5 * abs(a - target_a) + 0.5 * abs(b - target_b) + 0.4 * abs(c - 2))
        sec_mult = (
            (1.35 if cfg["pad"] == 8 else 1.0)
            * (1.30 if cfg["gsu"] == (2 if ctx["M"] < 2048 else 1) else 1.0)
            * (1.15 if cfg["stag"] == 32 else 1.0)
            * (1.20 if cfg["pgr"] == 2 else 1.0)
        )
        return float(40.0 * tile_eff * sec_mult)

    from salbo import canonical_key

    compiled: set[tuple] = set()

    def cost_fn(cfgs, ctxs):
        del ctxs
        return np.array([1.0 if canonical_key(c) in compiled else 3.0 for c in cfgs], dtype=np.float64)

    acq = PortfolioEI(mode="max", cost_fn=cost_fn)
    opt = Optimizer(
        space,
        minimize=False,
        encoder=MixedEncoder(space, context_keys=["M", "N"], log_context_keys=["M", "N"]),
        surrogate=RandomForestSurrogate(n_estimators=48, min_samples_leaf=1),
        feasibility=LaplaceFeasibility(n_estimators=48, min_samples_leaf=1),
        acquisition=acq,
        n_init=12,
        seed=0,
    )

    best_per_ctx: dict[tuple, float] = {}
    for r in range(16):
        acq.cost_exponent = max(0.25, 1.0 - 0.75 * (r / 15.0))
        pairs = opt.ask_multi_context(contexts, n=12, max_per_context=2)
        assert pairs
        cfgs = [p[0] for p in pairs]
        ctxs = [p[1] for p in pairs]
        vals = [score_pair(c, x) for c, x in pairs]
        for c, x, v in zip(cfgs, ctxs, vals):
            compiled.add(canonical_key(c))
            ck = (x["M"], x["N"])
            best_per_ctx[ck] = max(best_per_ctx.get(ck, 0.0), v)
        opt.tell(cfgs, vals, contexts=ctxs)

    mean_best = sum(best_per_ctx.values()) / len(contexts)
    # Apples-to-apples random baseline: same number of unique compiled configs evaluated across contexts.
    rng_b = np.random.default_rng(0)
    rand_cfgs = space.sample(len(compiled), rng_b)
    rand_best = {(x["M"], x["N"]): 0.0 for x in contexts}
    for c in rand_cfgs:
        for idx in rng_b.choice(len(contexts), size=3, replace=False):
            x = contexts[int(idx)]
            ck = (x["M"], x["N"])
            rand_best[ck] = max(rand_best[ck], score_pair(c, x))
    rand_mean = sum(rand_best.values()) / len(contexts)
    assert mean_best > rand_mean + 10.0, f"NicheArchive ({mean_best:.1f}) did not beat matched random ({rand_mean:.1f})"
