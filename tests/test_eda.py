"""Mathematical and contract tests for population-free bias-corrected MI-EDA and spill penalization."""

from __future__ import annotations

import numpy as np

from salbo import (
    ChoiceParam,
    Infeasible,
    IntParam,
    LinkageEDA,
    Optimizer,
    SearchSpace,
    soft_elite_weights,
)


def test_miller_madow_rejects_spurious_linkage_on_independent_noise() -> None:
    """Finite-sample Miller-Madow correction must return singleton blocks on independent data."""
    space = SearchSpace([IntParam(f"x{i}", [1, 2, 4, 8]) for i in range(6)])
    rng = np.random.default_rng(11)
    cfgs = [space.sample_raw(rng) for _ in range(40)]
    weights = np.ones(len(cfgs), dtype=np.float64)

    eda = LinkageEDA(su_floor=0.10, min_link_samples=12).fit(space, cfgs, weights)
    # No spurious merges under independent uniform draws.
    assert eda.blocks == [(0,), (1,), (2,), (3,), (4,), (5,)]


def test_linkage_eda_discovers_coupled_pair_and_preserves_joint_modes() -> None:
    """Strongly coupled XOR/product parameters must merge into one block and sample jointly."""
    space = SearchSpace(
        [
            IntParam("a", [1, 2, 4, 8]),
            IntParam("b", [1, 2, 4, 8]),
            IntParam("c", [1, 2, 4, 8]),
            IntParam("d", [1, 2, 4, 8]),
        ]
    )
    rng = np.random.default_rng(7)
    cfgs = []
    losses = []
    # Two disjoint optimal coupled modes: (a=2, b=8) and (a=8, b=2) (a*b == 16); c, d independent.
    for _ in range(120):
        cfg = space.sample_raw(rng)
        if cfg["a"] * cfg["b"] == 16 and cfg["a"] in (2, 8):
            loss = np.log(5.0)
        else:
            loss = np.log(15.0)
        cfgs.append(cfg)
        losses.append(loss)

    w = soft_elite_weights(np.array(losses), beta=4.0)
    eda = LinkageEDA(su_floor=0.10).fit(space, cfgs, w)

    # (0, 1) must be merged into the same linkage block while independent (2, 3) stay separate.
    assert any(0 in blk and 1 in blk for blk in eda.blocks), f"Expected (0,1) coupled: {eda.blocks}"
    assert not any(0 in blk and 2 in blk for blk in eda.blocks), f"Spurious merge with noise: {eda.blocks}"

    samples = [eda.sample_one(rng) for _ in range(400)]
    hit_modes = sum(1 for s in samples if (s["a"], s["b"]) in ((2, 8), (8, 2)))
    bad_cross = sum(1 for s in samples if (s["a"], s["b"]) in ((2, 2), (8, 8)))
    # Joint block sampling preserves both modes without crossover-style (2,2)/(8,8) collisions.
    assert hit_modes > 240, f"Joint modes under-sampled: {hit_modes}/400"
    assert hit_modes > 4 * bad_cross, f"Modes ({hit_modes}) did not dominate cross-terms ({bad_cross})"


def test_high_dim_default_prior_suppresses_trap_knobs_and_preserves_sparsity() -> None:
    """In 50D+ default-anchored spaces, trap knobs stay near 0 prob while elite knobs rise cleanly."""
    params = [ChoiceParam("tile", list(range(64)))] + [
        ChoiceParam(f"k{i}", [0, 1, 2]) for i in range(51)
    ]
    defaults = {f"k{i}": 0 for i in range(51)}
    space = SearchSpace(params, defaults=defaults)
    rng = np.random.default_rng(42)

    # k0 is a trap knob (k0=1 crashes throughput by 3x); k1 is a positive knob (k1=2 boosts 1.5x).
    cfgs = []
    losses = []
    for _ in range(80):
        cfg = {"tile": int(rng.integers(64)), **defaults}
        if rng.random() < 0.3:
            cfg["k0"] = 1
        if rng.random() < 0.3:
            cfg["k1"] = 2
        gflops = 50.0
        if cfg["k0"] == 1:
            gflops *= 0.33
        if cfg["k1"] == 2:
            gflops *= 1.50
        cfgs.append(cfg)
        losses.append(-np.log(gflops))

    w = soft_elite_weights(np.array(losses), beta=4.0)
    eda = LinkageEDA().fit(space, cfgs, w)
    samples = [eda.sample_one(rng) for _ in range(400)]

    trap_rate = sum(1 for s in samples if s["k0"] == 1) / 400.0
    win_rate = sum(1 for s in samples if s["k1"] == 2) / 400.0
    mean_flips = float(np.mean([sum(1 for i in range(51) if s[f"k{i}"] != 0) for s in samples]))

    assert trap_rate < 0.05, f"Trap knob k0=1 not suppressed: {trap_rate:.3f}"
    # Exact Bayes posterior for 30% rate at 1.5x gain (0.667^4 = 0.198 weight on k1=0) is ~0.66.
    assert win_rate > 0.60, f"Winning knob k1=2 did not override default prior: {win_rate:.3f}"
    # Sparsity: should not flip 20+ unproven knobs simultaneously.
    assert mean_flips < 7.0, f"High-D samples not sparse: mean_flips={mean_flips:.2f}"


def test_iso_product_vector_neighbors_bridge_tile_wave_swaps() -> None:
    """Numeric-vector ChoiceParam neighbors include exact iso-product 2-coord swaps."""
    tiles = [
        [16, 16, 16, 1, 1, wt_m, wt_n, wg_m, wg_n]
        for wt_m in (1, 2, 4)
        for wt_n in (1, 2, 3, 4)
        for wg_m in (1, 2, 4)
        for wg_n in (1, 2, 4)
    ]
    p = ChoiceParam("MatrixInstruction", tiles)
    cur = [16, 16, 16, 1, 1, 4, 2, 2, 4]
    target_iso = [16, 16, 16, 1, 1, 4, 4, 2, 2]
    nbs = p.neighbor_values(cur)
    assert nbs is not None and target_iso in nbs


def test_penalized_infeasible_rf_avoids_spill_cliff() -> None:
    """Infeasible spill observations penalize the regression RF so predictions rise over spill cliffs."""
    space = SearchSpace([IntParam("bk", [4, 8, 16, 32]), IntParam("tm", [1, 2, 4, 8])])
    opt = Optimizer(space, minimize=True, n_init=4, seed=0)
    # tm=8 always spills (infeasible); tm=4, bk=16 is fast (5.0); others are 10.0.
    for bk in (4, 8, 16, 32):
        opt.tell([{"bk": bk, "tm": 8}], [Infeasible("spill")])
        opt.tell([{"bk": bk, "tm": 4}], [5.0 if bk == 16 else 10.0])
        opt.tell([{"bk": bk, "tm": 2}], [12.0])

    mu_good, _, p_good = opt.predict([{"bk": 16, "tm": 4}])
    mu_spill, _, p_spill = opt.predict([{"bk": 16, "tm": 8}])
    assert float(mu_spill[0, 0]) > 2.0 * float(mu_good[0, 0])
    assert float(p_spill[0]) < float(p_good[0])


def test_generic_vector_choice_eda_generalizes_and_coordinate_box_crossover_stays_valid() -> None:
    """Coordinate-factored EDA generalizes (4,4,1,4)+(4,2,2,2) -> unseen valid (4,4,2,2), zero invalid draws."""
    # Omit (4, 4, 1, 2) intentionally to test valid-box projection on irregular feasible sets.
    valid_vecs = [
        [16, 16, 16, 1, 1, wt_m, wt_n, wg_m, wg_n]
        for wt_m in (1, 2, 4)
        for wt_n in (1, 2, 4)
        for wg_m in (1, 2)
        for wg_n in (1, 2, 4)
        if not (wt_m == 4 and wt_n == 4 and wg_m == 1 and wg_n == 2)
    ]
    p = ChoiceParam("tile_vec", valid_vecs)
    space = SearchSpace([p, IntParam("bk", [8, 16, 32])])
    rng = np.random.default_rng(13)

    elite_a = [16, 16, 16, 1, 1, 4, 4, 1, 4]
    elite_b = [16, 16, 16, 1, 1, 4, 2, 2, 2]
    unseen_target = [16, 16, 16, 1, 1, 4, 4, 2, 2]
    assert unseen_target in valid_vecs

    # Observe elites at elite_a and elite_b (never observing unseen_target) plus slow background points.
    cfgs = []
    losses = []
    for _ in range(15):
        cfgs.append({"tile_vec": elite_a, "bk": 16})
        losses.append(-np.log(70.0))
        cfgs.append({"tile_vec": elite_b, "bk": 16})
        losses.append(-np.log(70.0))
    for _ in range(40):
        v = valid_vecs[int(rng.integers(len(valid_vecs)))]
        if v in (elite_a, elite_b, unseen_target):
            continue
        cfgs.append({"tile_vec": v, "bk": 8})
        losses.append(-np.log(20.0))

    w = soft_elite_weights(np.array(losses), beta=4.0)
    eda = LinkageEDA().fit(space, cfgs, w)

    valid_set = {tuple(v) for v in valid_vecs}
    draws = [eda.sample_one(rng)["tile_vec"] for _ in range(1000)]
    assert all(tuple(v) in valid_set for v in draws)
    target_hits = sum(1 for v in draws if v == unseen_target)
    # Uniform chance across 53 choices would be ~19/1000; coordinate-factored EDA must boost it strongly.
    assert target_hits >= 55, f"Coordinate-factored EDA failed to boost unseen valid recombination: {target_hits}/1000"

    # Valid coordinate-box crossover between elite_a and elite_b must emit valid entries and hit unseen_target.
    cx_draws = [p.crossover_values(elite_a, elite_b, rng) for _ in range(200)]
    assert all(tuple(v) in valid_set for v in cx_draws)
    assert any(v == unseen_target for v in cx_draws)


def test_block_preserving_crossover_and_portfolio_max_elite_weights() -> None:
    """Block-preserving crossover keeps coupled pairs intact; mode='max' preserves single-shape specialists."""
    space = SearchSpace([IntParam(f"x{i}", [1, 2, 4, 8]) for i in range(4)])
    rng = np.random.default_rng(5)
    pa = {"x0": 2, "x1": 8, "x2": 1, "x3": 1}
    pb = {"x0": 8, "x1": 2, "x2": 4, "x3": 4}
    # Coupled block (0, 1) must NEVER split into (2, 2) or (8, 8).
    for _ in range(100):
        ch = space.crossover(pa, pb, rng, blocks=[(0, 1), (2,), (3,)])
        assert (ch["x0"], ch["x1"]) in ((2, 8), (8, 2))

    # Multi-objective mode='max' gives weight 1.0 to specialist A (best on obj 0) and specialist B (best on obj 1).
    losses = np.array(
        [
            [-np.log(70.0), -np.log(20.0)],  # specialist 0
            [-np.log(20.0), -np.log(70.0)],  # specialist 1
            [-np.log(40.0), -np.log(40.0)],  # mediocre compromise
        ]
    )
    w_max = soft_elite_weights(losses, beta=4.0, mode="max")
    assert np.isclose(w_max[0], 1.0) and np.isclose(w_max[1], 1.0)
    assert w_max[2] < 0.20


def test_vector_projection_matches_exact_conditional_probability_to_machine_precision() -> None:
    """Closed-form O(k*d) vector projection must equal exact brute-force P(X=c | X in choices) to 1e-12."""
    # Irregular valid subset of a 3x3 numeric vector grid (missing 2 invalid corners).
    valid = [[a, b] for a in (1, 2, 4) for b in (1, 2, 4) if (a, b) not in ((4, 4), (1, 4))]
    p = ChoiceParam("v", valid)
    space = SearchSpace([p])

    obs_cfgs = [{"v": [1, 1]}, {"v": [2, 1]}, {"v": [2, 2]}, {"v": [4, 2]}]
    obs_w = np.array([0.2, 1.0, 0.8, 0.5], dtype=np.float64)
    eda = LinkageEDA(alpha=0.5).fit(space, obs_cfgs, obs_w)

    # Extract exact CDF -> PMF from fitted singleton_discrete model.
    _, kind, (_, cdf) = eda._block_models[0]
    assert kind == "singleton_discrete"
    pmf = np.diff(np.concatenate([[0.0], cdf]))

    # Compute brute-force exact conditional P_marginal(a) * P_marginal(b) restricted to valid choices.
    w_tot = float(np.sum(obs_w))
    pa = np.array([0.2 + 0.5, 1.8 + 0.5, 0.5 + 0.5]) / (w_tot + 0.5 * 3)
    pb = np.array([1.2 + 0.5, 1.3 + 0.5, 0.0 + 0.5]) / (w_tot + 0.5 * 3)
    raw_q = np.array([pa[(1, 2, 4).index(a)] * pb[(1, 2, 4).index(b)] for a, b in valid])
    q_exact = raw_q / np.sum(raw_q)

    # Empirical + prior mixture matching LinkageEDA's exact closed form.
    emp = np.zeros(len(valid), dtype=np.float64)
    for cfg, wt in zip(obs_cfgs, obs_w):
        emp[valid.index(cfg["v"])] += wt / w_tot
    prior_mass = max(0.5, 0.20 * w_tot)
    lam = prior_mass / (w_tot + prior_mass)
    expected_pmf = (1.0 - lam) * (0.5 * emp + 0.5 * q_exact) + lam * (1.0 / len(valid))
    expected_pmf /= np.sum(expected_pmf)

    assert np.allclose(pmf, expected_pmf, atol=1e-12, rtol=1e-12)


def test_oneshot_eda_avoids_coupled_spill_cliffs_better_than_unconstrained_crossover() -> None:
    """On a coupled spill-cliff landscape (a*b > 16 => spill), 1-shot MI-EDA keeps spill rate low."""
    space = SearchSpace(
        [
            IntParam("a", [1, 2, 4, 8]),
            IntParam("b", [1, 2, 4, 8]),
            IntParam("c", [1, 2, 4, 8]),
            IntParam("d", [1, 2, 4, 8]),
        ]
    )

    def eval_fn(cfg):
        if cfg["a"] * cfg["b"] > 16:
            return Infeasible("spill")
        # Optimal modes at (a=4, b=4, c=4) and (a=8, b=2, c=4).
        dist = abs(cfg["a"] * cfg["b"] - 16) + abs(cfg["c"] - 4) + 0.1 * abs(cfg["d"] - 2)
        return float(4.8 + dist)

    opt = Optimizer(space, minimize=True, n_init=12, seed=3)
    spills_model = 0
    for step in range(48):
        cand = opt.ask(1)[0]
        out = eval_fn(cand)
        if step >= 12 and isinstance(out, Infeasible):
            spills_model += 1
        opt.tell([cand], [out])

    best_obs = opt.best()
    assert best_obs is not None and best_obs.raw_score is not None
    assert float(best_obs.raw_score[0]) <= 5.0
    assert spills_model <= 8, f"1-shot MI-EDA hit too many model spills: {spills_model}/36"
