"""Module contract and failure-mode tests for `salbo.surrogate`."""

from __future__ import annotations

import numpy as np

from salbo import LaplaceFeasibility, RandomForestSurrogate


def test_rf_surrogate_log_transform_roundtrip_and_feature_importance_separation() -> None:
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, size=(120, 6))
    # Positive heavy-tailed target driven almost exclusively by feature 0 and feature 1.
    y = (np.exp(2.5 * (X[:, 0] - 0.5) ** 2 + 1.5 * X[:, 1]) + 0.01 * rng.normal(size=120))[:, None]

    rf = RandomForestSurrogate(n_estimators=64, min_samples_leaf=2, log_transform=True)
    rf.fit(X, y, seed=42)
    mu, sigma = rf.predict(X)

    assert mu.shape == y.shape and sigma.shape == y.shape
    assert np.all(np.isfinite(mu)) and np.all(sigma >= 0.0)
    corr = float(np.corrcoef(mu[:, 0], y[:, 0])[0, 1])
    assert corr > 0.92

    imp_pairs = dict(rf.feature_importances())
    assert len(imp_pairs) == 6
    assert np.isclose(sum(imp_pairs.values()), 1.0, atol=1e-6)
    # Signal features (f0, f1) must dominate pure-noise features (f2..f5).
    signal = [imp_pairs["f0"], imp_pairs["f1"]]
    noise = [imp_pairs[f"f{i}"] for i in range(2, 6)]
    assert sum(signal) > 0.70
    assert max(noise) < min(signal)


def test_rf_surrogate_uncertainty_calibration_and_degenerate_inputs() -> None:
    rng = np.random.default_rng(5)
    X_near = np.linspace(0.0, 0.35, 30)[:, None]
    X_far = np.linspace(0.75, 1.0, 30)[:, None]
    X = np.vstack([X_near, X_far])
    y = np.vstack([np.full((30, 1), 1.0), np.full((30, 1), 5.0)])

    rf = RandomForestSurrogate(n_estimators=64, min_samples_leaf=1, log_transform=False)
    rf.fit(X, y, seed=5)
    _, s_in = rf.predict(np.array([[0.1], [0.9]]))
    _, s_gap = rf.predict(np.array([[0.55]]))
    assert float(s_gap[0, 0]) > float(np.mean(s_in))

    # Constant targets and negative targets with log_transform=True must remain finite.
    rf_const = RandomForestSurrogate(n_estimators=16, log_transform=True)
    rf_const.fit(rng.uniform(size=(6, 3)), np.full((6, 1), 2.5), seed=1)
    mu_c, sig_c = rf_const.predict(rng.uniform(size=(4, 3)))
    assert np.allclose(mu_c, 2.5, atol=1e-6)
    assert np.all(sig_c >= 0.0) and np.all(np.isfinite(sig_c))

    rf_neg = RandomForestSurrogate(n_estimators=16, log_transform=True)
    rf_neg.fit(rng.uniform(size=(10, 2)), np.linspace(-5.0, 5.0, 10)[:, None], seed=2)
    mu_n, sig_n = rf_neg.predict(rng.uniform(size=(5, 2)))
    assert np.all(np.isfinite(mu_n)) and np.all(np.isfinite(sig_n))


def test_laplace_feasibility_bounds_calibration_and_single_class_fallback() -> None:
    rng = np.random.default_rng(13)
    X = rng.uniform(0.0, 1.0, size=(80, 3))
    feasible = (X[:, 0] + X[:, 1] < 1.1).astype(bool)

    lf = LaplaceFeasibility(n_estimators=48, prior=1.0)
    lf.fit(X, feasible, seed=13)

    X_safe = np.array([[0.1, 0.1, 0.5], [0.2, 0.2, 0.8]])
    X_cliff = np.array([[0.9, 0.9, 0.5], [0.85, 0.85, 0.2]])
    p_safe = lf.predict_proba(X_safe)
    p_cliff = lf.predict_proba(X_cliff)

    # Laplace smoothing strictly keeps active probabilities inside (0, 1) — never hard 0 or 1.
    assert np.all((p_safe > 0.0) & (p_safe < 1.0))
    assert np.all((p_cliff > 0.0) & (p_cliff < 1.0))
    assert float(np.mean(p_safe)) > 0.80
    assert float(np.mean(p_cliff)) < 0.25

    # Single-class (all feasible or all infeasible) and unfitted states remain neutral (1.0)
    # so exploration is never locked out before both classes are observed.
    for flag in (True, False):
        lf_edge = LaplaceFeasibility(n_estimators=16, prior=1.0)
        lf_edge.fit(X[:10], np.full(10, flag, dtype=bool), seed=1)
        assert np.allclose(lf_edge.predict_proba(X[10:15]), 1.0)
    assert np.allclose(LaplaceFeasibility().predict_proba(X[:3]), 1.0)


def test_zero_var_column_pruning_and_smac3_max_features_accuracy() -> None:
    """Zero-variance columns get exact 0 importance without hurting SMAC3-RF accuracy."""
    rng = np.random.default_rng(7)
    X_cfg = rng.uniform(0.0, 1.0, size=(80, 4))
    y_cfg = (2.0 * (X_cfg[:, 0] - 0.5) ** 2 + 0.5 * X_cfg[:, 1])[:, None]

    # Add 20 constant noise columns that must be pruned cleanly before fitting.
    X_full = np.hstack([X_cfg, np.full((80, 20), 3.14)])
    rf = RandomForestSurrogate(n_estimators=48, min_samples_leaf=1, log_transform=False)
    rf.fit(X_full, y_cfg, seed=7)

    imps = dict(rf.feature_importances())
    for c_idx in range(4, 24):
        assert imps[f"f{c_idx}"] == 0.0
    assert imps["f0"] + imps["f1"] > 0.80
    assert min(imps["f0"], imps["f1"]) > 3.0 * max(imps["f2"], imps["f3"])

    X_test = np.hstack([rng.uniform(0.0, 1.0, size=(30, 4)), np.full((30, 20), 3.14)])
    y_true = (2.0 * (X_test[:, 0] - 0.5) ** 2 + 0.5 * X_test[:, 1])[:, None]
    mu, sig = rf.predict(X_test)
    assert float(np.sqrt(np.mean((mu - y_true) ** 2))) < 0.12
    assert np.all(sig > 0.0)


def test_tree_co_split_matrix_detects_coupled_multiplicative_parameters() -> None:
    """Tree co-split matrix must rank a strongly coupled pair (x0, x1) above all uncoupled pairs."""
    rng = np.random.default_rng(21)
    # 6 parameters: x0 and x1 interact strongly via XOR/product ridge; x2..x5 are independent noise.
    X = rng.integers(0, 4, size=(240, 6)).astype(np.float64)
    y = (np.abs((X[:, 0] + 1.0) * (X[:, 1] + 1.0) - 6.0) + 0.05 * rng.normal(size=240))[:, None]

    rf = RandomForestSurrogate(n_estimators=64, min_samples_leaf=1, log_transform=False)
    rf.fit(X, y, seed=21)
    C = rf.co_split_matrix(list(range(6)), 6)

    assert C.shape == (6, 6)
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(C), 0.0)
    # (0, 1) must be the single strongest off-diagonal coupling pair.
    off_max = float(np.max(C))
    assert np.isclose(C[0, 1], off_max) and C[0, 1] > 1.7 * float(np.median(C[np.triu_indices(6, 1)]))
