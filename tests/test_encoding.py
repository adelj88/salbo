"""Module contract and failure-mode tests for `salbo.encoding`."""

from __future__ import annotations

import numpy as np
import pytest

from salbo import ChoiceParam, CompoundParam, FloatParam, IntParam, MixedEncoder, SearchSpace


def test_mixed_encoder_numeric_log_onehot_compound_and_context_invariants() -> None:
    space = SearchSpace(
        [
            IntParam("depth", [8, 16, 32, 64], log=True),
            FloatParam("ratio", low=0.25, high=4.0, log=True),
            ChoiceParam("layout", ["NN", "NT", "TN"]),
            CompoundParam(
                "mi",
                [{"m": 16, "n": 16}, {"m": 32, "n": 32}],
            ),
        ]
    )
    enc = MixedEncoder(space, context_keys=["M", "N"], log_context_keys=["M"])
    cfgs = [
        {"depth": 8, "ratio": 0.25, "layout": "NN", "mi": {"m": 16, "n": 16}},
        {"depth": 32, "ratio": 1.0, "layout": "NT", "mi": {"m": 32, "n": 32}},
        {"depth": 64, "ratio": 4.0, "layout": "TN", "mi": {"m": 16, "n": 16}},
    ]
    ctxs = [{"M": 128, "N": 256}, {"M": 512, "N": 256}, {"M": 2048, "N": 1024}]
    X = enc.transform(cfgs, ctxs)
    names = enc.feature_names

    assert X.shape == (3, len(names))
    assert np.all(np.isfinite(X))
    # Small discrete IntParam gets both log-numeric column and one-hot indicators.
    i_depth = names.index("depth")
    i_ratio = names.index("ratio")
    assert np.isclose(X[1, i_depth] - X[0, i_depth], 2.0 * (X[2, i_depth] - X[1, i_depth]), atol=1e-9)
    assert np.isclose(X[1, i_ratio] - X[0, i_ratio], X[2, i_ratio] - X[1, i_ratio], atol=1e-9)
    depth_oh_cols = [names.index(f"depth={v}") for v in (8, 16, 32, 64)]
    assert np.allclose(X[:, depth_oh_cols].sum(axis=1), 1.0)
    # One-hot block for 3 categorical levels must form identity.
    layout_cols = [names.index(f"layout={v}") for v in ("NN", "NT", "TN")]
    assert np.allclose(X[:, layout_cols], np.eye(3))
    # Context column indices and col_to_param_index align with feature_names.
    assert enc.context_col_indices == (len(names) - 2, len(names) - 1)
    assert enc.col_to_param_index[-2:] == [-1, -1]
    assert all(p >= 0 for p in enc.col_to_param_index[:-2])
    # Cached re-encoding is bit-for-bit identical.
    assert np.array_equal(X, enc.transform(cfgs, ctxs))


def test_mixed_encoder_handles_missing_context_and_unknown_values() -> None:
    space = SearchSpace([IntParam("x", low=1, high=8), ChoiceParam("c", ["a", "b"])])
    enc = MixedEncoder(space, context_keys=["M"], log_context_keys=["M"])

    # Context count mismatch must fail loudly.
    with pytest.raises(ValueError):
        enc.transform([{"x": 1, "c": "a"}, {"x": 2, "c": "b"}], [{"M": 64}])

    # Zero-valued log context encodes cleanly without NaN/Inf.
    X_zero = enc.transform([{"x": 1, "c": "a"}], [{"M": 0.0}])
    assert np.all(np.isfinite(X_zero))

    # Unknown categorical value yields an all-zero one-hot slice rather than crashing.
    X_unk = enc.transform([{"x": 2, "c": "unknown"}], [{"M": 128}])
    assert np.all(np.isfinite(X_unk))
    c_cols = [enc.feature_names.index(f"c={v}") for v in ("a", "b")]
    assert np.allclose(X_unk[0, c_cols], 0.0)
