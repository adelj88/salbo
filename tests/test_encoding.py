"""Module contract and failure-mode tests for `salbo.encoding`."""

from __future__ import annotations

import numpy as np
import pytest

from salbo import ChoiceParam, CompoundParam, FloatParam, IntParam, MixedEncoder, SearchSpace


def test_mixed_encoder_numeric_log_onehot_compound_and_context_invariants() -> None:
    space = SearchSpace(
        [
            IntParam("depth", low=8, high=64, log=True),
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

    assert X.shape == (3, len(enc.feature_names))
    assert np.all(np.isfinite(X))
    # Log-encoded columns must be strictly monotone and evenly spaced for geometric progressions.
    assert np.isclose(X[1, 0] - X[0, 0], 2.0 * (X[2, 0] - X[1, 0]), atol=1e-9)
    assert np.isclose(X[1, 1] - X[0, 1], X[2, 1] - X[1, 1], atol=1e-9)
    # One-hot block for 3 categorical levels must sum to 1 per row and form identity.
    onehot = X[:, 2:5]
    assert np.allclose(onehot, np.eye(3))
    # Deterministic re-encoding.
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
    assert np.allclose(X_unk[0, 1:3], 0.0)
