"""Module contract and failure-mode tests for `salbo.acquisition`."""

from __future__ import annotations

import numpy as np
import pytest

from salbo import ExpectedImprovement, PortfolioEI


class _StubSurrogate:
    min_std: float = 1e-6

    def __init__(self, mu: np.ndarray, sigma: np.ndarray, *, n_trees: int = 32) -> None:
        self._mu = np.asarray(mu, dtype=np.float64)
        self._sigma = np.asarray(sigma, dtype=np.float64)
        rng = np.random.default_rng(0)
        # Synthetic tree ensemble with exact mean=mu and std=sigma for `min` mode testing.
        z = rng.standard_normal((n_trees, *self._mu.shape))
        z = (z - z.mean(axis=0, keepdims=True)) / np.maximum(z.std(axis=0, keepdims=True), 1e-12)
        self._trees = self._mu[None, :, :] + self._sigma[None, :, :] * z

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._mu[: len(X)], self._sigma[: len(X)]

    def predict_trees(self, X: np.ndarray) -> np.ndarray:
        return self._trees[:, : len(X), :]


def test_expected_improvement_matches_monte_carlo_and_is_monotone() -> None:
    rng = np.random.default_rng(123)
    mu = np.array([[0.8], [1.0], [1.2], [1.5]])
    sigma = np.array([[0.3], [0.5], [0.2], [0.6]])
    best = np.array([1.0])
    xi = 0.02

    acq = ExpectedImprovement(xi=xi)
    exact = acq.score(_StubSurrogate(mu, sigma), np.zeros((4, 1)), best, np.ones(4))

    z = rng.standard_normal((200_000, 4))
    draws = mu[:, 0][None, :] + sigma[:, 0][None, :] * z
    mc = np.mean(np.maximum(0.0, best[0] - draws - xi), axis=0)
    assert np.allclose(exact, mc, rtol=1.5e-2, atol=2e-3)

    mu_mono = np.array([[1.4], [1.1], [0.9], [0.6]])
    ei_mu = acq.score(_StubSurrogate(mu_mono, np.full((4, 1), 0.3)), np.zeros((4, 1)), best, np.ones(4))
    assert np.all(np.diff(ei_mu) > 0.0)

    sig_mono = np.array([[0.05], [0.2], [0.5], [1.0]])
    ei_sig = acq.score(_StubSurrogate(np.full((4, 1), 1.0), sig_mono), np.zeros((4, 1)), best, np.ones(4))
    assert np.all(np.diff(ei_sig) > 0.0)


def test_expected_improvement_zero_sigma_and_feasibility_scaling() -> None:
    mu = np.array([[0.5], [1.0], [1.5]])
    sigma = np.zeros((3, 1))
    p_feas = np.array([0.8, 0.5, 0.2])
    ei = ExpectedImprovement(xi=0.0).score(
        _StubSurrogate(mu, sigma), np.zeros((3, 1)), np.array([1.0]), p_feas
    )
    assert np.allclose(ei, [0.5 * 0.8, 0.0, 0.0])


def test_portfolio_ei_modes_cost_exponent_and_edge_cases() -> None:
    mu = np.array(
        [
            [0.5, 2.0],  # specialist: strong on comp 0, weak on comp 1
            [0.9, 0.9],  # generalist: improves both components
            [1.5, 1.5],  # poor on both
        ]
    )
    sigma = np.full((3, 2), 0.2)
    best = np.array([1.0, 1.0])
    p_feas = np.ones(3)
    X = np.zeros((3, 1))
    stub = _StubSurrogate(mu, sigma)

    s_max = PortfolioEI(mode="max", xi=0.0).score(stub, X, best, p_feas)
    s_mean = PortfolioEI(mode="mean", xi=0.0).score(stub, X, best, p_feas)
    s_min = PortfolioEI(mode="min", xi=0.0).score(stub, X, best, p_feas)

    assert int(np.argmax(s_max)) == 0
    assert int(np.argmax(s_min)) == 1
    assert np.all(s_max >= s_mean - 1e-12)

    # Vectorized cost_fn scales as EI / cost^alpha and guards zero/negative costs.
    cfgs = [{"id": 0}, {"id": 1}, {"id": 2}]
    costs = {0: 4.0, 1: 1.0, 2: 0.0}
    acq_cost = PortfolioEI(
        mode="max",
        xi=0.0,
        cost_fn=lambda cs, _: np.array([costs[c["id"]] for c in cs], dtype=np.float64),
        cost_exponent=0.5,
    )
    s_cost = acq_cost.score(stub, X, best, p_feas, configs=cfgs)
    assert np.isclose(s_cost[0], s_max[0] / np.sqrt(4.0), rtol=1e-9)
    assert np.isclose(s_cost[1], s_max[1], rtol=1e-9)
    assert np.isfinite(s_cost[2])

    with pytest.raises(ValueError):
        PortfolioEI(mode="invalid_mode")
