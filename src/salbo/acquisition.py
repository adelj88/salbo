"""Acquisition functions: Expected Improvement and multi-component PortfolioEI with optional cost."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.special import ndtr

from .space import Config
from .surrogate import RandomForestSurrogate


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
CostFn = Callable[[Sequence[Config], Sequence[dict[str, Any] | None] | None], np.ndarray]


def _normal_pdf(u: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * u * u)


def gaussian_ei(mean: np.ndarray, std: np.ndarray, best: np.ndarray, xi: float) -> np.ndarray:
    """Closed-form Expected Improvement for minimization: E[max(0, best - xi - Y)]."""
    safe_std = np.maximum(std, 1e-12)
    imp = best - mean - xi
    u = imp / safe_std
    ei = imp * ndtr(u) + safe_std * _normal_pdf(u)
    return np.maximum(ei, 0.0)


class ExpectedImprovement:
    """Standard Expected Improvement (minimizing internal loss) with optional cost-cooled EIpu."""

    def __init__(
        self,
        *,
        xi: float = 0.01,
        cost_fn: CostFn | None = None,
        cost_exponent: float = 1.0,
    ) -> None:
        if float(cost_exponent) < 0.0:
            raise ValueError(f"cost_exponent must be >= 0.0, got {cost_exponent!r}")
        self.xi = float(xi)
        self.cost_fn = cost_fn
        self.cost_exponent = float(cost_exponent)

    def score(
        self,
        surrogate: RandomForestSurrogate,
        X: np.ndarray,
        best_loss: np.ndarray,
        p_feasible: np.ndarray,
        *,
        configs: Sequence[Config] | None = None,
        contexts: Sequence[dict[str, Any] | None] | None = None,
        best_scalar: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return acquisition scores of shape (N,) — higher is better."""
        mean, std = surrogate.predict(X)
        best_arr = np.asarray(best_loss, dtype=np.float64)
        if best_arr.ndim == 1:
            best_arr = best_arr[None, :]
        ei = gaussian_ei(mean[:, :1], std[:, :1], best_arr[:, :1], self.xi)[:, 0]
        val = ei * p_feasible
        return self._apply_cost(val, configs, contexts)

    def _apply_cost(
        self,
        values: np.ndarray,
        configs: Sequence[Config] | None,
        contexts: Sequence[dict[str, Any] | None] | None,
    ) -> np.ndarray:
        if self.cost_fn is None or configs is None or self.cost_exponent == 0.0:
            return values
        costs = np.maximum(np.asarray(self.cost_fn(configs, contexts), dtype=np.float64), 1e-12)
        if self.cost_exponent == 1.0:
            return values / costs
        return values / np.power(costs, self.cost_exponent)


class PortfolioEI(ExpectedImprovement):
    """Multi-component Expected Improvement supporting three aggregation semantics:

    - mode="max":  multi-candidate portfolio (reward beating ANY component's incumbent)
    - mode="mean": single generalist candidate (average improvement across components)
    - mode="min":  worst-case robust ratio (maximize min_k ratio_k across regimes)

    When K == 1, all three modes reduce identically to standard ExpectedImprovement.
    """

    def __init__(
        self,
        *,
        xi: float = 0.01,
        mode: Literal["max", "mean", "min"] = "max",
        cost_fn: CostFn | None = None,
        cost_exponent: float = 1.0,
    ) -> None:
        if mode not in ("max", "mean", "min"):
            raise ValueError(f"PortfolioEI mode must be 'max', 'mean', or 'min', got {mode!r}")
        super().__init__(xi=xi, cost_fn=cost_fn, cost_exponent=cost_exponent)
        self.mode = mode

    def score(
        self,
        surrogate: RandomForestSurrogate,
        X: np.ndarray,
        best_loss: np.ndarray,
        p_feasible: np.ndarray,
        *,
        configs: Sequence[Config] | None = None,
        contexts: Sequence[dict[str, Any] | None] | None = None,
        best_scalar: np.ndarray | None = None,
    ) -> np.ndarray:
        best_arr = np.asarray(best_loss, dtype=np.float64)
        if best_arr.ndim == 1:
            best_arr = best_arr[None, :]

        if self.mode == "min" and best_arr.shape[1] > 1:
            trees = surrogate.predict_trees(X)  # (T, N, K)
            gaps = trees - best_arr[None, :, :]  # (T, N, K)
            worst_gap = gaps.max(axis=2)  # (T, N)
            mu_w = worst_gap.mean(axis=0)
            std_w = np.maximum(worst_gap.std(axis=0), surrogate.min_std)
            incumbent_w = (
                np.zeros(X.shape[0], dtype=np.float64)
                if best_scalar is None
                else np.asarray(best_scalar, dtype=np.float64)
            )
            ei = gaussian_ei(mu_w, std_w, incumbent_w, self.xi)
            return self._apply_cost(ei * p_feasible, configs, contexts)

        mean, std = surrogate.predict(X)
        ei_per_comp = gaussian_ei(mean, std, best_arr, self.xi)  # (N, K)
        if ei_per_comp.shape[1] == 1:
            agg = ei_per_comp[:, 0]
        elif self.mode == "max":
            agg = ei_per_comp.max(axis=1)
        else:
            agg = ei_per_comp.mean(axis=1)
        return self._apply_cost(agg * p_feasible, configs, contexts)
