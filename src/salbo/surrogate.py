"""Surrogate models, feasibility classifiers, and outcome types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .space import Config


class Infeasible:
    """Sentinel representing an infeasible evaluation (spill, compile error, validation fail, SLA)."""

    def __init__(self, reason: str = "") -> None:
        self.reason = reason

    def __repr__(self) -> str:
        return f"Infeasible({self.reason!r})" if self.reason else "Infeasible()"


INFEASIBLE = Infeasible()


def is_infeasible(outcome: Any) -> bool:
    """Return True if an evaluation outcome is infeasible (sentinel, None, or non-finite)."""
    if outcome is None or isinstance(outcome, Infeasible):
        return True
    arr = np.asarray(outcome, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return True
    return False


@dataclass
class Observation:
    """One evaluated (config, optional context) pair and its outcome."""

    config: Config
    context: dict[str, Any] | None
    feasible: bool
    raw_score: np.ndarray | None
    loss: np.ndarray | None
    reason: str = ""


DEFAULT_MAX_FEATURES: str = "sqrt"


class RandomForestSurrogate:
    """SMAC-style Random Forest surrogate returning predictive mean, std, and tree draws.

    Handles both scalar (K=1) and vector (K>1) loss targets uniformly: fits one RF per component
    up to `per_output_threshold` (so each component gets dedicated splits), and switches to a
    single multi-output RF above that threshold to keep CPU cost bounded.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        min_samples_leaf: int = 2,
        max_features: str | float | int | None = DEFAULT_MAX_FEATURES,
        log_transform: bool = True,
        per_output_threshold: int = 8,
        min_std: float = 1e-6,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.log_transform = bool(log_transform)
        self.per_output_threshold = int(per_output_threshold)
        self.min_std = float(min_std)
        self.n_jobs = int(n_jobs)
        self._models: list[RandomForestRegressor] = []
        self._multi_output: bool = False
        self._n_outputs: int = 1

    def to_loss(self, raw: np.ndarray, *, minimize: bool) -> np.ndarray:
        """Convert raw user score vector to internal minimize-oriented loss."""
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if self.log_transform:
            if np.any(arr <= 0.0):
                raise ValueError(
                    "log_transform=True requires strictly positive scores; "
                    "pass log_transform=False for zero/negative objectives"
                )
            logged = np.log(arr)
            return logged if minimize else -logged
        return arr if minimize else -arr

    def from_loss(self, loss: np.ndarray, *, minimize: bool) -> np.ndarray:
        """Invert internal loss back to the user's raw score scale."""
        arr = np.asarray(loss, dtype=np.float64)
        signed = arr if minimize else -arr
        return np.exp(signed) if self.log_transform else signed

    def fit(self, X: np.ndarray, Y: np.ndarray, *, seed: int = 0) -> None:
        """Fit surrogate on X (N, D) and internal loss matrix Y (N, K)."""
        if Y.ndim == 1:
            Y = Y[:, None]
        n_samples, n_outputs = Y.shape
        if n_samples == 0:
            raise ValueError("Cannot fit surrogate with zero observations")
        self._n_outputs = n_outputs
        self._models = []

        if n_outputs == 1 or n_outputs > self.per_output_threshold:
            self._multi_output = n_outputs > 1
            rf = RandomForestRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
                n_jobs=self.n_jobs,
            )
            target = Y[:, 0] if n_outputs == 1 else Y
            rf.fit(X, target)
            self._models = [rf]
        else:
            self._multi_output = False
            for k in range(n_outputs):
                rf = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features,
                    random_state=seed + k,
                    n_jobs=self.n_jobs,
                )
                rf.fit(X, Y[:, k])
                self._models.append(rf)

    def predict_trees(self, X: np.ndarray) -> np.ndarray:
        """Return per-tree predictions of shape (T, N, K)."""
        if not self._models:
            raise RuntimeError("Surrogate must be fit before predicting")
        n_samples = X.shape[0]
        if len(self._models) == 1:
            rf = self._models[0]
            preds = np.stack([tree.predict(X) for tree in rf.estimators_], axis=0)
            if preds.ndim == 2:
                return preds[:, :, None]
            return preds
        n_trees = len(self._models[0].estimators_)
        out = np.empty((n_trees, n_samples, self._n_outputs), dtype=np.float64)
        for k, rf in enumerate(self._models):
            out[:, :, k] = np.stack([tree.predict(X) for tree in rf.estimators_], axis=0)
        return out

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) arrays each of shape (N, K)."""
        trees = self.predict_trees(X)
        mean = trees.mean(axis=0)
        std = np.maximum(trees.std(axis=0), self.min_std)
        return mean, std

    def feature_importances(
        self,
        feature_names: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return feature importances sorted descending (averaged across per-output RFs)."""
        if not self._models:
            raise RuntimeError("Surrogate must be fit before querying feature_importances")
        avg = np.mean([rf.feature_importances_ for rf in self._models], axis=0)
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"f{i}" for i in range(avg.size)]
        )
        pairs = [(names[i], float(avg[i])) for i in range(avg.size)]
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        return pairs


class LaplaceFeasibility:
    """Laplace-smoothed Random Forest feasibility classifier for EIC = EI * P_smooth(feasible).

    Inactive (returns 1.0) until at least one feasible and one infeasible point are observed.
    Smoothing `(T * p_raw + prior) / (T + 2 * prior)` prevents a single tree's zero-probability
    prediction from permanently zeroing out promising boundary regions.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        min_samples_leaf: int = 2,
        max_features: str | float | int | None = DEFAULT_MAX_FEATURES,
        prior: float = 1.0,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.prior = float(prior)
        self.n_jobs = int(n_jobs)
        self._clf: RandomForestClassifier | None = None
        self._active: bool = False

    def fit(self, X: np.ndarray, feasible: np.ndarray, *, seed: int = 0) -> None:
        y = np.asarray(feasible, dtype=np.int32)
        if y.size == 0 or np.all(y == 1) or np.all(y == 0):
            self._clf = None
            self._active = False
            return
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=seed,
            n_jobs=self.n_jobs,
        )
        clf.fit(X, y)
        self._clf = clf
        self._active = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return Laplace-smoothed feasibility probabilities of shape (N,)."""
        if not self._active or self._clf is None:
            return np.ones(X.shape[0], dtype=np.float64)
        classes = list(self._clf.classes_)
        pos_idx = classes.index(1)
        p_raw = self._clf.predict_proba(X)[:, pos_idx]
        t = float(self.n_estimators)
        return (t * p_raw + self.prior) / (t + 2.0 * self.prior)
