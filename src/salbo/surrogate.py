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


# Adaptive feature subsampling: "sqrt" preserves rich tree diversity on low/mid-D spaces
# (<= 64 active encoded columns), stepping up to 0.5 on wide high-D spaces (> 64 columns) so
# active knobs are not starved across 150+ one-hot indicators.
DEFAULT_MAX_FEATURES: str = "auto"
WIDE_FEATURE_THRESHOLD: int = 64


class RandomForestSurrogate:
    """Random Forest surrogate with zero-variance column pruning and adaptive `max_features`.

    Handles scalar (K=1) and vector (K>1) loss targets uniformly. Prunes constant/zero-variance
    feature columns prior to fitting so unperturbed knobs in 50+D spaces do not waste split budget.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        min_samples_leaf: int = 1,
        min_samples_split: int = 3,
        max_features: str | float | int | None = DEFAULT_MAX_FEATURES,
        log_transform: bool = True,
        per_output_threshold: int = 8,
        min_std: float = 1e-6,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.log_transform = bool(log_transform)
        self.per_output_threshold = int(per_output_threshold)
        self.min_std = float(min_std)
        self.n_jobs = int(n_jobs)
        self._models: list[RandomForestRegressor] = []
        self._multi_output: bool = False
        self._n_outputs: int = 1
        self._n_full_features: int = 0
        self._active_cols: np.ndarray | None = None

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
        self._n_full_features = X.shape[1]
        self._models = []

        span = np.ptp(X, axis=0)
        active = np.where(span > 1e-12)[0]
        if active.size == 0:
            active = np.arange(min(1, X.shape[1]), dtype=np.intp)
        self._active_cols = active
        X_fit = X[:, active]

        resolved_mf: str | float | int | None = self.max_features
        if resolved_mf == "auto":
            resolved_mf = 0.5 if X_fit.shape[1] > WIDE_FEATURE_THRESHOLD else "sqrt"
        common_kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "min_samples_leaf": self.min_samples_leaf,
            "min_samples_split": max(2, self.min_samples_split),
            "max_features": resolved_mf,
            "n_jobs": self.n_jobs,
        }

        if n_outputs == 1 or n_outputs > self.per_output_threshold:
            self._multi_output = n_outputs > 1
            rf = RandomForestRegressor(random_state=seed, **common_kwargs)
            target = Y[:, 0] if n_outputs == 1 else Y
            rf.fit(X_fit, target)
            self._models = [rf]
        else:
            self._multi_output = False
            for k in range(n_outputs):
                rf = RandomForestRegressor(random_state=seed + k, **common_kwargs)
                rf.fit(X_fit, Y[:, k])
                self._models.append(rf)

    def predict_trees(self, X: np.ndarray) -> np.ndarray:
        """Return per-tree predictions of shape (T, N, K) on the full loss scale."""
        if not self._models or self._active_cols is None:
            raise RuntimeError("Surrogate must be fit before predicting")
        X_sub = X[:, self._active_cols]
        n_samples = X_sub.shape[0]
        if len(self._models) == 1:
            rf = self._models[0]
            preds = np.stack([tree.predict(X_sub) for tree in rf.estimators_], axis=0)
            if preds.ndim == 2:
                preds = preds[:, :, None]
            return preds
        n_trees = len(self._models[0].estimators_)
        preds = np.empty((n_trees, n_samples, self._n_outputs), dtype=np.float64)
        for k, rf in enumerate(self._models):
            preds[:, :, k] = np.stack([tree.predict(X_sub) for tree in rf.estimators_], axis=0)
        return preds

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
        """Return full-space feature importances sorted descending (0 for pruned constant cols)."""
        if not self._models or self._active_cols is None:
            raise RuntimeError("Surrogate must be fit before querying feature_importances")
        avg_active = np.mean([rf.feature_importances_ for rf in self._models], axis=0)
        full = np.zeros(self._n_full_features, dtype=np.float64)
        full[self._active_cols] = avg_active
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"f{i}" for i in range(full.size)]
        )
        pairs = [(names[i], float(full[i])) for i in range(full.size)]
        pairs.sort(key=lambda kv: kv[1], reverse=True)
        return pairs

    def per_output_feature_importances(self) -> list[np.ndarray]:
        """Return per-output full-space feature importance vectors (length `n_outputs`).

        When per-output forests are fit (`len(_models) == _n_outputs`), each objective k gets
        its own exact importance vector so shape-specific knobs are never masked by averaging.
        """
        if not self._models or self._active_cols is None:
            raise RuntimeError("Surrogate must be fit before querying feature_importances")
        if len(self._models) == self._n_outputs:
            out: list[np.ndarray] = []
            for rf in self._models:
                full = np.zeros(self._n_full_features, dtype=np.float64)
                full[self._active_cols] = rf.feature_importances_
                out.append(full)
            return out
        avg_active = np.mean([rf.feature_importances_ for rf in self._models], axis=0)
        full = np.zeros(self._n_full_features, dtype=np.float64)
        full[self._active_cols] = avg_active
        return [full.copy() for _ in range(self._n_outputs)]


class LaplaceFeasibility:
    """Laplace-smoothed Random Forest feasibility classifier for EIC = EI * P_smooth(feasible).

    Inactive (returns 1.0) until at least one feasible and one infeasible point are observed.
    Smoothing `(T * p_raw + prior) / (T + 2 * prior)` prevents a single tree's zero-probability
    prediction from permanently zeroing out promising boundary regions.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        min_samples_leaf: int = 1,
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
        self._active_cols: np.ndarray | None = None

    def fit(self, X: np.ndarray, feasible: np.ndarray, *, seed: int = 0) -> None:
        y = np.asarray(feasible, dtype=np.int32)
        if y.size == 0 or np.all(y == 1) or np.all(y == 0):
            self._clf = None
            self._active = False
            self._active_cols = None
            return
        span = np.ptp(X, axis=0)
        active = np.where(span > 1e-12)[0]
        if active.size == 0:
            self._clf = None
            self._active = False
            self._active_cols = None
            return
        self._active_cols = active
        resolved_mf: str | float | int | None = self.max_features
        if resolved_mf == "auto":
            resolved_mf = 0.5 if len(active) > WIDE_FEATURE_THRESHOLD else "sqrt"
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=resolved_mf,
            random_state=seed,
            n_jobs=self.n_jobs,
        )
        clf.fit(X[:, active], y)
        self._clf = clf
        self._active = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return Laplace-smoothed feasibility probabilities of shape (N,)."""
        if not self._active or self._clf is None or self._active_cols is None:
            return np.ones(X.shape[0], dtype=np.float64)
        classes = list(self._clf.classes_)
        pos_idx = classes.index(1)
        p_raw = self._clf.predict_proba(X[:, self._active_cols])[:, pos_idx]
        t = float(self.n_estimators)
        return (t * p_raw + self.prior) / (t + 2.0 * self.prior)
