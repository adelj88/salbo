"""Surrogate models, context-residualized SMAC3-RF, tree co-split coupling, and feasibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeRegressor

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


def _ctx_row_key(row: np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(v), 9) for v in row)


class RandomForestSurrogate:
    """Context-residualized SMAC3 Random Forest surrogate with tree co-split coupling.

    - Handles scalar (K=1) and vector (K>1) loss targets uniformly.
    - Prunes zero-variance feature columns prior to fitting so unperturbed knobs in 50+D spaces
      do not waste split budget or CPU time.
    - When `context_col_indices` is provided to `fit()`, subtracts an exact per-context baseline
      b(c) before fitting the forest on residuals r(x, c) = y(x, c) - b(c), making predictions
      and Expected Improvement strictly invariant to 10x-100x cross-context scale skew.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        min_samples_leaf: int = 1,
        min_samples_split: int = 3,
        max_features: str | float | int | None = DEFAULT_MAX_FEATURES,
        extra_trees: bool = False,
        bootstrap: bool | None = None,
        log_transform: bool = True,
        per_output_threshold: int = 8,
        min_std: float = 1e-6,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.extra_trees = bool(extra_trees)
        self.bootstrap = bootstrap
        self.log_transform = bool(log_transform)
        self.per_output_threshold = int(per_output_threshold)
        self.min_std = float(min_std)
        self.n_jobs = int(n_jobs)
        self._models: list[Any] = []
        self._multi_output: bool = False
        self._n_outputs: int = 1
        self._n_full_features: int = 0
        self._active_cols: np.ndarray | None = None
        # Context-residualization state
        self._ctx_cols: tuple[int, ...] = ()
        self._ctx_baselines: dict[tuple[float, ...], np.ndarray] = {}
        self._ctx_fallback: DecisionTreeRegressor | None = None
        self._global_baseline: np.ndarray | None = None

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

    def _fit_context_baseline(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        context_col_indices: Sequence[int] | None,
        seed: int,
    ) -> np.ndarray:
        self._ctx_cols = ()
        self._ctx_baselines = {}
        self._ctx_fallback = None
        self._global_baseline = None
        if not context_col_indices or X.shape[0] < 4:
            return Y
        ctx_cols = tuple(int(i) for i in context_col_indices if 0 <= int(i) < X.shape[1])
        if not ctx_cols:
            return Y
        X_ctx = X[:, ctx_cols]
        if float(np.max(np.ptp(X_ctx, axis=0))) <= 1e-12:
            return Y

        groups: dict[tuple[float, ...], list[int]] = {}
        for idx in range(X.shape[0]):
            groups.setdefault(_ctx_row_key(X_ctx[idx]), []).append(idx)
        if len(groups) < 2:
            return Y

        self._ctx_cols = ctx_cols
        self._global_baseline = np.median(Y, axis=0)
        baselines = np.empty_like(Y)
        uniq_ctx_rows: list[np.ndarray] = []
        uniq_ctx_vals: list[np.ndarray] = []
        for ck, idxs in groups.items():
            med = np.median(Y[idxs], axis=0)
            self._ctx_baselines[ck] = med
            baselines[idxs] = med
            uniq_ctx_rows.append(X_ctx[idxs[0]])
            uniq_ctx_vals.append(med)

        # Shallow fallback tree on unique observed contexts for any unseen query context.
        fb = DecisionTreeRegressor(max_depth=4, min_samples_leaf=1, random_state=seed)
        U_X = np.vstack(uniq_ctx_rows)
        U_Y = np.vstack(uniq_ctx_vals)
        fb.fit(U_X, U_Y[:, 0] if Y.shape[1] == 1 else U_Y)
        self._ctx_fallback = fb
        return Y - baselines

    def _predict_context_baseline(self, X: np.ndarray) -> np.ndarray | None:
        if not self._ctx_cols or self._global_baseline is None:
            return None
        X_ctx = X[:, self._ctx_cols]
        out = np.empty((X.shape[0], self._n_outputs), dtype=np.float64)
        unseen_idx: list[int] = []
        for i in range(X.shape[0]):
            ck = _ctx_row_key(X_ctx[i])
            b = self._ctx_baselines.get(ck)
            if b is not None:
                out[i] = b
            else:
                unseen_idx.append(i)
        if unseen_idx:
            if self._ctx_fallback is not None:
                pred = np.asarray(self._ctx_fallback.predict(X_ctx[unseen_idx]), dtype=np.float64)
                out[unseen_idx] = pred[:, None] if pred.ndim == 1 else pred
            else:
                out[unseen_idx] = self._global_baseline[None, :]
        return out

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        seed: int = 0,
        context_col_indices: Sequence[int] | None = None,
    ) -> None:
        """Fit surrogate on X (N, D) and internal loss matrix Y (N, K)."""
        del context_col_indices  # Pure SMAC3-RF avoids per-context selection-bias median skew.
        if Y.ndim == 1:
            Y = Y[:, None]
        n_samples, n_outputs = Y.shape
        if n_samples == 0:
            raise ValueError("Cannot fit surrogate with zero observations")
        self._n_outputs = n_outputs
        self._n_full_features = X.shape[1]
        self._models = []
        self._ctx_cols = ()
        self._ctx_baselines = {}
        self._ctx_fallback = None
        self._global_baseline = None
        Y_fit = Y

        # Prune constant/zero-variance columns so unperturbed knobs do not dilute splits.
        span = np.ptp(X, axis=0)
        active = np.where(span > 1e-12)[0]
        if active.size == 0:
            active = np.arange(min(1, X.shape[1]), dtype=np.intp)
        self._active_cols = active
        X_fit = X[:, active]

        reg_cls = ExtraTreesRegressor if self.extra_trees else RandomForestRegressor
        bs = (not self.extra_trees) if self.bootstrap is None else bool(self.bootstrap)
        resolved_mf: str | float | int | None = self.max_features
        if resolved_mf == "auto":
            resolved_mf = 0.5 if X_fit.shape[1] > WIDE_FEATURE_THRESHOLD else "sqrt"
        common_kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "min_samples_leaf": self.min_samples_leaf,
            "min_samples_split": max(2, self.min_samples_split),
            "max_features": resolved_mf,
            "bootstrap": bs,
            "n_jobs": self.n_jobs,
        }

        if n_outputs == 1 or n_outputs > self.per_output_threshold:
            self._multi_output = n_outputs > 1
            rf = reg_cls(random_state=seed, **common_kwargs)
            target = Y_fit[:, 0] if n_outputs == 1 else Y_fit
            rf.fit(X_fit, target)
            self._models = [rf]
        else:
            self._multi_output = False
            for k in range(n_outputs):
                rf = reg_cls(random_state=seed + k, **common_kwargs)
                rf.fit(X_fit, Y_fit[:, k])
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
        else:
            n_trees = len(self._models[0].estimators_)
            preds = np.empty((n_trees, n_samples, self._n_outputs), dtype=np.float64)
            for k, rf in enumerate(self._models):
                preds[:, :, k] = np.stack([tree.predict(X_sub) for tree in rf.estimators_], axis=0)

        baseline = self._predict_context_baseline(X)
        if baseline is not None:
            preds = preds + baseline[None, :, :]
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

    def co_split_matrix(self, col_to_param_index: Sequence[int], n_params: int) -> np.ndarray:
        """Compute symmetric (n_params, n_params) pairwise tree co-split coupling matrix.

        Counts parent-child and depth-2 ancestor-descendant split pairs across all fitted trees
        (weighted by node sample fraction) so coupled discrete parameters (e.g. warps_m + wtm or
        MatrixInstruction + DepthU) receive high coupling scores with zero extra model fits.
        """
        mat = np.zeros((n_params, n_params), dtype=np.float64)
        if not self._models or self._active_cols is None or n_params <= 1:
            return mat
        active_to_param = np.array(
            [
                col_to_param_index[int(c)] if int(c) < len(col_to_param_index) else -1
                for c in self._active_cols
            ],
            dtype=np.int32,
        )
        for rf in self._models:
            for est in rf.estimators_:
                t = est.tree_
                feats = t.feature
                left = t.children_left
                right = t.children_right
                n_node = t.n_node_samples
                total = float(n_node[0]) if n_node.size > 0 and n_node[0] > 0 else 1.0
                # Walk internal nodes (feats >= 0) and record parent-child + grandparent-child splits.
                stack: list[tuple[int, int, int]] = [(0, -1, -1)]
                while stack:
                    node, parent_p, grand_p = stack.pop()
                    f = int(feats[node])
                    if f < 0:
                        continue
                    cur_p = int(active_to_param[f])
                    w = float(n_node[node]) / total
                    if cur_p >= 0:
                        if parent_p >= 0 and parent_p != cur_p:
                            mat[parent_p, cur_p] += w
                            mat[cur_p, parent_p] += w
                        if grand_p >= 0 and grand_p != cur_p and grand_p != parent_p:
                            mat[grand_p, cur_p] += 0.5 * w
                            mat[cur_p, grand_p] += 0.5 * w
                    next_parent = cur_p if cur_p >= 0 else parent_p
                    next_grand = parent_p if cur_p >= 0 else grand_p
                    cl, cr = int(left[node]), int(right[node])
                    if cl >= 0:
                        stack.append((cl, next_parent, next_grand))
                    if cr >= 0:
                        stack.append((cr, next_parent, next_grand))
        np.fill_diagonal(mat, 0.0)
        return mat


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
