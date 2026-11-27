"""Core ask/tell SMAC + Laplace-EIC + SAEA optimizer."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .acquisition import ExpectedImprovement, PortfolioEI
from .batch import BatchSelector
from .encoding import MixedEncoder
from .search import AutoSearch, CandidateSearch
from .space import Config, SearchSpace, canonical_key
from .store import JsonlStore
from .surrogate import (
    INFEASIBLE,
    Infeasible,
    LaplaceFeasibility,
    Observation,
    RandomForestSurrogate,
    is_infeasible,
)


class Optimizer:
    """Modular ask/tell surrogate optimizer with zero domain-specific modes.

    Supports scalar or vector outcomes, infeasibility classification, single or batch ask(n),
    async pending-evaluation tracking, optional context features for cross-problem transfer,
    cost-aware acquisition (`EI / cost`), and JSONL checkpoint/resume.
    """

    def __init__(
        self,
        space: SearchSpace,
        *,
        minimize: bool = True,
        encoder: MixedEncoder | None = None,
        surrogate: RandomForestSurrogate | None = None,
        feasibility: LaplaceFeasibility | None = None,
        acquisition: ExpectedImprovement | None = None,
        search: CandidateSearch | None = None,
        batch: BatchSelector | None = None,
        store: JsonlStore | None = None,
        n_init: int | None = None,
        min_feasible_for_model: int = 3,
        seed: int = 0,
    ) -> None:
        self.space = space
        self.minimize = bool(minimize)
        self.encoder = encoder if encoder is not None else MixedEncoder(space)
        self.surrogate = surrogate if surrogate is not None else RandomForestSurrogate()
        self.feasibility = feasibility if feasibility is not None else LaplaceFeasibility()
        self.acquisition = acquisition if acquisition is not None else PortfolioEI()
        self.search = search if search is not None else AutoSearch()
        self.batch = batch if batch is not None else BatchSelector()
        self.store = store

        default_init = max(8, min(20, 2 * len(space.params)))
        self.n_init = int(n_init) if n_init is not None else default_init
        self.min_feasible_for_model = int(min_feasible_for_model)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._fit_step = 0
        self._dirty = True
        self._feas_dirty = True

        self.observations: list[Observation] = []
        self._seen: set[tuple[Any, ...]] = set()
        self._pending: dict[tuple[Any, ...], tuple[Config, dict[str, Any] | None]] = {}
        self._n_outputs: int | None = None
        self._n_warm_start_total: int = 0
        self._n_warm_start_feasible: int = 0

        if self.store is not None:
            self._load_store()

    def _load_store(self) -> None:
        assert self.store is not None
        for rec in self.store.load():
            cfg = rec["config"]
            ctx = rec.get("context")
            if rec.get("feasible", False) and rec.get("score") is not None:
                outcome: Any = rec["score"]
            else:
                outcome = Infeasible(rec.get("reason", ""))
            self._record_one(cfg, outcome, ctx, persist=False)

    def _record_one(
        self,
        config: Config,
        outcome: Any,
        context: dict[str, Any] | None,
        *,
        persist: bool,
        warm_start: bool = False,
    ) -> None:
        key = canonical_key(config, context)
        self._pending.pop(key, None)
        self._seen.add(key)
        self._dirty = True
        self._feas_dirty = True
        if warm_start:
            self._n_warm_start_total += 1

        if context is not None:
            self.encoder.ensure_context_keys(context)

        if is_infeasible(outcome):
            reason = outcome.reason if isinstance(outcome, Infeasible) else "infeasible"
            obs = Observation(
                config=dict(config),
                context=dict(context) if context is not None else None,
                feasible=False,
                raw_score=None,
                loss=None,
                reason=reason,
            )
            self.observations.append(obs)
            if persist and self.store is not None:
                self.store.append(config, None, context=context, feasible=False, reason=reason)
            return

        raw = np.asarray(outcome, dtype=np.float64).reshape(-1)
        if self._n_outputs is None:
            self._n_outputs = raw.size
        elif raw.size != self._n_outputs:
            raise ValueError(
                f"Outcome vector length {raw.size} does not match previous length {self._n_outputs}"
            )
        loss = self.surrogate.to_loss(raw, minimize=self.minimize)
        obs = Observation(
            config=dict(config),
            context=dict(context) if context is not None else None,
            feasible=True,
            raw_score=raw,
            loss=loss,
        )
        self.observations.append(obs)
        if warm_start:
            self._n_warm_start_feasible += 1
        if persist and self.store is not None:
            saved = float(raw[0]) if raw.size == 1 else raw.tolist()
            self.store.append(config, saved, context=context, feasible=True)

    def tell(
        self,
        configs: Sequence[Config],
        outcomes: Sequence[Any],
        *,
        contexts: Sequence[dict[str, Any] | None] | None = None,
        warm_start: bool = False,
    ) -> None:
        """Record one or more evaluated (config, outcome) pairs.

        Pass `warm_start=True` for external prior seeds (e.g. winners carried over from another
        shape) so they inform the surrogate without consuming `n_init` fresh exploration slots.
        """
        if len(configs) != len(outcomes):
            raise ValueError("configs and outcomes must have equal length")
        if contexts is not None and len(contexts) != len(configs):
            raise ValueError("contexts must match configs length")
        for idx, (cfg, out) in enumerate(zip(configs, outcomes)):
            ctx = None if contexts is None else contexts[idx]
            self._record_one(cfg, out, ctx, persist=True, warm_start=warm_start)

    @property
    def feasible_observations(self) -> list[Observation]:
        return [o for o in self.observations if o.feasible]

    def _incumbent_loss(self, context: dict[str, Any] | None = None) -> np.ndarray:
        """Return per-component minimum internal loss (for a specific context if available)."""
        feas = self.feasible_observations
        if not feas:
            raise RuntimeError("No feasible observations recorded yet")
        if context is not None:
            ck = canonical_key({}, context)
            matching = [o for o in feas if o.context is not None and canonical_key({}, o.context) == ck]
            if matching:
                return np.min(np.stack([o.loss for o in matching], axis=0), axis=0)  # type: ignore[arg-type]
        return np.min(np.stack([o.loss for o in feas], axis=0), axis=0)  # type: ignore[arg-type]

    def _incumbent_worst_gap(
        self,
        best_loss: np.ndarray,
        context: dict[str, Any] | None = None,
    ) -> float:
        """Best observed worst-case gap max_k (loss_k - best_loss_k) for mode='min'."""
        feas = self.feasible_observations
        if context is not None:
            ck = canonical_key({}, context)
            matching = [o for o in feas if o.context is not None and canonical_key({}, o.context) == ck]
            if matching:
                feas = matching
        losses = np.stack([o.loss for o in feas], axis=0)  # type: ignore[arg-type]
        return float(np.min(np.max(losses - best_loss[None, :], axis=1)))

    def _sorted_elites(self, context: dict[str, Any] | None = None) -> list[Config]:
        feas = self.feasible_observations
        if not feas:
            return []
        mode = getattr(self.acquisition, "mode", "mean")

        def _gap_scalar(gaps: np.ndarray) -> float:
            if mode == "max":
                return float(np.min(gaps))
            if mode == "min":
                return float(np.max(gaps))
            return float(np.mean(gaps))

        if context is not None:
            target_ck = canonical_key({}, context)
            matching = [
                o for o in feas if o.context is not None and canonical_key({}, o.context) == target_ck
            ]
            if matching:
                best_loss = np.min(np.stack([o.loss for o in matching], axis=0), axis=0)  # type: ignore[arg-type]
                scores = [_gap_scalar(o.loss - best_loss) for o in matching]  # type: ignore[operator]
                order = np.argsort(scores)
                return [matching[int(i)].config for i in order]

        # When ranking globally across multiple contexts, normalize each observation relative to
        # its own context's incumbent so heterogeneous context scales (e.g. 3000 vs 1500 GFLOPS)
        # do not bias global elites toward easy contexts.
        has_contexts = any(o.context is not None for o in feas)
        if has_contexts:
            ctx_losses: dict[tuple[Any, ...], list[np.ndarray]] = {}
            for o in feas:
                assert o.loss is not None
                ck = canonical_key({}, o.context) if o.context is not None else ()
                ctx_losses.setdefault(ck, []).append(o.loss)
            ctx_best = {ck: np.min(np.stack(ls, axis=0), axis=0) for ck, ls in ctx_losses.items()}

            best_gap_by_cfg: dict[tuple[Any, ...], tuple[float, Config]] = {}
            for o in feas:
                assert o.loss is not None
                ck = canonical_key({}, o.context) if o.context is not None else ()
                gap = _gap_scalar(o.loss - ctx_best[ck])
                cfg_k = canonical_key(o.config)
                prev = best_gap_by_cfg.get(cfg_k)
                if prev is None or gap < prev[0]:
                    best_gap_by_cfg[cfg_k] = (gap, o.config)
            ranked = sorted(best_gap_by_cfg.values(), key=lambda kv: kv[0])
            return [cfg for _, cfg in ranked]

        best_loss = self._incumbent_loss(None)
        scores = [_gap_scalar(o.loss - best_loss) for o in feas]  # type: ignore[operator]
        order = np.argsort(scores)
        return [feas[int(i)].config for i in order]

    def best(self, context: dict[str, Any] | None = None) -> Observation | None:
        """Return the best feasible Observation (overall or for a given context)."""
        feas = self.feasible_observations
        if context is not None:
            ck = canonical_key({}, context)
            feas = [o for o in feas if o.context is not None and canonical_key({}, o.context) == ck]
        if not feas:
            return None
        best_loss = np.min(np.stack([o.loss for o in feas], axis=0), axis=0)  # type: ignore[arg-type]
        mode = getattr(self.acquisition, "mode", "mean")
        best_obs = feas[0]
        best_val = float("inf")
        for o in feas:
            assert o.loss is not None
            gaps = o.loss - best_loss
            val = float(np.max(gaps) if mode == "min" else (np.min(gaps) if mode == "max" else np.mean(gaps)))
            if val < best_val:
                best_val = val
                best_obs = o
        return best_obs

    def best_per_context(
        self,
        contexts: Sequence[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], Observation | None]]:
        """Return `(context, best_observation)` for each context in `contexts`."""
        return [(ctx, self.best(context=ctx)) for ctx in contexts]

    def _fit_models(
        self,
        extra_X: np.ndarray | None = None,
        extra_Y: np.ndarray | None = None,
        *,
        refit_feasibility: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit feasibility classifier and regression surrogate on current observations (+ optional fantasy)."""
        self._fit_step += 1
        fit_seed = self.seed + 1009 * self._fit_step

        all_cfgs = [o.config for o in self.observations]
        all_ctxs = [o.context for o in self.observations]
        X_all = self.encoder.transform(all_cfgs, all_ctxs)
        if refit_feasibility:
            y_feas = np.array([1 if o.feasible else 0 for o in self.observations], dtype=np.int32)
            self.feasibility.fit(X_all, y_feas, seed=fit_seed)
            self._feas_dirty = False

        feas_idx = [i for i, o in enumerate(self.observations) if o.feasible]
        X_feas = X_all[feas_idx]
        Y_feas = np.stack([self.observations[i].loss for i in feas_idx], axis=0)  # type: ignore[arg-type]

        if extra_X is not None and extra_Y is not None and extra_X.shape[0] > 0:
            X_train = np.vstack([X_feas, extra_X])
            Y_train = np.vstack([Y_feas, extra_Y])
        else:
            X_train, Y_train = X_feas, Y_feas

        self.surrogate.fit(X_train, Y_train, seed=fit_seed)
        if extra_X is None:
            self._dirty = False
        return X_feas, Y_feas

    def predict(
        self,
        configs: Sequence[Config],
        *,
        contexts: Sequence[dict[str, Any] | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict `(score_mean, loss_std, p_feasible)` for unseen `(config, context)` inputs.

        Refits automatically if new observations have been recorded since the last fit.
        `score_mean` is returned on the user's raw score scale with shape `(N, K)`.
        """
        if not self.feasible_observations:
            raise RuntimeError("At least one feasible observation is required before predict()")
        if self._dirty or not self.surrogate._models:
            self._fit_models()
        X = self.encoder.transform(configs, contexts)
        loss_mean, loss_std = self.surrogate.predict(X)
        raw_mean = self.surrogate.from_loss(loss_mean, minimize=self.minimize)
        p_feas = self.feasibility.predict_proba(X)
        return raw_mean, loss_std, p_feas

    def feature_importances(self) -> list[tuple[str, float]]:
        """Return sorted `(feature_name, importance)` pairs from the fitted surrogate."""
        if not self.feasible_observations:
            return []
        if self._dirty or not self.surrogate._models:
            self._fit_models()
        return self.surrogate.feature_importances(self.encoder.feature_names)

    def summary(self, *, top_k_features: int = 8) -> dict[str, Any]:
        """Return a JSON-serializable summary of current optimization progress."""
        n_total = len(self.observations)
        n_feas = len(self.feasible_observations)
        n_infeas = n_total - n_feas
        reasons: dict[str, int] = {}
        for o in self.observations:
            if not o.feasible:
                key = o.reason or "infeasible"
                reasons[key] = reasons.get(key, 0) + 1

        best_obs = self.best()
        best_payload: dict[str, Any] | None = None
        if best_obs is not None and best_obs.raw_score is not None:
            score_val = (
                float(best_obs.raw_score[0])
                if best_obs.raw_score.size == 1
                else [float(x) for x in best_obs.raw_score]
            )
            best_payload = {
                "config": best_obs.config,
                "context": best_obs.context,
                "score": score_val,
            }

        imps: list[list[Any]] = []
        if n_feas >= self.min_feasible_for_model:
            imps = [[name, round(val, 4)] for name, val in self.feature_importances()[:top_k_features]]

        return {
            "total_evaluations": n_total,
            "feasible": n_feas,
            "infeasible": n_infeas,
            "feasible_rate": round(n_feas / n_total, 4) if n_total else 0.0,
            "infeasible_reasons": reasons,
            "best": best_payload,
            "top_features": imps,
        }

    def _excluded_for_context(self, context: dict[str, Any] | None) -> set[tuple[Any, ...]]:
        """Return config-only canonical keys already seen or pending for `context`."""
        if context is None:
            return set(self._seen) | set(self._pending.keys())
        target_ck = canonical_key({}, context)
        excluded: set[tuple[Any, ...]] = set()
        for o in self.observations:
            if o.context is not None and canonical_key({}, o.context) == target_ck:
                excluded.add(canonical_key(o.config))
        for cfg, ctx in self._pending.values():
            if ctx is not None and canonical_key({}, ctx) == target_ck:
                excluded.add(canonical_key(cfg))
        return excluded

    def _model_ready(self) -> bool:
        n_feas = len(self.feasible_observations)
        fresh_feas = n_feas - self._n_warm_start_feasible
        fresh_total = len(self.observations) - self._n_warm_start_total
        return n_feas >= self.min_feasible_for_model and (
            fresh_feas >= self.n_init or fresh_total >= 2 * self.n_init
        )

    def ask(
        self,
        n: int = 1,
        *,
        context: dict[str, Any] | None = None,
    ) -> list[Config]:
        """Propose up to `n` unseen valid configs for `context` (and mark them pending)."""
        if n <= 0:
            return []
        if context is not None:
            self.encoder.ensure_context_keys(context)

        excluded = self._excluded_for_context(context)

        if not self._model_ready():
            if self.observations and any(not o.feasible for o in self.observations) and any(
                o.feasible for o in self.observations
            ):
                if self._feas_dirty:
                    all_cfgs = [o.config for o in self.observations]
                    all_ctxs = [o.context for o in self.observations]
                    X_all = self.encoder.transform(all_cfgs, all_ctxs)
                    y_feas = np.array([1 if o.feasible else 0 for o in self.observations], dtype=np.int32)
                    self._fit_step += 1
                    self.feasibility.fit(X_all, y_feas, seed=self.seed + self._fit_step)
                    self._feas_dirty = False
                pool = self.space.sample_stratified(
                    max(n * 8, 64), self._rng, exclude=excluded, validate=False
                )
                if pool:
                    ctxs = [context] * len(pool) if context is not None else None
                    p_feas = self.feasibility.predict_proba(self.encoder.transform(pool, ctxs))
                    probs = p_feas / np.sum(p_feas)
                    order = self._rng.choice(len(pool), size=len(pool), replace=False, p=probs)
                    picked: list[Config] = []
                    for i in order:
                        cfg = pool[int(i)]
                        if self.space.is_valid(cfg):
                            picked.append(cfg)
                            if len(picked) >= n:
                                break
                    self._mark_pending(picked, context)
                    return picked
            picked = self.space.sample_stratified(n, self._rng, exclude=excluded, validate=True)
            self._mark_pending(picked, context)
            return picked

        pending_cfgs = [cfg for cfg, _ in self._pending.values()]
        pending_ctxs = [ctx for _, ctx in self._pending.values()]
        X_feas, Y_feas = self._fit_models(refit_feasibility=self._feas_dirty)
        fantasy_X_list: list[np.ndarray] = []
        fantasy_Y_list: list[np.ndarray] = []

        if pending_cfgs:
            X_pend = self.encoder.transform(pending_cfgs, pending_ctxs)
            mu_pend, _ = self.surrogate.predict(X_pend)
            if self.batch.liar == "worst":
                worst_y = np.max(Y_feas, axis=0, keepdims=True)
                y_pend = np.repeat(worst_y, X_pend.shape[0], axis=0)
            else:
                y_pend = mu_pend
            fantasy_X_list.append(X_pend)
            fantasy_Y_list.append(y_pend)
            self._fit_models(
                np.vstack(fantasy_X_list),
                np.vstack(fantasy_Y_list),
                refit_feasibility=False,
            )

        best_loss = self._incumbent_loss(context)
        best_scalar_val = self._incumbent_worst_gap(best_loss, context)
        elites = self._sorted_elites(context)

        if n == 1:
            picked = self._propose_one(
                excluded=excluded,
                elites=elites,
                best_loss=best_loss,
                best_scalar=best_scalar_val,
                context=context,
            )
            self._mark_pending(picked, context)
            return picked

        strategy = self.batch.resolve(n)
        if strategy == "constant_liar":
            picked = self._ask_constant_liar(
                n=n,
                excluded=excluded,
                elites=elites,
                best_loss=best_loss,
                best_scalar=best_scalar_val,
                context=context,
                Y_feas=Y_feas,
                fantasy_X_list=fantasy_X_list,
                fantasy_Y_list=fantasy_Y_list,
            )
        else:
            picked = self._ask_thompson(
                n=n,
                excluded=excluded,
                elites=elites,
                best_loss=best_loss,
                context=context,
            )

        self._mark_pending(picked, context)
        return picked

    def _propose_one(
        self,
        *,
        excluded: set[tuple[Any, ...]],
        elites: Sequence[Config],
        best_loss: np.ndarray,
        best_scalar: float,
        context: dict[str, Any] | None,
    ) -> list[Config]:
        def score_fn(cfgs: Sequence[Config]) -> np.ndarray:
            ctxs = [context] * len(cfgs) if context is not None else None
            X = self.encoder.transform(cfgs, ctxs)
            p_feas = self.feasibility.predict_proba(X)
            return self.acquisition.score(
                self.surrogate,
                X,
                best_loss,
                p_feas,
                configs=cfgs,
                contexts=ctxs,
                best_scalar=np.full(len(cfgs), best_scalar, dtype=np.float64),
            )

        ranked = self.search.propose(
            self.space,
            score_fn,
            n_return=1,
            exclude=excluded,
            elites=elites,
            rng=self._rng,
        )
        return [ranked[0][0]] if ranked else []

    def _ask_constant_liar(
        self,
        *,
        n: int,
        excluded: set[tuple[Any, ...]],
        elites: Sequence[Config],
        best_loss: np.ndarray,
        best_scalar: float,
        context: dict[str, Any] | None,
        Y_feas: np.ndarray,
        fantasy_X_list: list[np.ndarray],
        fantasy_Y_list: list[np.ndarray],
    ) -> list[Config]:
        picked: list[Config] = []
        local_excluded = set(excluded)
        worst_y = np.max(Y_feas, axis=0, keepdims=True)
        # SMAC3 interleaved RandomDesign: reserve a small feasibility-weighted exploration slice
        # in multi-slot batches (e.g. 1/8 when explore_frac=0.125) to guarantee basin escape.
        n_explore = (
            min(n - 1, int(round(n * self.batch.explore_frac)))
            if n >= 4 and self.batch.explore_frac > 0.0
            else 0
        )
        n_eic = n - n_explore

        for slot in range(n_eic):
            one = self._propose_one(
                excluded=local_excluded,
                elites=elites,
                best_loss=best_loss,
                best_scalar=best_scalar,
                context=context,
            )
            if not one:
                break
            cfg = one[0]
            picked.append(cfg)
            local_excluded.add(canonical_key(cfg))
            if slot + 1 < n_eic:
                ctxs = [context] if context is not None else None
                X_new = self.encoder.transform([cfg], ctxs)
                if self.batch.liar == "worst":
                    Y_new = worst_y
                else:
                    Y_new, _ = self.surrogate.predict(X_new)
                fantasy_X_list.append(X_new)
                fantasy_Y_list.append(Y_new)
                self._fit_models(
                    np.vstack(fantasy_X_list),
                    np.vstack(fantasy_Y_list),
                    refit_feasibility=False,
                )

        if n_explore > 0 and len(picked) < n:
            need = n - len(picked)
            raw_pool = self.space.sample_stratified(
                max(need * 16, 48), self._rng, exclude=local_excluded, validate=False
            )
            if raw_pool:
                ctxs = [context] * len(raw_pool) if context is not None else None
                p_feas = np.maximum(
                    self.feasibility.predict_proba(self.encoder.transform(raw_pool, ctxs)),
                    1e-6,
                )
                probs = p_feas / np.sum(p_feas)
                order = self._rng.choice(len(raw_pool), size=len(raw_pool), replace=False, p=probs)
                for i in order:
                    cfg = raw_pool[int(i)]
                    if self.space.is_valid(cfg):
                        picked.append(cfg)
                        local_excluded.add(canonical_key(cfg))
                        if len(picked) >= n:
                            break
        return picked

    def _ask_thompson(
        self,
        *,
        n: int,
        excluded: set[tuple[Any, ...]],
        elites: Sequence[Config],
        best_loss: np.ndarray,
        context: dict[str, Any] | None,
    ) -> list[Config]:
        """Fast O(1)-fit batch selection: EIC candidate pool + per-slot random RF tree draws."""
        pool_target = max(n * 6, 192)

        def eic_score_fn(cfgs: Sequence[Config]) -> np.ndarray:
            ctxs = [context] * len(cfgs) if context is not None else None
            X = self.encoder.transform(cfgs, ctxs)
            p_feas = self.feasibility.predict_proba(X)
            return self.acquisition.score(
                self.surrogate,
                X,
                best_loss,
                p_feas,
                configs=cfgs,
                contexts=ctxs,
            )

        ranked = self.search.propose(
            self.space,
            eic_score_fn,
            n_return=pool_target,
            exclude=excluded,
            elites=elites,
            rng=self._rng,
        )
        if not ranked:
            return []
        pool = [c for c, _ in ranked]
        if len(pool) <= n:
            return pool

        ctxs = [context] * len(pool) if context is not None else None
        X_pool = self.encoder.transform(pool, ctxs)
        trees = self.surrogate.predict_trees(X_pool)  # (T, M, K)
        p_feas = self.feasibility.predict_proba(X_pool)
        costs = (
            np.ones(len(pool), dtype=np.float64)
            if self.acquisition.cost_fn is None
            else np.maximum(
                np.asarray(self.acquisition.cost_fn(pool, ctxs), dtype=np.float64),
                1e-12,
            )
        )
        mode = getattr(self.acquisition, "mode", "mean")
        n_trees = trees.shape[0]
        n_comp = trees.shape[2]

        # Reserve a small exploration slice (SMAC-style random immigrants, feasibility-weighted)
        # so large batches always keep discovering unseen basins instead of collapsing on elites.
        n_explore = 0
        if self.batch.explore_frac > 0.0 and n >= 4:
            n_explore = max(1, int(round(n * self.batch.explore_frac)))
            n_explore = min(n_explore, n - 1)
        n_exploit = n - n_explore

        # Normalized feature coordinates for farthest-point tie-breaking across constant RF leaves.
        span = np.ptp(X_pool, axis=0)
        span = np.where(span > 1e-12, span, 1.0)
        X_norm = (X_pool - np.min(X_pool, axis=0)) / span

        chosen_indices = [0]
        available = np.ones(len(pool), dtype=bool)
        available[0] = False
        min_dist = np.linalg.norm(X_norm - X_norm[0], axis=1)

        for slot in range(1, n_exploit):
            if not np.any(available):
                break
            t_idx = int(self._rng.integers(n_trees))
            gains = best_loss[None, :] - trees[t_idx]  # (M, K)
            if n_comp == 1:
                raw_gain = gains[:, 0]
            elif mode == "max":
                raw_gain = gains[:, (slot - 1) % n_comp]
            elif mode == "min":
                raw_gain = gains.min(axis=1)
            else:
                raw_gain = gains.mean(axis=1)
            shifted = raw_gain - np.min(raw_gain) + 1e-6
            utility = shifted * p_feas / costs
            utility[~available] = -np.inf

            max_u = float(np.max(utility))
            tied = np.where(available & (utility >= max_u - 1e-9 * max(1.0, abs(max_u))))[0]
            if tied.size > 1:
                best_i = int(tied[int(np.argmax(min_dist[tied]))])
            else:
                best_i = int(np.argmax(utility))
            available[best_i] = False
            chosen_indices.append(best_i)
            dists = np.linalg.norm(X_norm - X_norm[best_i], axis=1)
            min_dist = np.minimum(min_dist, dists)

        picked = [pool[i] for i in chosen_indices]
        if n_explore > 0:
            used_keys = set(excluded) | {canonical_key(c) for c in picked}
            explore_pool = self.space.sample_stratified(
                max(n_explore * 16, 48),
                self._rng,
                exclude=used_keys,
                validate=False,
            )
            if explore_pool:
                e_ctxs = [context] * len(explore_pool) if context is not None else None
                e_p_feas = np.maximum(
                    self.feasibility.predict_proba(self.encoder.transform(explore_pool, e_ctxs)),
                    1e-6,
                )
                probs = e_p_feas / np.sum(e_p_feas)
                order = self._rng.choice(len(explore_pool), size=len(explore_pool), replace=False, p=probs)
                for idx in order:
                    cand = explore_pool[int(idx)]
                    ck = canonical_key(cand)
                    if ck not in used_keys and self.space.is_valid(cand):
                        picked.append(cand)
                        used_keys.add(ck)
                        if len(picked) >= n:
                            break
            # Fall back to remaining Thompson pool if the space has few unseen points left.
            while len(picked) < n and np.any(available):
                rem = np.where(available)[0]
                best_i = int(rem[int(np.argmax(min_dist[rem]))])
                available[best_i] = False
                picked.append(pool[best_i])

        return picked

    def _multi_context_model_ready(self, n_contexts: int) -> bool:
        """Gate surrogate fitting on both pair observations and unique config diversity."""
        if not self._model_ready():
            return False
        if n_contexts < 2:
            return True
        # Shared-anchor warmup evaluates each anchor across multiple contexts; require enough
        # distinct configs before trusting the surrogate + feasibility forest so an unlucky
        # first round of 3-4 anchors cannot lock out entire tile/parameter regimes.
        min_unique_feas = max(self.min_feasible_for_model, min(self.n_init, 12))
        unique_feas = {canonical_key(o.config) for o in self.feasible_observations}
        if len(unique_feas) >= min_unique_feas:
            return True
        unique_total = {canonical_key(o.config) for o in self.observations}
        return len(unique_total) >= 2 * min_unique_feas

    def ask_multi_context(
        self,
        contexts: Sequence[dict[str, Any]],
        n: int = 1,
        *,
        candidates_per_context: int = 64,
        max_per_context: int | None = None,
    ) -> list[tuple[Config, dict[str, Any]]]:
        """Jointly select `n` highest-EIC (config, context) pairs across a grid of contexts.

        Combines cheap cached configs already evaluated on other contexts with newly mutated or
        sampled configs in large spaces, scored uniformly under `acquisition.score(...)`.
        """
        if not contexts or n <= 0:
            return []
        for ctx in contexts:
            self.encoder.ensure_context_keys(ctx)

        if not self._multi_context_model_ready(len(contexts)):
            out: list[tuple[Config, dict[str, Any]]] = []
            ctx_order = [contexts[int(i)] for i in self._rng.permutation(len(contexts))]
            ctx_cursor = 0
            # Never broadcast an unverified config across multiple contexts during warmup (a single
            # spill or compile failure would waste multiple slots). Instead:
            # 1. Reuse already-verified feasible configs on new contexts (shared-anchor deconfounding
            #    with zero wasted spill retries, up to half the batch when feasible anchors exist).
            # 2. Fill the rest with distinct stratified fresh configs (1 context each) so Round 1
            #    achieves maximum unique-config diversity across all parameter regimes.
            feasible_anchors: list[Config] = []
            seen_feas: set[tuple[Any, ...]] = set()
            for o in self.feasible_observations:
                ck = canonical_key(o.config)
                if ck not in seen_feas:
                    seen_feas.add(ck)
                    feasible_anchors.append(o.config)
            if len(contexts) >= 2 and feasible_anchors and n >= 4:
                n_anchor_slots = min(n // 2, len(feasible_anchors))
                perm = self._rng.permutation(len(feasible_anchors))
                for idx_a in perm:
                    if len(out) >= n_anchor_slots:
                        break
                    anchor = feasible_anchors[int(idx_a)]
                    for _ in range(len(ctx_order)):
                        ctx = ctx_order[ctx_cursor % len(ctx_order)]
                        ctx_cursor += 1
                        if canonical_key(anchor) in self._excluded_for_context(ctx):
                            continue
                        out.append((anchor, ctx))
                        self._mark_pending([anchor], ctx)
                        break

            # Cap fresh unverified compiles in Round 1 (e.g. 16) so initial compilation stays
            # fast while still giving broad stratified coverage across all parameter regimes.
            target_n = min(n, 16) if (len(contexts) >= 2 and not feasible_anchors) else n
            need_fresh = target_n - len(out)
            if need_fresh > 0:
                existing_cfgs = {canonical_key(o.config) for o in self.observations}
                existing_cfgs |= {canonical_key(c) for c, _ in out}
                fresh_cfgs = self.space.sample_stratified(
                    need_fresh, self._rng, exclude=existing_cfgs, validate=True
                )
                for cand in fresh_cfgs:
                    if len(out) >= target_n:
                        break
                    for _ in range(len(ctx_order)):
                        ctx = ctx_order[ctx_cursor % len(ctx_order)]
                        ctx_cursor += 1
                        if canonical_key(cand) in self._excluded_for_context(ctx):
                            continue
                        out.append((cand, ctx))
                        self._mark_pending([cand], ctx)
                        break

            # Top up if the space has few unseen configs left.
            idx = 0
            while len(out) < target_n and idx < target_n * 4:
                ctx = ctx_order[idx % len(ctx_order)]
                idx += 1
                excluded = self._excluded_for_context(ctx)
                picked = self.space.sample(1, self._rng, exclude=excluded, validate=True)
                if not picked:
                    break
                out.append((picked[0], ctx))
                self._mark_pending(picked, ctx)
            return out

        self._fit_models()

        cached_by_key: dict[tuple[Any, ...], Config] = {}
        for o in self.feasible_observations:
            ck_cfg = canonical_key(o.config)
            if ck_cfg not in cached_by_key:
                cached_by_key[ck_cfg] = o.config
        cached_configs = list(cached_by_key.values())

        all_cfgs: list[Config] = []
        all_ctxs: list[dict[str, Any]] = []
        best_losses: list[np.ndarray] = []
        best_scalars: list[float] = []

        enumerated = self.space.enumerate(max_size=4000)
        global_elites = self._sorted_elites(None)

        for ctx in contexts:
            excluded = self._excluded_for_context(ctx)
            unseen: list[Config] = []
            local_seen = set(excluded)

            for c in cached_configs:
                ck_c = canonical_key(c)
                if ck_c not in local_seen:
                    local_seen.add(ck_c)
                    unseen.append(c)

            if enumerated is not None:
                rem = [c for c in enumerated if canonical_key(c) not in local_seen]
                budget_new = max(len(rem), candidates_per_context) if len(rem) <= 1024 else max(0, candidates_per_context)
                if len(rem) > budget_new:
                    sel = self._rng.choice(len(rem), size=budget_new, replace=False)
                    rem = [rem[int(i)] for i in sel]
                unseen.extend(rem)
            else:
                elites = self._sorted_elites(ctx) or global_elites
                if elites:
                    # Include 1-coordinate local neighbors of the incumbent so high-cardinality
                    # knobs (e.g. MatrixInstruction tiles) are systematically scored alongside
                    # the best known pipeline parameters instead of relying on random mutation luck.
                    for nb in self.space.local_neighbors(elites[0], self._rng):
                        ck_c = canonical_key(nb)
                        if ck_c not in local_seen and self.space.passes_pre_filter(nb):
                            local_seen.add(ck_c)
                            unseen.append(nb)
                n_mut = max(8, candidates_per_context // 2)
                if elites:
                    top_k = elites[: min(16, len(elites))]
                    for _ in range(n_mut):
                        p1 = top_k[int(self._rng.integers(len(top_k)))]
                        if len(top_k) >= 2 and self._rng.random() < 0.6:
                            p2 = top_k[int(self._rng.integers(len(top_k)))]
                            cand = self.space.crossover(p1, p2, self._rng)
                        else:
                            cand = dict(p1)
                        cand = self.space.mutate(cand, self._rng, 0.18)
                        ck_c = canonical_key(cand)
                        if ck_c not in local_seen and self.space.passes_pre_filter(cand):
                            local_seen.add(ck_c)
                            unseen.append(cand)
                n_rand = max(8, candidates_per_context - n_mut)
                fresh = self.space.sample_stratified(
                    n_rand, self._rng, exclude=local_seen, validate=False
                )
                for cand in fresh:
                    ck_c = canonical_key(cand)
                    if ck_c not in local_seen:
                        local_seen.add(ck_c)
                        unseen.append(cand)

            if not unseen:
                continue

            ck = canonical_key({}, ctx)
            matching = [
                o
                for o in self.feasible_observations
                if o.context is not None and canonical_key({}, o.context) == ck
            ]
            if matching:
                inc_loss = np.min(np.stack([o.loss for o in matching], axis=0), axis=0)  # type: ignore[arg-type]
                inc_scalar = float(
                    np.min(np.max(np.stack([o.loss for o in matching], axis=0) - inc_loss[None, :], axis=1))  # type: ignore[arg-type]
                )
            else:
                X_ctx = self.encoder.transform(unseen, [ctx] * len(unseen))
                mu_ctx, _ = self.surrogate.predict(X_ctx)
                inc_loss = np.median(mu_ctx, axis=0)
                inc_scalar = 0.0

            for cfg in unseen:
                all_cfgs.append(cfg)
                all_ctxs.append(ctx)
                best_losses.append(inc_loss)
                best_scalars.append(inc_scalar)

        if not all_cfgs:
            return []

        X_joint = self.encoder.transform(all_cfgs, all_ctxs)
        p_feas = self.feasibility.predict_proba(X_joint)
        scores = self.acquisition.score(
            self.surrogate,
            X_joint,
            np.stack(best_losses, axis=0),
            p_feas,
            configs=all_cfgs,
            contexts=all_ctxs,
            best_scalar=np.asarray(best_scalars, dtype=np.float64),
        )

        # Reserve an unseen discovery slice (`n_discover`) split between model-guided high-EI
        # new configs and genuine stratified random exploration (SMAC3 interleaved RandomDesign)
        # so multi-context search can never lock out an entire region on early false negatives.
        n_discover = 0
        if self.batch.explore_frac > 0.0 and n >= 4:
            n_discover = max(1, int(round(n * self.batch.explore_frac)))
            n_discover = min(n_discover, n - 1)
        n_rand_explore = 1 if n_discover >= 2 else (1 if (n_discover == 1 and self._rng.random() < 0.5) else 0)
        n_model_discover = n_discover - n_rand_explore
        n_joint = n - n_discover

        order = np.argsort(-scores)
        chosen: list[tuple[Config, dict[str, Any]]] = []
        chosen_keys: set[tuple[Any, ...]] = set()
        per_ctx_count: dict[tuple[Any, ...], int] = {}
        unseen_cfg_chosen: set[tuple[Any, ...]] = set()

        def _try_add_pair(cfg: Config, ctx: dict[str, Any], *, require_unseen: bool = False) -> bool:
            cfg_key = canonical_key(cfg)
            if require_unseen and cfg_key in cached_by_key:
                return False
            # Never broadcast an untested/uncompiled config across multiple contexts in the same
            # batch; evaluate it on 1 context first so spills or duds do not waste multiple slots.
            if cfg_key not in cached_by_key and cfg_key in unseen_cfg_chosen:
                return False
            ctx_key = canonical_key({}, ctx)
            if max_per_context is not None and per_ctx_count.get(ctx_key, 0) >= max_per_context:
                return False
            pair_key = canonical_key(cfg, ctx)
            if pair_key in chosen_keys or pair_key in self._pending:
                return False
            if cfg_key in self._excluded_for_context(ctx):
                return False
            if not self.space.is_valid(cfg):
                return False
            chosen_keys.add(pair_key)
            if cfg_key not in cached_by_key:
                unseen_cfg_chosen.add(cfg_key)
            per_ctx_count[ctx_key] = per_ctx_count.get(ctx_key, 0) + 1
            chosen.append((cfg, ctx))
            self._mark_pending([cfg], ctx)
            return True

        def _try_add(idx: int, *, require_unseen: bool = False) -> bool:
            return _try_add_pair(all_cfgs[idx], all_ctxs[idx], require_unseen=require_unseen)

        # 1. Joint EI/cost slots (mixes cheap cached cross-shape transfers + high-EI new configs).
        for idx in order:
            _try_add(int(idx), require_unseen=False)
            if len(chosen) >= n_joint:
                break

        # 2. Model-guided discovery slots (top-ranked unseen configs by EI/cost).
        target_after_model = n_joint + n_model_discover
        if len(chosen) < target_after_model:
            for idx in order:
                _try_add(int(idx), require_unseen=True)
                if len(chosen) >= target_after_model:
                    break

        # 3. Genuine stratified random exploration slots (unweighted by surrogate/feasibility
        # so early false-negative spill beliefs can always be corrected).
        if n_rand_explore > 0 and len(chosen) < n:
            known_cfgs = set(cached_by_key.keys()) | unseen_cfg_chosen
            known_cfgs |= {canonical_key(o.config) for o in self.observations}
            rand_cands = self.space.sample_stratified(
                max(n_rand_explore * 8, 24),
                self._rng,
                exclude=known_cfgs,
                validate=False,
            )
            ctx_perm = [contexts[int(i)] for i in self._rng.permutation(len(contexts))]
            ctx_pos = 0
            for cand in rand_cands:
                if len(chosen) >= n:
                    break
                for _ in range(len(ctx_perm)):
                    ctx = ctx_perm[ctx_pos % len(ctx_perm)]
                    ctx_pos += 1
                    if _try_add_pair(cand, ctx, require_unseen=True):
                        break

        # 4. Top up from any remaining valid ranked pairs if unseen pool is exhausted.
        if len(chosen) < n:
            for idx in order:
                _try_add(int(idx), require_unseen=False)
                if len(chosen) >= n:
                    break

        return chosen

    def _mark_pending(self, configs: Sequence[Config], context: dict[str, Any] | None) -> None:
        for cfg in configs:
            self._pending[canonical_key(cfg, context)] = (
                dict(cfg),
                dict(context) if context is not None else None,
            )

    def run(
        self,
        evaluate: Callable[[Sequence[Config]], Sequence[Any]],
        *,
        budget: int,
        batch_size: int = 1,
        context: dict[str, Any] | None = None,
    ) -> Observation | None:
        """Convenience loop wrapping ask/tell up to `budget` total evaluations."""
        while len(self.observations) < budget:
            step = min(batch_size, budget - len(self.observations))
            batch = self.ask(step, context=context)
            if not batch:
                break
            outcomes = evaluate(batch)
            ctxs = [context] * len(batch) if context is not None else None
            self.tell(batch, outcomes, contexts=ctxs)
        return self.best(context=context)
