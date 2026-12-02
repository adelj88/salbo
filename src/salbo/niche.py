"""Real-fitness MAP-Elites / Niche Genetic Archive and correlated per-tree SCBO Thompson."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .space import ChoiceParam, Config, SearchSpace, canonical_key, canonical_value
from .surrogate import Observation


NICHE_SINGLE_AXIS_CARDINALITY: int = 12


def select_scbo_thompson_index(
    raw_gain: np.ndarray,
    p_feas: np.ndarray,
    costs: np.ndarray,
    available: np.ndarray,
    min_dist: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """SCBO Constrained Thompson Sampling (Eriksson & Poloczek 2021, Alg. 1).

    Draws feasibility realizations `c_i ~ Bernoulli(p_feas[i])` over available candidates.
    Among candidates realized feasible, maximizes `raw_gain` (or cost-scaled positive
    improvement when costs vary), breaking RF leaf ties by farthest feature distance `min_dist`.
    Falls back to argmax `p_feas` only if none realize feasible.
    """
    avail_idx = np.where(available)[0]
    if avail_idx.size == 1:
        return int(avail_idx[0])

    draws = rng.random(avail_idx.size) < p_feas[avail_idx]
    feas_idx = avail_idx[draws]
    if feas_idx.size > 0:
        sub_costs = costs[feas_idx]
        if float(np.ptp(sub_costs)) <= 1e-12:
            util = raw_gain[feas_idx]
        else:
            pos_imp = np.maximum(raw_gain[feas_idx], 0.0)
            if float(np.max(pos_imp)) > 0.0:
                util = pos_imp / np.maximum(sub_costs, 1e-12)
            else:
                util = raw_gain[feas_idx] * np.maximum(sub_costs, 1e-12)
        max_u = float(np.max(util))
        tied = feas_idx[util >= max_u - 1e-9 * max(1.0, abs(max_u))]
        if tied.size > 1:
            return int(tied[int(np.argmax(min_dist[tied]))])
        return int(tied[0])

    pf = p_feas[avail_idx]
    max_p = float(np.max(pf))
    tied = avail_idx[pf >= max_p - 1e-12]
    if tied.size > 1:
        return int(tied[int(np.argmax(min_dist[tied]))])
    return int(tied[0])


def discover_niche_axes(
    space: SearchSpace,
    param_importances: Sequence[tuple[str, float]],
) -> list[str]:
    """Select 1D or 2D structural niche axes dynamically from RF parameter importances.

    - High-cardinality top discrete knob (`>= 12` levels, e.g. 325-choice tile instruction):
      1D niche axis already yields rich behavioral niches.
    - Low/mid-cardinality discrete knobs (`< 12` levels, e.g. 4-level tile factors):
      2D `(p1, p2)` MAP-Elites grid preserves competing structural basins in parallel.
    """
    disc_ranked: list[tuple[str, int]] = []
    for pname, _imp in param_importances:
        p = space._by_name.get(pname)
        if p is None:
            continue
        vals = p.discrete_values()
        if vals is not None and len(vals) >= 2:
            disc_ranked.append((pname, len(vals)))

    if not disc_ranked:
        for p in space.params:
            vals = p.discrete_values()
            if vals is not None and len(vals) >= 2:
                disc_ranked.append((p.name, len(vals)))
    if not disc_ranked:
        return [space.params[0].name]

    if disc_ranked[0][1] >= NICHE_SINGLE_AXIS_CARDINALITY or len(disc_ranked) == 1:
        return [disc_ranked[0][0]]
    return [disc_ranked[0][0], disc_ranked[1][0]]


class NicheArchive:
    """Real-fitness MAP-Elites / Niche Genetic Archive for 1-generation candidate proposal.

    Maintains the best real-evaluated elite per `(objective, niche_key)` so distinct structural
    basins never crowd each other out. Generates a 1-generation offspring pool strictly from
    real-evaluated parents (no multi-generation loop against CART leaves):
      1. Within-niche secondary-knob polish & crossover using per-objective RF importances.
      2. Cross-niche structural crossover + elite-context probing of unseen/recombined niches.
      3. Deterministic 1-step `local_neighbors` around top incumbents.
      4. Stratified fresh exploration immigrants.
    """

    def __init__(
        self,
        space: SearchSpace,
        feasible_observations: Sequence[Observation],
        *,
        avg_importances: Sequence[tuple[str, float]],
        per_obj_importances: Sequence[Mapping[str, float]] | None = None,
        unexplored_params: Sequence[str] | set[str] = (),
        n_objectives: int = 1,
    ) -> None:
        self.space = space
        self.n_objectives = max(1, int(n_objectives))
        self.niche_params = discover_niche_axes(space, avg_importances)
        self.niche_set = set(self.niche_params)
        self.unexplored = set(unexplored_params)

        avg_map = dict(avg_importances)
        if per_obj_importances is not None and len(per_obj_importances) == self.n_objectives:
            self.imp_per_obj: list[Mapping[str, float]] = list(per_obj_importances)
        else:
            self.imp_per_obj = [avg_map for _ in range(self.n_objectives)]

        # Build global per-objective niche tables and context-indexed niche tables.
        self.niches_per_obj: list[dict[tuple[Any, ...], tuple[float, Config]]] = [
            {} for _ in range(self.n_objectives)
        ]
        self.global_niches: dict[tuple[Any, ...], tuple[float, Config]] = {}
        self.ctx_niches: dict[tuple[Any, ...], dict[tuple[Any, ...], tuple[float, Config]]] = {}

        for obs in feasible_observations:
            if obs.loss is None:
                continue
            nk = self.niche_key(obs.config)
            mean_l = float(np.mean(obs.loss))
            prev_g = self.global_niches.get(nk)
            if prev_g is None or mean_l < prev_g[0]:
                self.global_niches[nk] = (mean_l, obs.config)

            if obs.context is not None:
                ck = canonical_key({}, obs.context)
                cn = self.ctx_niches.setdefault(ck, {})
                prev_c = cn.get(nk)
                if prev_c is None or mean_l < prev_c[0]:
                    cn[nk] = (mean_l, obs.config)

            for k in range(min(self.n_objectives, obs.loss.size)):
                lk = float(obs.loss[k])
                prev_k = self.niches_per_obj[k].get(nk)
                if prev_k is None or lk < prev_k[0]:
                    self.niches_per_obj[k][nk] = (lk, obs.config)

        self.ranked_per_obj: list[list[tuple[float, tuple[Any, ...], Config]]] = []
        for k in range(self.n_objectives):
            items = [(lk, nk, cfg) for nk, (lk, cfg) in self.niches_per_obj[k].items()]
            items.sort(key=lambda t: t[0])
            self.ranked_per_obj.append(items)

        self.ranked_global: list[tuple[float, tuple[Any, ...], Config]] = sorted(
            [(l, nk, cfg) for nk, (l, cfg) in self.global_niches.items()],
            key=lambda t: t[0],
        )

        # Secondary parameters (all non-niche knobs, falling back to full space if none).
        self.sec_params = [p for p in space.params if p.name not in self.niche_set]
        if not self.sec_params:
            self.sec_params = list(space.params)

        n_sec = max(1, len(self.sec_params))
        self.sec_weights_per_obj: list[np.ndarray] = []
        for k in range(self.n_objectives):
            ik = self.imp_per_obj[k]
            w = np.array(
                [
                    0.55 * float(ik.get(p.name, 0.0))
                    + 0.45 / float(n_sec)
                    + (1.5 / float(n_sec) if p.name in self.unexplored else 0.0)
                    for p in self.sec_params
                ],
                dtype=np.float64,
            )
            w /= float(np.sum(w))
            self.sec_weights_per_obj.append(w)

        # Cache O(k * d) coordinate-factored vector niche distributions per (objective, param).
        self._vec_dist_cache: dict[tuple[int, str, bool], tuple[Sequence[Any], np.ndarray]] = {}

    def niche_key(self, cfg: Config) -> tuple[Any, ...]:
        """Return canonical tuple key identifying `cfg`'s structural niche."""
        return tuple(canonical_value(cfg[nm]) for nm in self.niche_params)

    def has_niche(self, nk: tuple[Any, ...]) -> bool:
        return nk in self.global_niches

    def _mutate_secondary(
        self,
        cfg: Config,
        n_flips: int,
        obj_idx: int,
        rng: np.random.Generator,
    ) -> Config:
        out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        k_use = min(obj_idx, len(self.sec_weights_per_obj) - 1)
        chosen = rng.choice(
            len(self.sec_params),
            size=min(n_flips, len(self.sec_params)),
            replace=False,
            p=self.sec_weights_per_obj[k_use],
        )
        for idx in chosen:
            p = self.sec_params[int(idx)]
            out[p.name] = p.mutate(out[p.name], rng)
        return out

    def _crossover(
        self,
        p1: Config,
        p2: Config,
        rng: np.random.Generator,
        *,
        keep_niche_from_p1: bool,
    ) -> Config:
        child: Config = {}
        for p in self.space.params:
            if keep_niche_from_p1 and p.name in self.niche_set:
                v = p1[p.name]
            else:
                v = p1[p.name] if rng.random() < 0.5 else p2[p.name]
            child[p.name] = dict(v) if isinstance(v, dict) else v
        return child

    def sample_niche_value(
        self,
        param_name: str,
        ranked_niches: Sequence[tuple[float, tuple[Any, ...], Config]],
        rng: np.random.Generator,
        *,
        obj_idx: int = 0,
        prefer_unseen: bool = False,
    ) -> Any:
        """Sample a niche value via coordinate-factored vector recombination or uniform choice."""
        p_obj = self.space._by_name[param_name]
        vals = p_obj.discrete_values()
        if vals is None or len(vals) == 0:
            return p_obj.sample(rng)

        if isinstance(p_obj, ChoiceParam) and p_obj._coord_codes is not None and len(ranked_niches) >= 2:
            cache_key = (obj_idx, param_name, prefer_unseen)
            cached = self._vec_dist_cache.get(cache_key)
            if cached is None:
                codes = p_obj._coord_codes
                cards = p_obj._coord_cards
                val_to_i = {canonical_value(v): i for i, v in enumerate(vals)}
                p_pos = self.niche_params.index(param_name)
                top_m = ranked_niches[: min(24, len(ranked_niches))]
                l0 = top_m[0][0]
                idxs_list: list[int] = []
                ws_list: list[float] = []
                for l_val, nk, _ in top_m:
                    ci = val_to_i.get(nk[p_pos])
                    if ci is not None:
                        idxs_list.append(ci)
                        ws_list.append(math.exp(-3.0 * max(0.0, l_val - l0)))
                if len(idxs_list) >= 2:
                    idxs = np.asarray(idxs_list, dtype=np.int64)
                    ws = np.asarray(ws_list, dtype=np.float64)
                    w_tot = float(np.sum(ws))
                    log_q = np.zeros(len(vals), dtype=np.float64)
                    for m_c in range(codes.shape[1]):
                        lm = cards[m_c]
                        cnt = np.bincount(codes[idxs, m_c], weights=ws, minlength=lm).astype(np.float64)
                        pm = (cnt + 0.5) / (w_tot + 0.5 * lm)
                        log_q += np.log(np.maximum(pm[codes[:, m_c]], 1e-300))
                    log_q -= float(np.max(log_q))
                    q = np.exp(log_q)
                    q = 0.72 * (q / float(np.sum(q))) + 0.28 / float(len(vals))
                    if prefer_unseen and len(self.niche_params) == 1:
                        unseen_mask = np.array(
                            [(canonical_value(v),) not in self.global_niches for v in vals],
                            dtype=bool,
                        )
                        if np.any(unseen_mask):
                            q = np.where(unseen_mask, q * 2.5, q * 0.5)
                            q /= float(np.sum(q))
                    cached = (vals, q)
                    self._vec_dist_cache[cache_key] = cached
            if cached is not None:
                c_vals, c_q = cached
                return c_vals[int(rng.choice(len(c_vals), p=c_q))]

        if prefer_unseen and len(self.niche_params) == 1:
            unseen_vals = [v for v in vals if (canonical_value(v),) not in self.global_niches]
            if unseen_vals and rng.random() < 0.7:
                return unseen_vals[int(rng.integers(len(unseen_vals)))]
        return vals[int(rng.integers(len(vals)))]

    def generate_pool(
        self,
        pool_target: int,
        *,
        exclude: set[tuple[Any, ...]],
        progress: float,
        rng: np.random.Generator,
    ) -> list[Config]:
        """Generate a 1-generation real-fitness offspring pool for scalar/multi-output search."""
        seen = set(exclude)
        pool: list[Config] = []

        def try_add(cfg: Config) -> bool:
            ck = canonical_key(cfg)
            if ck in seen or not self.space.passes_pre_filter(cfg):
                return False
            seen.add(ck)
            pool.append(cfg)
            return True

        prog = float(np.clip(progress, 0.0, 1.0))
        within_frac = 0.18 + 0.32 * prog
        cross_frac = 0.62 - 0.24 * prog
        n_within = int(pool_target * within_frac)
        n_cross = int(pool_target * cross_frac)
        n_probe = max(16, pool_target - n_within - n_cross)

        # (a) Within-niche secondary-knob polish & crossover using objective-k own RF importances.
        attempts = 0
        added = 0
        while added < n_within and attempts < n_within * 8:
            attempts += 1
            k = attempts % self.n_objectives
            rk = self.ranked_per_obj[k] or self.ranked_global
            if not rk:
                break
            top_k = rk[: min(6, len(rk))]
            l0 = top_k[0][0]
            w_n = np.array([math.exp(-4.0 * max(0.0, t[0] - l0)) for t in top_k], dtype=np.float64)
            w_n /= float(np.sum(w_n))
            _, _, p1 = top_k[int(rng.choice(len(top_k), p=w_n))]
            if rng.random() < 0.5 and len(rk) >= 2:
                _, _, p2 = rk[int(rng.integers(min(12, len(rk))))]
                child = self._crossover(p1, p2, rng, keep_niche_from_p1=True)
                child = self._mutate_secondary(child, int(rng.choice([1, 2])), k, rng)
            else:
                child = self._mutate_secondary(p1, int(rng.choice([1, 1, 2, 3])), k, rng)
            if try_add(child):
                added += 1

        # (b) Cross-niche structural crossover + elite-context unseen-niche probing.
        attempts = 0
        added = 0
        while added < n_cross and attempts < n_cross * 8:
            attempts += 1
            k = attempts % self.n_objectives
            rk = self.ranked_per_obj[k] or self.ranked_global
            if not rk:
                break
            t_sz = min(3, len(rk))
            i1 = int(np.min(rng.integers(len(rk), size=t_sz)))
            i2 = int(np.min(rng.integers(len(rk), size=t_sz)))
            p1, p2 = rk[i1][2], rk[i2][2]
            if rng.random() < 0.65:
                child = {kk: (dict(vv) if isinstance(vv, dict) else vv) for kk, vv in p1.items()}
                for np_name in self.niche_params:
                    child[np_name] = self.sample_niche_value(
                        np_name,
                        rk,
                        rng,
                        obj_idx=k,
                        prefer_unseen=(prog < 0.7),
                    )
                if rng.random() < 0.65:
                    child = self._mutate_secondary(child, int(rng.choice([1, 2])), k, rng)
            else:
                child = self._crossover(p1, p2, rng, keep_niche_from_p1=False)
                child = self._mutate_secondary(child, int(rng.choice([1, 2])), k, rng)
            if try_add(child):
                added += 1

        # (c) Fresh stratified exploration.
        for cfg in self.space.sample_stratified(n_probe, rng, exclude=seen, validate=False):
            try_add(cfg)

        return pool

    def generate_context_pool(
        self,
        context: dict[str, Any],
        *,
        exclude: set[tuple[Any, ...]],
        progress: float,
        rng: np.random.Generator,
        neighbor_cap: int | None = 16,
    ) -> list[Config]:
        """Generate unseen candidates for one context in `ask_multi_context`."""
        seen = set(exclude)
        out: list[Config] = []

        def try_add(cfg: Config) -> bool:
            ck = canonical_key(cfg)
            if ck in seen or not self.space.passes_pre_filter(cfg):
                return False
            seen.add(ck)
            out.append(cfg)
            return True

        ck_ctx = canonical_key({}, context)
        cn = self.ctx_niches.get(ck_ctx)
        rk = (
            sorted([(l, nk, cfg) for nk, (l, cfg) in cn.items()], key=lambda t: t[0])
            if cn
            else self.ranked_global
        )

        # 1. Deterministic 1-step local neighbors of this context's incumbent (sharp local polish).
        if rk:
            for nb in self.space.local_neighbors(
                rk[0][2],
                rng,
                priority_params=self.unexplored,
                max_total=neighbor_cap,
            ):
                try_add(nb)

            prog = float(np.clip(progress, 0.0, 1.0))
            n_within = 8 if prog < 0.4 else 12
            added_w = 0
            for i_w in range(n_within * 3):
                if added_w >= n_within:
                    break
                p1 = rk[min(i_w % min(4, len(rk)), len(rk) - 1)][2]
                if rng.random() < 0.5 and len(rk) >= 2:
                    p2 = rk[int(rng.integers(min(8, len(rk))))][2]
                    child = self._crossover(p1, p2, rng, keep_niche_from_p1=True)
                    child = self._mutate_secondary(child, int(rng.choice([1, 2])), 0, rng)
                else:
                    child = self._mutate_secondary(p1, int(rng.choice([1, 1, 2])), 0, rng)
                if try_add(child):
                    added_w += 1

            # 2. Cross-niche elite-context probing (transfer winning secondary knobs to new niches).
            n_cross = 14 if prog < 0.4 else 10
            added_c = 0
            for _ in range(n_cross * 3):
                if added_c >= n_cross:
                    break
                p1 = rk[int(rng.integers(min(6, len(rk))))][2]
                if rng.random() < 0.65:
                    child = {kk: (dict(vv) if isinstance(vv, dict) else vv) for kk, vv in p1.items()}
                    for np_name in self.niche_params:
                        child[np_name] = self.sample_niche_value(
                            np_name,
                            self.ranked_global,
                            rng,
                            obj_idx=0,
                            prefer_unseen=(prog < 0.6),
                        )
                    if rng.random() < 0.5:
                        child = self._mutate_secondary(child, 1, 0, rng)
                else:
                    p2 = self.ranked_global[int(rng.integers(min(12, len(self.ranked_global))))][2]
                    child = self._crossover(p1, p2, rng, keep_niche_from_p1=False)
                    child = self._mutate_secondary(child, int(rng.choice([1, 2])), 0, rng)
                if try_add(child):
                    added_c += 1

        # 3. Stratified fresh exploration immigrants.
        for cand in self.space.sample_stratified(4, rng, exclude=seen, validate=False):
            try_add(cand)

        return out
