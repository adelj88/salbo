"""Population-free, Miller-Madow bias-corrected Mutual-Information EDA generative model."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np

from .space import (
    ChoiceParam,
    Config,
    FloatParam,
    IntParam,
    Parameter,
    SearchSpace,
    canonical_key,
    canonical_value,
)


def _exp_weights_1d(values: np.ndarray, beta: float) -> np.ndarray:
    l_min = float(np.min(values))
    span = float(np.std(values))
    scale = 1.0 if span <= 5.0 else (span / 2.0)
    z = np.clip((values - l_min) / max(scale, 1e-12), 0.0, 50.0)
    return np.exp(-float(beta) * z)


def soft_elite_weights(
    losses: np.ndarray,
    *,
    beta: float = 4.0,
    context_keys: Sequence[tuple[Any, ...]] | None = None,
    mode: str = "mean",
) -> np.ndarray:
    """Compute scale-invariant soft elite weights w = exp(-beta * (loss - loss_min)).

    In internal log-loss space (loss = log(t) or -log(gflops)), exp(-beta * (loss - loss_min))
    equals (t_min / t)^beta (or (gflops / gflops_max)^beta), assigning 1.0 to incumbents,
    smooth leverage to near-elites, and ~0 to catastrophic trap values.
    - For multi-output vectors (K > 1) with `mode="max"`, takes the max per-objective weight so
      every single-objective specialist keeps weight 1.0 (matching `PortfolioEI(mode="max")`).
    - When `context_keys` are provided, normalizes per context so every context contributes equally.
    """
    arr = np.asarray(losses, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] > 1:
        finite = np.all(np.isfinite(arr), axis=1)
        weights = np.zeros(arr.shape[0], dtype=np.float64)
        if not np.any(finite):
            return weights
        if context_keys is None:
            if mode == "max":
                sub = arr[finite]
                col_w = np.stack([_exp_weights_1d(sub[:, j], beta) for j in range(sub.shape[1])], axis=1)
                weights[finite] = np.max(col_w, axis=1)
                return weights
            if mode == "min":
                sub = arr[finite]
                col_mins = np.min(sub, axis=0, keepdims=True)
                scalar_sub = np.max(sub - col_mins, axis=1)
                weights[finite] = _exp_weights_1d(scalar_sub, beta)
                return weights
            weights[finite] = _exp_weights_1d(np.mean(arr[finite], axis=1), beta)
            return weights
        scalar = np.mean(arr, axis=1)
    else:
        scalar = arr.reshape(-1)
        finite = np.isfinite(scalar)
        weights = np.zeros(scalar.shape[0], dtype=np.float64)
        if not np.any(finite):
            return weights

    if context_keys is None:
        weights[finite] = _exp_weights_1d(scalar[finite], beta)
        return weights

    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, ck in enumerate(context_keys):
        if finite[idx]:
            groups.setdefault(ck, []).append(idx)
    for idxs in groups.values():
        w_ctx = _exp_weights_1d(scalar[idxs], beta)
        w_sum = float(np.sum(w_ctx))
        if w_sum > 1e-12:
            weights[idxs] = w_ctx / w_sum
    return weights


class LinkageEDA:
    """Factored discrete generative model with Miller-Madow bias-corrected MI linkage.

    - Rebuilt cleanly from the archive of feasible observations (no population state).
    - Estimates pairwise Symmetric Uncertainty `SU = 2 * MI_corr / (H_i + H_j)` using
      finite-sample Miller-Madow bias correction `MI -= (|Vi|-1)(|Vj|-1) / (2 * N_eff)` so
      spurious couplings are rejected on small archives.
    - Greedily merges coupled parameters into blocks (`<= group_cap` params, `<= max_block_cells`
      joint states) and builds Dirichlet-smoothed weighted joint distributions `P(x_g)`.
    - Uses uniform Jeffreys smoothing (`alpha=0.5`) on standard spaces and a default-centered
      shrinkage prior when `space.defaults` is set on high-dimensional spaces (`> 15` params),
      preserving sparsity while allowing any elite-improving knob to override the prior.
    """

    def __init__(
        self,
        *,
        beta: float = 4.0,
        alpha: float = 0.5,
        su_floor: float = 0.10,
        group_cap: int = 4,
        max_link_card: int = 32,
        max_block_cells: int = 256,
        min_link_samples: int = 12,
    ) -> None:
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.su_floor = float(su_floor)
        self.group_cap = int(group_cap)
        self.max_link_card = int(max_link_card)
        self.max_block_cells = int(max_block_cells)
        self.min_link_samples = int(min_link_samples)
        self.blocks: list[tuple[int, ...]] = []
        self._space: SearchSpace | None = None
        self._param_values: list[list[Any] | None] = []
        self._val_to_idx: list[dict[Any, int] | None] = []
        self._block_models: list[tuple[tuple[int, ...], str, Any]] = []

    def fit(
        self,
        space: SearchSpace,
        configs: Sequence[Config],
        weights: np.ndarray,
    ) -> "LinkageEDA":
        """Learn linkage blocks and Dirichlet-smoothed block distributions from weighted configs."""
        self._space = space
        n_params = len(space.params)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(configs) != w.shape[0]:
            raise ValueError("configs and weights must have equal length")

        # Keep only strictly positive-weight entries (infeasible points get w == 0).
        pos = np.where(w > 1e-15)[0]
        pos_cfgs = [configs[int(i)] for i in pos]
        pos_w = w[pos]
        w_sum = float(np.sum(pos_w))

        self._param_values = []
        self._val_to_idx = []
        for p in space.params:
            dvals = p.discrete_values()
            if dvals is not None:
                vals = [dict(v) if isinstance(v, dict) else v for v in dvals]
                self._param_values.append(vals)
                self._val_to_idx.append({canonical_value(v): idx for idx, v in enumerate(vals)})
            else:
                self._param_values.append(None)
                self._val_to_idx.append(None)

        # Build integer index matrix (-1 for continuous or unseen values).
        n_pos = len(pos_cfgs)
        idx_mat = np.full((n_pos, n_params), -1, dtype=np.int32)
        for col, p in enumerate(space.params):
            vmap = self._val_to_idx[col]
            if vmap is None:
                continue
            pname = p.name
            for row, cfg in enumerate(pos_cfgs):
                idx_mat[row, col] = vmap.get(canonical_value(cfg.get(pname)), -1)

        self.blocks = self._learn_linkage(idx_mat, pos_w)
        self._block_models = self._build_block_models(
            space,
            self.blocks,
            pos_cfgs,
            idx_mat,
            pos_w,
            w_sum,
        )
        return self

    def _learn_linkage(self, idx_mat: np.ndarray, weights: np.ndarray) -> list[tuple[int, ...]]:
        n_obs, n_params = idx_mat.shape
        singletons = [(i,) for i in range(n_params)]
        if n_obs < self.min_link_samples or n_params <= 1:
            return singletons

        w_sum = float(np.sum(weights))
        w_sq = float(np.sum(weights * weights))
        if w_sum <= 1e-15 or w_sq <= 1e-15:
            return singletons
        n_eff = (w_sum * w_sum) / w_sq
        if n_eff < 4.0:
            return singletons

        # Eligible discrete parameters: 2 <= |V_i| <= max_link_card and >= 2 observed levels.
        eligible: list[int] = []
        cards: dict[int, int] = {}
        margs: dict[int, np.ndarray] = {}
        entropies: dict[int, float] = {}
        alpha = self.alpha

        for i in range(n_params):
            vals = self._param_values[i]
            if vals is None:
                continue
            k = len(vals)
            if k < 2 or k > self.max_link_card:
                continue
            col = idx_mat[:, i]
            valid = col >= 0
            if int(np.sum(valid)) < self.min_link_samples:
                continue
            if len(np.unique(col[valid])) < 2:
                continue
            counts = np.bincount(col[valid], weights=weights[valid], minlength=k).astype(np.float64)
            w_i = float(np.sum(counts))
            p_i = (counts + alpha) / (w_i + alpha * k)
            h_i = float(-np.sum(p_i * np.log(np.maximum(p_i, 1e-300))))
            if h_i <= 1e-12:
                continue
            eligible.append(i)
            cards[i] = k
            margs[i] = p_i
            entropies[i] = h_i

        if len(eligible) < 2:
            return singletons

        su = np.zeros((n_params, n_params), dtype=np.float64)
        for pos_a in range(len(eligible)):
            i = eligible[pos_a]
            ki = cards[i]
            col_i = idx_mat[:, i]
            pi = margs[i]
            hi = entropies[i]
            for pos_b in range(pos_a + 1, len(eligible)):
                j = eligible[pos_b]
                kj = cards[j]
                if ki * kj > self.max_block_cells:
                    continue
                col_j = idx_mat[:, j]
                valid = (col_i >= 0) & (col_j >= 0)
                if int(np.sum(valid)) < self.min_link_samples:
                    continue
                w_v = weights[valid]
                w_pair = float(np.sum(w_v))
                if w_pair <= 1e-15:
                    continue
                n_joint = ki * kj
                flat = col_i[valid] * kj + col_j[valid]
                joint_counts = np.bincount(flat, weights=w_v, minlength=n_joint).reshape(ki, kj)
                p_ij = (joint_counts + alpha) / (w_pair + alpha * n_joint)
                p_prod = pi[:, None] * margs[j][None, :]
                mi = float(np.sum(p_ij * np.log(np.maximum(p_ij, 1e-300) / np.maximum(p_prod, 1e-300))))
                # Miller-Madow finite-sample bias correction under effective sample size N_eff.
                mi_corr = max(0.0, mi - ((ki - 1) * (kj - 1)) / (2.0 * n_eff))
                denom_h = hi + entropies[j]
                if denom_h > 1e-12 and mi_corr > 0.0:
                    val = 2.0 * mi_corr / denom_h
                    su[i, j] = su[j, i] = val

        blocks: list[list[int]] = [[i] for i in range(n_params)]
        block_cards: list[int] = [
            len(self._param_values[i]) if self._param_values[i] is not None else self.max_block_cells + 1
            for i in range(n_params)
        ]

        while True:
            best_pair: tuple[int, int] | None = None
            best_su = self.su_floor
            n_b = len(blocks)
            for a in range(n_b):
                if len(blocks[a]) >= self.group_cap or block_cards[a] > self.max_block_cells:
                    continue
                for b in range(a + 1, n_b):
                    if len(blocks[a]) + len(blocks[b]) > self.group_cap:
                        continue
                    if block_cards[a] * block_cards[b] > self.max_block_cells:
                        continue
                    total_su = 0.0
                    for x in blocks[a]:
                        for y in blocks[b]:
                            total_su += su[x, y]
                    avg_su = total_su / float(len(blocks[a]) * len(blocks[b]))
                    if avg_su > best_su:
                        best_su = avg_su
                        best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            blocks[a] = blocks[a] + blocks[b]
            block_cards[a] = block_cards[a] * block_cards[b]
            blocks.pop(b)
            block_cards.pop(b)

        return [tuple(sorted(g)) for g in blocks]

    def _fit_vector_choice_cdf(
        self,
        param: ChoiceParam,
        col_idx: np.ndarray,
        weights: np.ndarray,
        *,
        def_idx: int,
        eps_default: float,
    ) -> np.ndarray:
        """Closed-form coordinate-factored distribution projected onto valid numeric-vector choices.

        Learns intra-vector coordinate blocks via Miller-Madow bias-corrected SU over the varying
        coordinates of `param`, computes the exact conditional distribution P(x = c | x in choices)
        in O(k * d) vectorized NumPy, and mixes it with the empirical choice distribution + prior.
        """
        assert param._coord_codes is not None and param._coord_cards is not None
        codes = param._coord_codes  # (k, d)
        cards = param._coord_cards  # (L_0, ..., L_{d-1})
        k, d = codes.shape
        valid = col_idx >= 0
        obs_c = col_idx[valid]
        obs_w = weights[valid]
        w_tot = float(np.sum(obs_w))

        # Prior over valid choices (default-centered in high-D, else uniform).
        if def_idx >= 0 and k > 1:
            q_prior = np.full(k, eps_default / float(k - 1), dtype=np.float64)
            q_prior[def_idx] = 1.0 - eps_default
        else:
            q_prior = np.full(k, 1.0 / float(k), dtype=np.float64)

        if obs_c.size == 0 or w_tot <= 1e-15:
            cdf = np.cumsum(q_prior)
            cdf[-1] = 1.0
            return cdf

        # Empirical distribution over observed choices.
        emp_counts = np.bincount(obs_c, weights=obs_w, minlength=k).astype(np.float64)
        q_emp = emp_counts / w_tot

        # Coordinate-marginal factored projection onto valid choices in O(k * d):
        # q_emp retains exact joint epistasis across observed vectors while q_factored recombines
        # winning coordinates into unseen valid vectors (never emitting invalid tuples).
        c_obs = codes[obs_c]  # (N, d)
        alpha = self.alpha
        log_q = np.zeros(k, dtype=np.float64)
        for m in range(d):
            lm = cards[m]
            cnt = np.bincount(c_obs[:, m], weights=obs_w, minlength=lm).astype(np.float64)
            p_m = (cnt + alpha) / (w_tot + alpha * lm)
            log_q += np.log(np.maximum(p_m[codes[:, m]], 1e-300))

        log_q -= float(np.max(log_q))
        q_factored = np.exp(log_q)
        q_factored /= float(np.sum(q_factored))

        # Mix empirical (retains exact elite epistasis) + coordinate-factored (generalizes to
        # unseen valid recombinations) + gentle exploration prior.
        prior_mass = self.alpha * 2.0 if def_idx >= 0 else max(self.alpha, 0.20 * w_tot)
        lam_prior = prior_mass / (w_tot + prior_mass)
        probs = (1.0 - lam_prior) * (0.5 * q_emp + 0.5 * q_factored) + lam_prior * q_prior
        probs /= float(np.sum(probs))
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        return cdf

    def _build_block_models(
        self,
        space: SearchSpace,
        blocks: Sequence[tuple[int, ...]],
        pos_cfgs: Sequence[Config],
        idx_mat: np.ndarray,
        weights: np.ndarray,
        w_sum: float,
    ) -> list[tuple[tuple[int, ...], str, Any]]:
        n_params = len(space.params)
        use_default_prior = space.defaults is not None and n_params > 15
        # Expected unproven flips across D default-anchored params ~ 2.5 (sparse & feasible).
        eps_default = min(0.25, 2.5 / float(max(n_params, 1))) if use_default_prior else 0.0
        models: list[tuple[tuple[int, ...], str, Any]] = []

        for g in blocks:
            if len(g) == 1 and self._param_values[g[0]] is None:
                # Continuous / unbounded numeric parameter: empirical weighted sample + perturbation.
                col = g[0]
                p = space.params[col]
                vals = [cfg[p.name] for cfg in pos_cfgs if p.name in cfg]
                w_valid = np.array(
                    [weights[r] for r, cfg in enumerate(pos_cfgs) if p.name in cfg],
                    dtype=np.float64,
                )
                models.append((g, "continuous", (p, vals, w_valid)))
                continue

            val_lists = [self._param_values[i] for i in g]
            cards = [len(v) for v in val_lists]  # type: ignore[arg-type]

            if len(g) == 1:
                col = g[0]
                p_col = space.params[col]
                if isinstance(p_col, ChoiceParam) and p_col._coord_codes is not None:
                    vmap = self._val_to_idx[col] or {}
                    def_idx = (
                        vmap.get(canonical_value(space.defaults[p_col.name]), -1)
                        if (use_default_prior and space.defaults is not None and p_col.name in space.defaults)
                        else -1
                    )
                    cdf = self._fit_vector_choice_cdf(
                        p_col,
                        idx_mat[:, col],
                        weights,
                        def_idx=def_idx,
                        eps_default=eps_default,
                    )
                    models.append((g, "singleton_discrete", (val_lists[0], cdf)))
                    continue

            if len(g) == 1 and cards[0] > self.max_block_cells:
                # High-cardinality discrete knob (e.g. 325-choice MatrixInstruction):
                # vectorized O(|V|) weighted counts + gentle uniform smoothing.
                col = g[0]
                k = cards[0]
                col_idx = idx_mat[:, col]
                valid = col_idx >= 0
                counts = (
                    np.bincount(col_idx[valid], weights=weights[valid], minlength=k).astype(np.float64)
                    if np.any(valid)
                    else np.zeros(k, dtype=np.float64)
                )
                p_name = space.params[col].name
                vmap = self._val_to_idx[col] or {}
                if use_default_prior and space.defaults is not None and p_name in space.defaults:
                    def_idx = vmap.get(canonical_value(space.defaults[p_name]), -1)
                else:
                    def_idx = -1
                if def_idx >= 0 and k > 1:
                    alpha_tot = self.alpha * 2.0
                    prior = np.full(k, alpha_tot * eps_default / float(k - 1), dtype=np.float64)
                    prior[def_idx] = alpha_tot * (1.0 - eps_default)
                else:
                    # Unanchored high-cardinality knob: mild smoothing so elite tiles dominate
                    # while keeping ~15-25% exploration mass across untested tiles.
                    prior_mass = max(self.alpha, 0.20 * w_sum)
                    prior = np.full(k, prior_mass / float(k), dtype=np.float64)
                probs = counts + prior
                probs /= float(np.sum(probs))
                cdf = np.cumsum(probs)
                cdf[-1] = 1.0
                models.append((g, "singleton_discrete", (val_lists[0], cdf)))
                continue

            # Standard discrete block (1..group_cap params, <= max_block_cells joint cells).
            n_cells = 1
            for k in cards:
                n_cells *= k
            strides = []
            acc = 1
            for k in reversed(cards):
                strides.append(acc)
                acc *= k
            strides.reverse()

            counts = np.zeros(n_cells, dtype=np.float64)
            if idx_mat.shape[0] > 0:
                sub = idx_mat[:, list(g)]
                valid = np.all(sub >= 0, axis=1)
                if np.any(valid):
                    flat = np.zeros(int(np.sum(valid)), dtype=np.int64)
                    sub_v = sub[valid]
                    for pos_d, st in enumerate(strides):
                        flat += sub_v[:, pos_d] * st
                    counts = np.bincount(flat, weights=weights[valid], minlength=n_cells).astype(np.float64)

            # Determine default joint cell index if all parameters in block have defaults.
            def_cell = -1
            if use_default_prior and space.defaults is not None:
                all_have_def = True
                cell_idx = 0
                for pos_d, col in enumerate(g):
                    p_name = space.params[col].name
                    if p_name not in space.defaults:
                        all_have_def = False
                        break
                    vmap = self._val_to_idx[col] or {}
                    di = vmap.get(canonical_value(space.defaults[p_name]), -1)
                    if di < 0:
                        all_have_def = False
                        break
                    cell_idx += di * strides[pos_d]
                if all_have_def:
                    def_cell = cell_idx

            if def_cell >= 0 and n_cells > 1:
                # Default-centered shrinkage prior for high-D spaces (>15 params).
                alpha_tot = self.alpha * float(min(n_cells, 4))
                prior = np.full(n_cells, alpha_tot * eps_default / float(n_cells - 1), dtype=np.float64)
                prior[def_cell] = alpha_tot * (1.0 - eps_default)
            else:
                # Exact OLD_HEAD_EDA uniform Jeffreys prior across all cells.
                prior = np.full(n_cells, self.alpha, dtype=np.float64)

            probs = counts + prior
            probs /= float(np.sum(probs))
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            cells = list(itertools.product(*val_lists))  # type: ignore[arg-type]
            models.append((g, "joint_discrete", (cells, cdf)))

        return models

    def sample_one(self, rng: np.random.Generator) -> Config:
        """Draw a single config from the factored block generative model."""
        if self._space is None:
            raise RuntimeError("LinkageEDA must be fit before sampling")
        cfg: Config = {}
        params = self._space.params
        for g, kind, payload in self._block_models:
            if kind == "joint_discrete":
                cells, cdf = payload
                idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                if idx >= len(cells):
                    idx = len(cells) - 1
                chosen = cells[idx]
                for pos, col in enumerate(g):
                    val = chosen[pos]
                    cfg[params[col].name] = dict(val) if isinstance(val, dict) else val
            elif kind == "singleton_discrete":
                vals, cdf = payload
                idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                if idx >= len(vals):
                    idx = len(vals) - 1
                val = vals[idx]
                cfg[params[g[0]].name] = dict(val) if isinstance(val, dict) else val
            else:
                p, vals, w_valid = payload
                if vals and float(np.sum(w_valid)) > 1e-12 and rng.random() < 0.85:
                    probs = w_valid / float(np.sum(w_valid))
                    base = vals[int(rng.choice(len(vals), p=probs))]
                    cfg[p.name] = p.mutate(base, rng) if rng.random() < 0.5 else base
                else:
                    cfg[p.name] = p.sample(rng)
        return cfg

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        exclude: set[tuple[Any, ...]] | None = None,
        validate: bool = False,
        max_attempts: int | None = None,
    ) -> list[Config]:
        """Draw up to `n` distinct pre-filtered (and optionally validated) configs."""
        if self._space is None or n <= 0:
            return []
        seen = set(exclude) if exclude is not None else set()
        limit = max_attempts if max_attempts is not None else max(n * 12, 256)
        out: list[Config] = []
        for _ in range(limit):
            if len(out) >= n:
                break
            cand = self.sample_one(rng)
            ck = canonical_key(cand)
            if ck in seen:
                continue
            if not self._space.passes_pre_filter(cand):
                continue
            if validate and not self._space.is_valid(cand):
                continue
            seen.add(ck)
            out.append(cand)
        return out
