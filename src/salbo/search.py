"""Candidate search strategies: Exact enumeration, SAEA evolutionary search, and AutoSearch."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .eda import LinkageEDA
from .space import Config, FloatParam, SearchSpace, canonical_key, canonical_value


ScoreFn = Callable[[Sequence[Config]], np.ndarray]


class CandidateSearch:
    """Base interface for generating scored, lazily-validated candidate configs."""

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        eda: LinkageEDA | None = None,
        priority_params: Sequence[str] | set[str] | None = None,
        bad_configs: Sequence[Config] | None = None,
        param_weights: Mapping[str, float] | None = None,
        co_split: np.ndarray | None = None,
    ) -> list[tuple[Config, float]]:
        raise NotImplementedError


def _select_top_valid(
    candidates: Sequence[Config],
    scores: np.ndarray,
    space: SearchSpace,
    n_return: int,
    *,
    already_validated: bool = False,
    rng: np.random.Generator | None = None,
) -> list[tuple[Config, float]]:
    """Rank candidates by score descending (breaking RF leaf ties randomly) and validate lazily."""
    if rng is not None and len(scores) > 1:
        # Round near-identical floating-point leaf ties (1e-12 relative) so equal RF leaves
        # are sampled uniformly rather than always picking lexicographic index 0.
        scale = max(1.0, float(np.max(np.abs(scores))))
        quantized = np.round(scores / (1e-12 * scale))
        order = np.lexsort((rng.random(len(scores)), -quantized))
    else:
        order = np.argsort(-scores)
    out: list[tuple[Config, float]] = []
    for idx in order:
        cfg = candidates[int(idx)]
        if already_validated or space.is_valid(cfg):
            out.append((cfg, float(scores[int(idx)])))
            if len(out) >= n_return:
                break
    return out


class ExactSearch(CandidateSearch):
    """Exact acquisition maximization over every unseen candidate in a finite space."""

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        eda: LinkageEDA | None = None,
        priority_params: Sequence[str] | set[str] | None = None,
        bad_configs: Sequence[Config] | None = None,
        param_weights: Mapping[str, float] | None = None,
        co_split: np.ndarray | None = None,
    ) -> list[tuple[Config, float]]:
        all_cfgs = space.enumerate()
        if all_cfgs is None:
            raise ValueError("ExactSearch requires a finite discrete SearchSpace")
        unseen = [c for c in all_cfgs if canonical_key(c) not in exclude]
        if not unseen:
            return []
        scores = score_fn(unseen)
        return _select_top_valid(unseen, scores, space, n_return, rng=rng)


def _select_diverse_elites(elites: Sequence[Config], max_count: int) -> list[Config]:
    """Select up to `max_count` elites favoring distinct basins (>= 2 differing parameters)."""
    if len(elites) <= 1 or max_count <= 1:
        return list(elites[:max_count])
    chosen: list[Config] = [elites[0]]
    rest: list[Config] = []
    for cand in elites[1:]:
        if len(chosen) >= max_count:
            break
        if all(
            sum(1 for k in cand if cand[k] != prev.get(k)) >= 2
            for prev in chosen
        ):
            chosen.append(cand)
        else:
            rest.append(cand)
    for cand in rest:
        if len(chosen) >= max_count:
            break
        chosen.append(cand)
    return chosen


def active_subspace_log_ratio(
    candidates: Sequence[Config],
    space: SearchSpace,
    good_configs: Sequence[Config],
    bad_configs: Sequence[Config],
    *,
    param_weights: Mapping[str, float] | None = None,
    max_active_dims: int = 12,
    prior_weight: float = 1.0,
) -> np.ndarray:
    """Compute active-subspace TPE log density ratio log(l(x) / g(x)) in pure NumPy.

    Restricts the product ratio to the top `max_active_dims` parameters by `param_weights` so
    35+ irrelevant knobs in 50D+ spaces cannot inject O(sqrt(D_noise)) ratio variance.
    Uses Laplace/Aitchison-Aitken smoothing over discrete values (or quantile bins for continuous
    FloatParams) with prior weight `prior_weight`.
    """
    n_cands = len(candidates)
    if n_cands == 0 or not good_configs or not bad_configs:
        return np.zeros(n_cands, dtype=np.float64)

    params = list(space.params)
    if param_weights is not None and len(params) > max_active_dims:
        params.sort(key=lambda p: float(param_weights.get(p.name, 0.0)), reverse=True)
        active_params = params[:max_active_dims]
    else:
        active_params = params[:max_active_dims]

    scores = np.zeros(n_cands, dtype=np.float64)
    n_good = float(len(good_configs))
    n_bad = float(len(bad_configs))

    for p in active_params:
        dvals = p.discrete_values()
        if dvals is not None:
            k_dom = float(max(2, len(dvals)))
            p0 = prior_weight / k_dom
            denom_g = n_good + prior_weight
            denom_b = n_bad + prior_weight
            g_counts: dict[Any, int] = {}
            for c in good_configs:
                vk = canonical_value(c[p.name])
                g_counts[vk] = g_counts.get(vk, 0) + 1
            b_counts: dict[Any, int] = {}
            for c in bad_configs:
                vk = canonical_value(c[p.name])
                b_counts[vk] = b_counts.get(vk, 0) + 1
            for idx, cand in enumerate(candidates):
                vk = canonical_value(cand[p.name])
                l_prob = (g_counts.get(vk, 0) + p0) / denom_g
                g_prob = (b_counts.get(vk, 0) + p0) / denom_b
                scores[idx] += np.log(l_prob / g_prob)
        elif isinstance(p, FloatParam):
            n_bins = 8
            lo, hi = float(p.low), float(p.high)
            span = max(hi - lo, 1e-12)
            p0 = prior_weight / float(n_bins)
            denom_g = n_good + prior_weight
            denom_b = n_bad + prior_weight
            g_bins = np.zeros(n_bins, dtype=np.float64)
            b_bins = np.zeros(n_bins, dtype=np.float64)
            for c in good_configs:
                bi = int(np.clip((float(c[p.name]) - lo) / span * n_bins, 0, n_bins - 1))
                g_bins[bi] += 1.0
            for c in bad_configs:
                bi = int(np.clip((float(c[p.name]) - lo) / span * n_bins, 0, n_bins - 1))
                b_bins[bi] += 1.0
            for idx, cand in enumerate(candidates):
                bi = int(np.clip((float(cand[p.name]) - lo) / span * n_bins, 0, n_bins - 1))
                scores[idx] += np.log(((g_bins[bi] + p0) / denom_g) / ((b_bins[bi] + p0) / denom_b))
    return scores


def sample_sparse_mtpe(
    space: SearchSpace,
    good_configs: Sequence[Config],
    *,
    bad_configs: Sequence[Config] | None = None,
    n_raw: int = 256,
    n_keep: int = 64,
    exclude: set[tuple[Any, ...]] | None = None,
    param_weights: Mapping[str, float] | None = None,
    co_split: np.ndarray | None = None,
    rng: np.random.Generator,
) -> list[Config]:
    """Generate multi-modal coupled discrete proposals via Sparse Co-Split Multivariate TPE.

    1. Draws intact elite components from a diverse multi-modal elite pool (preserving disjoint
       basins without bundle-destroying crossover).
    2. Draws a sparse flip count k in {1, 2, 3, 4} (so both 10D coupled spaces and 50D+ sparse
       spaces move 1-4 coupled knobs together without colliding on 10+ noise knobs).
    3. Selects the first parameter from dynamic importance weights `w_d` and subsequent
       parameters from `0.5 * w_d + 0.5 * normalize(co_split[prev_d])` so tree-discovered
       coupled pairs co-mutate together.
    4. Shortlists `n_keep` candidates by active-subspace `log(l(x)/g(x))` when `bad_configs`
       are available.
    """
    if not good_configs or n_keep <= 0:
        return []
    n_params = len(space.params)
    if n_params == 0:
        return []

    diverse_good = _select_diverse_elites(good_configs, min(len(good_configs), 24))
    n_elites = len(diverse_good)
    elite_w = np.array([1.0 / np.sqrt(i + 1.0) for i in range(n_elites)], dtype=np.float64)
    elite_w /= np.sum(elite_w)

    # Parameter selection distribution from soft RF importance (or uniform).
    if param_weights is not None:
        base_p = np.array(
            [max(1e-6, float(param_weights.get(p.name, 1.0))) for p in space.params],
            dtype=np.float64,
        )
    else:
        base_p = np.ones(n_params, dtype=np.float64)
    base_p /= np.sum(base_p)

    # Pre-normalize co-split rows for fast O(D) coupled-parameter draws.
    co_rows: np.ndarray | None = None
    if co_split is not None and co_split.shape == (n_params, n_params):
        row_sums = np.sum(co_split, axis=1, keepdims=True)
        co_rows = np.where(row_sums > 1e-12, co_split / np.maximum(row_sums, 1e-12), 0.0)

    # Sparse flip-count probabilities over k in {1, 2, 3, 4} (clamped to n_params).
    max_k = min(4, n_params)
    k_choices = np.arange(1, max_k + 1)
    k_raw = np.array([0.35, 0.40, 0.18, 0.07][:max_k], dtype=np.float64)
    k_probs = k_raw / np.sum(k_raw)

    seen = set(exclude) if exclude is not None else set()
    pool: list[Config] = []
    target_raw = max(n_raw, n_keep)
    max_attempts = max(target_raw * 6, 512)

    for _ in range(max_attempts):
        if len(pool) >= target_raw:
            break
        base = diverse_good[int(rng.choice(n_elites, p=elite_w))]
        cand = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
        k_flip = int(rng.choice(k_choices, p=k_probs))

        picked_dims: list[int] = []
        avail = np.ones(n_params, dtype=bool)
        for step_i in range(k_flip):
            if step_i == 0 or co_rows is None:
                probs = base_p * avail
            else:
                prev_d = picked_dims[-1]
                row_c = co_rows[prev_d]
                if float(np.sum(row_c * avail)) > 1e-12:
                    probs = (0.5 * base_p + 0.5 * row_c) * avail
                else:
                    probs = base_p * avail
            s_p = float(np.sum(probs))
            if s_p <= 1e-12:
                break
            d_idx = int(rng.choice(n_params, p=probs / s_p))
            avail[d_idx] = False
            picked_dims.append(d_idx)
            p = space.params[d_idx]
            # Only pull low-importance knobs back toward defaults (never revert active winners).
            is_low_imp = param_weights is not None and base_p[d_idx] <= (1.0 / float(n_params))
            cand[p.name] = space._mutate_param_value(
                p,
                cand[p.name],
                rng,
                revert_prob=0.5 if is_low_imp else 0.0,
            )

        ck = canonical_key(cand)
        if ck in seen or not space.passes_pre_filter(cand):
            continue
        seen.add(ck)
        pool.append(cand)

    if len(pool) <= n_keep or not bad_configs:
        return pool[:n_keep]

    ratios = active_subspace_log_ratio(
        pool,
        space,
        diverse_good,
        bad_configs,
        param_weights=param_weights,
    )
    order = np.argsort(-ratios)[:n_keep]
    return [pool[int(i)] for i in order]


class SAEASearch(CandidateSearch):
    """Surrogate-Assisted Evolutionary Algorithm (CPU-side) for large or continuous spaces.

    Seeds a population from top observed configs + random immigrants, runs `n_gens` vectorized
    tournament-selection + crossover + mutation generations evaluated purely against the CPU
    surrogate, and runs the expensive `space.validator` lazily only on the top-ranked finalists.
    """

    def __init__(
        self,
        *,
        pop_size: int = 256,
        n_gens: int = 2,
        mut_rate: float = 0.15,
        cx_rate: float = 0.7,
        tournament_k: int = 3,
        random_pool: int = 64,
        elite_seed_frac: float = 0.25,
    ) -> None:
        self.pop_size = int(pop_size)
        self.n_gens = int(n_gens)
        self.mut_rate = float(mut_rate)
        self.cx_rate = float(cx_rate)
        self.tournament_k = int(tournament_k)
        self.random_pool = int(random_pool)
        self.elite_seed_frac = float(elite_seed_frac)

    def _add_unique(
        self,
        cfg: Config,
        space: SearchSpace,
        seen: set[tuple[Any, ...]],
        out: list[Config],
    ) -> bool:
        ck = canonical_key(cfg)
        if ck in seen:
            return False
        if not space.passes_pre_filter(cfg):
            return False
        seen.add(ck)
        out.append(cfg)
        return True

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        eda: LinkageEDA | None = None,
        priority_params: Sequence[str] | set[str] | None = None,
        bad_configs: Sequence[Config] | None = None,
        param_weights: Mapping[str, float] | None = None,
        co_split: np.ndarray | None = None,
    ) -> list[tuple[Config, float]]:
        seen = set(exclude)
        archive: list[Config] = []
        pop: list[Config] = []

        n_elite_seeds = min(len(elites), max(1, int(self.pop_size * self.elite_seed_frac)))
        diverse_elites = _select_diverse_elites(elites, n_elite_seeds)

        # 1. Local search: 1-coordinate (+ iso-product 2-coord) neighbors of the incumbent
        # (uncapped for <= 24 params; capped only on high-D >24 spaces).
        nb_cap = 32 if len(space.params) > 24 else None
        if eda is not None:
            if diverse_elites:
                for nb in space.local_neighbors(
                    diverse_elites[0],
                    rng,
                    priority_params=priority_params,
                    max_total=nb_cap,
                ):
                    if self._add_unique(nb, space, seen, pop):
                        archive.append(nb)
            # Clean 1-shot LinkageEDA + stratified immigrant pool (avoids multi-gen GA Goodharting
            # against piecewise-constant CART leaves on spill cliffs).
            n_eda = max(128, self.pop_size // 2)
            for cfg in eda.sample(n_eda, rng, exclude=seen, validate=False):
                if self._add_unique(cfg, space, seen, pop):
                    archive.append(cfg)
            n_imm = max(32, self.random_pool // 2)
            for cfg in space.sample_stratified(n_imm, rng, exclude=seen, validate=False):
                ck = canonical_key(cfg)
                if ck not in seen:
                    seen.add(ck)
                    pop.append(cfg)
                    archive.append(cfg)
            if not archive:
                return []
            scores = score_fn(archive)
            return _select_top_valid(archive, scores, space, n_return, rng=rng)

        # Standalone SAEA fallback when called without a fitted LinkageEDA model.
        cx_blocks = None
        for base in diverse_elites[:3]:
            for nb in space.local_neighbors(
                base,
                rng,
                priority_params=priority_params,
                max_total=nb_cap,
            ):
                if self._add_unique(nb, space, seen, pop):
                    archive.append(nb)

        if diverse_elites:
            n_mtpe = max(32, self.pop_size // 2)
            mtpe_cands = sample_sparse_mtpe(
                space,
                diverse_elites,
                bad_configs=bad_configs,
                n_raw=max(n_mtpe * 4, 256),
                n_keep=n_mtpe,
                exclude=seen,
                param_weights=param_weights,
                co_split=co_split,
                rng=rng,
            )
            for cfg in mtpe_cands:
                if self._add_unique(cfg, space, seen, pop):
                    archive.append(cfg)

        need = max(self.pop_size - len(pop), self.random_pool)
        fresh = space.sample(need, rng, exclude=seen, validate=False)
        for cfg in fresh:
            ck = canonical_key(cfg)
            if ck not in seen:
                seen.add(ck)
                pop.append(cfg)
                archive.append(cfg)

        if not pop:
            return []

        pop_scores = score_fn(pop)
        archive_scores_list = [pop_scores]

        for _ in range(self.n_gens):
            offspring: list[Config] = []
            attempts = 0
            max_attempts = max(self.pop_size * 8, 512)
            while len(offspring) < self.pop_size and attempts < max_attempts:
                attempts += 1
                p1 = self._tournament(pop, pop_scores, rng)
                if rng.random() < self.cx_rate and len(pop) >= 2:
                    p2 = self._tournament(pop, pop_scores, rng)
                    child = space.crossover(p1, p2, rng, blocks=cx_blocks)
                else:
                    child = {k: (dict(v) if isinstance(v, dict) else v) for k, v in p1.items()}
                child = space.mutate(child, rng, self.mut_rate, param_weights=param_weights)
                if self._add_unique(child, space, seen, offspring):
                    archive.append(child)

            if eda is not None and self.random_pool > 0:
                n_eda_imm = max(16, self.random_pool // 2)
                for cfg in eda.sample(n_eda_imm, rng, exclude=seen, validate=False):
                    if self._add_unique(cfg, space, seen, offspring):
                        archive.append(cfg)
            if self.random_pool > 0:
                immigrants = space.sample(self.random_pool, rng, exclude=seen, validate=False)
                for cfg in immigrants:
                    ck = canonical_key(cfg)
                    if ck not in seen:
                        seen.add(ck)
                        offspring.append(cfg)
                        archive.append(cfg)

            if not offspring:
                break

            off_scores = score_fn(offspring)
            archive_scores_list.append(off_scores)

            combined_cfgs = pop + offspring
            combined_scores = np.concatenate([pop_scores, off_scores])
            keep_idx = np.argsort(-combined_scores)[: self.pop_size]
            pop = [combined_cfgs[int(i)] for i in keep_idx]
            pop_scores = combined_scores[keep_idx]

        all_scores = np.concatenate(archive_scores_list)
        return _select_top_valid(archive, all_scores, space, n_return, rng=rng)

    def _tournament(
        self,
        pop: Sequence[Config],
        scores: np.ndarray,
        rng: np.random.Generator,
    ) -> Config:
        k = min(self.tournament_k, len(pop))
        idxs = rng.integers(len(pop), size=k)
        best_i = int(idxs[int(np.argmax(scores[idxs]))])
        return pop[best_i]


class AutoSearch(CandidateSearch):
    """Uses ExactSearch when the finite space cardinality <= exact_threshold, else SAEASearch."""

    def __init__(
        self,
        *,
        exact_threshold: int = 4000,
        pop_size: int = 256,
        n_gens: int = 2,
        mut_rate: float = 0.15,
        cx_rate: float = 0.7,
        tournament_k: int = 3,
        random_pool: int = 64,
        elite_seed_frac: float = 0.25,
    ) -> None:
        self.exact_threshold = int(exact_threshold)
        self.exact = ExactSearch()
        self.saea = SAEASearch(
            pop_size=pop_size,
            n_gens=n_gens,
            mut_rate=mut_rate,
            cx_rate=cx_rate,
            tournament_k=tournament_k,
            random_pool=random_pool,
            elite_seed_frac=elite_seed_frac,
        )

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        eda: LinkageEDA | None = None,
        priority_params: Sequence[str] | set[str] | None = None,
        bad_configs: Sequence[Config] | None = None,
        param_weights: Mapping[str, float] | None = None,
        co_split: np.ndarray | None = None,
    ) -> list[tuple[Config, float]]:
        card = space.total_cardinality()
        if card is not None and card <= self.exact_threshold:
            return self.exact.propose(
                space,
                score_fn,
                n_return=n_return,
                exclude=exclude,
                elites=elites,
                rng=rng,
                eda=eda,
                priority_params=priority_params,
                bad_configs=bad_configs,
                param_weights=param_weights,
                co_split=co_split,
            )
        return self.saea.propose(
            space,
            score_fn,
            n_return=n_return,
            exclude=exclude,
            elites=elites,
            rng=rng,
            eda=eda,
            priority_params=priority_params,
            bad_configs=bad_configs,
            param_weights=param_weights,
            co_split=co_split,
        )
