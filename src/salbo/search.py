"""Candidate search strategies: Exact enumeration, SAEA evolutionary search, and AutoSearch."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .space import Config, SearchSpace, canonical_key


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
    ) -> list[tuple[Config, float]]:
        seen = set(exclude)
        archive: list[Config] = []
        pop: list[Config] = []

        n_elite_seeds = min(len(elites), max(1, int(self.pop_size * self.elite_seed_frac)))
        diverse_elites = _select_diverse_elites(elites, n_elite_seeds)

        # SMAC3 local search: systematically expand 1-coordinate neighbors of top 3 diverse elites
        # so single-knob improvements are always scored directly by the surrogate.
        for base in diverse_elites[:3]:
            for nb in space.local_neighbors(base, rng):
                if self._add_unique(nb, space, seen, pop):
                    archive.append(nb)

        for base in diverse_elites:
            for _ in range(4):
                mutated = space.mutate(base, rng, self.mut_rate)
                if self._add_unique(mutated, space, seen, pop):
                    archive.append(mutated)
                    if len(pop) >= self.pop_size // 2:
                        break
            if len(pop) >= self.pop_size // 2:
                break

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
                    child = space.crossover(p1, p2, rng)
                else:
                    child = {k: (dict(v) if isinstance(v, dict) else v) for k, v in p1.items()}
                child = space.mutate(child, rng, self.mut_rate)
                if self._add_unique(child, space, seen, offspring):
                    archive.append(child)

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
            )
        return self.saea.propose(
            space,
            score_fn,
            n_return=n_return,
            exclude=exclude,
            elites=elites,
            rng=rng,
        )
