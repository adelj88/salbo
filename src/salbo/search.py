"""Candidate search strategies: Exact enumeration, 1-shot Niche/MAP-Elites search, and AutoSearch."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .niche import NicheArchive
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
        niche: NicheArchive | None = None,
        progress: float = 0.0,
        priority_params: Sequence[str] | set[str] | None = None,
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
    if len(candidates) == 0 or n_return <= 0:
        return []
    if rng is not None:
        tie_break = rng.random(len(candidates))
        order = np.lexsort((tie_break, -scores))
    else:
        order = np.argsort(-scores, kind="stable")
    picked: list[tuple[Config, float]] = []
    for idx in order:
        cfg = candidates[int(idx)]
        if already_validated or space.is_valid(cfg):
            picked.append((cfg, float(scores[int(idx)])))
            if len(picked) >= n_return:
                break
    return picked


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
        niche: NicheArchive | None = None,
        progress: float = 0.0,
        priority_params: Sequence[str] | set[str] | None = None,
    ) -> list[tuple[Config, float]]:
        del elites, niche, progress, priority_params
        all_cfgs = space.enumerate()
        if all_cfgs is None:
            raise RuntimeError("ExactSearch requires a discrete finite SearchSpace")
        unseen = [c for c in all_cfgs if canonical_key(c) not in exclude]
        if not unseen:
            return []
        scores = score_fn(unseen)
        return _select_top_valid(unseen, scores, space, n_return, rng=rng)


class NicheSearch(CandidateSearch):
    """1-generation Real-Fitness Niche/MAP-Elites candidate generator with 1-step screening."""

    def __init__(self, *, pool_size: int = 384) -> None:
        self.pool_size = int(pool_size)

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        niche: NicheArchive | None = None,
        progress: float = 0.0,
        priority_params: Sequence[str] | set[str] | None = None,
    ) -> list[tuple[Config, float]]:
        pool_target = max(self.pool_size, n_return * 4)
        if niche is not None:
            pool = niche.generate_pool(
                pool_target,
                exclude=exclude,
                progress=progress,
                rng=rng,
            )
        else:
            # Standalone fallback when invoked directly without an Optimizer NicheArchive.
            seen = set(exclude)
            pool = []
            nb_cap = 32 if len(space.params) > 24 else None
            for base in elites[:3]:
                for nb in space.local_neighbors(
                    base,
                    rng,
                    priority_params=priority_params,
                    max_total=nb_cap,
                ):
                    ck = canonical_key(nb)
                    if ck not in seen and space.passes_pre_filter(nb):
                        seen.add(ck)
                        pool.append(nb)
            for base in elites[:8]:
                for _ in range(4):
                    child = space.mutate(base, rng, 0.15)
                    ck = canonical_key(child)
                    if ck not in seen and space.passes_pre_filter(child):
                        seen.add(ck)
                        pool.append(child)
            need = max(64, pool_target - len(pool))
            for cfg in space.sample_stratified(need, rng, exclude=seen, validate=False):
                ck = canonical_key(cfg)
                if ck not in seen:
                    seen.add(ck)
                    pool.append(cfg)

        if not pool:
            return []
        scores = score_fn(pool)
        return _select_top_valid(pool, scores, space, n_return, rng=rng)


class AutoSearch(CandidateSearch):
    """Uses ExactSearch when finite space cardinality <= exact_threshold, else NicheSearch."""

    def __init__(
        self,
        *,
        exact_threshold: int = 4000,
        pool_size: int = 384,
    ) -> None:
        self.exact_threshold = int(exact_threshold)
        self.exact = ExactSearch()
        self.niche_search = NicheSearch(pool_size=pool_size)

    def uses_exact(self, space: SearchSpace) -> bool:
        card = space.total_cardinality()
        return card is not None and card <= self.exact_threshold

    def propose(
        self,
        space: SearchSpace,
        score_fn: ScoreFn,
        *,
        n_return: int,
        exclude: set[tuple[Any, ...]],
        elites: Sequence[Config],
        rng: np.random.Generator,
        niche: NicheArchive | None = None,
        progress: float = 0.0,
        priority_params: Sequence[str] | set[str] | None = None,
    ) -> list[tuple[Config, float]]:
        delegate: CandidateSearch = self.exact if self.uses_exact(space) else self.niche_search
        return delegate.propose(
            space,
            score_fn,
            n_return=n_return,
            exclude=exclude,
            elites=elites,
            rng=rng,
            niche=niche,
            progress=progress,
            priority_params=priority_params,
        )
