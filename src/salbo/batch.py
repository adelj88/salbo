"""Batch selection configuration for ask(n > 1) and async pending evaluations."""

from __future__ import annotations

from typing import Literal


class BatchSelector:
    """Configuration for selecting diverse batches of size n > 1 via parallel Thompson sampling.

    - Slot 0 selects the exact EIC argmax; remaining exploitation slots draw distinct trees from
      the fitted Random Forest (zero hallucinated labels or fantasy refits) with farthest-point
      tie-breaking across constant leaves.
    - `explore_frac` reserves a small feasibility-weighted random exploration slice in batches
      with `n >= 4` so search cannot collapse onto a single basin.
    """

    def __init__(
        self,
        *,
        strategy: Literal["auto", "thompson"] = "thompson",
        explore_frac: float = 0.125,
    ) -> None:
        if strategy not in ("auto", "thompson"):
            raise ValueError(f"Unknown batch strategy: {strategy!r} (use 'thompson' or 'auto')")
        if not (0.0 <= float(explore_frac) <= 0.5):
            raise ValueError(f"explore_frac must be in [0.0, 0.5], got {explore_frac!r}")
        self.strategy = strategy
        self.explore_frac = float(explore_frac)

    def resolve(self, batch_size: int) -> Literal["thompson"]:
        del batch_size
        return "thompson"
