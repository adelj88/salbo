"""Batch selection strategies for ask(n > 1) and async pending evaluations."""

from __future__ import annotations

from typing import Literal


class BatchSelector:
    """Configuration for selecting diverse batches of size n > 1.

    - strategy="auto": uses Kriging Believer / Constant Liar for small batches (n <= kb_max_batch)
      and fast Thompson tree-sampling for larger batches (e.g. n = 32..64).
    - strategy="constant_liar": sequentially adds fantasy observations (predicted mean when
      liar="mean" [Kriging Believer], or worst observed loss when liar="worst") and refits.
    - strategy="thompson": draws one RF tree per batch slot to select diverse high-performing
      candidates in O(1) surrogate fits.
    """

    def __init__(
        self,
        *,
        strategy: Literal["auto", "constant_liar", "thompson"] = "auto",
        liar: Literal["mean", "worst"] = "mean",
        kb_max_batch: int = 8,
        explore_frac: float = 0.125,
    ) -> None:
        if strategy not in ("auto", "constant_liar", "thompson"):
            raise ValueError(f"Unknown batch strategy: {strategy!r}")
        if liar not in ("mean", "worst"):
            raise ValueError(f"Unknown liar value: {liar!r}")
        if not (0.0 <= float(explore_frac) <= 0.5):
            raise ValueError(f"explore_frac must be in [0.0, 0.5], got {explore_frac!r}")
        self.strategy = strategy
        self.liar = liar
        self.kb_max_batch = int(kb_max_batch)
        self.explore_frac = float(explore_frac)

    def resolve(self, batch_size: int) -> Literal["constant_liar", "thompson"]:
        if self.strategy != "auto":
            return self.strategy
        return "constant_liar" if batch_size <= self.kb_max_batch else "thompson"
