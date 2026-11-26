"""Unified cached-vs-new-build multi-context optimization with EI / cost.

Shows how a single SALBO loop can jointly:
  - cheaply cross-evaluate already-compiled configs across new problem sizes (cost = 1.0), and
  - discover & compile brand-new configs when expected improvement justifies compile cost.
"""

from __future__ import annotations

import math
import numpy as np

from salbo import (
    Infeasible,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    SearchSpace,
    canonical_key,
)


def main() -> None:
    space = SearchSpace.from_dict(
        {
            "tile_m": [32, 64, 128, 256],
            "tile_n": [32, 64, 128, 256],
            "depth_k": [16, 32, 64],
            "prefetch": [0, 1, 2],
        }
    )

    shapes = [
        {"M": 512, "N": 512, "K": 1024},
        {"M": 1024, "N": 4096, "K": 4096},
        {"M": 4096, "N": 4096, "K": 4096},
    ]

    compiled_cache: set[tuple] = set()

    def cost_fn(cfgs, ctxs):
        # Already-compiled configs are cheap to time on another shape; new builds cost 10x more.
        return np.array(
            [1.0 if canonical_key(c) in compiled_cache else 10.0 for c in cfgs],
            dtype=np.float64,
        )

    def benchmark(cfg, ctx):
        if cfg["tile_m"] * cfg["tile_n"] * cfg["depth_k"] > 256 * 128 * 32:
            return Infeasible("lds_overflow")
        ideal = 64.0 if ctx["M"] < 1000 else (128.0 if ctx["M"] < 2000 else 256.0)
        dist = abs(math.log2(cfg["tile_m"]) - math.log2(ideal)) + abs(
            math.log2(cfg["tile_n"]) - math.log2(ideal)
        )
        cold = 90.0 / (1.0 + 0.35 * dist) * (1.08 if cfg["prefetch"] >= 1 else 0.92)
        warm = 105.0 / (1.0 + 0.30 * dist) * (1.05 if cfg["depth_k"] >= 32 else 0.94)
        return [cold, warm]

    opt = Optimizer(
        space,
        minimize=False,
        encoder=MixedEncoder(
            space,
            context_keys=["M", "N", "K"],
            log_context_keys=["M", "N", "K"],
        ),
        acquisition=PortfolioEI(mode="min", cost_fn=cost_fn),
        n_init=12,
        seed=0,
    )

    for _ in range(8):
        pairs = opt.ask_multi_context(shapes, n=6, max_per_context=2)
        cfgs = [p[0] for p in pairs]
        ctxs = [p[1] for p in pairs]
        outcomes = []
        for cfg, ctx in pairs:
            compiled_cache.add(canonical_key(cfg))
            outcomes.append(benchmark(cfg, ctx))
        opt.tell(cfgs, outcomes, contexts=ctxs)

    print(f"Total evaluations: {len(opt.observations)} | Unique compiled configs: {len(compiled_cache)}")
    for ctx, obs in opt.best_per_context(shapes):
        if obs is not None and obs.raw_score is not None:
            print(f"  {ctx}: cold={obs.raw_score[0]:.1f} warm={obs.raw_score[1]:.1f} cfg={obs.config}")


if __name__ == "__main__":
    main()
