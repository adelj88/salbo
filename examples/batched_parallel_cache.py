"""Low-overhead tuning pattern: Thompson batching + parallel builds + compiled-config cache.

Shows the three main ways to minimize wall time when tuning compiled kernels:
  1. Batched ask (`BatchSelector(strategy="thompson")`) cuts RF refits by ~batch_size x.
  2. Parallel compilation (`ThreadPoolExecutor`) builds only unseen configs in a batch.
  3. Cached reuse (`EI / cost` + `ask_multi_context`) evaluates already-compiled configs on
     other problem sizes without recompiling them.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import time
import numpy as np

from salbo import (
    BatchSelector,
    Infeasible,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)


def main() -> None:
    space = SearchSpace.from_dict(
        {
            "tile_m": [32, 64, 128, 256],
            "tile_n": [32, 64, 128, 256],
            "unroll_k": [16, 32, 64],
            "prefetch": [0, 1, 2],
            "swizzle": ["none", "xor", "pad"],
        }
    )

    shapes = [
        {"M": 512, "N": 1024, "K": 2048},
        {"M": 2048, "N": 2048, "K": 2048},
        {"M": 4096, "N": 4096, "K": 4096},
    ]

    # Simulated in-memory module cache: config_key -> compiled handle (or None if spilled).
    module_cache: dict[tuple, dict | None] = {}

    def compile_one(cfg: dict) -> tuple[tuple, dict | None]:
        ck = canonical_key(cfg)
        if ck in module_cache:
            return ck, module_cache[ck]
        # Replace with hipRTC / TensileLite compile call; spill check happens once per unique config.
        if cfg["tile_m"] * cfg["tile_n"] * cfg["unroll_k"] > 256 * 128 * 32:
            return ck, None
        return ck, {"cfg": cfg}

    def bench_cached(handle: dict, ctx: dict) -> list[float]:
        cfg = handle["cfg"]
        ideal = 64.0 if ctx["M"] < 1000 else (128.0 if ctx["M"] < 3000 else 256.0)
        dist = abs(math.log2(cfg["tile_m"]) - math.log2(ideal)) + abs(
            math.log2(cfg["tile_n"]) - math.log2(ideal)
        )
        sw = 1.08 if cfg["swizzle"] == "xor" else 0.96
        cold = 95.0 * sw / (1.0 + 0.35 * dist) * (1.06 if cfg["prefetch"] >= 1 else 0.92)
        warm = 110.0 * sw / (1.0 + 0.30 * dist) * (1.05 if cfg["unroll_k"] >= 32 else 0.95)
        return [cold, warm]

    def cost_fn(cfgs, ctxs):
        return np.array(
            [1.0 if canonical_key(c) in module_cache else 8.0 for c in cfgs],
            dtype=np.float64,
        )

    opt = Optimizer(
        space,
        minimize=False,
        encoder=MixedEncoder(space, context_keys=["M", "N", "K"], log_context_keys=["M", "N", "K"]),
        surrogate=RandomForestSurrogate(n_estimators=50, n_jobs=1),
        acquisition=PortfolioEI(mode="min", cost_fn=cost_fn),
        batch=BatchSelector(strategy="thompson"),
        n_init=12,
        seed=0,
    )

    t0 = time.perf_counter()
    new_builds = 0
    cache_hits = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(8):
            pairs = opt.ask_multi_context(shapes, n=8, max_per_context=3)
            # 1. Deduplicate and compile only unseen configs in parallel across CPU threads.
            unseen = []
            seen_batch = set()
            for cfg, _ in pairs:
                ck = canonical_key(cfg)
                if ck not in module_cache and ck not in seen_batch:
                    seen_batch.add(ck)
                    unseen.append(cfg)
            for ck, handle in pool.map(compile_one, unseen):
                module_cache[ck] = handle
                new_builds += 1

            # 2. Time all feasible pairs (reusing already-compiled handles on new shapes).
            outcomes = []
            for cfg, ctx in pairs:
                ck = canonical_key(cfg)
                handle = module_cache[ck]
                if handle is None:
                    outcomes.append(Infeasible("register_spill"))
                else:
                    if ck not in seen_batch:
                        cache_hits += 1
                    outcomes.append(bench_cached(handle, ctx))
            opt.tell([p[0] for p in pairs], outcomes, contexts=[p[1] for p in pairs])

    dt = time.perf_counter() - t0
    print(f"Finished {len(opt.observations)} evals in {dt:.2f}s (new builds={new_builds}, cached reuses={cache_hits})")
    for ctx, obs in opt.best_per_context(shapes):
        if obs is not None and obs.raw_score is not None:
            print(f"  {ctx}: cold={obs.raw_score[0]:.1f} warm={obs.raw_score[1]:.1f} cfg={obs.config}")


if __name__ == "__main__":
    main()
