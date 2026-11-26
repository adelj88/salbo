"""Minimal constrained black-box tuning example with SALBO.

Demonstrates SearchSpace.from_dict, LaplaceFeasibility handling of arbitrary
Infeasible("reason") failures, and Optimizer.summary().
"""

from __future__ import annotations

from salbo import INFEASIBLE, Infeasible, Optimizer, SearchSpace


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

    def evaluate(batch):
        outcomes = []
        for cfg in batch:
            # Simulate a register / shared-memory spill cliff on large tiles + deep prefetch.
            est_regs = (cfg["tile_m"] * cfg["tile_n"]) // 128 + cfg["prefetch"] * 48 + cfg["unroll_k"]
            if est_regs > 256:
                outcomes.append(Infeasible("register_spill"))
                continue

            # Synthetic throughput model (higher is better).
            tile_score = 1.0 - 0.15 * abs(cfg["tile_m"] - 128) / 128.0 - 0.15 * abs(cfg["tile_n"] - 128) / 128.0
            k_bonus = 1.10 if cfg["unroll_k"] == 32 else 0.95
            pf_bonus = 1.12 if cfg["prefetch"] == 1 else (0.98 if cfg["prefetch"] == 0 else 1.05)
            sw_bonus = 1.08 if cfg["swizzle"] == "xor" else 0.97
            outcomes.append(100.0 * tile_score * k_bonus * pf_bonus * sw_bonus)
        return outcomes

    opt = Optimizer(space, minimize=False, n_init=12, seed=0)
    opt.run(evaluate, budget=48, batch_size=4)

    info = opt.summary()
    print("Best config:", info["best"])
    print(f"Feasible: {info['feasible']}/{info['total_evaluations']} ({info['infeasible_reasons']})")
    print("Top knobs:", info["top_features"][:5])


if __name__ == "__main__":
    main()
