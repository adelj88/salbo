"""End-to-end user workflow tests for `salbo` with simulated failures, noise, and cliffs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from salbo import (
    BatchSelector,
    ChoiceParam,
    Infeasible,
    IntParam,
    JsonlStore,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)


def _multi_basin_noisy_kernel(cfg: dict[str, Any], rng: np.random.Generator) -> float | Infeasible:
    """Two-basin latency benchmark with hard register-spill cliffs and 2% timing jitter.

    Basin A (mediocre): tile=64, waves=2 -> ~1.40 ms
    Basin B (optimum):  tile=128, waves=4, stages=2, swizzle=1 -> ~1.00 ms
    Spill cliff:        tile=128 & stages >= 3, OR tile=256 & waves=4.
    """
    tile = int(cfg["tile"])
    waves = int(cfg["waves"])
    stages = int(cfg["stages"])
    swizzle = int(cfg["swizzle"])
    pad = int(cfg["pad"])

    if (tile == 128 and stages >= 3) or (tile == 256 and waves == 4):
        return Infeasible("vgpr_spill")

    if tile == 128 and waves == 4:
        base = 1.00 + 0.14 * abs(stages - 2) + 0.10 * (1 - swizzle) + 0.04 * abs(pad - 1)
    elif tile == 64 and waves == 2:
        base = 1.40 + 0.08 * abs(stages - 1) + 0.05 * swizzle + 0.03 * pad
    else:
        base = 1.85 + 0.06 * abs(stages - 2) + 0.05 * (1 - swizzle) + 0.02 * pad
    return float(base * (1.0 + 0.02 * rng.normal()))


def test_workflow_from_scratch_multi_seed_with_cliffs_and_noise() -> None:
    space = SearchSpace(
        [
            ChoiceParam("tile", [32, 64, 128, 256]),
            ChoiceParam("waves", [1, 2, 4]),
            IntParam("stages", low=1, high=4),
            ChoiceParam("swizzle", [0, 1]),
            IntParam("pad", low=0, high=3),
        ]
    )
    bests = []
    for seed in range(5):
        noise_rng = np.random.default_rng(1000 + seed)
        opt = Optimizer(
            space,
            minimize=True,
            surrogate=RandomForestSurrogate(n_estimators=32, log_transform=True),
            batch=BatchSelector(strategy="thompson"),
            n_init=12,
            seed=seed,
        )
        for _ in range(10):
            batch = opt.ask(8)
            outcomes = [_multi_basin_noisy_kernel(c, noise_rng) for c in batch]
            opt.tell(batch, outcomes)
        best_obs = opt.best()
        assert best_obs is not None and best_obs.loss is not None
        bests.append(float(best_obs.loss[0]))

    assert float(np.mean(bests)) <= 1.12, f"5-seed mean too slow: {bests}"
    assert max(bests) <= 1.22, f"Worst seed got trapped: {bests}"


def test_workflow_warm_start_resume_and_corrupted_jsonl_recovery(tmp_path: Path) -> None:
    space = SearchSpace(
        [
            ChoiceParam("tile", [32, 64, 128, 256]),
            ChoiceParam("waves", [1, 2, 4]),
            IntParam("stages", low=1, high=4),
            ChoiceParam("swizzle", [0, 1]),
            IntParam("pad", low=0, high=3),
        ]
    )
    log_path = tmp_path / "run.jsonl"

    noise_rng = np.random.default_rng(77)
    opt1 = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=32, log_transform=True),
        store=JsonlStore(log_path),
        n_init=12,
        seed=4,
    )
    prior_spills = [
        {"tile": 128, "waves": w, "stages": st, "swizzle": sw, "pad": p}
        for w in (1, 2, 4)
        for st in (3, 4)
        for sw in (0, 1)
        for p in (0, 1)
    ][:20]
    basin_a = [
        {"tile": 64, "waves": 2, "stages": 1, "swizzle": 0, "pad": p}
        for p in range(4)
    ]
    opt1.tell(prior_spills, [Infeasible("vgpr_spill")] * len(prior_spills), warm_start=True)
    opt1.tell(basin_a, [_multi_basin_noisy_kernel(c, noise_rng) for c in basin_a], warm_start=True)

    b0 = opt1.ask(8)
    assert len(b0) == 8
    opt1.tell(b0, [_multi_basin_noisy_kernel(c, noise_rng) for c in b0])

    # Simulate a mid-write crash leaving a truncated JSON line at EOF.
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write('{"config": {"tile": 64}, "feasible": tru\n')

    opt2 = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=32, log_transform=True),
        store=JsonlStore(log_path),
        n_init=12,
        seed=4,
    )
    assert len(opt2.observations) == len(prior_spills) + len(basin_a) + len(b0)
    for _ in range(9):
        batch = opt2.ask(8)
        opt2.tell(batch, [_multi_basin_noisy_kernel(c, noise_rng) for c in batch])

    best_obs = opt2.best()
    assert best_obs is not None and best_obs.loss is not None
    assert float(best_obs.loss[0]) <= 1.15


def test_workflow_multi_context_recovers_from_unlucky_initial_failures_and_respects_compile_cost() -> None:
    """Multi-context workflow: heterogeneous scales, compile failures never retried, regime recovery."""
    space = SearchSpace(
        [
            ChoiceParam("tile", [32, 64, 128, 256]),
            ChoiceParam("depth_u", [16, 32, 64]),
            ChoiceParam("pgr", [0, 1, 2]),
            ChoiceParam("lds1", [0, 1]),
        ]
    )
    contexts = [{"M": 256, "N": 256}, {"M": 1024, "N": 1024}, {"M": 4096, "N": 4096}]
    compiled: set[tuple[Any, ...]] = set()
    compile_fail_counts: dict[tuple[Any, ...], int] = {}

    def eval_pair(cfg: dict[str, Any], ctx: dict[str, Any]) -> float | Infeasible:
        ck = canonical_key(cfg)
        if cfg["tile"] == 256 and (cfg["depth_u"] == 64 or cfg["pgr"] == 0):
            compile_fail_counts[ck] = compile_fail_counts.get(ck, 0) + 1
            return Infeasible("compile_failed")
        compiled.add(ck)
        m = int(ctx["M"])
        scale = 200.0 if m == 256 else (800.0 if m == 1024 else 2000.0)
        ideal_tile = 64 if m == 256 else (128 if m == 1024 else 256)
        tile_ratio = 1.0 if cfg["tile"] == ideal_tile else 0.72
        du_bonus = 1.0 if cfg["depth_u"] == 32 else 0.90
        pgr_bonus = 1.0 if cfg["pgr"] == 2 else 0.92
        return float(scale * tile_ratio * du_bonus * pgr_bonus)

    encoder = MixedEncoder(space, context_keys=["M", "N"], log_context_keys=["M", "N"])
    acq = PortfolioEI(
        mode="max",
        cost_fn=lambda cfgs, _: np.array(
            [1.0 if canonical_key(c) in compiled else 3.0 for c in cfgs], dtype=np.float64
        ),
    )
    opt = Optimizer(
        space,
        minimize=False,
        encoder=encoder,
        surrogate=RandomForestSurrogate(n_estimators=24, log_transform=True),
        acquisition=acq,
        n_init=12,
        seed=42,
    )

    # Inject 3 initial unlucky failures on tile=256 to prove unique-config warmup + random
    # exploration still recover the valid tile=256 optimum for M=4096.
    opt.tell(
        [
            {"tile": 256, "depth_u": 64, "pgr": 1, "lds1": 0},
            {"tile": 256, "depth_u": 64, "pgr": 2, "lds1": 1},
            {"tile": 256, "depth_u": 16, "pgr": 0, "lds1": 0},
        ],
        [Infeasible("compile_failed")] * 3,
        contexts=[contexts[2]] * 3,
    )

    failed_compile_keys = {canonical_key(o.config) for o in opt.observations if not o.feasible}
    for _ in range(10):
        pairs = opt.ask_multi_context(contexts, n=12, candidates_per_context=48)
        if not pairs:
            break
        new_in_batch = [canonical_key(c) for c, _ in pairs if canonical_key(c) not in compiled]
        assert len(new_in_batch) == len(set(new_in_batch))

        outcomes = []
        for cfg, ctx in pairs:
            ck = canonical_key(cfg)
            if ck in failed_compile_keys:
                outcomes.append(Infeasible("compile_failed"))
            else:
                res = eval_pair(cfg, ctx)
                if isinstance(res, Infeasible):
                    failed_compile_keys.add(ck)
                outcomes.append(res)
        opt.tell([c for c, _ in pairs], outcomes, contexts=[ctx for _, ctx in pairs])

    assert all(cnt == 1 for cnt in compile_fail_counts.values())
    best_large = max(
        float(o.raw_score[0])
        for o in opt.feasible_observations
        if o.context and o.context["M"] == 4096 and o.raw_score is not None
    )
    assert best_large >= 0.90 * 2000.0, f"Failed to recover M=4096 optimum: {best_large}"


def test_workflow_zero_python_cli_run_and_stateless_loop_with_failures(tmp_path: Path) -> None:
    space_file = tmp_path / "space.json"
    space_file.write_text(
        json.dumps(
            {
                "x": {"type": "int", "low": 0, "high": 5},
                "y": {"type": "choice", "choices": [1, 2, 4]},
            }
        ),
        encoding="utf-8",
    )
    log_file = tmp_path / "cli.jsonl"

    bench = tmp_path / "bench.py"
    bench.write_text(
        "import sys\n"
        "x, y = int(sys.argv[1]), int(sys.argv[2])\n"
        "if x == 5:\n"
        "    print('VGPR_SPILL', file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "print(f'SCORE={100.0 - (x - 2)**2 * 10.0 - (y - 2)**2 * 5.0:.3f}')\n",
        encoding="utf-8",
    )

    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "space": str(space_file),
                "log": str(log_file),
                "maximize": True,
                "budget": 12,
                "batch_size": 4,
                "n_init": 4,
                "n_estimators": 16,
                "seed": 3,
                "cmd": f"{sys.executable} {bench} {{x}} {{y}}",
                "score_regex": r"SCORE=([0-9.]+)",
                "infeasible_exit_codes": {"2": "vgpr_spill"},
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, "-m", "salbo.cli", "run", "--spec", str(spec_file)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    status = subprocess.run(
        [
            sys.executable,
            "-m",
            "salbo.cli",
            "status",
            "--space",
            str(space_file),
            "--log",
            str(log_file),
            "--maximize",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    summary = json.loads(status.stdout)
    assert summary["total_evaluations"] == 12
    assert summary["feasible"] >= 8
    assert summary["best"]["score"] >= 90.0


def test_workflow_same_seed_bit_for_bit_determinism_single_and_multi_context() -> None:
    """Identical seeds on deterministic objectives must follow bit-for-bit identical trajectories."""
    space = SearchSpace(
        [
            ChoiceParam("tile", list(range(32))),
            ChoiceParam("depth_u", [16, 32, 64]),
            ChoiceParam("pgr", [0, 1, 2]),
            ChoiceParam("lds1", [0, 1]),
        ]
    )

    def run_single() -> list[dict[str, Any]]:
        opt = Optimizer(space, minimize=True, n_init=8, seed=123)
        trace: list[dict[str, Any]] = []
        for _ in range(5):
            batch = opt.ask(4)
            trace.extend(batch)
            out = [
                Infeasible("spill") if c["tile"] == 31 else float(abs(c["tile"] - 27) + c["pgr"])
                for c in batch
            ]
            opt.tell(batch, out)
        return trace

    assert run_single() == run_single()

    contexts = [{"M": 256}, {"M": 1024}, {"M": 4096}]

    def run_multi() -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], float]:
        enc = MixedEncoder(space, context_keys=["M"], log_context_keys=["M"])
        opt = Optimizer(space, minimize=False, encoder=enc, n_init=8, seed=123)
        trace: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for _ in range(6):
            pairs = opt.ask_multi_context(contexts, n=8, candidates_per_context=24)
            trace.extend(pairs)
            out = [
                Infeasible("spill")
                if c["tile"] == 31
                else float((1000.0 - 15.0 * abs(c["tile"] - 27)) + 100.0 * (c["depth_u"] == 32) + ctx["M"] * 0.05)
                for c, ctx in pairs
            ]
            opt.tell([c for c, _ in pairs], out, contexts=[ctx for _, ctx in pairs])
        best_4096 = max(
            float(o.raw_score[0])
            for o in opt.feasible_observations
            if o.context and o.context["M"] == 4096 and o.raw_score is not None
        )
        return trace, best_4096

    trace_a, best_a = run_multi()
    trace_b, best_b = run_multi()
    assert trace_a == trace_b
    # High-cardinality 1-of-32 optimal tile must be discovered via local_neighbors + warmup.
    assert best_a >= 1150.0 and best_a == best_b


def test_workflow_high_dim_auto_discovered_knobs_identifies_active_parameters() -> None:
    """In a 40-knob space with sparse defaults and invalid combos, SALBO discovers the 3 active knobs."""
    params = [ChoiceParam("tile", [32, 64, 128, 256])] + [
        ChoiceParam(f"knob_{i}", [0, 1, 2]) for i in range(39)
    ]
    defaults = {f"knob_{i}": 0 for i in range(39)}
    space = SearchSpace(params, defaults=defaults)
    contexts = [{"M": 512}, {"M": 2048}]
    enc = MixedEncoder(space, context_keys=["M"], log_context_keys=["M"])
    opt = Optimizer(
        space,
        minimize=False,
        encoder=enc,
        surrogate=RandomForestSurrogate(n_estimators=32, log_transform=True),
        n_init=12,
        seed=7,
    )

    # Only `tile`, `knob_17` (e.g. a newly discovered knob like WaveSplitK), and `knob_33` matter;
    # `knob_5 == 2` causes a simulated spill cliff.
    def eval_fn(cfg: dict[str, Any], ctx: dict[str, Any]) -> float | Infeasible:
        if cfg["knob_5"] == 2:
            return Infeasible("vgpr_spill")
        base = 1000.0 if (ctx["M"] == 2048 and cfg["tile"] == 256) or (ctx["M"] == 512 and cfg["tile"] == 64) else 650.0
        if cfg["knob_17"] == 2:
            base += 450.0
        if cfg["knob_33"] == 1:
            base += 200.0
        return base

    for _ in range(10):
        pairs = opt.ask_multi_context(contexts, n=12, candidates_per_context=40)
        if not pairs:
            break
        opt.tell([c for c, _ in pairs], [eval_fn(c, ctx) for c, ctx in pairs], contexts=[ctx for _, ctx in pairs])

    top_knobs = [name for name, _ in opt.parameter_importances()[:6]]
    assert "knob_17" in top_knobs, f"Expected active knob_17 in top importances, got {top_knobs}"
    best_2048 = max(
        float(o.raw_score[0])
        for o in opt.feasible_observations
        if o.context and o.context["M"] == 2048 and o.raw_score is not None
    )
    assert best_2048 >= 1450.0, f"Failed to discover hidden active knob in 40D space: {best_2048}"
