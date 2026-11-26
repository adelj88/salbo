"""Unit tests for salbo core modules and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from salbo import (
    AutoSearch,
    BatchSelector,
    ChoiceParam,
    CompoundParam,
    ExpectedImprovement,
    FinitePool,
    FloatParam,
    INFEASIBLE,
    Infeasible,
    IntParam,
    JsonlStore,
    LaplaceFeasibility,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)
from salbo.cli import main as cli_main


def test_search_space_from_dict_mixed_specs():
    space = SearchSpace.from_dict(
        {
            "tile": [16, 32, 64, 128, 256],
            "lr": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True},
            "step_int": {"type": "int", "low": 2, "high": 8, "step": 2},
            "swizzle": ["none", "xor"],
            "bundle": [{"mt0": 64, "mt1": 128}, {"mt0": 128, "mt1": 128}],
        }
    )
    assert isinstance(space["tile"], IntParam) and space["tile"].log is True
    assert isinstance(space["lr"], FloatParam) and space["lr"].log is True
    assert isinstance(space["step_int"], IntParam) and space["step_int"].values == (2, 4, 6, 8)
    assert isinstance(space["swizzle"], ChoiceParam)
    assert isinstance(space["bundle"], CompoundParam)


def test_mixed_encoder_unpacks_compound_and_context():
    space = SearchSpace(
        [
            IntParam("depth_u", [16, 32, 64], log=True),
            ChoiceParam("swizzle", ["none", "xor"]),
            CompoundParam(
                "mi_group",
                [
                    {"MI": [16, 16, 16, 1], "WaveGroup": [2, 2], "Use1LDS": True},
                    {"MI": [32, 32, 8, 1], "WaveGroup": [4, 1], "Use1LDS": False},
                ],
            ),
        ]
    )
    enc = MixedEncoder(space, context_keys=["M", "N", "K"], log_context_keys=["M", "N", "K"])
    cfgs = [
        {
            "depth_u": 32,
            "swizzle": "xor",
            "mi_group": {"MI": [16, 16, 16, 1], "WaveGroup": [2, 2], "Use1LDS": True},
        },
        {
            "depth_u": 64,
            "swizzle": "none",
            "mi_group": {"MI": [32, 32, 8, 1], "WaveGroup": [4, 1], "Use1LDS": False},
        },
    ]
    ctxs = [{"M": 1024, "N": 2048, "K": 512}, {"M": 4096, "N": 4096, "K": 1024}]
    X = enc.transform(cfgs, ctxs)
    assert X.shape == (2, 13)
    assert len(enc.feature_names) == 13
    assert np.isclose(X[0, 0], 5.0)
    assert np.isclose(X[1, -3], 12.0)
    assert np.all(np.isfinite(X))


def test_scalar_optimization_with_infeasible_region_and_predict_summary():
    space = SearchSpace([IntParam("x", low=0, high=15), IntParam("y", low=0, high=15)])

    def evaluate(batch):
        out = []
        for c in batch:
            if c["x"] + c["y"] > 14:
                out.append(Infeasible("spill"))
            else:
                out.append(1.0 + 0.1 * ((c["x"] - 7) ** 2 + (c["y"] - 5) ** 2))
        return out

    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=40, log_transform=True),
        feasibility=LaplaceFeasibility(n_estimators=40),
        acquisition=ExpectedImprovement(xi=0.01),
        n_init=10,
        seed=42,
    )
    best = opt.run(evaluate, budget=40, batch_size=1)
    assert best is not None and best.feasible
    assert float(best.raw_score[0]) <= 1.2

    mean_pred, std_pred, p_feas = opt.predict([{"x": 7, "y": 5}, {"x": 15, "y": 15}])
    assert mean_pred.shape == (2, 1)
    assert std_pred.shape == (2, 1)
    assert p_feas[0] > p_feas[1]

    info = opt.summary()
    assert info["total_evaluations"] == 40
    assert info["best"] is not None
    assert "spill" in info["infeasible_reasons"]


def test_portfolio_ei_min_mode_prefers_balanced_cold_warm():
    candidates = [
        {"id": "cold_only", "tile": 64, "prefetch": 1},
        {"id": "warm_only", "tile": 256, "prefetch": 3},
        {"id": "balanced", "tile": 128, "prefetch": 2},
        {"id": "slow", "tile": 32, "prefetch": 0},
    ]
    scores_map = {
        "cold_only": [100.0, 50.0],
        "warm_only": [55.0, 100.0],
        "balanced": [92.0, 92.0],
        "slow": [40.0, 40.0],
    }
    pool = FinitePool(candidates)
    opt = Optimizer(
        pool,
        minimize=False,
        surrogate=RandomForestSurrogate(n_estimators=30),
        acquisition=PortfolioEI(mode="min"),
        n_init=2,
        seed=0,
    )
    opt.run(lambda batch: [scores_map[c["id"]] for c in batch], budget=4, batch_size=1)
    best = opt.best()
    assert best is not None
    assert best.config["id"] == "balanced"


def test_pending_and_batch_dedup_constant_liar_and_thompson():
    space = SearchSpace(
        [
            IntParam("a", [1, 2, 4, 8, 16]),
            IntParam("b", [1, 2, 4, 8, 16]),
            ChoiceParam("c", ["r", "c"]),
        ]
    )
    for strategy, bsz in [("constant_liar", 4), ("thompson", 12)]:
        opt = Optimizer(
            space,
            minimize=False,
            surrogate=RandomForestSurrogate(n_estimators=25),
            batch=BatchSelector(strategy=strategy),
            n_init=8,
            seed=7,
        )
        init = opt.ask(8)
        assert len({canonical_key(c) for c in init}) == 8
        opt.tell(init, [float(c["a"] + c["b"]) for c in init])

        b1 = opt.ask(bsz)
        b2 = opt.ask(2)
        keys_1 = {canonical_key(c) for c in b1}
        keys_2 = {canonical_key(c) for c in b2}
        assert len(keys_1) == bsz
        assert len(keys_2) == 2
        assert keys_1.isdisjoint(keys_2)


def test_saea_lazy_validation():
    validator_calls = {"count": 0}

    def lazy_validator(cfg):
        validator_calls["count"] += 1
        return (cfg["a"] + cfg["b"]) % 2 == 0

    space = SearchSpace(
        [
            IntParam("a", low=0, high=19),
            IntParam("b", low=0, high=19),
            IntParam("c", low=0, high=19),
            FloatParam("d", 0.1, 10.0, log=True),
        ],
        validator=lazy_validator,
    )
    opt = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=20),
        search=AutoSearch(exact_threshold=100, pop_size=48, n_gens=2, random_pool=16),
        n_init=6,
        seed=3,
    )
    init = opt.ask(6)
    opt.tell(init, [1.0 + float(c["a"] + c["b"]) for c in init])

    before = validator_calls["count"]
    nxt = opt.ask(1)
    after = validator_calls["count"]
    assert len(nxt) == 1
    assert (nxt[0]["a"] + nxt[0]["b"]) % 2 == 0
    assert (after - before) < 15


def test_jsonl_store_checkpoint_and_resume(tmp_path: Path):
    log_path = tmp_path / "tune.jsonl"
    space = SearchSpace([IntParam("x", low=1, high=10), IntParam("y", low=1, high=10)])

    opt1 = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=20),
        store=JsonlStore(log_path),
        n_init=5,
        seed=11,
    )
    b1 = opt1.ask(6)
    opt1.tell(b1, [float(c["x"] + c["y"]) if i != 2 else Infeasible("spill") for i, c in enumerate(b1)])

    opt2 = Optimizer(
        space,
        minimize=True,
        surrogate=RandomForestSurrogate(n_estimators=20),
        store=JsonlStore(log_path),
        n_init=5,
        seed=11,
    )
    assert len(opt2.observations) == 6
    assert len(opt2.feasible_observations) == 5
    nxt = opt2.ask(4)
    seen_before = {canonical_key(c) for c in b1}
    assert all(canonical_key(c) not in seen_before for c in nxt)


def test_multi_context_cost_aware_and_best_per_context():
    pool = FinitePool([{"tile": t, "du": d} for t in (32, 64, 128, 256) for d in (16, 32, 64)])
    compiled: set[tuple] = set()

    def cost_fn(cfgs, ctxs):
        return np.array([1.0 if canonical_key(c) in compiled else 25.0 for c in cfgs])

    contexts = [{"M": 512, "N": 512, "K": 512}, {"M": 4096, "N": 4096, "K": 1024}]
    opt = Optimizer(
        pool,
        minimize=False,
        encoder=MixedEncoder(pool, context_keys=["M", "N", "K"], log_context_keys=["M", "N", "K"]),
        surrogate=RandomForestSurrogate(n_estimators=25),
        acquisition=PortfolioEI(mode="min", cost_fn=cost_fn),
        n_init=6,
        seed=5,
    )

    def sim_score(cfg, ctx):
        ideal = 64.0 if ctx["M"] < 1000 else 256.0
        dist = abs(np.log2(cfg["tile"]) - np.log2(ideal))
        return [80.0 / (1.0 + 0.4 * dist), 95.0 / (1.0 + 0.3 * dist)]

    for _ in range(5):
        pairs = opt.ask_multi_context(contexts, n=3)
        cfgs = [p[0] for p in pairs]
        ctxs = [p[1] for p in pairs]
        for c in cfgs:
            compiled.add(canonical_key(c))
        opt.tell(cfgs, [sim_score(c, s) for c, s in pairs], contexts=ctxs)

    assert len(opt.observations) == 15
    per_ctx = opt.best_per_context(contexts)
    assert len(per_ctx) == 2
    assert all(obs is not None for _, obs in per_ctx)
    imps = opt.feature_importances()
    assert len(imps) == 5
    assert np.isclose(sum(v for _, v in imps), 1.0, atol=1e-6)


def test_stateless_cli_ask_tell_status_roundtrip(tmp_path: Path, capsys):
    space_file = tmp_path / "space.json"
    log_file = tmp_path / "run.jsonl"
    res_file = tmp_path / "res.json"
    space_file.write_text(
        json.dumps({"a": [1, 2, 4, 8], "b": [1, 2, 4, 8], "mode": ["x", "y"]}),
        encoding="utf-8",
    )

    for _ in range(3):
        rc = cli_main(["ask", "--space", str(space_file), "--log", str(log_file), "-n", "3", "--maximize", "--n-estimators", "20", "--n-init", "5"])
        assert rc == 0
        batch = json.loads(capsys.readouterr().out)
        assert len(batch) == 3

        results = [
            {"config": c, "feasible": False, "reason": "oom"}
            if c["a"] * c["b"] >= 64
            else {"config": c, "score": float(c["a"] + c["b"] + (2 if c["mode"] == "x" else 0))}
            for c in batch
        ]
        res_file.write_text(json.dumps(results), encoding="utf-8")
        rc = cli_main(["tell", "--space", str(space_file), "--log", str(log_file), "--results", str(res_file), "--maximize", "--n-estimators", "20", "--n-init", "5"])
        assert rc == 0
        _ = capsys.readouterr()

    rc = cli_main(["status", "--space", str(space_file), "--log", str(log_file), "--maximize", "--n-estimators", "20", "--n-init", "5"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_evaluations"] == 9
    assert summary["best"] is not None


def test_cli_run_from_json_spec(tmp_path: Path, capsys):
    bench = tmp_path / "bench.py"
    bench.write_text(
        "import sys\n"
        "a, b = int(sys.argv[1]), int(sys.argv[2])\n"
        "if a + b > 10: sys.exit(3)\n"
        "print(f'throughput: {50.0 + a * 2 + b:.2f} GFLOPS')\n",
        encoding="utf-8",
    )
    spec = tmp_path / "tune.json"
    spec.write_text(
        json.dumps(
            {
                "space": {"a": [1, 2, 4, 8], "b": [1, 2, 4, 8]},
                "cmd": f"python3 {bench.name} {{a}} {{b}}",
                "maximize": True,
                "budget": 12,
                "batch_size": 3,
                "log": "run.jsonl",
                "score_regex": r"([0-9.]+)\s+GFLOPS",
                "infeasible_exit_codes": {"3": "register_spill"},
                "n_estimators": 20,
                "n_init": 4,
                "seed": 0,
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["run", "--spec", str(spec)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_evaluations"] == 12
    assert summary["best"] is not None
    assert (tmp_path / "run.jsonl").is_file()

