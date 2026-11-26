"""Stateless JSON CLI for driving salbo from shell scripts, C++ harnesses, or agent loops.

Example agent / shell loop:
    # 1. Ask for 4 candidate configs (JSON list on stdout)
    salbo ask --space space.json --log run.jsonl -n 4 --maximize

    # 2. Record benchmark results (list of {"config": ..., "score": ...} or {"config": ..., "feasible": false, "reason": "vgpr_spill"})
    salbo tell --space space.json --log run.jsonl --results batch_results.json --maximize

    # 3. Inspect progress, feasibility rate, current best, and top knob importances
    salbo status --space space.json --log run.jsonl --maximize
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Sequence

import numpy as np

from .acquisition import PortfolioEI
from .batch import BatchSelector
from .encoding import MixedEncoder
from .optimizer import Optimizer
from .search import AutoSearch
from .space import Config, SearchSpace
from .store import JsonlStore
from .surrogate import Infeasible, LaplaceFeasibility, RandomForestSurrogate


def _load_space_obj(raw: Any) -> tuple[SearchSpace, list[str], list[str]]:
    if isinstance(raw, dict) and "params" in raw and isinstance(raw["params"], dict):
        params_spec = raw["params"]
        ctx_keys = list(raw.get("context_keys", []))
        log_ctx_keys = list(raw.get("log_context_keys", []))
    elif isinstance(raw, dict):
        params_spec = raw
        ctx_keys = []
        log_ctx_keys = []
    else:
        raise ValueError("space JSON must be a dict of parameter specs (or {'params': {...}})")
    return SearchSpace.from_dict(params_spec), ctx_keys, log_ctx_keys


def _load_space(path: str | Path) -> tuple[SearchSpace, list[str], list[str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return _load_space_obj(raw)


def _build_optimizer(args: argparse.Namespace) -> Optimizer:
    space, ctx_keys, log_ctx_keys = _load_space(args.space)
    minimize = not args.maximize
    encoder = MixedEncoder(
        space,
        context_keys=ctx_keys or None,
        log_context_keys=log_ctx_keys or None,
    )
    surrogate = RandomForestSurrogate(
        n_estimators=args.n_estimators,
        min_samples_leaf=args.min_samples_leaf,
        log_transform=not args.no_log_transform,
        n_jobs=args.n_jobs,
    )
    feasibility = LaplaceFeasibility(
        n_estimators=args.n_estimators,
        min_samples_leaf=args.min_samples_leaf,
        prior=args.laplace_prior,
        n_jobs=args.n_jobs,
    )
    acquisition = PortfolioEI(xi=args.xi, mode=args.mode)
    search = AutoSearch(
        exact_threshold=args.exact_threshold,
        pop_size=args.pop_size,
        n_gens=args.n_gens,
        mut_rate=args.mut_rate,
    )
    batch = BatchSelector(strategy=args.batch_strategy)
    store = JsonlStore(args.log)
    return Optimizer(
        space,
        minimize=minimize,
        encoder=encoder,
        surrogate=surrogate,
        feasibility=feasibility,
        acquisition=acquisition,
        search=search,
        batch=batch,
        store=store,
        n_init=args.n_init,
        seed=args.seed,
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--space", required=True, help="Path to JSON search-space definition")
    parser.add_argument("--log", required=True, help="Path to JSONL state/history file")
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--minimize", action="store_true", help="Minimize score (default)")
    direction.add_argument("--maximize", action="store_true", help="Maximize score (e.g. TFLOPS)")
    parser.add_argument("--mode", default="max", choices=["max", "mean", "min"])
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--laplace-prior", type=float, default=1.0)
    parser.add_argument("--no-log-transform", action="store_true")
    parser.add_argument("--xi", type=float, default=0.01)
    parser.add_argument("--exact-threshold", type=int, default=4000)
    parser.add_argument("--pop-size", type=int, default=256)
    parser.add_argument("--n-gens", type=int, default=2)
    parser.add_argument("--mut-rate", type=float, default=0.15)
    parser.add_argument("--batch-strategy", default="auto", choices=["auto", "constant_liar", "thompson"])
    parser.add_argument("--n-init", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)


def _parse_score_stdout(stdout: str, score_regex: str | None) -> Any:
    if score_regex:
        m = re.search(score_regex, stdout)
        if not m:
            return Infeasible("score_parse_failed")
        return float(m.group(1))
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return Infeasible("empty_output")
    last = lines[-1]
    try:
        parsed = json.loads(last)
        if isinstance(parsed, dict):
            if parsed.get("feasible", True) is False or parsed.get("score") is None:
                return Infeasible(str(parsed.get("reason", "infeasible")))
            return parsed["score"]
        return parsed
    except json.JSONDecodeError:
        try:
            return float(last)
        except ValueError:
            return Infeasible("score_parse_failed")


def _run_from_spec(spec_path: str | Path, budget_override: int | None = None) -> int:
    sp = Path(spec_path).resolve()
    spec_dir = sp.parent
    spec = json.loads(sp.read_text(encoding="utf-8"))

    raw_space = spec["space"]
    if isinstance(raw_space, str):
        space_file = Path(raw_space)
        if not space_file.is_absolute():
            space_file = spec_dir / space_file
        space, ctx_keys, log_ctx_keys = _load_space(space_file)
    else:
        space, ctx_keys, log_ctx_keys = _load_space_obj(raw_space)

    ctx_keys = list(spec.get("context_keys", ctx_keys))
    log_ctx_keys = list(spec.get("log_context_keys", log_ctx_keys))

    raw_contexts = spec.get("contexts")
    contexts: list[dict[str, Any]] | None = None
    if isinstance(raw_contexts, str):
        cf = Path(raw_contexts)
        if not cf.is_absolute():
            cf = spec_dir / cf
        contexts = json.loads(cf.read_text(encoding="utf-8"))
    elif isinstance(raw_contexts, list):
        contexts = raw_contexts

    log_path = spec.get("log")
    store: JsonlStore | None = None
    if log_path:
        lp = Path(log_path)
        if not lp.is_absolute():
            lp = spec_dir / lp
        store = JsonlStore(lp)

    n_est = int(spec.get("n_estimators", 80))
    opt = Optimizer(
        space,
        minimize=not bool(spec.get("maximize", False)),
        encoder=MixedEncoder(
            space,
            context_keys=ctx_keys or None,
            log_context_keys=log_ctx_keys or None,
        ),
        surrogate=RandomForestSurrogate(
            n_estimators=n_est,
            min_samples_leaf=int(spec.get("min_samples_leaf", 2)),
            log_transform=not bool(spec.get("no_log_transform", False)),
            n_jobs=int(spec.get("n_jobs", 1)),
        ),
        feasibility=LaplaceFeasibility(
            n_estimators=n_est,
            min_samples_leaf=int(spec.get("min_samples_leaf", 2)),
            prior=float(spec.get("laplace_prior", 1.0)),
            n_jobs=int(spec.get("n_jobs", 1)),
        ),
        acquisition=PortfolioEI(xi=float(spec.get("xi", 0.01)), mode=str(spec.get("mode", "max"))),
        search=AutoSearch(
            exact_threshold=int(spec.get("exact_threshold", 4000)),
            pop_size=int(spec.get("pop_size", 256)),
            n_gens=int(spec.get("n_gens", 2)),
            mut_rate=float(spec.get("mut_rate", 0.15)),
        ),
        batch=BatchSelector(strategy=str(spec.get("batch_strategy", "auto"))),
        store=store,
        n_init=spec.get("n_init"),
        seed=int(spec.get("seed", 0)),
    )

    cmd_tpl = spec["cmd"]
    score_regex = spec.get("score_regex")
    timeout_s = float(spec.get("timeout", 120.0))
    raw_infeas = spec.get("infeasible_exit_codes", {})
    infeas_map: dict[int, str] = (
        {int(k): str(v) for k, v in raw_infeas.items()}
        if isinstance(raw_infeas, dict)
        else {int(code): f"exit_{int(code)}" for code in raw_infeas}
    )

    def eval_one(item: tuple[Config, dict[str, Any] | None]) -> Any:
        cfg, ctx = item
        fmt_vars: dict[str, Any] = {}
        for k, v in cfg.items():
            fmt_vars[k] = v
            if isinstance(v, dict):
                for sk, sv in v.items():
                    fmt_vars[f"{k}_{sk}"] = sv
        if ctx:
            fmt_vars.update(ctx)
        if isinstance(cmd_tpl, list):
            argv = [str(tok).format(**fmt_vars) for tok in cmd_tpl]
        else:
            argv = shlex.split(str(cmd_tpl).format(**fmt_vars))
        try:
            proc = subprocess.run(
                argv,
                cwd=spec_dir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Infeasible("timeout")
        if proc.returncode != 0:
            reason = infeas_map.get(proc.returncode, f"exit_{proc.returncode}")
            return Infeasible(reason)
        return _parse_score_stdout(proc.stdout, score_regex)

    budget = int(budget_override if budget_override is not None else spec.get("budget", 40))
    batch_size = int(spec.get("batch_size", 1))
    workers = max(1, int(spec.get("workers", 1)))
    max_per_ctx = spec.get("max_per_context")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        while len(opt.observations) < budget:
            step = min(batch_size, budget - len(opt.observations))
            if contexts is not None:
                pairs = opt.ask_multi_context(contexts, n=step, max_per_context=max_per_ctx)
                if not pairs:
                    break
                outcomes = list(ex.map(eval_one, pairs)) if workers > 1 else [eval_one(p) for p in pairs]
                opt.tell([p[0] for p in pairs], outcomes, contexts=[p[1] for p in pairs])
            else:
                batch = opt.ask(step)
                if not batch:
                    break
                items = [(c, None) for c in batch]
                outcomes = list(ex.map(eval_one, items)) if workers > 1 else [eval_one(p) for p in items]
                opt.tell(batch, outcomes)

    print(json.dumps(opt.summary(), indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="salbo",
        description="SALBO: Surrogate Ask-tell Laplace Bayesian Optimizer CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a complete tuning loop from a JSON spec (zero Python)")
    p_run.add_argument("--spec", required=True, help="Path to tune.json specification file")
    p_run.add_argument("--budget", type=int, default=None, help="Optional budget override")

    p_ask = sub.add_parser("ask", help="Propose next candidate config(s) as JSON")
    _add_common_args(p_ask)
    p_ask.add_argument("-n", "--num", type=int, default=1, help="Number of candidates to propose")
    p_ask.add_argument("--context", default=None, help="Optional JSON context dict (e.g. '{\"M\":2048,\"N\":2048,\"K\":2048}')")
    p_ask.add_argument("--contexts", default=None, help="Optional JSON file/string list of contexts for multi-context ask")
    p_ask.add_argument("--max-per-context", type=int, default=None)

    p_tell = sub.add_parser("tell", help="Record evaluated result(s) into the JSONL log")
    _add_common_args(p_tell)
    p_tell.add_argument(
        "--results",
        default="-",
        help="Path to JSON result record or list of records ('-' reads stdin)",
    )

    p_status = sub.add_parser("status", help="Print optimization summary, best config, and top features as JSON")
    _add_common_args(p_status)
    p_status.add_argument("--top-k", type=int, default=8)

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run_from_spec(args.spec, budget_override=args.budget)

    opt = _build_optimizer(args)

    if args.command == "ask":
        if args.contexts is not None:
            ctx_path = Path(args.contexts)
            ctx_list = json.loads(
                ctx_path.read_text(encoding="utf-8") if ctx_path.is_file() else args.contexts
            )
            pairs = opt.ask_multi_context(
                ctx_list, n=args.num, max_per_context=args.max_per_context
            )
            payload = [{"config": cfg, "context": ctx} for cfg, ctx in pairs]
        else:
            ctx = json.loads(args.context) if args.context is not None else None
            if len(opt.observations) > 0:
                opt._rng = np.random.default_rng(args.seed + 7919 * len(opt.observations))
            payload = opt.ask(args.num, context=ctx)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "tell":
        raw_text = (
            sys.stdin.read()
            if args.results == "-"
            else Path(args.results).read_text(encoding="utf-8")
        )
        data = json.loads(raw_text)
        records: list[dict[str, Any]] = data if isinstance(data, list) else [data]
        cfgs = []
        outcomes = []
        ctxs = []
        has_ctx = False
        for rec in records:
            cfgs.append(rec["config"])
            ctx = rec.get("context")
            if ctx is not None:
                has_ctx = True
            ctxs.append(ctx)
            if rec.get("feasible", True) is False or rec.get("score") is None:
                outcomes.append(Infeasible(str(rec.get("reason", "infeasible"))))
            else:
                outcomes.append(rec["score"])
        opt.tell(cfgs, outcomes, contexts=ctxs if has_ctx else None)
        print(json.dumps({"recorded": len(records), "total_evaluations": len(opt.observations)}))
        return 0

    if args.command == "status":
        print(json.dumps(opt.summary(top_k_features=args.top_k), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
