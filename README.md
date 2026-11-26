# SALBO

**S**urrogate **A**sk-tell **L**aplace **B**ayesian **O**ptimizer.

A small Python library originally designed for **GPU kernel optimization** (tile sizes, wave/workgroup layouts, unroll depth, LDS/VGPR spill cliffs, and multi-shape GEMM tuning), built on Batch SMAC + Laplace-smoothed Expected Improvement with Constraints (EIC) + SAEA using only `numpy` and `scikit-learn`.

Because there are no GPU, compiler, or framework dependencies inside `salbo`, you can plug in any GPU kernel binary, compiler schedule, Python callback, or coding-agent loop without modifying the library.

---

## Overview

When each evaluation is expensive (compiling a GPU kernel, running a benchmark, or running a simulation), grid search and pure genetic algorithms burn most of their budget on slow or broken configurations. SALBO fits two Random Forests on measured results as they arrive:

- **Fewer evaluations than pure GA or grid search.** Every measured point updates the performance surrogate, so the search focuses budget on promising regions instead of mutating blindly across large populations.
- **No prior model or seeds required.** It learns parameter interactions directly from measured outcomes with no analytical hardware model or hand-tuned starting points. Existing known configs can still be fed in at `t = 0` when available.
- **Finds which knobs matter.** Random Forest splits spend their depth on high-impact parameters and ignore dead knobs across 10–40+ dimensions. `feature_importances()` reports what drove the results.
- **Learns both good and bad regions.** `LaplaceFeasibility` trains a classifier on feasible vs. infeasible results (`EIC = EI * P_smooth(feasible)`). Any failure condition (register spills, shared-memory overflow, compile errors, verification mismatches, OOMs, timeouts) can be returned as `Infeasible("reason")`. Laplace smoothing keeps high-performing boundary regions reachable instead of zeroing them out permanently.
- **Keeps multiple performance basins alive.** Tuning spaces often have distinct near-optimal basins (for example, high-occupancy small tiles vs. compute-bound large tiles). `AutoSearch` scores every unseen config directly when `<= 4,000` remain, and switches to a CPU-side evolutionary search (`SAEASearch`: diverse elites + crossover/mutation + random immigrants) on larger spaces so it does not get stuck on one peak.
- **Multi-regime and cost-aware search.** `PortfolioEI` handles single generalists (`mode="mean"`), multi-config portfolios (`mode="max"`), and worst-case ratios across regimes such as cold + warm cache (`mode="min"`). An optional `cost_fn` weights acquisition by `EI / cost`, balancing cheap cached re-evaluations against expensive new builds in one loop.

---

## Comparison with Other Methods

| Method | How it works | What SALBO does better |
|---|---|---|
| **Standard GA** | Evolves a population via blind crossover and mutation across generations, discarding most structural information from past runs. | Fits a Random Forest surrogate on every measured result, cutting real evaluations and wall time significantly; explicitly learns failure cliffs via `LaplaceFeasibility` instead of repeatedly mutating into spills or errors. |
| **GOMEA / GOMEA-LT** | Builds a linkage tree over a large population to mix correlated discrete variables together. | Learns knob interactions in ~20-50 evaluations without needing a large population; keeps disjoint performance basins far apart in parameter space alive (where a single linkage tree tends to collapse or break blocks when mixing basins); natively handles continuous floats, context features `(M, N, K)`, and `EI / cost`. |
| **Gaussian Process BO** (e.g. BoTorch) | Fits a smooth kernel Gaussian Process over continuous vectors (`O(N^3)` fit cost, usually PyTorch-backed). | Handles mixed discrete, categorical, and coupled `CompoundParam` spaces plus sharp discontinuities (tile divisibility, cache/register cliffs) at `O(N log N)` fit cost, with only `numpy` and `scikit-learn`. |
| **Grid / Random Search** | Sweeps or samples the parameter space without learning from prior measurements. | Scales to spaces with millions or billions of configurations and focuses budget on high-performing, feasible regions. |

*(For tiny spaces with fewer than ~100 cheap configs, an exhaustive sweep is still simplest; for smooth, low-dimensional purely continuous functions, a Gaussian Process can fit slightly tighter.)*

---

## Installation

### Python (`pip`)
```bash
pip install "git+https://github.com/adelj88/salbo.git"
```

Local development:
```bash
git clone https://github.com/adelj88/salbo.git
cd salbo
pip install -e ".[dev]"
pytest -q
```

### CMake `FetchContent`
```cmake
include(FetchContent)
FetchContent_Declare(
    salbo
    GIT_REPOSITORY https://github.com/adelj88/salbo.git
    GIT_TAG        main # pin a commit hash for reproducible builds
)
FetchContent_MakeAvailable(salbo)
# Add ${salbo_SOURCE_DIR}/src to PYTHONPATH when invoking your tuner script
```

Requires Python `>= 3.10`, `numpy`, and `scikit-learn`.

---

## Quick Start

SALBO can be used with **zero Python** (`salbo run --spec tune.json`), in **~15 lines of Python**, or via a stateless JSON CLI for agent loops.

### Option A: Zero Python (`salbo run --spec tune.json`)

Write one small JSON file pointing at your existing benchmark binary or script:

```json
{
  "space": {
    "tile_m":   [32, 64, 128, 256],
    "tile_n":   [32, 64, 128, 256],
    "unroll_k": [16, 32, 64],
    "swizzle":  ["none", "xor", "pad"]
  },
  "cmd": "./my_bench --tm {tile_m} --tn {tile_n} --uk {unroll_k} --sw {swizzle}",
  "maximize": true,
  "budget": 60,
  "batch_size": 4,
  "log": "run.jsonl",
  "score_regex": "([0-9.]+)\\s+GFLOPS",
  "infeasible_exit_codes": {"3": "register_spill", "4": "verification_failed"}
}
```

Then run:
```bash
python3 -m salbo run --spec tune.json
```

See `examples/zero_python/` for a runnable example and [docs/space_json_guide.md](docs/space_json_guide.md) for all `tune.json` fields (including `contexts` and parallel `workers`).

### Option B: Python API (~15 lines)

```python
from salbo import Infeasible, Optimizer, SearchSpace

space = SearchSpace.from_dict({
    "tile_m":   [32, 64, 128, 256],
    "tile_n":   [32, 64, 128, 256],
    "unroll_k": [16, 32, 64],
    "prefetch": [0, 1, 2],
    "swizzle":  ["none", "xor", "pad"],
})

def evaluate(batch):
    outcomes = []
    for cfg in batch:
        result = compile_and_bench(cfg) # user evaluator
        if result is None:
            outcomes.append(Infeasible("register_spill"))
        else:
            outcomes.append(result.tflops)
    return outcomes

opt = Optimizer(space, minimize=False, seed=0)
best = opt.run(evaluate, budget=60, batch_size=4)
print(opt.summary())
```

### Option C: Stateless CLI for Agent Loops (`python -m salbo ask / tell / status`)

For non-Python harnesses or agent optimization loops, SALBO includes a stateless JSON CLI backed by an append-only JSONL log:

```bash
# 1. Propose 4 unseen configs as JSON on stdout
python3 -m salbo ask --space space.json --log run.jsonl -n 4 --maximize > batch.json

# 2. Evaluate batch.json with your compiler/benchmark binary and write results.json:
#    [{"config": {...}, "score": 84.2}, {"config": {...}, "feasible": false, "reason": "vgpr_spill"}]

# 3. Record results into run.jsonl
python3 -m salbo tell --space space.json --log run.jsonl --results results.json --maximize

# 4. Print current best, feasibility rate, failure reasons, and top knobs
python3 -m salbo status --space space.json --log run.jsonl --maximize
```

See [docs/space_json_guide.md](docs/space_json_guide.md) for the full `space.json`, `results.json`, and multi-context CLI format, and `examples/agent_loop.sh` for a working shell loop.

---

## Usage Patterns

### 1. Explicit Parameter Types & Validation
Use `IntParam`, `FloatParam`, `ChoiceParam`, and `CompoundParam` when you need log scaling, continuous floats, or coupled parameter dicts (mutated as one unit during search, unpacked into separate columns for tree splits). Attach cheap checks to `pre_filter` and slower deterministic checks to `validator` (evaluated lazily on top finalists only):

```python
from salbo import ChoiceParam, CompoundParam, FloatParam, IntParam, SearchSpace

space = SearchSpace(
    [
        CompoundParam("tile_group", [
            {"mt0": 64,  "mt1": 128, "waves": [2, 2]},
            {"mt0": 128, "mt1": 128, "waves": [2, 4]},
        ]),
        IntParam("depth_k", [16, 32, 64, 128], log=True),
        FloatParam("split_ratio", 0.25, 4.0, log=True),
        ChoiceParam("layout", ["row", "col"]),
    ],
    pre_filter=lambda c: c["tile_group"]["mt0"] * c["depth_k"] <= 16384,
    validator=expensive_compiler_check,
)
```

### 2. Negative / Infeasible Constraints
`LaplaceFeasibility` is a plain binary classifier trained on whatever your evaluator returns as `Infeasible("reason")` (or `None` / `NaN`). It is not tied to register spills; any failure mode can be tracked or combined:

```python
from salbo import Infeasible, LaplaceFeasibility, Optimizer

def evaluate(batch):
    outcomes = []
    for cfg in batch:
        build = compile_kernel(cfg)
        if not build.ok:
            outcomes.append(Infeasible("compile_error"))
        elif build.scratch_bytes > 0:
            outcomes.append(Infeasible("register_spill"))
        elif build.lds_bytes > 65536:
            outcomes.append(Infeasible("lds_overflow"))
        else:
            res = run_and_verify(build)
            if res.max_abs_error > 1e-3:
                outcomes.append(Infeasible("verification_failed"))
            elif res.latency_ms > sla_limit_ms:
                outcomes.append(Infeasible("sla_timeout"))
            else:
                outcomes.append(res.tflops)
    return outcomes

# Higher `prior` softens avoidance near failure boundaries.
opt = Optimizer(
    space,
    minimize=False,
    feasibility=LaplaceFeasibility(n_estimators=100, prior=1.0),
)
```

- **Hard failure vs. soft tradeoff:** Return `Infeasible("reason")` for hard cliffs you want avoided. All reasons are logged to `JsonlStore` and counted in `opt.summary()["infeasible_reasons"]`. For soft tradeoffs (cold vs. warm throughput, speed vs. power), return a score vector with `PortfolioEI(mode="min")` or pass a `cost_fn`.
- **In the CLI (`salbo tell`):** Mark an infeasible point with `{"config": {...}, "feasible": false, "reason": "verification_failed"}`.
- **Cheap deterministic rules:** Put closed-form checks (such as `tile_m % wave_m == 0`) in `pre_filter` or `validator` so they do not consume evaluation budget.

### 3. Multi-Context & Cost-Aware Search (`EI / cost`)
Pass context dicts (for example `{"M": 2048, "N": 4096, "K": 4096}`) to `ask_multi_context(...)` with a `cost_fn`:

```python
from salbo import MixedEncoder, Optimizer, PortfolioEI, canonical_key

compiled = set()
cost_fn = lambda cfgs, ctxs: [1.0 if canonical_key(c) in compiled else 10.0 for c in cfgs]

opt = Optimizer(
    space,
    minimize=False,
    encoder=MixedEncoder(space, context_keys=["M", "N", "K"], log_context_keys=["M", "N", "K"]),
    acquisition=PortfolioEI(mode="min", cost_fn=cost_fn),  # "max" | "mean" | "min"
)

pairs = opt.ask_multi_context(shapes, n=8, max_per_context=2)
```

Already-compiled configs get cross-timed cheaply on other shapes (`cost = 1`), while new configs are compiled when their predicted gain justifies the higher build cost.

### 4. Finite Pools, Prediction & Resume
- `FinitePool(candidates)`: search over an explicit list of pre-compiled or pre-enumerated configs.
- `JsonlStore("run.jsonl")`: pass `store=JsonlStore(...)` to `Optimizer` for atomic checkpointing and resume.
- `opt.predict(configs, contexts=...)`: returns `(score_mean, loss_std, p_feasible)` on unseen configs.
- `opt.best_per_context(contexts)` and `opt.feature_importances()`: per-context winners and knob rankings.

---

## Modules & Hyperparameters

| Module | Role |
|---|---|
| `salbo.space` | `IntParam`, `FloatParam`, `ChoiceParam`, `CompoundParam`, `SearchSpace` (`from_dict`), `FinitePool` |
| `salbo.encoding` | `MixedEncoder` (numeric, log2, one-hot, recursive `CompoundParam` unpacking, context features) |
| `salbo.surrogate` | `RandomForestSurrogate` (scalar, per-component, multi-output), `LaplaceFeasibility`, `Infeasible` |
| `salbo.acquisition` | `ExpectedImprovement`, `PortfolioEI(mode="max" \| "mean" \| "min", cost_fn=...)` |
| `salbo.search` | `ExactSearch`, `SAEASearch`, `AutoSearch` |
| `salbo.batch` | `BatchSelector` (`auto` / `constant_liar` / `thompson`) + pending dedup |
| `salbo.store` | `JsonlStore` atomic append & resume |
| `salbo.optimizer` | `Optimizer` (`ask`, `ask_multi_context`, `tell`, `run`, `predict`, `best`, `best_per_context`, `summary`) |
| `salbo.cli` | Stateless JSON CLI (`salbo ask / tell / status`) |

All model knobs are exposed as constructor arguments with defaults:

| Component | Key Arguments (Defaults) |
|---|---|
| `Optimizer` | `minimize=True`, `n_init=None` (auto `8..20`), `min_feasible_for_model=3`, `seed=0` |
| `RandomForestSurrogate` | `n_estimators=100`, `min_samples_leaf=2`, `max_features="sqrt"`, `log_transform=True`, `per_output_threshold=8`, `n_jobs=1` |
| `LaplaceFeasibility` | `n_estimators=100`, `min_samples_leaf=2`, `max_features="sqrt"`, `prior=1.0`, `n_jobs=1` |
| `PortfolioEI` | `xi=0.01`, `mode="max" \| "mean" \| "min"`, `cost_fn=None` |
| `AutoSearch` / `SAEASearch` | `exact_threshold=4000`, `pop_size=256`, `n_gens=2`, `mut_rate=0.15`, `cx_rate=0.7`, `tournament_k=3`, `random_pool=64` |
| `BatchSelector` | `strategy="auto" \| "constant_liar" \| "thompson"`, `liar="mean" \| "worst"`, `kb_max_batch=8` |

---

## Guides & Examples

- [docs/space_json_guide.md](docs/space_json_guide.md): `tune.json`, `space.json`, `results.json`, multi-context CLI, and agent loop reference
- [docs/tuning_guide.md](docs/tuning_guide.md): choosing `pre_filter` / `validator` / `Infeasible`, `PortfolioEI` modes, `cost_fn`, and cutting evaluation overhead
- `examples/zero_python/`: zero-Python `salbo run --spec tune.json` example
- `examples/basic_constrained.py`: minimal ~20-line Python example with spill feasibility learning
- `examples/multi_shape_cost.py`: multi-context `(M, N, K)` tuning with `EI / cost` and cold+warm `mode="min"`
- `examples/batched_parallel_cache.py`: Thompson batching, parallel builds, and cached multi-shape reuse
- `examples/hip_gemm/`: optional ROCm HIP tiled SGEMM harness supporting both JIT (`--compiler hiprtc`) and parallel AOT LTO (`--compiler amdclang++ --jobs 4`) with module caching, spill detection, and numerical verification
- `examples/agent_loop.sh`: stateless JSON CLI loop

## License

MIT - see [LICENSE](LICENSE).
