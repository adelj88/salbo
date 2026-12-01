# SALBO

SALBO (Surrogate Ask-tell Laplace Bayesian Optimizer) is a small Python library built for GPU kernel optimization (tile sizes, wave/workgroup layouts, unroll depth, LDS/VGPR spill cliffs, and multi-shape GEMM tuning). It combines a penalized-infeasible Random Forest surrogate, Laplace-smoothed Expected Improvement with Constraints (EIC), population-free bias-corrected Mutual-Information EDA (`LinkageEDA`), and parallel Thompson sampling using only `numpy` and `scikit-learn`.

Because there are no GPU, compiler, or framework dependencies inside `salbo`, you can plug in any GPU kernel binary, compiler schedule, Python callback, or agent loop without modifying the library.

## Purpose

This repository aims to:

- Cut real evaluations and wall time compared to grid search or pure genetic algorithms when each evaluation is expensive (kernel compilation, benchmarking, or simulation).
- Learn parameter interactions and failure cliffs directly from measured outcomes, requiring no analytical hardware model or hand-tuned starting points.
- Handle mixed discrete, categorical, continuous, and coupled (`CompoundParam`) parameter spaces across 10-40+ dimensions, reporting which knobs mattered via `feature_importances()`.
- Stay small, modular, and dependency-light (`numpy` and `scikit-learn` only), usable from Python, CMake `FetchContent`, a zero-Python `tune.json` runner, or a stateless JSON CLI.

## Overview

SALBO fits two Random Forests on measured results as they arrive: a log-space performance surrogate (including infeasible points at a conservative 5x penalty so trees learn spill cliffs directly) and a `LaplaceFeasibility` binary classifier trained on feasible vs. `Infeasible("reason")` outcomes (`EIC = EI * P_smooth(feasible)`). Both models prune zero-variance columns and adapt `max_features` automatically (`"sqrt"` up to 64 active columns, `0.5` on wider high-dimensional spaces).

For candidate generation, `AutoSearch` evaluates every unseen config directly when `<= 4,000` remain (`ExactSearch`) and otherwise scores a one-shot candidate pool built from `LinkageEDA` (Miller-Madow bias-corrected pairwise Symmetric Uncertainty blocks, closed-form coordinate-factored projection on numeric-vector `ChoiceParam`s, and default-centered shrinkage priors on high-dimensional spaces), 1-coordinate and iso-product 2-coordinate incumbent neighbors, and stratified random immigrants. Parallel batches (`n > 1`) use hallucination-free Thompson tree sampling (`BatchSelector(strategy="thompson")`). `PortfolioEI` supports single generalists (`mode="mean"`), multi-config portfolios (`mode="max"`), worst-case ratios (`mode="min"`), multi-context `(M, N, K)` tuning (`ask_multi_context`), and cost-aware acquisition (`EI / cost`).

### Comparison with Other Methods

| Method | How it works | What SALBO does better |
|---|---|---|
| Standard GA | Evolves a population via blind crossover and mutation across generations, discarding most structural information from past runs | Fits a Random Forest surrogate on every measured result, cutting real evaluations and wall time; learns failure cliffs via `LaplaceFeasibility` instead of repeatedly mutating into spills or errors |
| GOMEA / GOMEA-LT | Builds a linkage tree over a large population to mix correlated discrete variables together | Learns knob interactions in ~20-50 evaluations without needing a large population; keeps disjoint performance basins alive; handles continuous floats, context features `(M, N, K)`, and `EI / cost` |
| Gaussian Process BO (e.g. BoTorch) | Fits a smooth kernel Gaussian Process over continuous vectors (`O(N^3)` fit cost, usually PyTorch-backed) | Handles mixed discrete, categorical, and coupled `CompoundParam` spaces plus sharp discontinuities (tile divisibility, cache/register cliffs) at `O(N log N)` fit cost with only `numpy` and `scikit-learn` |
| Grid / Random Search | Sweeps or samples the parameter space without learning from prior measurements | Scales to millions or billions of configurations and focuses budget on high-performing, feasible regions |

For tiny spaces with fewer than ~100 cheap configs, an exhaustive sweep is still simplest; for smooth, low-dimensional purely continuous functions, a Gaussian Process can fit slightly tighter.

### Modules and Hyperparameters

| Module | Role |
|---|---|
| `salbo.space` | `IntParam`, `FloatParam`, `ChoiceParam` (with numeric-vector iso-product neighbors and coordinate-box crossover), `CompoundParam`, `SearchSpace` (`from_dict`, `defaults`), `FinitePool` |
| `salbo.encoding` | `MixedEncoder` (cached numeric/log2/small-int one-hot, `seq_num`, recursive `CompoundParam` unpacking, context features) |
| `salbo.eda` | `LinkageEDA` (Miller-Madow bias-corrected MI linkage, coordinate-factored vector projection, default-prior shrinkage), `soft_elite_weights` |
| `salbo.surrogate` | `RandomForestSurrogate` (adaptive `max_features`, zero-variance pruning, penalized-infeasible support), `LaplaceFeasibility`, `Infeasible` |
| `salbo.acquisition` | `ExpectedImprovement`, `PortfolioEI(mode="max" \| "mean" \| "min", cost_fn=...)` |
| `salbo.search` | `ExactSearch`, `SAEASearch` (1-shot `LinkageEDA` + incumbent neighbors + immigrants), `AutoSearch` |
| `salbo.batch` | `BatchSelector` (`thompson` / `auto`) and pending dedup |
| `salbo.store` | `JsonlStore` atomic append and resume |
| `salbo.optimizer` | `Optimizer` (`ask`, `ask_multi_context`, `tell`, `run`, `predict`, `best`, `best_per_context`, `parameter_importances`, `summary`) |
| `salbo.cli` | Zero-Python `salbo run` and stateless JSON CLI (`salbo ask / tell / status`) |

| Component | Key Arguments (Defaults) |
|---|---|
| `Optimizer` | `minimize=True`, `n_init=None` (auto `8..20`), `min_feasible_for_model=3`, `seed=0` |
| `RandomForestSurrogate` | `n_estimators=64`, `min_samples_leaf=1`, `min_samples_split=3`, `max_features="auto"`, `log_transform=True`, `per_output_threshold=8`, `n_jobs=1` |
| `LaplaceFeasibility` | `n_estimators=64`, `min_samples_leaf=1`, `max_features="auto"`, `prior=1.0`, `n_jobs=1` |
| `LinkageEDA` | `beta=4.0`, `alpha=0.5`, `su_floor=0.10`, `group_cap=4`, `max_block_cells=256`, `min_link_samples=12` |
| `PortfolioEI` | `xi=0.01`, `mode="max" \| "mean" \| "min"`, `cost_fn=None` |
| `AutoSearch` / `SAEASearch` | `exact_threshold=4000`, `pop_size=256`, `n_gens=2`, `mut_rate=0.15`, `cx_rate=0.7`, `random_pool=64` |
| `BatchSelector` | `strategy="thompson" \| "auto"`, `explore_frac=0.125` |

## Building the Project

### Prerequisites

- Python 3.10 or higher
- `numpy` and `scikit-learn`
- `pytest`, for the unit tests only

### Installation Steps

1. Install with `pip`:
   ```bash
   pip install "git+https://github.com/adelj88/salbo.git"
   ```
2. Or clone for local development:
   ```bash
   git clone https://github.com/adelj88/salbo.git
   cd salbo
   pip install -e ".[dev]"
   ```
3. Or include from CMake via `FetchContent`:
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

### Usage

#### Python API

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
        result = compile_and_bench(cfg)
        if result is None:
            outcomes.append(Infeasible("register_spill"))
        else:
            outcomes.append(result.tflops)
    return outcomes

opt = Optimizer(space, minimize=False, seed=0)
best = opt.run(evaluate, budget=60, batch_size=4)
print(opt.summary())
```

#### Zero-Python Runner (`salbo run --spec tune.json`)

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

```bash
python3 -m salbo run --spec tune.json
```

#### Stateless JSON CLI (`salbo ask / tell / status`)

```bash
# Propose 4 unseen configs as JSON on stdout
python3 -m salbo ask --space space.json --log run.jsonl -n 4 --maximize > batch.json

# Evaluate batch.json and write results.json:
#   [{"config": {...}, "score": 84.2}, {"config": {...}, "feasible": false, "reason": "vgpr_spill"}]

# Record results into run.jsonl and print summary
python3 -m salbo tell --space space.json --log run.jsonl --results results.json --maximize
python3 -m salbo status --space space.json --log run.jsonl --maximize
```

#### Explicit Types, Infeasible Constraints, and Multi-Context Search

```python
from salbo import (
    ChoiceParam, CompoundParam, FloatParam, IntParam,
    Infeasible, LaplaceFeasibility, MixedEncoder, Optimizer,
    PortfolioEI, SearchSpace, canonical_key,
)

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

compiled = set()
cost_fn = lambda cfgs, ctxs: [1.0 if canonical_key(c) in compiled else 10.0 for c in cfgs]

opt = Optimizer(
    space,
    minimize=False,
    encoder=MixedEncoder(space, context_keys=["M", "N", "K"], log_context_keys=["M", "N", "K"]),
    feasibility=LaplaceFeasibility(n_estimators=100, prior=1.0),
    acquisition=PortfolioEI(mode="min", cost_fn=cost_fn),
)
pairs = opt.ask_multi_context(shapes, n=8, max_per_context=2)
```

- `FinitePool(candidates)` searches over an explicit list of pre-enumerated configs.
- `JsonlStore("run.jsonl")` provides atomic checkpointing and resume.
- `opt.predict(configs, contexts=...)` returns `(score_mean, loss_std, p_feasible)` on unseen configs.
- `opt.best_per_context(contexts)` and `opt.feature_importances()` report per-context winners and knob rankings.

### Unit Tests

All 35 module, mathematical-contract, and workflow tests run on CPU:

```bash
pytest -q
```

## Examples and Guides

- [docs/space_json_guide.md](docs/space_json_guide.md): `tune.json`, `space.json`, `results.json`, multi-context CLI, and agent loop reference
- [docs/tuning_guide.md](docs/tuning_guide.md): choosing `pre_filter` / `validator` / `Infeasible`, `PortfolioEI` modes, `cost_fn`, and cutting evaluation overhead
- `examples/zero_python/`: zero-Python `salbo run --spec tune.json` example
- `examples/basic_constrained.py`: minimal ~20-line Python example with spill feasibility learning
- `examples/multi_shape_cost.py`: multi-context `(M, N, K)` tuning with `EI / cost` and cold+warm `mode="min"`
- `examples/batched_parallel_cache.py`: Thompson batching, parallel builds, and cached multi-shape reuse
- `examples/hip_gemm/`: optional ROCm HIP tiled SGEMM harness supporting JIT (`--compiler hiprtc`) and parallel AOT LTO (`--compiler amdclang++ --jobs 4`) with module caching, spill detection, and numerical verification
- `examples/agent_loop.sh`: stateless JSON CLI loop

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
