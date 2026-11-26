# `space.json` & Stateless CLI Guide

SALBO's CLI (`python -m salbo` or `salbo`) lets shell scripts, C++/HIP benchmark harnesses, and coding-agent loops run full Bayesian optimization without writing any Python glue.

---

## 1. `space.json` Schema

A `space.json` file is either:
- A **flat dict** mapping parameter names to specs, or
- A **wrapper object** `{"params": {...}, "context_keys": [...], "log_context_keys": [...]}` when using multi-context transfer (e.g. sharing one surrogate across GEMM shapes `M, N, K`).

### Parameter spec formats

Every parameter accepts either a **shorthand list** or an **explicit typed dict**:

```json
{
  "params": {
    "tile_m":   [32, 64, 128, 256],
    "tile_n":   {"type": "int", "low": 32, "high": 256, "step": 32, "log": true},
    "depth_k":  {"type": "int", "values": [16, 32, 64, 128], "log": true},
    "lr":       {"type": "float", "low": 0.0001, "high": 0.1, "log": true},
    "weight":   {"type": "float", "values": [0.1, 0.25, 0.5, 1.0]},
    "swizzle":  ["none", "xor", "pad"],
    "use_lds":  {"type": "choice", "choices": [false, true]},
    "wave_cfg": {
      "type": "compound",
      "bundles": [
        {"mt0": 64,  "mt1": 128, "waves": [2, 2]},
        {"mt0": 128, "mt1": 128, "waves": [2, 4]},
        {"mt0": 128, "mt1": 256, "waves": [4, 2]}
      ]
    }
  },
  "context_keys": ["M", "N", "K"],
  "log_context_keys": ["M", "N", "K"]
}
```

| Spec Form | Inferred Type | Notes |
|---|---|---|
| `[16, 32, 64, 128]` | `IntParam` | Automatically sets `log=True` when `>= 3` positive values span `>= 8×` |
| `[0.1, 0.5, 1.0]` | `FloatParam` | Discrete float grid |
| `["none", "xor"]` / `[false, true]` | `ChoiceParam` | Unordered categorical (one-hot encoded) |
| `[{"mt0": 64, ...}, ...]` | `CompoundParam` | Sampled/mutated atomically; every sub-field unpacked into tree features |
| `{"type": "int", "low": ..., "high": ..., "step": 1, "log": false}` | `IntParam` | Explicit integer range or `"values": [...]` |
| `{"type": "float", "low": ..., "high": ..., "log": false}` | `FloatParam` | Continuous float range or `"values": [...]` |
| `{"type": "choice", "choices": [...]}` | `ChoiceParam` | Explicit categorical |
| `{"type": "compound", "bundles": [...]}` | `CompoundParam` | Explicit coupled bundle |

---

## 2. `results.json` Schema (for `salbo tell`)

Pass a single JSON object or a JSON list of objects via `--results results.json` (or `--results -` from stdin).

### Feasible scalar result
```json
[
  {"config": {"tile_m": 128, "tile_n": 128, "depth_k": 32}, "score": 84.7}
]
```

### Feasible multi-regime vector result (e.g. `[cold_tflops, warm_tflops]` with `--mode min`)
```json
[
  {
    "config": {"tile_m": 128, "tile_n": 128, "depth_k": 32},
    "context": {"M": 2048, "N": 4096, "K": 4096},
    "score": [79.4, 86.2]
  }
]
```

### Infeasible / negative result (any custom reason string)
```json
[
  {"config": {"tile_m": 256, "tile_n": 256, "depth_k": 128}, "feasible": false, "reason": "vgpr_spill"},
  {"config": {"tile_m": 256, "tile_n": 128, "depth_k": 64},  "feasible": false, "reason": "verification_failed"},
  {"config": {"tile_m": 128, "tile_n": 256, "depth_k": 128}, "feasible": false, "reason": "compile_timeout"}
]
```

Any record with `"feasible": false` or `"score": null` is recorded as `Infeasible(reason)` and used to train `LaplaceFeasibility`.

---

## 3. One-File Zero-Python Runner (`salbo run --spec tune.json`)

If you already have a benchmark binary or script that accepts CLI flags, you do not need to write any Python or shell loop at all. Define one `tune.json`:

```json
{
  "space": "space.json",
  "cmd": "./my_bench --tm {tile_m} --tn {tile_n} --uk {unroll_k} --sw {swizzle}",
  "maximize": true,
  "budget": 60,
  "batch_size": 4,
  "workers": 1,
  "log": "run.jsonl",
  "score_regex": "([0-9.]+)\\s+GFLOPS",
  "infeasible_exit_codes": {"3": "register_spill", "4": "verification_failed"},
  "seed": 0
}
```

Run it directly:
```bash
python3 -m salbo run --spec tune.json
```

Notes:
- `"space"` can be either a path to `space.json` or an inline dict of parameters.
- If `"score_regex"` is omitted, SALBO parses the last non-empty stdout line as a float, a JSON array (for multi-regime scores like `[cold, warm]`), or a JSON object `{"score": ...}` / `{"feasible": false, "reason": "..."}`.
- Add `"contexts": [{"M": 1024, "N": 1024, "K": 1024}, ...]` (or a path to `contexts.json`) to tune across multiple problem sizes with `{M}`, `{N}`, `{K}` available in `"cmd"`.
- For `CompoundParam` keys like `"wave_cfg": {"mt0": 64, "mt1": 128}`, sub-fields are available as `{wave_cfg_mt0}`, `{wave_cfg_mt1}`.

---

## 4. Stateless CLI Commands (`ask` / `tell` / `status`)

### Single-problem loop
```bash
# Ask for 4 candidates
python3 -m salbo ask --space space.json --log run.jsonl -n 4 --maximize > batch.json

# Tell evaluated results (feasible scores and/or infeasible failures)
python3 -m salbo tell --space space.json --log run.jsonl --results results.json --maximize

# Inspect current best, feasibility rate, failure reasons, and top learned knobs
python3 -m salbo status --space space.json --log run.jsonl --maximize
```

### Multi-context loop (across shapes in `contexts.json`)
`contexts.json`:
```json
[
  {"M": 512,  "N": 2048, "K": 4096},
  {"M": 2048, "N": 4096, "K": 4096},
  {"M": 4096, "N": 4096, "K": 4096}
]
```

```bash
# Jointly pick 6 (config, context) pairs across all shapes
python3 -m salbo ask --space space.json --log run.jsonl \
  --contexts contexts.json -n 6 --max-per-context 2 --maximize --mode min > batch.json
```

Each entry in `batch.json` is `{"config": {...}, "context": {...}}`.

---

## 5. Coding-Agent Loop Recipe

When driving SALBO from an autonomous optimization agent:
1. Define the kernel's tunable knobs in `space.json` (the agent can also emit `space.json` directly after parsing a kernel's template parameters or YAML config).
2. Run `salbo ask -n <batch>` to get the next batch of configs.
3. Compile, verify numerically, and benchmark each config. Map compile errors, spills, OOMs, or verification mismatches to `{"feasible": false, "reason": "..."}`.
4. Feed outcomes back with `salbo tell`.
5. Call `salbo status` periodically, using `top_features` and `infeasible_reasons` to decide whether to widen promising knobs, narrow dead ones, or stop.
