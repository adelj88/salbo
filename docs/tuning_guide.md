# Practical Tuning Guide

Notes on choosing SALBO's settings when hooking up a new kernel, compiler, or simulator.

---

## 1. Constraints: `pre_filter` vs. `validator` vs. `Infeasible`

| Mechanism | When it runs | Use it for |
|---|---|---|
| `SearchSpace(..., pre_filter=fn)` | Before encoding (microseconds) | Cheap closed-form rules (`tile_m % wave_m == 0`, `lds_bytes <= 65536`) |
| `SearchSpace(..., validator=fn)` | Lazily on top-ranked finalists only | Slower deterministic checks (~1–50 ms, e.g. compiler config validation) |
| `Infeasible("reason")` in `tell()` | After real evaluation | Hardware/runtime cliffs only visible after compiling or running (VGPR spills, numerical error, OOM, timeout) |

Putting cheap rules in `pre_filter` keeps invalid combos out of the candidate pool. Returning `Infeasible("reason")` lets `LaplaceFeasibility` learn hardware cliffs from data without writing an analytical spill model.

---

## 2. Choosing `PortfolioEI(mode=...)`

When your evaluator returns a **scalar**, all modes behave identically. When it returns a **vector** (shape `K`):

- **`mode="max"` (default):** Library / portfolio tuning: rewards a candidate that beats *any* incumbent component (e.g. specializing different kernels for small vs. large GEMMs).
- **`mode="mean"`:** Single generalist: rewards average improvement across all components (e.g. one shared kernel across multiple shapes).
- **`mode="min"`:** Worst-case robust ratio: maximizes `min_k (score_k / best_k)` across regimes (e.g. finding a kernel that performs well under *both* cold L2-flushed and warm L2-resident runs).

---

## 3. Setting `cost_fn` (`EI / cost`) for Unified Cached + New Builds

When evaluating an already-compiled candidate on another problem size costs ~1 unit (milliseconds) while compiling a new candidate costs `C` units (seconds):

```python
cost_fn = lambda cfgs, ctxs: [1.0 if canonical_key(c) in compiled else C for c in cfgs]
```

**Rule of thumb for `C`:**
Use the *amortized* compile-to-bench ratio: `(compile_time_per_kernel / n_shapes) / bench_time_per_pair`.
- **Seeded with decent kernels:** `C = 4.0 .. 10.0` works well: cross-times existing kernels first, compiles new ones only when predicted gain is substantial.
- **Zero-shot (0 seed kernels):** `C = 2.0 .. 4.0` encourages discovering strong new kernels before exhaustively cross-timing mediocre random warm-up kernels.

---

## 4. Surrogate, Feasibility & Batch Defaults

- **`n_init`:** Defaults to `clamp(2 * n_params, 8, 20)`. For large spaces (`15+` knobs) or noisy objectives, `16..32` gives a sharper initial forest.
- **`log_transform=True` (default):** Works best for strictly positive, multiplicative metrics (runtime in ms, TFLOPS, latency). Pass `log_transform=False` if your objective can be zero or negative.
- **`LaplaceFeasibility(prior=1.0)`:** Higher `prior` softens avoidance near failure boundaries (useful if the optimum sits right next to a 256-VGPR cliff); lower `prior` avoids failure regions more aggressively.
- **`BatchSelector(strategy="auto")`:** Uses Kriging Believer (`constant_liar`) for small batches (`n <= 8`) and fast Thompson tree sampling (`O(1)` fits per batch, rotating portfolio components) for large parallel compile batches (`n = 16..64`).
- **`AutoSearch(exact_threshold=4000)`:** Evaluates *every* unseen config exactly when `cardinality <= 4,000` (zero proposal bias) and switches automatically to CPU-side `SAEASearch` for spaces with millions or billions of configs.

---

## 5. Cutting Evaluation & CPU Overhead

When tuning compiled GPU kernels, most wall time usually goes into process startup, serial compilation, and recompiling the same config for each problem size, not into SALBO itself. Three simple patterns remove almost all of that overhead:

1. **Batch proposals (`ask(8..32)` + Thompson sampling):**
   Calling `ask(1)` refits the Random Forest after every evaluation. Using `ask(8)` or `ask(16)` with `BatchSelector(strategy="thompson")` cuts RF fits by `8-16x` (bringing SALBO's CPU overhead down to a few seconds total) and gives you a batch of candidates to compile in parallel across CPU cores.
2. **Persistent benchmark worker instead of per-config subprocesses:**
   Spawning a fresh executable per config repeats runtime initialization, device allocation, and matrix setup on every eval. Keep one persistent worker process (reading config batches over stdin or loaded via `ctypes`) so buffers are allocated once and each timing takes milliseconds.
3. **Cache compiled kernels across problem sizes (`ask_multi_context` + `EI / cost`):**
   Keep compiled code objects / modules in an in-memory or on-disk cache keyed by `canonical_key(cfg)`. Pass a `cost_fn` that assigns `cost = 1.0` to cached kernels and `cost = compile_cost` to uncompiled ones so SALBO never recompiles a kernel just to test it on another `(M, N, K)` shape.

See `examples/batched_parallel_cache.py` (CPU-only) and `examples/hip_gemm/` (live ROCm `hipRTC` + `ctypes` runner) for self-contained examples combining these patterns.

---

## 6. Compiling ROCm GPU Kernels: `hipRTC` vs. `amdclang++` AOT

Match the tuner's compiler to whichever compiler your production kernels use:

- **Use `hipRTC`** when your production application JIT-compiles kernels with `hipRTC` (`examples/hip_gemm/tune_hip_gemm.py --compiler hiprtc`).
- **Use `amdclang++` AOT** when your production application ships ahead-of-time compiled libraries (`examples/hip_gemm/tune_hip_gemm.py --compiler amdclang++ --jobs 4`). `hipRTC` can run a different backend/LTO pipeline than an AOT shared-library build, leading to different VGPR counts, spill boundaries, and winning tiles. Compile each unique candidate in parallel across CPU cores (`ThreadPoolExecutor`) through the same shared-library LTO link path as production, extract the embedded device `.hsaco`, and load it in a persistent `hipModuleLoad` runner:

```bash
# 1. Compile with -c (runs full clang-linker-wrapper AOT LTO into .hip_fatbin without host
#    shared-library link overhead). Avoid `--cuda-device-only` / `--offload-device-only`,
#    which skip clang-linker-wrapper and drop back to a non-LTO pipeline.
amdclang++ -x hip -c -fPIC -O3 -DNDEBUG -ffast-math -mcumode -std=gnu++20 \
    --offload-arch=gfx1151 -I<headers> kernel.hip -o k.o

# 2. Extract the embedded device code object and kernel symbol (milliseconds).
llvm-objcopy --dump-section=.hip_fatbin=k.fatbin k.o
clang-offload-bundler --unbundle --type=o \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx1151 --input=k.fatbin --output=k.hsaco
llvm-nm --defined-only k.hsaco | awk '$2 == "T" {print $3}'
```

- **Keeping wall time low with AOT compiles:**
  1. **Phase-separated parallel batch compiles (default, safe on all hardware):** Call `batch = opt.ask(8..16)`, compile the whole batch across all CPU cores (`ThreadPoolExecutor`), **wait for all compiler processes to exit**, and only then benchmark the batch on the GPU. Keeping the CPU idle during GPU timing is critical on APUs and unified-memory systems (e.g., Strix Halo, MI300A) where concurrent `amdclang++` processes share package TDP and memory bandwidth and distort kernel timings by 5-10%.
  2. **Async compile/GPU overlap (discrete GPUs only):** On discrete GPUs with an independent power budget and dedicated VRAM, you can optionally overlap compiling `opt.ask(...)` in a background thread while the GPU benchmarks the current batch (`_pending` tracking avoids duplicate proposals). Do not enable this on APUs.
  3. **Cache `.hsaco` + symbol files on disk:** Key by `(config, layout, arch)` so moving to new matrix sizes or resuming a run costs `0.0 s` compile time.
  4. **Persistent GPU runner + tuned `MinTime`:** Keep one `--server` process alive (e.g. Google Benchmark with `UseManualTime()`, `MinTime(0.15)`, `hipModuleLoad`, and `HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` spill detection) so GPU buffers are allocated once and timings finish ~3x faster than Google Benchmark's default `0.5 s` window.
  5. **Clear stale spill caches when switching compilers:** Discard old `hipRTC` spill/scratch caches before starting an AOT retune so AOT-valid configs are not falsely excluded.


