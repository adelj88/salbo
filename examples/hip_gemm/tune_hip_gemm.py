"""Live HIP GPU example: tuning a tiled SGEMM kernel with SALBO (JIT hipRTC or AOT amdclang++).

Demonstrates both compilation paths from `docs/tuning_guide.md` on the same kernel:
  - `--compiler hiprtc` (default): in-process hipRTC JIT compilation + cached `hipModule_t`.
  - `--compiler amdclang++`: parallel AOT LTO compilation (`amdclang++ -shared -fPIC --hip-link`
    -> `.hip_fatbin` unbundle -> `.hsaco` disk cache) loaded via `hipModuleLoad` into the same
    persistent runner.

Both paths reuse GPU buffers across shapes, detect VGPR spills (`localSizeBytes > 0`) and
numerical mismatches as `Infeasible("reason")`, and use `ask_multi_context` + `EI / cost`.

Build & run on any ROCm GPU/iGPU:
    bash examples/hip_gemm/build.sh
    OMP_NUM_THREADS=1 PYTHONPATH=src python3 examples/hip_gemm/tune_hip_gemm.py --compiler hiprtc
    OMP_NUM_THREADS=1 PYTHONPATH=src python3 examples/hip_gemm/tune_hip_gemm.py --compiler amdclang++ --jobs 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from salbo import (
    BatchSelector,
    Infeasible,
    LaplaceFeasibility,
    MixedEncoder,
    Optimizer,
    PortfolioEI,
    RandomForestSurrogate,
    SearchSpace,
    canonical_key,
)


STATUS_REASONS = {
    1: "compile_error",
    2: "register_spill",
    3: "lds_overflow",
    4: "launch_error",
    5: "verification_failed",
}

SHAPES = [
    {"M": 512, "N": 512, "K": 512},
    {"M": 1024, "N": 1024, "K": 1024},
    {"M": 2048, "N": 2048, "K": 1024},
]


class HipGemmRunner:
    """Thin ctypes wrapper over libhip_runner.so (supports both hipRTC JIT and AOT .hsaco)."""

    def __init__(self, dir_path: Path) -> None:
        lib_path = dir_path / "libhip_runner.so"
        if not lib_path.is_file():
            raise FileNotFoundError(f"Build {lib_path} first: bash {dir_path / 'build.sh'}")
        lib = ctypes.CDLL(str(lib_path))
        lib.hip_runner_create.argtypes = [ctypes.c_char_p]
        lib.hip_runner_create.restype = ctypes.c_void_p
        lib.hip_runner_destroy.argtypes = [ctypes.c_void_p]
        lib.hip_runner_destroy.restype = None
        lib.hip_runner_arch.argtypes = [ctypes.c_void_p]
        lib.hip_runner_arch.restype = ctypes.c_char_p
        lib.hip_runner_compile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.hip_runner_compile.restype = ctypes.c_int
        lib.hip_runner_load_hsaco.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.hip_runner_load_hsaco.restype = ctypes.c_int
        lib.hip_runner_bench.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.hip_runner_bench.restype = ctypes.c_int

        self._lib = lib
        self._st = lib.hip_runner_create(str(dir_path / "gemm_kernel.hip").encode("utf-8"))
        if not self._st:
            raise RuntimeError("hip_runner_create failed (check ROCm GPU availability)")
        self.arch = lib.hip_runner_arch(self._st).decode("utf-8")

    def close(self) -> None:
        if getattr(self, "_st", None):
            self._lib.hip_runner_destroy(self._st)
            self._st = None

    def __enter__(self) -> "HipGemmRunner":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def compile_jit(self, cfg: dict) -> tuple[int, int]:
        handle = ctypes.c_int(-1)
        rc = self._lib.hip_runner_compile(
            self._st,
            int(cfg["bm"]),
            int(cfg["bn"]),
            int(cfg["bk"]),
            int(cfg["tm"]),
            int(cfg["tn"]),
            int(cfg["lds_pad"]),
            int(cfg["unroll"]),
            ctypes.byref(handle),
        )
        return int(rc), int(handle.value)

    def load_hsaco(self, hsaco_path: str | Path, cfg: dict) -> tuple[int, int]:
        handle = ctypes.c_int(-1)
        rc = self._lib.hip_runner_load_hsaco(
            self._st,
            str(hsaco_path).encode("utf-8"),
            int(cfg["bm"]),
            int(cfg["bn"]),
            int(cfg["tm"]),
            int(cfg["tn"]),
            ctypes.byref(handle),
        )
        return int(rc), int(handle.value)

    def bench(self, handle: int, shape: dict, warmup: int = 3, iters: int = 10) -> tuple[int, float]:
        gflops = ctypes.c_double(0.0)
        rc = self._lib.hip_runner_bench(
            self._st,
            int(handle),
            int(shape["M"]),
            int(shape["N"]),
            int(shape["K"]),
            int(warmup),
            int(iters),
            ctypes.byref(gflops),
        )
        return int(rc), float(gflops.value)


def compile_aot_hsaco(
    cfg: dict,
    *,
    kernel_src: Path,
    arch: str,
    cache_dir: Path,
    rocm_path: Path,
) -> tuple[int, Path | None]:
    """Compile one config through the production AOT LTO path (amdclang++ -shared --hip-link)."""
    lds_bytes = (cfg["bm"] * (cfg["bk"] + cfg["lds_pad"]) + cfg["bk"] * (cfg["bn"] + cfg["lds_pad"])) * 4
    if lds_bytes > 65536:
        return 3, None  # lds_overflow

    digest = hashlib.sha1(repr((canonical_key(cfg), arch)).encode("utf-8")).hexdigest()[:16]
    hsaco_path = cache_dir / f"k_{digest}.hsaco"
    if hsaco_path.is_file():
        return 0, hsaco_path

    amdclang = str(rocm_path / "bin" / "amdclang++")
    llvm_bin = rocm_path / "lib" / "llvm" / "bin"
    objcopy = str(llvm_bin / "llvm-objcopy") if (llvm_bin / "llvm-objcopy").is_file() else "llvm-objcopy"
    bundler = (
        str(llvm_bin / "clang-offload-bundler")
        if (llvm_bin / "clang-offload-bundler").is_file()
        else "clang-offload-bundler"
    )

    tmp_obj = cache_dir / f"k_{digest}.tmp.o"
    tmp_fatbin = cache_dir / f"k_{digest}.tmp.fatbin"
    tmp_hsaco = cache_dir / f"k_{digest}.tmp.hsaco"

    cmd = [
        amdclang,
        "-x", "hip",
        "-c",
        "-fPIC",
        "-O3",
        "-DNDEBUG",
        f"--offload-arch={arch}",
        f"-DBM={cfg['bm']}",
        f"-DBN={cfg['bn']}",
        f"-DBK={cfg['bk']}",
        f"-DTM={cfg['tm']}",
        f"-DTN={cfg['tn']}",
        f"-DLDS_PAD={cfg['lds_pad']}",
        f"-DUNROLL={cfg['unroll']}",
        str(kernel_src),
        "-o", str(tmp_obj),
    ]
    try:
        r1 = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if r1.returncode != 0 or not tmp_obj.is_file():
            return 1, None
        r2 = subprocess.run(
            [objcopy, f"--dump-section=.hip_fatbin={tmp_fatbin}", str(tmp_obj)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if r2.returncode != 0 or not tmp_fatbin.is_file():
            return 1, None
        r3 = subprocess.run(
            [
                bundler,
                "--unbundle",
                "--type=o",
                f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
                f"--input={tmp_fatbin}",
                f"--output={tmp_hsaco}",
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if r3.returncode != 0 or not tmp_hsaco.is_file():
            return 1, None
        os.replace(tmp_hsaco, hsaco_path)
        return 0, hsaco_path
    finally:
        tmp_obj.unlink(missing_ok=True)
        tmp_fatbin.unlink(missing_ok=True)
        tmp_hsaco.unlink(missing_ok=True)


def valid_block_geometry(cfg: dict) -> bool:
    """Cheap structural pre-filter: valid workgroup size (64..1024 threads, multiple of 32)."""
    bm, bn, tm, tn = cfg["bm"], cfg["bn"], cfg["tm"], cfg["tn"]
    if bm % tm != 0 or bn % tn != 0:
        return False
    threads = (bm // tm) * (bn // tn)
    return 64 <= threads <= 1024 and (threads % 32 == 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live HIP tiled SGEMM tuning example with SALBO")
    parser.add_argument("--compiler", default="hiprtc", choices=["hiprtc", "amdclang++"])
    parser.add_argument("--jobs", type=int, default=4, help="Parallel amdclang++ compile workers")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--compile-cost", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    rocm_path = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    spec = json.loads((here / "space.json").read_text(encoding="utf-8"))
    space = SearchSpace.from_dict(spec["params"], pre_filter=valid_block_geometry)

    # Cache: canonical_key(cfg) -> (status_code, compiled_handle)
    compile_cache: dict[tuple, tuple[int, int]] = {}

    def cost_fn(cfgs, ctxs):
        return np.array(
            [1.0 if canonical_key(c) in compile_cache else args.compile_cost for c in cfgs],
            dtype=np.float64,
        )

    opt = Optimizer(
        space,
        minimize=False,
        encoder=MixedEncoder(
            space,
            context_keys=spec["context_keys"],
            log_context_keys=spec["log_context_keys"],
        ),
        surrogate=RandomForestSurrogate(n_estimators=50, min_samples_leaf=2, n_jobs=1),
        feasibility=LaplaceFeasibility(n_estimators=50, n_jobs=1),
        acquisition=PortfolioEI(xi=0.01, mode="max", cost_fn=cost_fn),
        batch=BatchSelector(strategy="thompson"),
        n_init=12,
        seed=args.seed,
    )

    t_wall0 = time.perf_counter()
    t_compile = 0.0
    t_gpu = 0.0
    t_salbo = 0.0
    new_compiles = 0
    cache_reuses = 0

    with tempfile.TemporaryDirectory(prefix="salbo_hip_aot_") as tmp_dir, HipGemmRunner(here) as runner:
        aot_dir = Path(tmp_dir)
        print(
            f"GPU: {runner.arch} | Compiler: {args.compiler}"
            f"{f' (jobs={args.jobs})' if args.compiler == 'amdclang++' else ''} | "
            f"Pre-filtered configs: {len(space.enumerate() or [])} | Shapes: {len(SHAPES)}"
        )

        def compile_unseen(cfgs: list[dict]) -> None:
            nonlocal t_compile, new_compiles
            unseen = []
            seen_batch = set()
            for c in cfgs:
                ck = canonical_key(c)
                if ck not in compile_cache and ck not in seen_batch:
                    seen_batch.add(ck)
                    unseen.append(c)
            if not unseen:
                return
            tc0 = time.perf_counter()
            if args.compiler == "hiprtc":
                for c in unseen:
                    compile_cache[canonical_key(c)] = runner.compile_jit(c)
            else:
                with ThreadPoolExecutor(max_workers=min(args.jobs, len(unseen))) as ex:
                    futs = [
                        (
                            c,
                            ex.submit(
                                compile_aot_hsaco,
                                c,
                                kernel_src=here / "gemm_kernel.hip",
                                arch=runner.arch,
                                cache_dir=aot_dir,
                                rocm_path=rocm_path,
                            ),
                        )
                        for c in unseen
                    ]
                    for c, fut in futs:
                        rc_a, hsaco = fut.result()
                        if rc_a != 0 or hsaco is None:
                            compile_cache[canonical_key(c)] = (rc_a, -1)
                        else:
                            compile_cache[canonical_key(c)] = runner.load_hsaco(hsaco, c)
            t_compile += time.perf_counter() - tc0
            new_compiles += len(unseen)

        # Quick naive baseline (32x32x8, tm=2, tn=2, pad=0, unroll=0) for reference.
        naive_cfg = {"bm": 32, "bn": 32, "bk": 8, "tm": 2, "tn": 2, "lds_pad": 0, "unroll": 0}
        compile_unseen([naive_cfg])
        rc_n, h_n = compile_cache[canonical_key(naive_cfg)]
        naive_scores = {}
        if rc_n == 0:
            for sh in SHAPES:
                rc_b, gf = runner.bench(h_n, sh)
                naive_scores[canonical_key({}, sh)] = gf if rc_b == 0 else 0.0

        for _ in range(args.rounds):
            t0 = time.perf_counter()
            pairs = opt.ask_multi_context(SHAPES, n=args.batch_size, max_per_context=2)
            t_salbo += time.perf_counter() - t0
            if not pairs:
                break

            before_keys = set(compile_cache.keys())
            compile_unseen([p[0] for p in pairs])

            outcomes = []
            for cfg, sh in pairs:
                ck = canonical_key(cfg)
                if ck in before_keys:
                    cache_reuses += 1
                rc_c, handle = compile_cache[ck]
                if rc_c != 0:
                    outcomes.append(Infeasible(STATUS_REASONS.get(rc_c, "compile_error")))
                    continue
                tg0 = time.perf_counter()
                rc_b, gf = runner.bench(handle, sh)
                t_gpu += time.perf_counter() - tg0
                if rc_b != 0:
                    outcomes.append(Infeasible(STATUS_REASONS.get(rc_b, "bench_error")))
                else:
                    outcomes.append(gf)

            t0 = time.perf_counter()
            opt.tell([p[0] for p in pairs], outcomes, contexts=[p[1] for p in pairs])
            t_salbo += time.perf_counter() - t0

    total_wall = time.perf_counter() - t_wall0
    info = opt.summary(top_k_features=6)

    print(
        f"\nFinished {info['total_evaluations']} evals in {total_wall:.2f}s "
        f"({args.compiler} compile={t_compile:.2f}s for {new_compiles} unique builds, "
        f"GPU={t_gpu:.2f}s, SALBO CPU={t_salbo:.2f}s, cached reuses={cache_reuses})"
    )
    print(f"Feasible: {info['feasible']}/{info['total_evaluations']} | Failures: {info['infeasible_reasons']}")
    print("\nPer-shape winners vs naive 32x32x8 baseline:")
    for sh, obs in opt.best_per_context(SHAPES):
        base = naive_scores.get(canonical_key({}, sh), 0.0)
        if obs is not None and obs.raw_score is not None:
            gf = float(obs.raw_score[0])
            ratio = gf / max(base, 1e-6)
            print(f"  {sh['M']}x{sh['N']}x{sh['K']:<4d}: {gf:7.1f} GFLOPS ({ratio:.2f}x vs {base:.1f})  cfg={obs.config}")
    print("\nTop learned knobs:", info["top_features"])


if __name__ == "__main__":
    main()
