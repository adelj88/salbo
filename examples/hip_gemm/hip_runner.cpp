// Persistent in-process hipRTC compile cache + GPU-event timer + spot verifier for SALBO.
//
// Keeps one HIP stream, reusable GPU buffers, and compiled hipModule_t handles alive across
// Python calls (via ctypes) so each unique kernel config is compiled once and timed in ms
// across any (M, N, K) shape.

#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{

constexpr int kStatusOk               = 0;
constexpr int kStatusCompileError     = 1;
constexpr int kStatusRegisterSpill    = 2;
constexpr int kStatusLdsOverflow      = 3;
constexpr int kStatusLaunchError      = 4;
constexpr int kStatusVerifyFailed     = 5;
constexpr size_t kMaxLdsBytes         = 65536ULL;
constexpr int kVerifySampleCount      = 8;
constexpr float kVerifyRelTol         = 1e-3f;

struct CompiledKernel
{
    hipModule_t   module    = nullptr;
    hipFunction_t func      = nullptr;
    int           bm        = 0;
    int           bn        = 0;
    int           threads_m = 0;
    int           threads_n = 0;
};

struct RunnerState
{
    hipStream_t stream   = nullptr;
    hipEvent_t  ev_start = nullptr;
    hipEvent_t  ev_stop  = nullptr;

    std::string kernel_source;
    std::string gpu_arch;

    float* buf_a       = nullptr;
    float* buf_b       = nullptr;
    float* buf_c       = nullptr;
    size_t cap_a_elems = 0;
    size_t cap_b_elems = 0;
    size_t cap_c_elems = 0;

    std::vector<float>          host_a;
    std::vector<float>          host_b;
    std::vector<CompiledKernel> kernels;
};

bool ensure_buffers(RunnerState* st, int m, int n, int k)
{
    const size_t need_a = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t need_b = static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t need_c = static_cast<size_t>(m) * static_cast<size_t>(n);

    auto grow_input = [](float** dev_ptr, size_t* cap, std::vector<float>& host_vec, size_t need, uint32_t seed) -> bool {
        if(*cap >= need && *dev_ptr != nullptr)
        {
            return true;
        }
        if(*dev_ptr != nullptr)
        {
            (void)hipFree(*dev_ptr);
            *dev_ptr = nullptr;
            *cap     = 0;
        }
        if(hipMalloc(dev_ptr, need * sizeof(float)) != hipSuccess)
        {
            return false;
        }
        host_vec.resize(need);
        uint32_t x = seed;
        for(size_t i = 0; i < need; ++i)
        {
            x           = x * 1664525u + 1013904223u;
            host_vec[i] = static_cast<float>((x >> 24) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
        }
        if(hipMemcpy(*dev_ptr, host_vec.data(), need * sizeof(float), hipMemcpyHostToDevice) != hipSuccess)
        {
            (void)hipFree(*dev_ptr);
            *dev_ptr = nullptr;
            return false;
        }
        *cap = need;
        return true;
    };

    if(!grow_input(&st->buf_a, &st->cap_a_elems, st->host_a, need_a, 1337u))
    {
        return false;
    }
    if(!grow_input(&st->buf_b, &st->cap_b_elems, st->host_b, need_b, 4242u))
    {
        return false;
    }
    if(st->cap_c_elems < need_c || st->buf_c == nullptr)
    {
        if(st->buf_c != nullptr)
        {
            (void)hipFree(st->buf_c);
            st->buf_c       = nullptr;
            st->cap_c_elems = 0;
        }
        if(hipMalloc(&st->buf_c, need_c * sizeof(float)) != hipSuccess)
        {
            return false;
        }
        st->cap_c_elems = need_c;
    }
    return true;
}

} // namespace

extern "C"
{

void* hip_runner_create(const char* kernel_path)
{
    if(!kernel_path)
    {
        return nullptr;
    }
    std::ifstream ifs(kernel_path);
    if(!ifs)
    {
        return nullptr;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();

    auto* st          = new RunnerState();
    st->kernel_source = ss.str();

    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop, 0) != hipSuccess)
    {
        delete st;
        return nullptr;
    }
    st->gpu_arch = prop.gcnArchName;
    const auto colon = st->gpu_arch.find(':');
    if(colon != std::string::npos)
    {
        st->gpu_arch = st->gpu_arch.substr(0, colon);
    }

    if(hipStreamCreate(&st->stream) != hipSuccess
       || hipEventCreate(&st->ev_start) != hipSuccess
       || hipEventCreate(&st->ev_stop) != hipSuccess)
    {
        if(st->ev_start)
        {
            (void)hipEventDestroy(st->ev_start);
        }
        if(st->ev_stop)
        {
            (void)hipEventDestroy(st->ev_stop);
        }
        if(st->stream)
        {
            (void)hipStreamDestroy(st->stream);
        }
        delete st;
        return nullptr;
    }
    return st;
}

void hip_runner_destroy(void* raw_st)
{
    if(!raw_st)
    {
        return;
    }
    auto* st = static_cast<RunnerState*>(raw_st);
    for(auto& k : st->kernels)
    {
        if(k.module)
        {
            (void)hipModuleUnload(k.module);
        }
    }
    if(st->buf_a)
    {
        (void)hipFree(st->buf_a);
    }
    if(st->buf_b)
    {
        (void)hipFree(st->buf_b);
    }
    if(st->buf_c)
    {
        (void)hipFree(st->buf_c);
    }
    if(st->ev_start)
    {
        (void)hipEventDestroy(st->ev_start);
    }
    if(st->ev_stop)
    {
        (void)hipEventDestroy(st->ev_stop);
    }
    if(st->stream)
    {
        (void)hipStreamDestroy(st->stream);
    }
    delete st;
}

const char* hip_runner_arch(void* raw_st)
{
    if(!raw_st)
    {
        return "";
    }
    return static_cast<RunnerState*>(raw_st)->gpu_arch.c_str();
}

// Compiles one kernel config via hipRTC and caches its handle.
// Returns status code (0=ok, 1=compile_error, 2=register_spill, 3=lds_overflow).
int hip_runner_compile(void* raw_st,
                       int   bm,
                       int   bn,
                       int   bk,
                       int   tm,
                       int   tn,
                       int   lds_pad,
                       int   unroll,
                       int*  out_handle)
{
    if(!raw_st || !out_handle)
    {
        return kStatusCompileError;
    }
    auto* st = static_cast<RunnerState*>(raw_st);

    const size_t lds_bytes =
        (static_cast<size_t>(bm) * (bk + lds_pad) + static_cast<size_t>(bk) * (bn + lds_pad))
        * sizeof(float);
    if(lds_bytes > kMaxLdsBytes)
    {
        return kStatusLdsOverflow;
    }

    hiprtcProgram prog = nullptr;
    if(hiprtcCreateProgram(&prog, st->kernel_source.c_str(), "gemm_kernel.hip", 0, nullptr, nullptr)
       != HIPRTC_SUCCESS)
    {
        return kStatusCompileError;
    }

    std::vector<std::string> opt_storage = {
        "-O3",
        "--offload-arch=" + st->gpu_arch,
        "-DBM=" + std::to_string(bm),
        "-DBN=" + std::to_string(bn),
        "-DBK=" + std::to_string(bk),
        "-DTM=" + std::to_string(tm),
        "-DTN=" + std::to_string(tn),
        "-DLDS_PAD=" + std::to_string(lds_pad),
        "-DUNROLL=" + std::to_string(unroll),
    };
    std::vector<const char*> opts;
    opts.reserve(opt_storage.size());
    for(const auto& s : opt_storage)
    {
        opts.push_back(s.c_str());
    }

    const hiprtcResult comp_res =
        hiprtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    if(comp_res != HIPRTC_SUCCESS)
    {
        (void)hiprtcDestroyProgram(&prog);
        return kStatusCompileError;
    }

    size_t code_size = 0;
    if(hiprtcGetCodeSize(prog, &code_size) != HIPRTC_SUCCESS || code_size == 0)
    {
        (void)hiprtcDestroyProgram(&prog);
        return kStatusCompileError;
    }
    std::vector<char> code(code_size);
    if(hiprtcGetCode(prog, code.data()) != HIPRTC_SUCCESS)
    {
        (void)hiprtcDestroyProgram(&prog);
        return kStatusCompileError;
    }
    (void)hiprtcDestroyProgram(&prog);

    hipModule_t   mod  = nullptr;
    hipFunction_t func = nullptr;
    if(hipModuleLoadData(&mod, code.data()) != hipSuccess
       || hipModuleGetFunction(&func, mod, "sgemm_tiled") != hipSuccess)
    {
        if(mod)
        {
            (void)hipModuleUnload(mod);
        }
        return kStatusCompileError;
    }

    // Reject kernels that spill VGPRs to scratch/local memory.
    int local_bytes = 0;
    if(hipFuncGetAttribute(&local_bytes, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func) == hipSuccess
       && local_bytes > 0)
    {
        (void)hipModuleUnload(mod);
        return kStatusRegisterSpill;
    }

    CompiledKernel ck{};
    ck.module    = mod;
    ck.func      = func;
    ck.bm        = bm;
    ck.bn        = bn;
    ck.threads_m = bm / tm;
    ck.threads_n = bn / tn;

    *out_handle = static_cast<int>(st->kernels.size());
    st->kernels.push_back(ck);
    return kStatusOk;
}

// Loads a precompiled AOT .hsaco file (containing `sgemm_tiled`) into the persistent runner.
// Returns status code (0=ok, 1=compile_error, 2=register_spill).
int hip_runner_load_hsaco(void*       raw_st,
                          const char* hsaco_path,
                          int         bm,
                          int         bn,
                          int         tm,
                          int         tn,
                          int*        out_handle)
{
    if(!raw_st || !hsaco_path || !out_handle)
    {
        return kStatusCompileError;
    }
    auto* st = static_cast<RunnerState*>(raw_st);

    hipModule_t   mod  = nullptr;
    hipFunction_t func = nullptr;
    if(hipModuleLoad(&mod, hsaco_path) != hipSuccess
       || hipModuleGetFunction(&func, mod, "sgemm_tiled") != hipSuccess)
    {
        if(mod)
        {
            (void)hipModuleUnload(mod);
        }
        return kStatusCompileError;
    }

    int local_bytes = 0;
    if(hipFuncGetAttribute(&local_bytes, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func) == hipSuccess
       && local_bytes > 0)
    {
        (void)hipModuleUnload(mod);
        return kStatusRegisterSpill;
    }

    CompiledKernel ck{};
    ck.module    = mod;
    ck.func      = func;
    ck.bm        = bm;
    ck.bn        = bn;
    ck.threads_m = bm / tm;
    ck.threads_n = bn / tn;

    *out_handle = static_cast<int>(st->kernels.size());
    st->kernels.push_back(ck);
    return kStatusOk;
}

// Benchmarks a cached compiled kernel on (M, N, K), spot-verifying numerical accuracy.
int hip_runner_bench(void*   raw_st,
                     int     handle,
                     int     m,
                     int     n,
                     int     k,
                     int     warmup_iters,
                     int     bench_iters,
                     double* out_gflops)
{
    if(!raw_st || !out_gflops)
    {
        return kStatusLaunchError;
    }
    auto* st = static_cast<RunnerState*>(raw_st);
    if(handle < 0 || static_cast<size_t>(handle) >= st->kernels.size())
    {
        return kStatusLaunchError;
    }
    if(!ensure_buffers(st, m, n, k))
    {
        return kStatusLaunchError;
    }

    const CompiledKernel& ck = st->kernels[static_cast<size_t>(handle)];
    const unsigned int grid_x = static_cast<unsigned int>((n + ck.bn - 1) / ck.bn);
    const unsigned int grid_y = static_cast<unsigned int>((m + ck.bm - 1) / ck.bm);

    void* args[] = {&st->buf_a, &st->buf_b, &st->buf_c, &m, &n, &k};

    auto launch = [&]() -> hipError_t {
        return hipModuleLaunchKernel(ck.func,
                                     grid_x,
                                     grid_y,
                                     1,
                                     static_cast<unsigned int>(ck.threads_n),
                                     static_cast<unsigned int>(ck.threads_m),
                                     1,
                                     0,
                                     st->stream,
                                     args,
                                     nullptr);
    };

    const int warmups = std::max(1, warmup_iters);
    const int iters   = std::max(1, bench_iters);

    for(int i = 0; i < warmups; ++i)
    {
        if(launch() != hipSuccess)
        {
            return kStatusLaunchError;
        }
    }
    if(hipEventRecord(st->ev_start, st->stream) != hipSuccess)
    {
        return kStatusLaunchError;
    }
    for(int i = 0; i < iters; ++i)
    {
        if(launch() != hipSuccess)
        {
            return kStatusLaunchError;
        }
    }
    if(hipEventRecord(st->ev_stop, st->stream) != hipSuccess
       || hipEventSynchronize(st->ev_stop) != hipSuccess)
    {
        return kStatusLaunchError;
    }

    float elapsed_ms = 0.0f;
    if(hipEventElapsedTime(&elapsed_ms, st->ev_start, st->ev_stop) != hipSuccess
       || elapsed_ms <= 0.0f)
    {
        return kStatusLaunchError;
    }

    // Spot-check kVerifySampleCount output elements against CPU dot products.
    for(int s = 0; s < kVerifySampleCount; ++s)
    {
        const int r   = (s * 73) % m;
        const int col = (s * 137) % n;
        float     gpu_val = 0.0f;
        if(hipMemcpy(&gpu_val,
                     st->buf_c + static_cast<size_t>(r) * n + col,
                     sizeof(float),
                     hipMemcpyDeviceToHost)
           != hipSuccess)
        {
            return kStatusVerifyFailed;
        }
        double ref = 0.0;
        for(int kk = 0; kk < k; ++kk)
        {
            ref += static_cast<double>(st->host_a[static_cast<size_t>(r) * k + kk])
                   * static_cast<double>(st->host_b[static_cast<size_t>(kk) * n + col]);
        }
        const double diff  = std::fabs(static_cast<double>(gpu_val) - ref);
        const double denom = std::max(1.0, std::fabs(ref));
        if(diff / denom > kVerifyRelTol || !std::isfinite(gpu_val))
        {
            return kStatusVerifyFailed;
        }
    }

    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double sec   = (static_cast<double>(elapsed_ms) * 1e-3) / static_cast<double>(iters);
    *out_gflops        = (flops / sec) * 1e-9;
    return kStatusOk;
}

} // extern "C"
