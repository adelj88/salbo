// Simple parameterized tiled SGEMM kernel for SALBO's HIP tuning example.
// Compiled via hipRTC (JIT) or amdclang++ (AOT) with macros: BM, BN, BK, TM, TN, LDS_PAD, UNROLL.

#ifndef __HIPCC_RTC__
#include <hip/hip_runtime.h>
#endif

extern "C" __global__ void sgemm_tiled(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ c,
                                       int m,
                                       int n,
                                       int k)
{
    constexpr int kThreadsM = BM / TM;
    constexpr int kThreadsN = BN / TN;
    constexpr int kNumThreads = kThreadsM * kThreadsN;
    constexpr int kStrideA    = BK + LDS_PAD;
    constexpr int kStrideB    = BN + LDS_PAD;

    __shared__ float lds_a[BM * kStrideA];
    __shared__ float lds_b[BK * kStrideB];

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int tid       = threadIdx.y * kThreadsN + threadIdx.x;
    const int thread_row = threadIdx.y * TM;
    const int thread_col = threadIdx.x * TN;

    float acc[TM][TN];
    for(int i = 0; i < TM; ++i)
    {
        for(int j = 0; j < TN; ++j)
        {
            acc[i][j] = 0.0f;
        }
    }

    for(int k_base = 0; k_base < k; k_base += BK)
    {
        // Cooperatively load A tile (BM x BK) into LDS.
        for(int idx = tid; idx < BM * BK; idx += kNumThreads)
        {
            const int r = idx / BK;
            const int c_k = idx % BK;
            const int gr = block_row + r;
            const int gc = k_base + c_k;
            lds_a[r * kStrideA + c_k] = (gr < m && gc < k) ? a[gr * k + gc] : 0.0f;
        }

        // Cooperatively load B tile (BK x BN) into LDS.
        for(int idx = tid; idx < BK * BN; idx += kNumThreads)
        {
            const int r_k = idx / BN;
            const int c_n = idx % BN;
            const int gr = k_base + r_k;
            const int gc = block_col + c_n;
            lds_b[r_k * kStrideB + c_n] = (gr < k && gc < n) ? b[gr * n + gc] : 0.0f;
        }

        __syncthreads();

#if UNROLL
#pragma unroll
#endif
        for(int kk = 0; kk < BK; ++kk)
        {
            float reg_a[TM];
            float reg_b[TN];
            for(int i = 0; i < TM; ++i)
            {
                reg_a[i] = lds_a[(thread_row + i) * kStrideA + kk];
            }
            for(int j = 0; j < TN; ++j)
            {
                reg_b[j] = lds_b[kk * kStrideB + (thread_col + j)];
            }
            for(int i = 0; i < TM; ++i)
            {
                for(int j = 0; j < TN; ++j)
                {
                    acc[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }

        __syncthreads();
    }

    for(int i = 0; i < TM; ++i)
    {
        const int gr = block_row + thread_row + i;
        if(gr >= m)
        {
            continue;
        }
        for(int j = 0; j < TN; ++j)
        {
            const int gc = block_col + thread_col + j;
            if(gc < n)
            {
                c[gr * n + gc] = acc[i][j];
            }
        }
    }
}
