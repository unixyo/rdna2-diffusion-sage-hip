// Experimental Idol RoPE only. Production sources are deliberately untouched.
// FP16 input -> FP32 complex multiplication -> one final round-to-nearest FP16.
// Build uses -ffp-contract=off. Explicit FMA modes identify the installed
// PyTorch complex-multiply evaluation order; only bitwise-passing mode is eligible.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

template<int ARITH>
__global__ __launch_bounds__(256)
void idol_rope_d64(
    const __half* __restrict__ x, const float2* __restrict__ f,
    __half2* __restrict__ out, int pairs, int n, int heads,
    int f_batch, int f_n, int f_heads,
    int64_t s0, int64_t s1, int64_t s2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int d = i & 31;
    const int row = i >> 5;
    const int h = row % heads;
    const int bn = row / heads;
    const int ni = bn % n;
    const int b = bn / n;
    const int64_t xi = int64_t(b) * s0 + int64_t(ni) * s1 + int64_t(h) * s2 + 2*d;
    const __half2 hv = *reinterpret_cast<const __half2*>(x + xi);
    const float a = __half2float(__low2half(hv));
    const float c = __half2float(__high2half(hv));
    const int fi = (((f_batch == 1 ? 0 : b) * f_n + (f_n == 1 ? 0 : ni)) *
                    f_heads + (f_heads == 1 ? 0 : h)) * 32 + d;
    const float2 phase = f[fi];
    // Independent real/imaginary contraction choices. Preserve initial IDs 0..2:
    // 0=(0,0), 1=(1,1), 2=(2,2), 3=(0,1), 4=(0,2), 5=(1,0),
    // 6=(1,2), 7=(2,0), 8=(2,1). Component 0=separate, 1=first FMA,
    // 2=second FMA. This covers the complete 3x3 evaluation-order matrix.
    constexpr int REAL = ARITH <= 2 ? ARITH : ARITH <= 4 ? 0 : ARITH <= 6 ? 1 : 2;
    constexpr int IMAG = ARITH <= 2 ? ARITH : ARITH == 3 || ARITH == 8 ? 1 :
                         ARITH == 4 || ARITH == 6 ? 2 : 0;
    float re, im;
    if constexpr (REAL == 0)
        re = a * phase.x - c * phase.y;
    else if constexpr (REAL == 1)
        re = fmaf(a, phase.x, -(c * phase.y));
    else
        re = fmaf(-c, phase.y, a * phase.x);
    if constexpr (IMAG == 0)
        im = a * phase.y + c * phase.x;
    else if constexpr (IMAG == 1)
        im = fmaf(a, phase.y, c * phase.x);
    else
        im = fmaf(c, phase.x, a * phase.y);
    out[i] = __floats2half2_rn(re, im);
}

extern "C" int idol_rope_launch(
    const void* x, const void* f, void* out,
    int batch, int n, int heads, int f_batch, int f_n, int f_heads,
    int64_t s0, int64_t s1, int64_t s2, int arithmetic, void* stream) {
    if (!x || !f || !out || batch < 1 || n < 1 || heads < 1 ||
        (f_batch != 1 && f_batch != batch) || (f_n != 1 && f_n != n) ||
        (f_heads != 1 && f_heads != heads) || s0 < 0 || s1 < 0 || s2 < 0 ||
        (s0 & 1) || (s1 & 1) || (s2 & 1) ||
        (reinterpret_cast<uintptr_t>(x) & 3) || (reinterpret_cast<uintptr_t>(f) & 7) ||
        (reinterpret_cast<uintptr_t>(out) & 3) || arithmetic < 0 || arithmetic > 8)
        return int(hipErrorInvalidValue);
    const int64_t total = int64_t(batch) * n * heads * 32;
    if (total > INT32_MAX) return int(hipErrorInvalidValue);
    const int pairs = int(total);
    const dim3 grid((pairs + 255) / 256), block(256);
    const auto st = reinterpret_cast<hipStream_t>(stream);
#define RUN_MODE(M) case M: \
    hipLaunchKernelGGL(idol_rope_d64<M>, grid, block, 0, st, \
        static_cast<const __half*>(x), static_cast<const float2*>(f), \
        static_cast<__half2*>(out), pairs, n, heads, f_batch, f_n, f_heads, s0, s1, s2); break
    switch (arithmetic) {
        RUN_MODE(0); RUN_MODE(1); RUN_MODE(2);
        RUN_MODE(3); RUN_MODE(4); RUN_MODE(5);
        RUN_MODE(6); RUN_MODE(7); RUN_MODE(8);
    }
#undef RUN_MODE
    return int(hipGetLastError());
}
