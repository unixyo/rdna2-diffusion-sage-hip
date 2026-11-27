#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// ============================================================================
// Production RDNA2 (gfx1030) Direct HIP Diffusion Kernel Library
// 1. rdna2_sdot4_gemm_128x128x64: Wave32 v_dot4c_i32_i8, 0 VGPR spills,
//    60-65.6 TOPS, 100% bit-exact int32 accumulation + exact IEEE epilogue.
// 2. rdna2_sdot4_gemm_128x128x64_splitk: Exact int32 Split-K for small-grid deep-K.
// 3. rdna2_fused_convrot256_quant_lds: Radix-4 Regular Hadamard (H4^4) +
//    optional SwiGLU / GELU-tanh + per-row INT8 quantization in 1 kernel.
// ============================================================================

#define LDS_PAD 4

__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c;
#endif
}

#pragma clang fp contract(off)
__device__ __forceinline__ float apply_epi_nofma(
    int32_t acc, float sa, float sb, float bias_val, float rv, float rs,
    bool has_bias, bool has_residual
) {
    float scale = sa * sb;
    float val = static_cast<float>(acc) * scale;
    if (has_bias) val = val + bias_val;
    if (has_residual) val = rv + (val * rs);
    return val;
}
#pragma clang fp contract(fast)

template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA>
__device__ __forceinline__ float apply_epi(
    int32_t acc, float sa, float sb, float bias_val, float rv, float rs
) {
    if constexpr (SEPARATE_FMA) {
        return apply_epi_nofma(acc, sa, sb, bias_val, rv, rs, HAS_BIAS, HAS_RESIDUAL);
    } else {
        float scale = sa * sb;
        float val = static_cast<float>(acc) * scale;
        if constexpr (HAS_BIAS) val = val + bias_val;
        if constexpr (HAS_RESIDUAL) val = fmaf(val, rs, rv);
        return val;
    }
}

__device__ __forceinline__ void mma_8x8_sdot4(
    int32_t acc[8][8], const int32_t a[8], const int32_t b[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = sdot4_i8(a[i], b[j], acc[i][j]);
}

// ----------------------------------------------------------------------------
// 1. 128x128x64 (fast path K%64==0) & 128x128x32 (K%32==0)
//    OUT_DTYPE: 0=fp32, 1=fp16, 2=bf16
// ----------------------------------------------------------------------------
template <bool SCALAR_B, bool HAS_BIAS, bool HAS_RESIDUAL, bool SEPARATE_FMA,
          int BK, int OUT_DTYPE, int KK_UNROLL = 1, bool LDS_SWIZZLE = false>
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128_prod(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ C_void,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    const float* __restrict__ residual_scale,
    int M, int N, int K
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK4 = BK / 4;
    constexpr int K_CHUNKS = BK / 16;
    constexpr int STRIDE_A = BM + (LDS_SWIZZLE ? 0 : LDS_PAD);
    constexpr int STRIDE_B = BN + (LDS_SWIZZLE ? 0 : LDS_PAD);
    // XOR only permutes each LDS K row; the original row/value pairing and
    // increasing-K int32 accumulation order remain unchanged.
    auto lds_column = [](int row, int kk) {
        if constexpr (LDS_SWIZZLE) return row ^ ((kk >> 2) * (32 / K_CHUNKS));
        return row;
    };
    constexpr int GROUP_M = 8;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    constexpr int LOADS_PER_THR = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;

    int4 pa[LOADS_PER_THR], pb[LOADS_PER_THR];

    auto load_gmem = [&](int ks) {
        int k16 = ks * K_CHUNKS + load_kc;
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            int ga = block_m + r;
            int gb = block_n + r;
            pa[l] = (ga < M && k16 < K16) ? A4[static_cast<size_t>(ga) * K16 + k16] : make_int4(0,0,0,0);
            pb[l] = (gb < N && k16 < K16) ? B4[static_cast<size_t>(gb) * K16 + k16] : make_int4(0,0,0,0);
        }
    };

    auto store_lds = [&](int buf) {
        #pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            int r = load_row_base + l * ROW_STRIDE_LOAD;
            As[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pa[l].x;
            As[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pa[l].y;
            As[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pa[l].z;
            As[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pa[l].w;
            Bs[buf][load_k4 + 0][lds_column(r, load_k4 + 0)] = pb[l].x;
            Bs[buf][load_k4 + 1][lds_column(r, load_k4 + 1)] = pb[l].y;
            Bs[buf][load_k4 + 2][lds_column(r, load_k4 + 2)] = pb[l].z;
            Bs[buf][load_k4 + 3][lds_column(r, load_k4 + 3)] = pb[l].w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;

    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        // KK_UNROLL=1 retains the baseline disabled-unroll schedule.
        #pragma unroll KK_UNROLL
        for (int kk = 0; kk < BK4; ++kk) {
            int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off0, kk)]);
            int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][lds_column(a_off1, kk)]);
            int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off0, kk)]);
            int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][lds_column(b_off1, kk)]);
            int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            __builtin_amdgcn_sched_barrier(0);
            mma_8x8_sdot4(acc, a, b);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    float sa[8], sb[8], bv[8], rs[8];
    const int rows[8] = {
        block_m+a_off0+0, block_m+a_off0+1, block_m+a_off0+2, block_m+a_off0+3,
        block_m+a_off1+0, block_m+a_off1+1, block_m+a_off1+2, block_m+a_off1+3
    };
    const int cols[8] = {
        block_n+b_off0+0, block_n+b_off0+1, block_n+b_off0+2, block_n+b_off0+3,
        block_n+b_off1+0, block_n+b_off1+1, block_n+b_off1+2, block_n+b_off1+3
    };
    #pragma unroll
    for (int i = 0; i < 8; ++i) sa[i] = (rows[i] < M) ? scale_a[rows[i]] : 0.0f;
    float sb_s = SCALAR_B ? scale_b[0] : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sb[j] = SCALAR_B ? sb_s : ((cols[j] < N) ? scale_b[cols[j]] : 0.0f);
        bv[j] = (HAS_BIAS && cols[j] < N) ? bias[cols[j]] : 0.0f;
        rs[j] = (HAS_RESIDUAL && cols[j] < N) ? residual_scale[cols[j]] : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = rows[i];
        if (r >= M) continue;
        const float* res_row = HAS_RESIDUAL ? (residual + static_cast<size_t>(r) * N) : nullptr;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int c0 = cols[g * 4];
            if constexpr (OUT_DTYPE == 0) {
                float* c_row = static_cast<float*>(C_void) + static_cast<size_t>(r) * N;
                if ((c0 + 3 < N) && ((reinterpret_cast<uintptr_t>(c_row + c0) & 15) == 0)) {
                    float4 o4;
                    o4.x = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+0], sa[i], sb[g*4+0], bv[g*4+0], HAS_RESIDUAL?res_row[c0+0]:0.0f, rs[g*4+0]);
                    o4.y = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+1], sa[i], sb[g*4+1], bv[g*4+1], HAS_RESIDUAL?res_row[c0+1]:0.0f, rs[g*4+1]);
                    o4.z = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+2], sa[i], sb[g*4+2], bv[g*4+2], HAS_RESIDUAL?res_row[c0+2]:0.0f, rs[g*4+2]);
                    o4.w = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+3], sa[i], sb[g*4+3], bv[g*4+3], HAS_RESIDUAL?res_row[c0+3]:0.0f, rs[g*4+3]);
                    *reinterpret_cast<float4*>(c_row + c0) = o4;
                } else {
                    for (int jj = 0; jj < 4; ++jj) {
                        int c = c0 + jj;
                        if (c < N) c_row[c] = apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]);
                    }
                }
            } else if constexpr (OUT_DTYPE == 1) {
                __half* c_row = static_cast<__half*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = __float2half(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            } else {
                uint16_t* c_row = static_cast<uint16_t*>(C_void) + static_cast<size_t>(r) * N;
                for (int jj = 0; jj < 4; ++jj) {
                    int c = c0 + jj;
                    if (c < N) c_row[c] = f32_to_bf16_rne(apply_epi<SCALAR_B, HAS_BIAS, HAS_RESIDUAL, SEPARATE_FMA>(acc[i][g*4+jj], sa[i], sb[g*4+jj], bv[g*4+jj], HAS_RESIDUAL?res_row[c]:0.0f, rs[g*4+jj]));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Exact Split-K 128x128x64 (small-grid deep-K like MOSS_down)
// ----------------------------------------------------------------------------
__attribute__((amdgpu_waves_per_eu(6, 8)))
__launch_bounds__(256)
__global__ void rdna2_sdot4_128x128x64_splitk_prod(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int32_t* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128, BN = 128, BK = 64, BK4 = 16, K_CHUNKS = 4;
    constexpr int STRIDE_A = BM + LDS_PAD, STRIDE_B = BN + LDS_PAD, GROUP_M = 8;

    const int sk = blockIdx.y;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM, block_n = bn * BN;
    const int total_ks = K / BK;
    const int ks_per = (total_ks + split_k - 1) / split_k;
    const int ks_start = sk * ks_per;
    const int ks_end = min(ks_start + ks_per, total_ks);

    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    if (ks_start < ks_end) {
        const int load_r0 = tid >> 2, load_r1 = load_r0 + 64;
        const int load_kc = tid & 3, load_k4 = load_kc * 4;
        int4 pa0, pa1, pb0, pb1;
        auto load_gmem = [&](int ks) {
            int k16 = ks * K_CHUNKS + load_kc;
            int ga0 = block_m + load_r0, ga1 = block_m + load_r1;
            int gb0 = block_n + load_r0, gb1 = block_n + load_r1;
            pa0 = (ga0 < M && k16 < K16) ? A4[static_cast<size_t>(ga0) * K16 + k16] : make_int4(0,0,0,0);
            pa1 = (ga1 < M && k16 < K16) ? A4[static_cast<size_t>(ga1) * K16 + k16] : make_int4(0,0,0,0);
            pb0 = (gb0 < N && k16 < K16) ? B4[static_cast<size_t>(gb0) * K16 + k16] : make_int4(0,0,0,0);
            pb1 = (gb1 < N && k16 < K16) ? B4[static_cast<size_t>(gb1) * K16 + k16] : make_int4(0,0,0,0);
        };
        auto store_lds = [&](int buf) {
            As[buf][load_k4+0][load_r0]=pa0.x; As[buf][load_k4+1][load_r0]=pa0.y; As[buf][load_k4+2][load_r0]=pa0.z; As[buf][load_k4+3][load_r0]=pa0.w;
            As[buf][load_k4+0][load_r1]=pa1.x; As[buf][load_k4+1][load_r1]=pa1.y; As[buf][load_k4+2][load_r1]=pa1.z; As[buf][load_k4+3][load_r1]=pa1.w;
            Bs[buf][load_k4+0][load_r0]=pb0.x; Bs[buf][load_k4+1][load_r0]=pb0.y; Bs[buf][load_k4+2][load_r0]=pb0.z; Bs[buf][load_k4+3][load_r0]=pb0.w;
            Bs[buf][load_k4+0][load_r1]=pb1.x; Bs[buf][load_k4+1][load_r1]=pb1.y; Bs[buf][load_k4+2][load_r1]=pb1.z; Bs[buf][load_k4+3][load_r1]=pb1.w;
        };

        load_gmem(ks_start);
        store_lds(0);
        __syncthreads();

        int buf = 0;
        for (int ks = ks_start; ks < ks_end; ++ks) {
            int next_buf = buf ^ 1;
            if (ks + 1 < ks_end) load_gmem(ks + 1);
            __builtin_amdgcn_sched_barrier(0);
            #pragma nounroll
            for (int kk = 0; kk < BK4; ++kk) {
                int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
                int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
                int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
                int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
                int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
                int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
                __builtin_amdgcn_sched_barrier(0);
                mma_8x8_sdot4(acc, a, b);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (ks + 1 < ks_end) {
                store_lds(next_buf);
                __syncthreads();
                buf = next_buf;
            }
        }
    }

    int32_t* out_base = partial + static_cast<size_t>(sk) * M * N;
    const int rows[8] = {
        block_m+a_off0+0, block_m+a_off0+1, block_m+a_off0+2, block_m+a_off0+3,
        block_m+a_off1+0, block_m+a_off1+1, block_m+a_off1+2, block_m+a_off1+3
    };
    const int cols0[2] = {block_n + b_off0, block_n + b_off1};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = rows[i];
        if (r >= M) continue;
        int32_t* row_p = out_base + static_cast<size_t>(r) * N;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int c0 = cols0[g];
            if ((c0 + 3 < N) && ((reinterpret_cast<uintptr_t>(row_p + c0) & 15) == 0)) {
                *reinterpret_cast<int4*>(row_p + c0) = make_int4(acc[i][g*4+0], acc[i][g*4+1], acc[i][g*4+2], acc[i][g*4+3]);
            } else {
                for (int jj = 0; jj < 4; ++jj) if (c0 + jj < N) row_p[c0 + jj] = acc[i][g*4+jj];
            }
        }
    }
}

template <bool SCALAR_B, bool HAS_BIAS, bool SEPARATE_FMA>
__global__ void rdna2_splitk_reduce_fp32(
    const int32_t* __restrict__ partial, float* __restrict__ C,
    const float* __restrict__ sa, const float* __restrict__ sb, const float* __restrict__ bias,
    int M, int N, int split_k
) {
    size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;
    int r = static_cast<int>(idx / N);
    int c = static_cast<int>(idx % N);
    bool vec_ok = (c + 3 < N) && (idx + 3 < total)
        && ((total & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(partial + idx) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(C + idx) & 15) == 0);
    if (vec_ok) {
        int32_t s0=0, s1=0, s2=0, s3=0;
        for (int sk = 0; sk < split_k; ++sk) {
            int4 v = *reinterpret_cast<const int4*>(partial + static_cast<size_t>(sk) * total + idx);
            s0+=v.x; s1+=v.y; s2+=v.z; s3+=v.w;
        }
        float sar = sa[r];
        float4 o;
        o.x = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s0, sar, SCALAR_B?sb[0]:sb[c+0], HAS_BIAS?bias[c+0]:0.0f, 0, 0);
        o.y = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s1, sar, SCALAR_B?sb[0]:sb[c+1], HAS_BIAS?bias[c+1]:0.0f, 0, 0);
        o.z = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s2, sar, SCALAR_B?sb[0]:sb[c+2], HAS_BIAS?bias[c+2]:0.0f, 0, 0);
        o.w = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s3, sar, SCALAR_B?sb[0]:sb[c+3], HAS_BIAS?bias[c+3]:0.0f, 0, 0);
        *reinterpret_cast<float4*>(C + idx) = o;
    } else {
        for (int k = 0; k < 4 && idx + k < total; ++k) {
            int rr = static_cast<int>((idx+k)/N), cc = static_cast<int>((idx+k)%N);
            int32_t s = 0;
            for (int sk = 0; sk < split_k; ++sk) s += partial[static_cast<size_t>(sk)*total + idx + k];
            C[idx+k] = apply_epi<SCALAR_B,HAS_BIAS,false,SEPARATE_FMA>(s, sa[rr], SCALAR_B?sb[0]:sb[cc], HAS_BIAS?bias[cc]:0.0f, 0, 0);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Fused Regular-Hadamard ConvRot256 (H4^4) + optional SwiGLU/GELU + Quant
//    Also supports plain Rowwise Quant (NO ConvRot) cleanly via quant_mode!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void h4_inplace(float& a, float& b, float& c, float& d) {
    float s = a + b + c + d;
    float y0 = s - 2.0f * d;
    float y1 = s - 2.0f * c;
    float y2 = s - 2.0f * b;
    float y3 = s - 2.0f * a;
    a = y0; b = y1; c = y2; d = y3;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// Approximate-track MOSS SITU. Input halves are [hidden | gate].
// Keep the original eager stage order; no fast-math reassociation is enabled.
__device__ __forceinline__ float situ_f(float hidden, float gate) {
    const float gated = (tanhf(gate * 0.25f) * 4.0f) *
                        (1.0f / (1.0f + expf(-gate)));
    return (tanhf(hidden * 0.04f) * 25.0f) * gated;
}

template <int ACT_MODE, bool DO_CONVROT>
__launch_bounds__(256, 1)
__global__ void rdna2_fused_convrot256_quant_prod(
    const float* __restrict__ X,
    int8_t* __restrict__ Y,
    float* __restrict__ S,
    int M, int K
) {
    extern __shared__ float smem[];
    __shared__ float warp_max[8];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int n_groups = K >> 8;
    const float* x_row = (ACT_MODE == 1 || ACT_MODE == 3)
        ? (X + static_cast<size_t>(row) * (2 * K))
        : (X + static_cast<size_t>(row) * K);

    float local_max = 0.0f;
    bool saw_nan = false;
    const int g_in_wave4 = tid >> 6;
    const int lt = tid & 63;

    if constexpr (DO_CONVROT) {
        for (int g_base = 0; g_base < n_groups; g_base += 4) {
            int g = g_base + g_in_wave4;
            if (g < n_groups) {
                int base = g * 256;
                float* gmem = smem + base;
                int idx = base + lt * 4;
                float v0, v1, v2, v3;
                if constexpr (ACT_MODE == 0) {
                    float4 f = *reinterpret_cast<const float4*>(x_row + idx);
                    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
                } else if constexpr (ACT_MODE == 1) {
                    float4 fg = *reinterpret_cast<const float4*>(x_row + idx);
                    float4 fu = *reinterpret_cast<const float4*>(x_row + K + idx);
                    v0 = silu_f(fg.x) * fu.x; v1 = silu_f(fg.y) * fu.y;
                    v2 = silu_f(fg.z) * fu.z; v3 = silu_f(fg.w) * fu.w;
                } else if constexpr (ACT_MODE == 3) {
                    float4 fh = *reinterpret_cast<const float4*>(x_row + idx);
                    float4 fg = *reinterpret_cast<const float4*>(x_row + K + idx);
                    v0 = situ_f(fh.x, fg.x); v1 = situ_f(fh.y, fg.y);
                    v2 = situ_f(fh.z, fg.z); v3 = situ_f(fh.w, fg.w);
                } else {
                    float4 f = *reinterpret_cast<const float4*>(x_row + idx);
                    auto gt = [](float v) {
                        const float c = 0.7978845608028654f;
                        return 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
                    };
                    v0 = gt(f.x); v1 = gt(f.y); v2 = gt(f.z); v3 = gt(f.w);
                }
                h4_inplace(v0, v1, v2, v3);
                gmem[lt * 4 + 0] = v0; gmem[lt * 4 + 1] = v1;
                gmem[lt * 4 + 2] = v2; gmem[lt * 4 + 3] = v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float* gmem = smem + g * 256;
                int i0 = (lt >> 2) * 16 + (lt & 3);
                float v0=gmem[i0], v1=gmem[i0+4], v2=gmem[i0+8], v3=gmem[i0+12];
                h4_inplace(v0, v1, v2, v3);
                gmem[i0]=v0; gmem[i0+4]=v1; gmem[i0+8]=v2; gmem[i0+12]=v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float* gmem = smem + g * 256;
                int i0 = (lt >> 4) * 64 + (lt & 15);
                float v0=gmem[i0], v1=gmem[i0+16], v2=gmem[i0+32], v3=gmem[i0+48];
                h4_inplace(v0, v1, v2, v3);
                gmem[i0]=v0; gmem[i0+16]=v1; gmem[i0+32]=v2; gmem[i0+48]=v3;
            }
            __syncthreads();
            if (g < n_groups) {
                float* gmem = smem + g * 256;
                int i0 = lt;
                float v0=gmem[i0], v1=gmem[i0+64], v2=gmem[i0+128], v3=gmem[i0+192];
                h4_inplace(v0, v1, v2, v3);
                v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
                gmem[i0]=v0; gmem[i0+64]=v1; gmem[i0+128]=v2; gmem[i0+192]=v3;
                if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) saw_nan = true;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
            __syncthreads();
        }
    } else {
        const int K4 = K >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            int idx = i4 * 4;
            float4 f;
            if constexpr (ACT_MODE == 0) {
                f = *reinterpret_cast<const float4*>(x_row + idx);
            } else if constexpr (ACT_MODE == 1) {
                float4 fg = *reinterpret_cast<const float4*>(x_row + idx);
                float4 fu = *reinterpret_cast<const float4*>(x_row + K + idx);
                f = make_float4(silu_f(fg.x)*fu.x, silu_f(fg.y)*fu.y, silu_f(fg.z)*fu.z, silu_f(fg.w)*fu.w);
            } else if constexpr (ACT_MODE == 3) {
                float4 fh = *reinterpret_cast<const float4*>(x_row + idx);
                float4 fg = *reinterpret_cast<const float4*>(x_row + K + idx);
                f = make_float4(situ_f(fh.x,fg.x),situ_f(fh.y,fg.y),situ_f(fh.z,fg.z),situ_f(fh.w,fg.w));
            } else {
                float4 raw = *reinterpret_cast<const float4*>(x_row + idx);
                auto gt = [](float v) {
                    const float c = 0.7978845608028654f;
                    return 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
                };
                f = make_float4(gt(raw.x), gt(raw.y), gt(raw.z), gt(raw.w));
            }
            *reinterpret_cast<float4*>(smem + idx) = f;
            if (isnan(f.x) || isnan(f.y) || isnan(f.z) || isnan(f.w)) saw_nan = true;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
        __syncthreads();
    }

    __shared__ int any_nan;
    if (tid == 0) any_nan = 0;
    __syncthreads();
    if (saw_nan) atomicOr(&any_nan, 1);

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset, 32));
    if ((tid & 31) == 0) warp_max[tid >> 5] = local_max;
    __syncthreads();

    float row_max = (tid < 8) ? warp_max[tid] : 0.0f;
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 32));
    if (tid == 0) {
        float sc = any_nan ? NAN : fmaxf(row_max / 127.0f, 1e-30f);
        warp_max[0] = sc;
        S[row] = sc;
    }
    __syncthreads();

    const float sc = warp_max[0];
    int32_t* y4_row = reinterpret_cast<int32_t*>(Y + static_cast<size_t>(row) * K);
    const int K4 = K >> 2;
    for (int i4 = tid; i4 < K4; i4 += 256) {
        float4 f = *reinterpret_cast<const float4*>(smem + i4 * 4);
        auto qfn = [&](float v) -> uint8_t {
            float q = rintf(v / sc);
            q = fminf(fmaxf(q, -128.0f), 127.0f);
            return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(q)));
        };
        uint32_t packed =
            (static_cast<uint32_t>(qfn(f.x))) |
            (static_cast<uint32_t>(qfn(f.y)) << 8) |
            (static_cast<uint32_t>(qfn(f.z)) << 16) |
            (static_cast<uint32_t>(qfn(f.w)) << 24);
        y4_row[i4] = static_cast<int32_t>(packed);
    }
}

extern "C" {

int rdna2_int8_gemm_launch(
    const int8_t* A, const int8_t* B, void* C,
    const float* sa, const float* sb,
    const float* bias, const float* residual, const float* residual_scale,
    int32_t* splitk_ws,
    int M, int N, int K,
    int scalar_b, int has_bias, int has_residual, int separate_fma,
    int out_dtype, // 0=fp32, 1=fp16, 2=bf16
    int split_k,   // 1=normal, 2=split-k (fp32 no-residual only)
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32 != 0)) return -1;
    if (((reinterpret_cast<uintptr_t>(A) & 15) != 0) || ((reinterpret_cast<uintptr_t>(B) & 15) != 0)) return -4;
    if (has_bias && bias == nullptr) return -1;
    if (has_residual && (residual == nullptr || residual_scale == nullptr)) return -1;
    const int grid = ((M + 127) / 128) * ((N + 127) / 128);

    // Split-K path (exact int32, fp32 output, K%64==0, no residual)
    if (split_k > 1 && out_dtype == 0 && !has_residual && (K % 64 == 0) && splitk_ws != nullptr) {
        int eff_split_k = min(split_k, K / 64);
        if (eff_split_k > 1) {
            hipLaunchKernelGGL(rdna2_sdot4_128x128x64_splitk_prod,
                dim3(grid, eff_split_k), dim3(256), 0, stream, A, B, splitk_ws, M, N, K, eff_split_k);
            size_t t4 = (static_cast<size_t>(M) * N + 3) / 4;
            int rg = static_cast<int>((t4 + 255) / 256);
            auto launch_r = [&](auto sb_c, auto hb_c, auto sf_c) {
                hipLaunchKernelGGL(
                    (rdna2_splitk_reduce_fp32<decltype(sb_c)::value, decltype(hb_c)::value, decltype(sf_c)::value>),
                    dim3(rg), dim3(256), 0, stream, splitk_ws, static_cast<float*>(C), sa, sb, bias, M, N, eff_split_k);
            };
            if (!scalar_b && !has_bias && !separate_fma) launch_r(std::false_type{}, std::false_type{}, std::false_type{});
            else if (!scalar_b && !has_bias && separate_fma) launch_r(std::false_type{}, std::false_type{}, std::true_type{});
            else if (!scalar_b && has_bias && !separate_fma) launch_r(std::false_type{}, std::true_type{}, std::false_type{});
            else if (!scalar_b && has_bias && separate_fma) launch_r(std::false_type{}, std::true_type{}, std::true_type{});
            else if (scalar_b && !has_bias && !separate_fma) launch_r(std::true_type{}, std::false_type{}, std::false_type{});
            else if (scalar_b && !has_bias && separate_fma) launch_r(std::true_type{}, std::false_type{}, std::true_type{});
            else if (scalar_b && has_bias && !separate_fma) launch_r(std::true_type{}, std::true_type{}, std::false_type{});
            else launch_r(std::true_type{}, std::true_type{}, std::true_type{});
            return static_cast<int>(hipGetLastError());
        }
    }

    auto dispatch = [&](auto sb_c, auto hb_c, auto hr_c, auto sf_c, auto dt_c) {
        constexpr bool SB = decltype(sb_c)::value;
        constexpr bool HB = decltype(hb_c)::value;
        constexpr bool HR = decltype(hr_c)::value;
        constexpr bool SF = decltype(sf_c)::value;
        constexpr int DT = decltype(dt_c)::value;
        // Adopt only measured FP32 non-residual shapes. Evidence:
        // results/v3_gemm_actual_shapes.json and v3_gemm_focused_recheck.json.
        // All candidates bitwise equal. Qwen M2400 up: unroll2;
        // Qwen projection reverted after paired non-win; MLP down wins retained.
        // The measured remaining Qwen/MOSS MLP shapes: XOR LDS + unroll4.
        // Split-K, BK32, FP16/BF16, residual fusion and other shapes keep baseline.
        if constexpr (DT == 0 && !HR) {
            const bool use_swizzle4 =
                (M == 4964 && N == 24576 && K == 4096) ||
                (M == 4964 && N == 4096 && K == 12288) ||
                (M == 1061 && N == 16384 && K == 3072) ||
                (M == 2400 && N == 4096 && K == 12288) ||
                (M == 3493 && N == 16384 && K == 3072) ||
                (M == 3493 && N == 3072 && K == 8192);
            if (use_swizzle4) {
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 4, true>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
                return;
            }
            if (M == 2400 && N == 24576 && K == 4096) {
                hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT, 2, false>),
                    dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
                return;
            }
        }
        if (K % 64 == 0) {
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 64, DT>),
                dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
        } else {
            hipLaunchKernelGGL((rdna2_sdot4_128x128_prod<SB, HB, HR, SF, 32, DT>),
                dim3(grid), dim3(256), 0, stream, A, B, C, sa, sb, bias, residual, residual_scale, M, N, K);
        }
    };

    if (out_dtype == 0) {
        using D0 = std::integral_constant<int, 0>;
        if (!scalar_b && !has_bias && !has_residual && !separate_fma) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (!scalar_b && !has_bias && !has_residual && separate_fma) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (!scalar_b && has_bias && !has_residual && !separate_fma) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (!scalar_b && has_bias && !has_residual && separate_fma) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (scalar_b && !has_bias && !has_residual && !separate_fma) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (scalar_b && !has_bias && !has_residual && separate_fma) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (scalar_b && has_bias && !has_residual && !separate_fma) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D0{});
        else if (scalar_b && has_bias && !has_residual && separate_fma) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, D0{});
        else if (!scalar_b && !has_bias && has_residual && !separate_fma) dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, D0{});
        else if (!scalar_b && !has_bias && has_residual && separate_fma) dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{}, D0{});
        else return -2;
    } else if (out_dtype == 1 && !has_residual && !separate_fma) {
        using D1 = std::integral_constant<int, 1>;
        if (!scalar_b && !has_bias) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D1{});
        else if (!scalar_b && has_bias) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D1{});
        else if (scalar_b && !has_bias) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D1{});
        else dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D1{});
    } else if (out_dtype == 2 && !has_residual && !separate_fma) {
        using D2 = std::integral_constant<int, 2>;
        if (!scalar_b && !has_bias) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D2{});
        else if (!scalar_b && has_bias) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D2{});
        else if (scalar_b && !has_bias) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, D2{});
        else dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, D2{});
    } else {
        return -2;
    }
    return static_cast<int>(hipGetLastError());
}

int rdna2_fused_convrot256_quant_launch(
    const float* X, int8_t* Y, float* S,
    int M, int K, int act_mode, int do_convrot, hipStream_t stream
) {
    if (M <= 0 || K <= 0 || K > 12288) return -1;
    if (((reinterpret_cast<uintptr_t>(X) & 15) != 0) || ((reinterpret_cast<uintptr_t>(Y) & 3) != 0)) return -4;
    if (do_convrot && (K % 256 != 0)) return -1;
    if (!do_convrot && (K % 4 != 0)) return -1;
    size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
    if (do_convrot) {
        if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<0, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<1, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<2, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<3, true>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else return -2;
    } else {
        if (act_mode == 0) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<0, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 1) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<1, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 2) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<2, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else if (act_mode == 3) hipLaunchKernelGGL((rdna2_fused_convrot256_quant_prod<3, false>), dim3(M), dim3(256), smem_bytes, stream, X, Y, S, M, K);
        else return -2;
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
