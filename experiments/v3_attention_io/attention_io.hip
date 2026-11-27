// Fused exact dtype/layout movement for Direct HIP attention.
// Conversions mirror PyTorch c10 Half/BFloat16 HIP constructors; no attention arithmetic here.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <type_traits>
#include "attention_io.h"

template<int TYPE>
__device__ __forceinline__ uint16_t load_half_bits(const void* ptr, int64_t offset) {
    if constexpr (TYPE == 1) {
        return static_cast<const uint16_t*>(ptr)[offset];
    } else if constexpr (TYPE == 0) {
        return __half_as_ushort(__float2half(static_cast<const float*>(ptr)[offset]));
    } else {
        auto value = reinterpret_cast<const __hip_bfloat16*>(ptr)[offset];
        return __half_as_ushort(__float2half(__bfloat162float(value)));
    }
}

template<int TYPE, int D>
__launch_bounds__(256)
__global__ void pack_qkv_hnd(
    const void* q, const void* k, const void* v,
    uint16_t* qo, uint16_t* ko, uint16_t* vo,
    int H, int NQ, int NK, IoStrides4 qs, IoStrides4 ks, IoStrides4 vs
) {
    const int which = blockIdx.z;
    const int S = which == 0 ? NQ : NK;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= static_cast<int64_t>(S) * D) return;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int s = static_cast<int>(i / D), d = static_cast<int>(i % D);
    const void* input = which == 0 ? q : (which == 1 ? k : v);
    uint16_t* output = which == 0 ? qo : (which == 1 ? ko : vo);
    const IoStrides4 st = which == 0 ? qs : (which == 1 ? ks : vs);
    const int64_t offset = b * st.b + h * st.h + s * st.s + d * st.d;
    output[static_cast<int64_t>(bh) * S * D + i] = load_half_bits<TYPE>(input, offset);
}

template<int TYPE, bool NHD, int D>
__launch_bounds__(256)
__global__ void unpack_attention(
    const uint16_t* input, void* output, int H, int S
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= static_cast<int64_t>(S) * D) return;
    const int bh = blockIdx.y;
    const int64_t source = static_cast<int64_t>(bh) * S * D + i;
    int64_t dest = source;
    if constexpr (NHD) {
        const int b = bh / H, h = bh % H;
        const int s = static_cast<int>(i / D), d = static_cast<int>(i % D);
        dest = ((static_cast<int64_t>(b) * S + s) * H + h) * D + d;
    }
    const uint16_t bits = input[source];
    if constexpr (TYPE == 1) {
        static_cast<uint16_t*>(output)[dest] = bits;
    } else {
        const float value = __half2float(__ushort_as_half(bits));
        if constexpr (TYPE == 0) static_cast<float*>(output)[dest] = value;
        else reinterpret_cast<__hip_bfloat16*>(output)[dest] = __float2bfloat16(value);
    }
}

extern "C" int rdna2_pack_qkv_launch(
    const void* q, const void* k, const void* v, void* qo, void* ko, void* vo,
    int B, int H, int NQ, int NK, int D, int type,
    IoStrides4 qs, IoStrides4 ks, IoStrides4 vs, hipStream_t stream
) {
    if (!q || !k || !v || !qo || !ko || !vo || B <= 0 || H <= 0 || NQ <= 0 || NK <= 0 ||
        (D != 64 && D != 128) || type < 0 || type > 2) return -1;
    const auto count = static_cast<int64_t>(NQ > NK ? NQ : NK) * D;
    const dim3 grid(static_cast<unsigned int>((count + 255) / 256), B * H, 3);
    auto launch = [&](auto code, auto dim) {
        hipLaunchKernelGGL((pack_qkv_hnd<decltype(code)::value,decltype(dim)::value>),grid,dim3(256),0,stream,
            q,k,v,static_cast<uint16_t*>(qo),static_cast<uint16_t*>(ko),static_cast<uint16_t*>(vo),
            H,NQ,NK,qs,ks,vs);
    };
    auto dispatch = [&](auto code) {
        if (D == 64) launch(code,std::integral_constant<int,64>{});
        else launch(code,std::integral_constant<int,128>{});
    };
    if (type == 0) dispatch(std::integral_constant<int,0>{});
    else if (type == 1) dispatch(std::integral_constant<int,1>{});
    else dispatch(std::integral_constant<int,2>{});
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna2_unpack_attention_launch(
    const void* input, void* output, int B, int H, int S, int D, int type, int nhd,
    hipStream_t stream
) {
    if (!input || !output || B <= 0 || H <= 0 || S <= 0 || (D != 64 && D != 128) ||
        type < 0 || type > 2 || nhd < 0 || nhd > 1) return -1;
    const int64_t count = static_cast<int64_t>(S) * D;
    const dim3 grid(static_cast<unsigned int>((count + 255) / 256), B * H);
    auto launch = [&](auto code, auto layout, auto dim) {
        hipLaunchKernelGGL((unpack_attention<decltype(code)::value,decltype(layout)::value,decltype(dim)::value>),
            grid,dim3(256),0,stream,static_cast<const uint16_t*>(input),output,H,S);
    };
    auto dimension = [&](auto code, auto layout) {
        if (D == 64) launch(code,layout,std::integral_constant<int,64>{});
        else launch(code,layout,std::integral_constant<int,128>{});
    };
    auto dispatch = [&](auto code) {
        if (nhd) dimension(code,std::true_type{});
        else dimension(code,std::false_type{});
    };
    if (type == 0) dispatch(std::integral_constant<int,0>{});
    else if (type == 1) dispatch(std::integral_constant<int,1>{});
    else dispatch(std::integral_constant<int,2>{});
    return static_cast<int>(hipGetLastError());
}
