// Guarded PyTorch C++ launch shim. Exact GEMM arithmetic stays in rdna2_diffusion.hip.
// No Python/ctypes dispatch in the launch path; scratch is private to (device, stream).
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

extern "C" {
int rdna2_int8_gemm_v4_tuned_launch(const int8_t*, const int8_t*, void*, const float*, const float*,
    const float*, const float*, const float*, int32_t*, int, int, int,
    int, int, int, int, int, int, int, hipStream_t);
int rdna2_int8_gemm_launch(const int8_t*, const int8_t*, void*, const float*, const float*,
    const float*, const float*, const float*, int32_t*, int, int, int,
    int, int, int, int, int, int, hipStream_t);
int rdna2_int8_gemm_tuned_launch(const int8_t*, const int8_t*, void*, const float*, const float*,
    const float*, const float*, const float*, int32_t*, int, int, int,
    int, int, int, int, int, int, int, hipStream_t);
int rdna2_fused_convrot256_quant_launch(const float*, int8_t*, float*, int, int, int, int, hipStream_t);
int rdna2_flash_v3_launch(const void*, const void*, const void*, void*, float*,
    int, int, int, int, int, float, hipStream_t);
int rdna2_sage_v3_launch(const void*, const void*, const void*, int8_t*, int8_t*,
    float*, float*, float*, void*, int, int, int, int, int, float, hipStream_t);
int rdna2_pack_kv_strided_f16_launch(
    const void*, const void*, size_t, size_t, size_t, size_t, size_t, size_t,
    const void*, const void*, size_t, size_t, size_t, size_t, size_t, size_t,
    void*, void*, int, int, int, int, int, int, int, hipStream_t);
int rdna2_flash_v3_strided_launch(
    const void*, size_t, size_t, size_t, const void*, const void*,
    void*, size_t, size_t, size_t, int, int, int, int, int, int, int, float, hipStream_t);
int rdna2_sage_v3_strided_launch(
    const void*, size_t, size_t, size_t, const void*, const void*,
    int8_t*, int8_t*, float*, float*, float*,
    void*, size_t, size_t, size_t, int, int, int, int, int, int, int, float, hipStream_t);
}

namespace {
using OptionalTensor = std::optional<at::Tensor>;
struct StreamKey {
    int device;
    uintptr_t stream;
    bool operator==(const StreamKey& rhs) const noexcept {
        return device == rhs.device && stream == rhs.stream;
    }
};
struct StreamKeyHash {
    size_t operator()(const StreamKey& k) const noexcept {
        return std::hash<uintptr_t>{}(k.stream) ^
            (std::hash<int>{}(k.device) + 0x9e3779b9U);
    }
};
struct Scratch {
    std::mutex mutex;
    at::Tensor splitk, q_i8, k_i8, q_scale, k_scale, k_mean, lse, k_f16, v_f16;
    at::Tensor v_pack, v_scale, v_sum, v_mean;
};
// Intentional process-lifetime registry: no Tensor destructor after HIP teardown.
// Each call holds a shared_ptr, so release_scratch cannot invalidate an active lease.
auto* registry_mutex = new std::mutex;
auto* registry = new std::unordered_map<StreamKey, std::shared_ptr<Scratch>, StreamKeyHash>;

std::shared_ptr<Scratch> scratch_for(const at::Device& device, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(*registry_mutex);
    auto& slot = (*registry)[{static_cast<int>(device.index()), reinterpret_cast<uintptr_t>(stream)}];
    if (!slot) slot = std::make_shared<Scratch>();
    return slot;
}

at::Tensor buffer(at::Tensor& slot, int64_t count, at::ScalarType dtype, const at::Device& device) {
    if (!slot.defined() || slot.numel() < count) {
        slot = at::empty({count}, at::TensorOptions().device(device).dtype(dtype));
    }
    return slot.narrow(0, 0, count);
}

bool aligned(const at::Tensor& t, uintptr_t alignment = 16) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (alignment - 1)) == 0;
}
bool on_device(const at::Tensor& t, const at::Device& device) {
    return t.defined() && t.is_cuda() && t.device() == device;
}
bool present(const OptionalTensor& t) { return t.has_value() && t->defined(); }
at::ScalarType output_type(int code) {
    return code == 0 ? at::kFloat : (code == 1 ? at::kHalf : at::kBFloat16);
}
int scalar_type_code(at::ScalarType st) {
    if (st == at::kFloat) return 0;
    if (st == at::kHalf) return 1;
    if (st == at::kBFloat16) return 2;
    return -1;
}
bool valid_strided_4d(const at::Tensor& t, int dt_code) {
    if (t.dim() != 4 || t.stride(3) != 1 || !aligned(t)) return false;
    const int64_t mult = (dt_code == 0) ? 4 : 8;
    for (int dim = 0; dim < 3; ++dim) {
        if (t.size(dim) <= 1) continue;
        if (t.stride(dim) <= 0 || (t.stride(dim) % mult) != 0) return false;
    }
    return true;
}
size_t eff_stride(const at::Tensor& t, int dim) {
    return (t.size(dim) <= 1) ? 0u : static_cast<size_t>(t.stride(dim));
}
void check_launch(int rc, const char* name) {
    TORCH_CHECK(rc == 0, name, " launch failed with HIP return code ", rc);
}
}

OptionalTensor int8_gemm_impl(
    const at::Tensor& a, const at::Tensor& w,
    const at::Tensor& a_scale, const at::Tensor& w_scale,
    const OptionalTensor& bias, const OptionalTensor& residual, const OptionalTensor& residual_scale,
    int out_code, bool separate_fma, int schedule_id
) {
    if (!a.defined() || !w.defined() || a.dim() != 2 || w.dim() != 2 ||
        a.scalar_type() != at::kChar || w.scalar_type() != at::kChar ||
        !a.is_cuda() || !on_device(w, a.device()) ||
        !a.is_contiguous() || !w.is_contiguous() || !aligned(a) || !aligned(w) ||
        out_code < 0 || out_code > 2 || (separate_fma && out_code != 0) ||
        schedule_id < -1 || schedule_id > 16) return std::nullopt;
    const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
    // K bound guarantees signed INT32 accumulation cannot overflow, including -128*-128;
    // grid bound keeps HSA AQL uint32_t work-item count (grid * 256) in range.
    if (M <= 0 || N <= 0 || K <= 0 || M > INT_MAX - 127 || N > INT_MAX - 127 ||
        K != w.size(1) || K % 32 || K > 131071 ||
        ((M + 127) / 128) * ((N + 127) / 128) > 16777215) return std::nullopt;
    const auto device = a.device();
    if (!on_device(a_scale, device) || !on_device(w_scale, device) ||
        a_scale.numel() != M || (w_scale.numel() != 1 && w_scale.numel() != N)) return std::nullopt;
    const bool scalar_b = w_scale.numel() == 1, has_bias = present(bias);
    const bool has_residual = present(residual) || present(residual_scale);
    if (has_bias && (!on_device(*bias, device) || bias->numel() != N)) return std::nullopt;
    if (has_residual && (!present(residual) || !present(residual_scale) || out_code != 0 ||
        has_bias || scalar_b || !on_device(*residual, device) ||
        !on_device(*residual_scale, device) || residual->scalar_type() != at::kFloat ||
        !residual->is_contiguous() || residual->numel() != M * N ||
        residual_scale->numel() != N)) return std::nullopt;
    if (schedule_id == 5 && (out_code != 0 || has_residual || (K % 64) != 0 || K < 128))
        return std::nullopt;

    c10::DeviceGuard device_guard(device);
    auto sa = a_scale.reshape({-1}).to(at::kFloat).contiguous();
    auto sb = w_scale.reshape({-1}).to(at::kFloat).contiguous();
    at::Tensor b, rs;
    if (has_bias) b = bias->to(at::kFloat).reshape({-1}).contiguous();
    if (has_residual) rs = residual_scale->to(at::kFloat).reshape({-1}).contiguous();
    auto out = at::empty({M, N}, a.options().dtype(output_type(out_code)));
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    const int64_t grid = ((M + 127) / 128) * ((N + 127) / 128);
    const bool auto_split = (schedule_id < 0 || schedule_id >= 6) && out_code == 0 && !has_residual && K % 64 == 0 &&
        K >= 8192 && grid <= 160 && M * N <= 12000000;
    const bool use_split = auto_split || schedule_id == 5;

    auto launch = [&](int32_t* partial, int split) {
        if (schedule_id >= 6) {
            return rdna2_int8_gemm_v4_tuned_launch(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), out.data_ptr(),
                sa.data_ptr<float>(), sb.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
                has_residual ? residual->data_ptr<float>() : nullptr, has_residual ? rs.data_ptr<float>() : nullptr,
                partial, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                scalar_b, has_bias, has_residual, separate_fma, out_code, split, schedule_id - 6, stream);
        }
        if (schedule_id < 0) {
            return rdna2_int8_gemm_launch(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), out.data_ptr(),
                sa.data_ptr<float>(), sb.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
                has_residual ? residual->data_ptr<float>() : nullptr, has_residual ? rs.data_ptr<float>() : nullptr,
                partial, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                scalar_b, has_bias, has_residual, separate_fma, out_code, split, stream);
        }
        return rdna2_int8_gemm_tuned_launch(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), out.data_ptr(),
            sa.data_ptr<float>(), sb.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
            has_residual ? residual->data_ptr<float>() : nullptr, has_residual ? rs.data_ptr<float>() : nullptr,
            partial, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            scalar_b, has_bias, has_residual, separate_fma, out_code, split, schedule_id, stream);
    };
    if (use_split) {
        auto scratch = scratch_for(device, stream);
        std::lock_guard<std::mutex> lock(scratch->mutex);
        auto partial = buffer(scratch->splitk, 2 * M * N, at::kInt, device);
        check_launch(launch(partial.data_ptr<int32_t>(), 2), "INT8 Split-K GEMM");
    } else {
        check_launch(launch(nullptr, 1), "INT8 GEMM");
    }
    return out;
}

OptionalTensor int8_gemm(
    const at::Tensor& a, const at::Tensor& w,
    const at::Tensor& a_scale, const at::Tensor& w_scale,
    const OptionalTensor& bias, const OptionalTensor& residual, const OptionalTensor& residual_scale,
    int out_code, bool separate_fma
) {
    return int8_gemm_impl(a, w, a_scale, w_scale, bias, residual, residual_scale, out_code, separate_fma, -1);
}

OptionalTensor int8_gemm_schedule(
    const at::Tensor& a, const at::Tensor& w,
    const at::Tensor& a_scale, const at::Tensor& w_scale,
    const OptionalTensor& bias, const OptionalTensor& residual, const OptionalTensor& residual_scale,
    int out_code, bool separate_fma, int schedule_id
) {
    if (schedule_id < -1 || schedule_id > 5) return std::nullopt;
    return int8_gemm_impl(a, w, a_scale, w_scale, bias, residual, residual_scale, out_code, separate_fma, schedule_id);
}


OptionalTensor int8_gemm_v4(
    const at::Tensor& a, const at::Tensor& w,
    const at::Tensor& a_scale, const at::Tensor& w_scale,
    const OptionalTensor& bias, const OptionalTensor& residual, const OptionalTensor& residual_scale,
    int out_code, bool separate_fma, int candidate_id
) {
    if (candidate_id < 0 || candidate_id > 10) return std::nullopt;
    return int8_gemm_impl(a, w, a_scale, w_scale, bias, residual, residual_scale,
                         out_code, separate_fma, candidate_id + 6);
}

std::optional<std::tuple<at::Tensor, at::Tensor>> convrot_quant(
    const at::Tensor& x, int act_mode, bool do_convrot
) {
    if (!x.defined() || !x.is_cuda() || x.dim() != 2 || x.scalar_type() != at::kFloat ||
        !x.is_contiguous() || !aligned(x) || act_mode < 0 || act_mode > 3) return std::nullopt;
    const bool gated = act_mode == 1 || act_mode == 3;
    const int64_t M = x.size(0), W = x.size(1), K = gated ? W / 2 : W;
    if (M <= 0 || M > 16777215 || K <= 0 || K > 12288 || (gated && W % 2) ||
        (do_convrot ? K % 256 != 0 : K % 4 != 0)) return std::nullopt;
    const auto device = x.device();
    c10::DeviceGuard device_guard(device);
    auto q = at::empty({M, K}, x.options().dtype(at::kChar));
    auto scale = at::empty({M, 1}, x.options());
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    check_launch(rdna2_fused_convrot256_quant_launch(x.data_ptr<float>(), q.data_ptr<int8_t>(),
        scale.data_ptr<float>(), static_cast<int>(M), static_cast<int>(K),
        act_mode, do_convrot, stream), "ConvRot quant");
    return std::make_tuple(q, scale);
}

OptionalTensor attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale, bool causal, bool sage
) {
    if (!q.defined() || !q.is_cuda() || q.dim() != 4 ||
        q.scalar_type() != at::kHalf || !q.is_contiguous() || !aligned(q) ||
        !on_device(k, q.device()) || !on_device(v, q.device()) ||
        k.dim() != 4 || v.dim() != 4 || k.scalar_type() != at::kHalf || v.scalar_type() != at::kHalf ||
        !k.is_contiguous() || !v.is_contiguous() || !aligned(k) || !aligned(v) ||
        !std::isfinite(scale) || std::abs(scale) > 0x1p+85) return std::nullopt;
    const int64_t B = q.size(0), H = q.size(1), NQ = q.size(2), D = q.size(3), NK = k.size(2);
    if (B <= 0 || H <= 0 || B > 65535 / H || NQ <= 0 || NK <= 0 ||
        NQ > 16777215 || NK > 16777215 || (D != 64 && D != 128) ||
        k.size(0) != B || v.size(0) != B || k.size(1) != H || v.size(1) != H ||
        v.size(2) != NK || k.size(3) != D || v.size(3) != D) return std::nullopt;
    const int64_t BH = B * H;
    const auto device = q.device();
    c10::DeviceGuard device_guard(device);
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    auto out = at::empty_like(q);
    auto scratch = scratch_for(device, stream);
    std::lock_guard<std::mutex> lock(scratch->mutex);
    if (sage) {
        auto qq = buffer(scratch->q_i8, BH * NQ * D, at::kChar, device);
        auto kq = buffer(scratch->k_i8, BH * NK * D, at::kChar, device);
        auto qs = buffer(scratch->q_scale, BH * ((NQ + 63) / 64), at::kFloat, device);
        auto ks = buffer(scratch->k_scale, BH * ((NK + 63) / 64), at::kFloat, device);
        auto km = buffer(scratch->k_mean, BH * D, at::kFloat, device);
        check_launch(rdna2_sage_v3_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(),
            qq.data_ptr<int8_t>(), kq.data_ptr<int8_t>(), qs.data_ptr<float>(), ks.data_ptr<float>(),
            km.data_ptr<float>(), out.data_ptr(), static_cast<int>(BH), static_cast<int>(NQ),
            static_cast<int>(NK), static_cast<int>(D), causal, static_cast<float>(scale), stream), "Sage v3");
    } else {
        auto lse = buffer(scratch->lse, BH * NQ, at::kFloat, device);
        check_launch(rdna2_flash_v3_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
            lse.data_ptr<float>(), static_cast<int>(BH), static_cast<int>(NQ),
            static_cast<int>(NK), static_cast<int>(D), causal, static_cast<float>(scale), stream), "Flash v3");
    }
    return out;
}

// Zero-copy strided [B, H, S, D] view attention (accepts BSHD permute views, BHSD tensors,
// and optional split prefix_k/prefix_v in [B, H, N_pref, D] view without torch.cat).
// If bshd_output is true, allocates contiguous [B, NQ, H, D] and returns its [B, H, NQ, D] view
// so caller's .permute(0, 2, 1, 3).reshape(B, NQ, H*D) is zero-copy!
OptionalTensor attention_strided(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const OptionalTensor& prefix_k, const OptionalTensor& prefix_v,
    double scale, bool causal, bool sage, bool bshd_output
) {
    if (!q.defined() || !q.is_cuda() || !on_device(k, q.device()) || !on_device(v, q.device()) ||
        !std::isfinite(scale) || std::abs(scale) > 0x1p+85) return std::nullopt;
    const int dt_code = scalar_type_code(q.scalar_type());
    if (dt_code < 0 || k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type())
        return std::nullopt;
    if (!valid_strided_4d(q, dt_code) || !valid_strided_4d(k, dt_code) || !valid_strided_4d(v, dt_code))
        return std::nullopt;

    const int64_t B = q.size(0), H = q.size(1), NQ = q.size(2), D = q.size(3), N_cur = k.size(2);
    if (B <= 0 || H <= 0 || B > 65535 / H || NQ <= 0 || N_cur <= 0 ||
        (D != 64 && D != 128) || k.size(0) != B || v.size(0) != B ||
        k.size(1) != H || v.size(1) != H || v.size(2) != N_cur ||
        k.size(3) != D || v.size(3) != D) return std::nullopt;

    const bool has_pk = present(prefix_k), has_pv = present(prefix_v);
    if (has_pk != has_pv) return std::nullopt;
    int64_t N_pref = 0;
    int pref_dt = dt_code;
    if (has_pk) {
        if (!on_device(*prefix_k, q.device()) || !on_device(*prefix_v, q.device()) ||
            prefix_k->scalar_type() != prefix_v->scalar_type() ||
            prefix_k->dim() != 4 || prefix_v->dim() != 4) return std::nullopt;
        pref_dt = scalar_type_code(prefix_k->scalar_type());
        if (pref_dt < 0 || (pref_dt != dt_code && pref_dt != 1)) return std::nullopt;
        N_pref = prefix_k->size(2);
        if (N_pref < 0 ||
            prefix_k->size(0) != B || prefix_v->size(0) != B ||
            prefix_k->size(1) != H || prefix_v->size(1) != H ||
            prefix_v->size(2) != N_pref ||
            prefix_k->size(3) != D || prefix_v->size(3) != D) return std::nullopt;
        if (N_pref > 0 && (!valid_strided_4d(*prefix_k, pref_dt) || !valid_strided_4d(*prefix_v, pref_dt)))
            return std::nullopt;
    }

    const int64_t NK = N_pref + N_cur;
    if (NQ > 16777215 || NK > 16777215) return std::nullopt;
    const bool kv_already_hnd_f16 = (N_pref == 0 && dt_code == 1 &&
        k.is_contiguous() && v.is_contiguous());
    // rdna2_pack_kv_strided_f16_v3 launches grid.z = B * 2 (HIP maxGridDimZ = 65535).
    if (!kv_already_hnd_f16 && B > 32767) return std::nullopt;

    const int64_t BH = B * H;
    const auto device = q.device();
    c10::DeviceGuard device_guard(device);
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();

    at::Tensor out_storage = bshd_output
        ? at::empty({B, NQ, H, D}, q.options())
        : at::empty({B, H, NQ, D}, q.options());
    at::Tensor out_view = bshd_output ? out_storage.permute({0, 2, 1, 3}) : out_storage;

    auto scratch = scratch_for(device, stream);
    std::lock_guard<std::mutex> lock(scratch->mutex);

    const void* k_hnd_ptr = k.data_ptr();
    const void* v_hnd_ptr = v.data_ptr();
    if (!kv_already_hnd_f16) {
        auto kf = buffer(scratch->k_f16, BH * NK * D, at::kHalf, device);
        auto vf = buffer(scratch->v_f16, BH * NK * D, at::kHalf, device);
        check_launch(rdna2_pack_kv_strided_f16_launch(
            N_pref > 0 ? prefix_k->data_ptr() : nullptr,
            N_pref > 0 ? prefix_v->data_ptr() : nullptr,
            N_pref > 0 ? eff_stride(*prefix_k, 0) : 0,
            N_pref > 0 ? eff_stride(*prefix_k, 1) : 0,
            N_pref > 0 ? eff_stride(*prefix_k, 2) : 0,
            N_pref > 0 ? eff_stride(*prefix_v, 0) : 0,
            N_pref > 0 ? eff_stride(*prefix_v, 1) : 0,
            N_pref > 0 ? eff_stride(*prefix_v, 2) : 0,
            k.data_ptr(), v.data_ptr(),
            eff_stride(k, 0), eff_stride(k, 1), eff_stride(k, 2),
            eff_stride(v, 0), eff_stride(v, 1), eff_stride(v, 2),
            kf.data_ptr(), vf.data_ptr(),
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(N_pref), static_cast<int>(N_cur),
            static_cast<int>(D), pref_dt, dt_code, stream), "Pack KV strided FP16");
        k_hnd_ptr = kf.data_ptr();
        v_hnd_ptr = vf.data_ptr();
    }

    if (sage) {
        auto qq = buffer(scratch->q_i8, BH * NQ * D, at::kChar, device);
        auto kq = buffer(scratch->k_i8, BH * NK * D, at::kChar, device);
        auto qs = buffer(scratch->q_scale, BH * ((NQ + 63) / 64), at::kFloat, device);
        auto ks = buffer(scratch->k_scale, BH * ((NK + 63) / 64), at::kFloat, device);
        auto km = buffer(scratch->k_mean, BH * D, at::kFloat, device);
        check_launch(rdna2_sage_v3_strided_launch(
            q.data_ptr(), eff_stride(q, 0), eff_stride(q, 1), eff_stride(q, 2),
            k_hnd_ptr, v_hnd_ptr,
            qq.data_ptr<int8_t>(), kq.data_ptr<int8_t>(), qs.data_ptr<float>(), ks.data_ptr<float>(), km.data_ptr<float>(),
            out_view.data_ptr(), eff_stride(out_view, 0), eff_stride(out_view, 1), eff_stride(out_view, 2),
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
            static_cast<int>(D), dt_code, causal, static_cast<float>(scale), stream), "Sage v3 strided");
    } else {
        check_launch(rdna2_flash_v3_strided_launch(
            q.data_ptr(), eff_stride(q, 0), eff_stride(q, 1), eff_stride(q, 2),
            k_hnd_ptr, v_hnd_ptr,
            out_view.data_ptr(), eff_stride(out_view, 0), eff_stride(out_view, 1), eff_stride(out_view, 2),
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
            static_cast<int>(D), dt_code, causal, static_cast<float>(scale), stream), "Flash v3 strided");
    }
    return out_view;
}

#include "rdna2_sage2_cpp.inc"

void release_scratch() {
    std::lock_guard<std::mutex> lock(*registry_mutex);
    registry->clear();
}

std::vector<std::tuple<int, uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> scratch_snapshot() {
    std::vector<std::tuple<int, uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> result;
    std::lock_guard<std::mutex> registry_lock(*registry_mutex);
    for (const auto& item : *registry) {
        std::lock_guard<std::mutex> scratch_lock(item.second->mutex);
        const auto& s = *item.second;
        auto num = [](const at::Tensor& t) -> int64_t { return t.defined() ? t.numel() : 0; };
        auto nbytes = [](const at::Tensor& t) -> int64_t { return t.defined() ? static_cast<int64_t>(t.nbytes()) : 0; };
        const int64_t aux_f32 = num(s.q_scale) + num(s.k_scale) + num(s.k_mean) + num(s.lse) +
            num(s.v_scale) + num(s.v_mean);
        const int64_t total_b = nbytes(s.splitk) + nbytes(s.q_i8) + nbytes(s.k_i8) +
            nbytes(s.q_scale) + nbytes(s.k_scale) + nbytes(s.k_mean) + nbytes(s.lse) +
            nbytes(s.k_f16) + nbytes(s.v_f16) + nbytes(s.v_pack) +
            nbytes(s.v_scale) + nbytes(s.v_sum) + nbytes(s.v_mean);
        result.emplace_back(item.first.device, item.first.stream,
            num(s.splitk), num(s.q_i8), num(s.k_i8),
            num(s.k_f16), num(s.v_f16), aux_f32, total_b);
    }
    return result;
}

#include "rdna2_idol_cpp.inc"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm", &int8_gemm, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("int8_gemm_schedule", &int8_gemm_schedule, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("int8_gemm_v4", &int8_gemm_v4, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("convrot_quant", &convrot_quant, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("attention", &attention, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("attention_strided", &attention_strided, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("attention_sage2_v4", &attention_sage2_v4, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("idol_attention", &idol_attention, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("idol_attention_strided", &idol_attention_strided, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("release_scratch", &release_scratch);
    m.def("scratch_snapshot", &scratch_snapshot);
}
