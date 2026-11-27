// Guarded PyTorch C++ launch shim. Exact GEMM arithmetic stays in rdna2_diffusion.hip.
// No Python/ctypes dispatch in the launch path; scratch is private to (device, stream).
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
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
int rdna2_int8_gemm_launch(const int8_t*, const int8_t*, void*, const float*, const float*,
    const float*, const float*, const float*, int32_t*, int, int, int,
    int, int, int, int, int, int, hipStream_t);
int rdna2_fused_convrot256_quant_launch(const float*, int8_t*, float*, int, int, int, int, hipStream_t);
int rdna2_flash_v3_launch(const void*, const void*, const void*, void*, float*,
    int, int, int, int, int, float, hipStream_t);
int rdna2_sage_v3_launch(const void*, const void*, const void*, int8_t*, int8_t*,
    float*, float*, float*, void*, int, int, int, int, int, float, hipStream_t);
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
    at::Tensor splitk, q_i8, k_i8, q_scale, k_scale, k_mean, lse;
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
void check_launch(int rc, const char* name) {
    TORCH_CHECK(rc == 0, name, " launch failed with HIP return code ", rc);
}
}

OptionalTensor int8_gemm(
    const at::Tensor& a, const at::Tensor& w,
    const at::Tensor& a_scale, const at::Tensor& w_scale,
    const OptionalTensor& bias, const OptionalTensor& residual, const OptionalTensor& residual_scale,
    int out_code, bool separate_fma
) {
    if (!a.defined() || !w.defined() || a.dim() != 2 || w.dim() != 2 ||
        a.scalar_type() != at::kChar || w.scalar_type() != at::kChar ||
        !a.is_cuda() || !on_device(w, a.device()) ||
        !a.is_contiguous() || !w.is_contiguous() || !aligned(a) || !aligned(w) ||
        out_code < 0 || out_code > 2 || (separate_fma && out_code != 0)) return std::nullopt;
    const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
    // K bound guarantees signed INT32 accumulation cannot overflow, including -128*-128.
    if (M <= 0 || N <= 0 || K <= 0 || M > INT_MAX - 127 || N > INT_MAX - 127 ||
        K != w.size(1) || K % 32 || K > 131071 ||
        ((M + 127) / 128) * ((N + 127) / 128) > INT_MAX) return std::nullopt;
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

    c10::DeviceGuard device_guard(device);
    auto sa = a_scale.reshape({-1}).to(at::kFloat).contiguous();
    auto sb = w_scale.reshape({-1}).to(at::kFloat).contiguous();
    at::Tensor b, rs;
    if (has_bias) b = bias->to(at::kFloat).reshape({-1}).contiguous();
    if (has_residual) rs = residual_scale->to(at::kFloat).reshape({-1}).contiguous();
    auto out = at::empty({M, N}, a.options().dtype(output_type(out_code)));
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    const int64_t grid = ((M + 127) / 128) * ((N + 127) / 128);
    const bool use_split = out_code == 0 && !has_residual && K % 64 == 0 &&
        K >= 8192 && grid <= 260 && M * N <= 12000000;

    auto launch = [&](int32_t* partial, int split) {
        return rdna2_int8_gemm_launch(a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), out.data_ptr(),
            sa.data_ptr<float>(), sb.data_ptr<float>(), has_bias ? b.data_ptr<float>() : nullptr,
            has_residual ? residual->data_ptr<float>() : nullptr, has_residual ? rs.data_ptr<float>() : nullptr,
            partial, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            scalar_b, has_bias, has_residual, separate_fma, out_code, split, stream);
    };
    if (use_split) {
        auto scratch = scratch_for(device, stream);
        // Same-stream launches must remain consecutive (partial then reduce); a lookup-only mutex is insufficient.
        std::lock_guard<std::mutex> lock(scratch->mutex);
        auto partial = buffer(scratch->splitk, 2 * M * N, at::kInt, device);
        check_launch(launch(partial.data_ptr<int32_t>(), 2), "INT8 Split-K GEMM");
    } else {
        check_launch(launch(nullptr, 1), "INT8 GEMM");
    }
    return out;
}

std::optional<std::tuple<at::Tensor, at::Tensor>> convrot_quant(
    const at::Tensor& x, int act_mode, bool do_convrot
) {
    if (!x.defined() || !x.is_cuda() || x.dim() != 2 || x.scalar_type() != at::kFloat ||
        !x.is_contiguous() || !aligned(x) || act_mode < 0 || act_mode > 3) return std::nullopt;
    const bool gated = act_mode == 1 || act_mode == 3;
    const int64_t M = x.size(0), W = x.size(1), K = gated ? W / 2 : W;
    if (M <= 0 || M > INT_MAX || K <= 0 || K > 12288 || (gated && W % 2) ||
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
    if (B <= 0 || H <= 0 || B > INT_MAX / H || NQ <= 0 || NK <= 0 ||
        NQ > INT_MAX - 127 || NK > INT_MAX - 63 || (D != 64 && D != 128) ||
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

void release_scratch() {
    std::lock_guard<std::mutex> lock(*registry_mutex);
    registry->clear();
}

std::vector<std::tuple<int, uintptr_t, int64_t, int64_t, int64_t>> scratch_snapshot() {
    std::vector<std::tuple<int, uintptr_t, int64_t, int64_t, int64_t>> result;
    std::lock_guard<std::mutex> registry_lock(*registry_mutex);
    for (const auto& item : *registry) {
        std::lock_guard<std::mutex> scratch_lock(item.second->mutex);
        const auto& s = *item.second;
        result.emplace_back(item.first.device, item.first.stream,
            s.splitk.defined() ? s.splitk.numel() : 0,
            s.q_i8.defined() ? s.q_i8.numel() : 0,
            s.k_i8.defined() ? s.k_i8.numel() : 0);
    }
    return result;
}

#include "rdna2_idol_cpp.inc"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm", &int8_gemm, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("convrot_quant", &convrot_quant, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("attention", &attention, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("idol_attention", &idol_attention, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("release_scratch", &release_scratch);
    m.def("scratch_snapshot", &scratch_snapshot);
}
