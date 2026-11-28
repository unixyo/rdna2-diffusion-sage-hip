// Included by rdna2_hip_cpp.cpp after its guarded allocator/stream helpers.
// Idol's dedicated noncausal D64 candidates. General causal/masked attention
// continues through attention(), with an independent stable public contract.
extern "C" {
int rdna2_idol_flash_d64_v3_launch(const void*, const void*, const void*, void*, float*,
    int, int, int, float, hipStream_t);
int rdna2_idol_sage_d64_v3_launch(const void*, const void*, const void*, int8_t*, int8_t*,
    float*, float*, void*, int, int, int, float, hipStream_t);
int rdna2_idol_sage_d64_v3_strided_launch(
    const void*, size_t, size_t, size_t,
    const void*, size_t, size_t, size_t,
    const void*, size_t, size_t, size_t, int,
    int8_t*, int8_t*, float*, float*, void*,
    void*, size_t, size_t, size_t,
    int, int, int, int, int, float, hipStream_t);
int rdna2_idol_flash_d64_v3_strided_launch(
    const void*, size_t, size_t, size_t,
    const void*, size_t, size_t, size_t,
    const void*, size_t, size_t, size_t, int,
    void*, void*,
    void*, size_t, size_t, size_t,
    int, int, int, int, int, float, hipStream_t);
}

OptionalTensor idol_attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale, bool sage
) {
    if (!q.defined() || !q.is_cuda() || q.dim() != 4 ||
        q.scalar_type() != at::kHalf || !q.is_contiguous() || !aligned(q) ||
        !on_device(k, q.device()) || !on_device(v, q.device()) ||
        k.dim() != 4 || v.dim() != 4 ||
        k.scalar_type() != at::kHalf || v.scalar_type() != at::kHalf ||
        !k.is_contiguous() || !v.is_contiguous() || !aligned(k) || !aligned(v) ||
        !std::isfinite(scale) || std::abs(scale) > 0x1p+85)
        return std::nullopt;
    const int64_t B=q.size(0), H=q.size(1), NQ=q.size(2), NK=k.size(2);
    if (B<=0 || H<=0 || B>65535/H || NQ<=0 || NK<=0 ||
        NQ>16777215 || NK>16777215 || q.size(3)!=64 ||
        k.size(0)!=B || v.size(0)!=B || k.size(1)!=H || v.size(1)!=H ||
        k.size(3)!=64 || v.size(3)!=64 || v.size(2)!=NK)
        return std::nullopt;
    const int64_t BH=B*H;
    const auto device=q.device();
    c10::DeviceGuard device_guard(device);
    auto stream=c10::hip::getCurrentHIPStream(device.index()).stream();
    auto out=at::empty_like(q);
    if (sage) {
        auto scratch=scratch_for(device,stream);
        std::lock_guard<std::mutex> lock(scratch->mutex);
        auto qq=buffer(scratch->q_i8,BH*NQ*64,at::kChar,device);
        auto kq=buffer(scratch->k_i8,BH*NK*64,at::kChar,device);
        auto qs=buffer(scratch->q_scale,BH*((NQ+63)/64),at::kFloat,device);
        auto ks=buffer(scratch->k_scale,BH*((NK+63)/64),at::kFloat,device);
        check_launch(rdna2_idol_sage_d64_v3_launch(
            q.data_ptr(),k.data_ptr(),v.data_ptr(),qq.data_ptr<int8_t>(),kq.data_ptr<int8_t>(),
            qs.data_ptr<float>(),ks.data_ptr<float>(),out.data_ptr(),
            static_cast<int>(BH),static_cast<int>(NQ),static_cast<int>(NK),
            static_cast<float>(scale),stream),"Idol Sage v3");
    } else {
        check_launch(rdna2_idol_flash_d64_v3_launch(
            q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),nullptr,
            static_cast<int>(BH),static_cast<int>(NQ),static_cast<int>(NK),
            static_cast<float>(scale),stream),"Idol Flash v3");
    }
    return out;
}

// Zero-copy strided [B, H, N, 64] view entry point for Idol:
// Accepts q, k, v views from layers.py (e.g. qkv.unbind(2).permute(0,2,1,3)) without .contiguous(),
// writes contiguous [B, NQ, H, 64] output, and returns out_bshd.permute(0, 2, 1, 3) so
// layers.py's out.permute(0, 2, 1, 3).reshape(B, L, C) becomes a 0-copy view!
OptionalTensor idol_attention_strided(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale, bool sage, bool bshd_output
) {
    if (!q.defined() || !q.is_cuda() || !on_device(k, q.device()) || !on_device(v, q.device()) ||
        !std::isfinite(scale) || std::abs(scale) > 0x1p+85)
        return std::nullopt;
    const int dt_code = scalar_type_code(q.scalar_type());
    if (dt_code < 0 || k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type())
        return std::nullopt;
    if (!valid_strided_4d(q, dt_code) || !valid_strided_4d(k, dt_code) || !valid_strided_4d(v, dt_code))
        return std::nullopt;
    const int64_t B=q.size(0), H=q.size(1), NQ=q.size(2), NK=k.size(2);
    if (B<=0 || H<=0 || B>65535/H || NQ<=0 || NK<=0 ||
        NQ>16777215 || NK>16777215 || q.size(3)!=64 ||
        k.size(0)!=B || v.size(0)!=B || k.size(1)!=H || v.size(1)!=H ||
        k.size(3)!=64 || v.size(3)!=64 || v.size(2)!=NK)
        return std::nullopt;
    const bool kv_already_hnd_f16 = (dt_code == 1 && k.is_contiguous() && v.is_contiguous());
    if (!sage && !kv_already_hnd_f16 && B > 32767)
        return std::nullopt;

    const int64_t BH=B*H;
    const auto device=q.device();
    c10::DeviceGuard device_guard(device);
    auto stream=c10::hip::getCurrentHIPStream(device.index()).stream();

    at::Tensor out_storage = bshd_output
        ? at::empty({B, NQ, H, 64}, q.options())
        : at::empty({B, H, NQ, 64}, q.options());
    at::Tensor out_view = bshd_output ? out_storage.permute({0, 2, 1, 3}) : out_storage;

    auto scratch=scratch_for(device,stream);
    std::lock_guard<std::mutex> lock(scratch->mutex);

    if (sage) {
        const bool v_is_hnd_f16 = (dt_code == 1 && v.is_contiguous());
        auto qq=buffer(scratch->q_i8,BH*NQ*64,at::kChar,device);
        auto kq=buffer(scratch->k_i8,BH*NK*64,at::kChar,device);
        auto qs=buffer(scratch->q_scale,BH*((NQ+63)/64),at::kFloat,device);
        auto ks=buffer(scratch->k_scale,BH*((NK+63)/64),at::kFloat,device);
        at::Tensor vf;
        if (!v_is_hnd_f16) vf = buffer(scratch->v_f16, BH*NK*64, at::kHalf, device);
        check_launch(rdna2_idol_sage_d64_v3_strided_launch(
            q.data_ptr(), eff_stride(q, 0), eff_stride(q, 1), eff_stride(q, 2),
            k.data_ptr(), eff_stride(k, 0), eff_stride(k, 1), eff_stride(k, 2),
            v.data_ptr(), eff_stride(v, 0), eff_stride(v, 1), eff_stride(v, 2),
            v_is_hnd_f16 ? 1 : 0,
            qq.data_ptr<int8_t>(), kq.data_ptr<int8_t>(), qs.data_ptr<float>(), ks.data_ptr<float>(),
            v_is_hnd_f16 ? nullptr : vf.data_ptr(),
            out_view.data_ptr(), eff_stride(out_view, 0), eff_stride(out_view, 1), eff_stride(out_view, 2),
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
            dt_code, static_cast<float>(scale), stream), "Idol Sage v3 strided");
    } else {
        const bool kv_is_hnd_f16 = (dt_code == 1 && k.is_contiguous() && v.is_contiguous());
        at::Tensor kf, vf;
        if (!kv_is_hnd_f16) {
            kf = buffer(scratch->k_f16, BH*NK*64, at::kHalf, device);
            vf = buffer(scratch->v_f16, BH*NK*64, at::kHalf, device);
        }
        check_launch(rdna2_idol_flash_d64_v3_strided_launch(
            q.data_ptr(), eff_stride(q, 0), eff_stride(q, 1), eff_stride(q, 2),
            k.data_ptr(), eff_stride(k, 0), eff_stride(k, 1), eff_stride(k, 2),
            v.data_ptr(), eff_stride(v, 0), eff_stride(v, 1), eff_stride(v, 2),
            kv_is_hnd_f16 ? 1 : 0,
            kv_is_hnd_f16 ? nullptr : kf.data_ptr(),
            kv_is_hnd_f16 ? nullptr : vf.data_ptr(),
            out_view.data_ptr(), eff_stride(out_view, 0), eff_stride(out_view, 1), eff_stride(out_view, 2),
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
            dt_code, static_cast<float>(scale), stream), "Idol Flash v3 strided");
    }
    return out_view;
}
