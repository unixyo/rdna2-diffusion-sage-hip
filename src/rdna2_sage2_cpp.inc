// Opt-in Sage2-style INT8 PV wrapper. Existing P2 entry points stay unchanged.
extern "C" int rdna2_sage2_v4_strided_launch(
    const void*, size_t, size_t, size_t, const void*, const void*,
    int8_t*, int8_t*, float*, float*, float*,
    int32_t*, float*, int32_t*, float*,
    void*, size_t, size_t, size_t,
    int, int, int, int, int, int, int, int, float, hipStream_t);

OptionalTensor attention_sage2_v4(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const OptionalTensor& prefix_k, const OptionalTensor& prefix_v,
    double scale, bool causal, bool center_k, bool bshd_output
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

    auto qq = buffer(scratch->q_i8, BH * NQ * D, at::kChar, device);
    auto kq = buffer(scratch->k_i8, BH * NK * D, at::kChar, device);
    auto qs = buffer(scratch->q_scale, BH * ((NQ + 63) / 64), at::kFloat, device);
    auto ks = buffer(scratch->k_scale, BH * ((NK + 63) / 64), at::kFloat, device);
    auto km = buffer(scratch->k_mean, BH * D, at::kFloat, device);
    const int64_t nv = BH * ((NK + 63) / 64) * D;
    auto vp = buffer(scratch->v_pack, nv * 16, at::kInt, device);
    auto vs = buffer(scratch->v_scale, nv, at::kFloat, device);
    auto vsm = buffer(scratch->v_sum, nv, at::kInt, device);
    auto vm = buffer(scratch->v_mean, BH * D, at::kFloat, device);
    check_launch(rdna2_sage2_v4_strided_launch(
        q.data_ptr(), eff_stride(q, 0), eff_stride(q, 1), eff_stride(q, 2),
        k_hnd_ptr, v_hnd_ptr,
        qq.data_ptr<int8_t>(), kq.data_ptr<int8_t>(), qs.data_ptr<float>(), ks.data_ptr<float>(), km.data_ptr<float>(),
        vp.data_ptr<int32_t>(), vs.data_ptr<float>(), vsm.data_ptr<int32_t>(), vm.data_ptr<float>(),
        out_view.data_ptr(), eff_stride(out_view, 0), eff_stride(out_view, 1), eff_stride(out_view, 2),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(NQ), static_cast<int>(NK),
        static_cast<int>(D), dt_code, causal, center_k, static_cast<float>(scale), stream), "Sage2 v4 strided");
    return out_view;
}
