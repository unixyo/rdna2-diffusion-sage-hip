// Included by rdna2_hip_cpp.cpp after its guarded allocator/stream helpers.
// Idol's dedicated noncausal D64 candidates. General causal/masked attention
// continues through attention(), with an independent stable public contract.
extern "C" {
int rdna2_idol_flash_d64_v3_launch(const void*, const void*, const void*, void*, float*,
    int, int, int, float, hipStream_t);
int rdna2_idol_sage_d64_v3_launch(const void*, const void*, const void*, int8_t*, int8_t*,
    float*, float*, void*, int, int, int, float, hipStream_t);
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
        !std::isfinite(scale) || std::abs(scale) > static_cast<double>(FLT_MAX))
        return std::nullopt;
    const int64_t B=q.size(0), H=q.size(1), NQ=q.size(2), NK=k.size(2);
    if (B<=0 || H<=0 || B>INT_MAX/H || NQ<=0 || NK<=0 ||
        NQ>INT_MAX-127 || NK>INT_MAX-127 || q.size(3)!=64 ||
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
