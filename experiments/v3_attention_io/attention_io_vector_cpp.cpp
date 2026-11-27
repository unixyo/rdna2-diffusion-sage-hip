// Experimental fused I/O shim, isolated from production extension and libraries.
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include "attention_io.h"

extern "C" {
int rdna2_pack_qkv_launch(const void*,const void*,const void*,void*,void*,void*,
    int,int,int,int,int,int,IoStrides4,IoStrides4,IoStrides4,hipStream_t);
int rdna2_unpack_attention_launch(const void*,void*,int,int,int,int,int,int,hipStream_t);
int rdna2_flash_v3_launch(const void*,const void*,const void*,void*,float*,
    int,int,int,int,int,float,hipStream_t);
int rdna2_sage_v3_launch(const void*,const void*,const void*,int8_t*,int8_t*,float*,float*,float*,void*,
    int,int,int,int,int,float,hipStream_t);
}

namespace {
using TensorOpt=std::optional<at::Tensor>;
using Packed=std::tuple<at::Tensor,at::Tensor,at::Tensor>;
struct Shape { int B,H,S,D,type; };
int typecode(at::ScalarType t) {
    if(t==at::kFloat) return 0;
    if(t==at::kHalf) return 1;
    if(t==at::kBFloat16) return 2;
    return -1;
}
at::ScalarType dtype(int type) {
    return type==0?at::kFloat:(type==1?at::kHalf:at::kBFloat16);
}
bool describe(const at::Tensor& t,int64_t heads,int nhd,Shape& x,IoStrides4& strides) {
    if(!t.defined() || !t.is_cuda() || t.layout()!=at::kStrided ||
        (nhd!=0 && nhd!=1) || t.dim()!=(nhd?3:4) || typecode(t.scalar_type())<0) return false;
    int64_t B=t.size(0),H=nhd?heads:t.size(1),S=t.size(nhd?1:2),D=0;
    if(H<=0 || H>65535 || B<=0 || B>65535/H || S<=0 || S>INT_MAX-63) return false;
    if(!nhd && heads>0 && heads!=H) return false;
    if(nhd) {
        if(t.size(2)%H) return false;
        D=t.size(2)/H;
    } else D=t.size(3);
    if((D!=64 && D!=128) || S>INT_MAX/D-32) return false;
    for(auto stride:t.strides()) if(stride<0) return false;
    x={static_cast<int>(B),static_cast<int>(H),static_cast<int>(S),static_cast<int>(D),typecode(t.scalar_type())};
    if(nhd) strides={t.stride(0),D*t.stride(2),t.stride(1),t.stride(2)};
    else strides={t.stride(0),t.stride(1),t.stride(2),t.stride(3)};
    return true;
}
bool validate(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    int64_t heads,int nhd,Shape& qs,Shape& ks,IoStrides4& qst,IoStrides4& kst,IoStrides4& vst) {
    Shape vs;
    return describe(q,heads,nhd,qs,qst) && describe(k,heads,nhd,ks,kst) && describe(v,heads,nhd,vs,vst) &&
        q.device()==k.device() && q.device()==v.device() && qs.B==ks.B && qs.B==vs.B &&
        qs.H==ks.H && qs.H==vs.H && qs.D==ks.D && qs.D==vs.D &&
        ks.S==vs.S && qs.type==ks.type && qs.type==vs.type;
}
void checked(int rc,const char* operation) { TORCH_CHECK(rc==0,operation," HIP launch failed: ",rc); }
at::Tensor fresh_hnd(const Shape& x,const at::Tensor& like) {
    return at::empty({x.B,x.H,x.S,x.D},like.options().dtype(at::kHalf));
}
at::Tensor fresh_out(const Shape& x,const at::Tensor& like,int nhd) {
    if(nhd) return at::empty({x.B,x.S,x.H*x.D},like.options().dtype(dtype(x.type)));
    return at::empty({x.B,x.H,x.S,x.D},like.options().dtype(dtype(x.type)));
}
struct Key {
    int device; uintptr_t stream;
    bool operator==(const Key& b) const noexcept { return device==b.device && stream==b.stream; }
};
struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
        return std::hash<uintptr_t>{}(k.stream) ^ (std::hash<int>{}(k.device)+0x9e3779b9U);
    }
};
struct Scratch {
    std::mutex mutex;
    at::Tensor pq,pk,pv,raw,qq,kq,qs,ks,km,lse;
};
auto* registry_mutex=new std::mutex;
auto* registry=new std::unordered_map<Key,std::shared_ptr<Scratch>,KeyHash>;
std::shared_ptr<Scratch> get_scratch(at::Device dev,hipStream_t stream) {
    std::lock_guard<std::mutex> lock(*registry_mutex);
    auto& s=(*registry)[{dev.index(),reinterpret_cast<uintptr_t>(stream)}];
    if(!s) s=std::make_shared<Scratch>();
    return s;
}
at::Tensor reserve(at::Tensor& slot,int64_t count,at::ScalarType type,at::Device dev) {
    if(!slot.defined() || slot.numel()<count) slot=at::empty({count},at::TensorOptions().device(dev).dtype(type));
    return slot.narrow(0,0,count);
}
bool aligned16(const at::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr())&15)==0; }
}

std::optional<Packed> pack(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,int64_t heads,int nhd
) {
    Shape qs,ks; IoStrides4 qst,kst,vst;
    if(!validate(q,k,v,heads,nhd,qs,ks,qst,kst,vst)) return std::nullopt;
    c10::DeviceGuard guard(q.device());
    auto stream=c10::hip::getCurrentHIPStream(q.device().index()).stream();
    auto qp=fresh_hnd(qs,q),kp=fresh_hnd(ks,k),vp=fresh_hnd(ks,v);
    checked(rdna2_pack_qkv_launch(q.data_ptr(),k.data_ptr(),v.data_ptr(),qp.data_ptr(),kp.data_ptr(),vp.data_ptr(),
        qs.B,qs.H,qs.S,ks.S,qs.D,qs.type,qst,kst,vst,stream),"QKV pack");
    return std::make_tuple(qp,kp,vp);
}

TensorOpt unpack(const at::Tensor& input,int type,int nhd) {
    Shape shape; IoStrides4 unused;
    if(!describe(input,0,0,shape,unused) || input.scalar_type()!=at::kHalf || !input.is_contiguous() ||
        type<0 || type>2 || (nhd!=0 && nhd!=1)) return std::nullopt;
    c10::DeviceGuard guard(input.device());
    if(type==1 && !nhd) return input;
    shape.type=type;
    auto out=fresh_out(shape,input,nhd);
    auto stream=c10::hip::getCurrentHIPStream(input.device().index()).stream();
    checked(rdna2_unpack_attention_launch(input.data_ptr(),out.data_ptr(),shape.B,shape.H,shape.S,shape.D,
        type,nhd,stream),"Attention unpack");
    return out;
}

TensorOpt attention(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    int64_t heads,int nhd,double scale,bool causal,bool sage
) {
    Shape qs,ks; IoStrides4 qst,kst,vst;
    if(!validate(q,k,v,heads,nhd,qs,ks,qst,kst,vst) ||
        !std::isfinite(scale) || std::abs(scale)>FLT_MAX) return std::nullopt;
    const auto device=q.device();
    c10::DeviceGuard guard(device);
    auto stream=c10::hip::getCurrentHIPStream(device.index()).stream();
    auto scratch=get_scratch(device,stream);
    std::lock_guard<std::mutex> lock(scratch->mutex);
    const int64_t BH=static_cast<int64_t>(qs.B)*qs.H;
    const int64_t qcount=BH*qs.S*qs.D,kcount=BH*ks.S*ks.D;
    at::Tensor qp,kp,vp;
    if(!nhd && qs.type==1 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
        aligned16(q) && aligned16(k) && aligned16(v)) {
        qp=q;kp=k;vp=v;
    } else {
        qp=reserve(scratch->pq,qcount,at::kHalf,device);
        kp=reserve(scratch->pk,kcount,at::kHalf,device);
        vp=reserve(scratch->pv,kcount,at::kHalf,device);
        checked(rdna2_pack_qkv_launch(q.data_ptr(),k.data_ptr(),v.data_ptr(),qp.data_ptr(),kp.data_ptr(),vp.data_ptr(),
            qs.B,qs.H,qs.S,ks.S,qs.D,qs.type,qst,kst,vst,stream),"QKV pack");
    }
    const bool direct_out=!nhd && qs.type==1;
    auto raw=direct_out?fresh_hnd(qs,q):reserve(scratch->raw,qcount,at::kHalf,device);
    if(sage) {
        auto qq=reserve(scratch->qq,qcount,at::kChar,device);
        auto kq=reserve(scratch->kq,kcount,at::kChar,device);
        auto qscale=reserve(scratch->qs,BH*((qs.S+63)/64),at::kFloat,device);
        auto kscale=reserve(scratch->ks,BH*((ks.S+63)/64),at::kFloat,device);
        auto mean=reserve(scratch->km,BH*qs.D,at::kFloat,device);
        checked(rdna2_sage_v3_launch(qp.data_ptr(),kp.data_ptr(),vp.data_ptr(),qq.data_ptr<int8_t>(),kq.data_ptr<int8_t>(),
            qscale.data_ptr<float>(),kscale.data_ptr<float>(),mean.data_ptr<float>(),raw.data_ptr(),
            static_cast<int>(BH),qs.S,ks.S,qs.D,causal,static_cast<float>(scale),stream),"Sage");
    } else {
        auto lse=reserve(scratch->lse,BH*qs.S,at::kFloat,device);
        checked(rdna2_flash_v3_launch(qp.data_ptr(),kp.data_ptr(),vp.data_ptr(),raw.data_ptr(),lse.data_ptr<float>(),
            static_cast<int>(BH),qs.S,ks.S,qs.D,causal,static_cast<float>(scale),stream),"Flash");
    }
    if(direct_out) return raw;
    auto out=fresh_out(qs,q,nhd);
    checked(rdna2_unpack_attention_launch(raw.data_ptr(),out.data_ptr(),qs.B,qs.H,qs.S,qs.D,qs.type,nhd,stream),"Attention unpack");
    return out;
}

void release_scratch() {
    std::lock_guard<std::mutex> lock(*registry_mutex);
    registry->clear();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("pack",&pack,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("unpack",&unpack,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("attention",&attention,pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("release_scratch",&release_scratch);
}
