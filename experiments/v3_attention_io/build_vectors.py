#!/usr/bin/env python3
"""Generate vector4/vector8 fused I/O candidates; preserve scalar and production libraries."""
from __future__ import annotations
import hashlib,json,os,re,subprocess,sys,sysconfig,time
from pathlib import Path
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["HIP_VISIBLE_DEVICES"]="-1"
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
SOURCE=r"""#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <type_traits>
#include "attention_io.h"
namespace io_vec@VEC@ {
constexpr int VEC=@VEC@;
struct Packed { uint32_t pair[VEC/2]; };
template<int TYPE>
__device__ __forceinline__ uint16_t scalar_half(const void* input,int64_t i) {
    if constexpr(TYPE==1) return static_cast<const uint16_t*>(input)[i];
    if constexpr(TYPE==0) return __half_as_ushort(__float2half(static_cast<const float*>(input)[i]));
    if constexpr(TYPE==2) return __half_as_ushort(__float2half(
        __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(input)[i])));
}
__device__ __forceinline__ Packed load_u16(const uint16_t* input) {
    Packed p;
    if constexpr(VEC==4) {
        const uint2 x=*reinterpret_cast<const uint2*>(input);
        p.pair[0]=x.x;p.pair[1]=x.y;
    } else {
        const uint4 x=*reinterpret_cast<const uint4*>(input);
        p.pair[0]=x.x;p.pair[1]=x.y;p.pair[2]=x.z;p.pair[3]=x.w;
    }
    return p;
}
__device__ __forceinline__ void store_u16(uint16_t* output,const Packed& p) {
    if constexpr(VEC==4) {
        *reinterpret_cast<uint2*>(output)=make_uint2(p.pair[0],p.pair[1]);
    } else {
        *reinterpret_cast<uint4*>(output)=make_uint4(p.pair[0],p.pair[1],p.pair[2],p.pair[3]);
    }
}
template<int TYPE>
__device__ __forceinline__ Packed load_half(const void* input,int64_t i,int64_t stride) {
    Packed p;
    if constexpr(TYPE==0) {
        const float* ptr=static_cast<const float*>(input)+i;
        if(stride==1 && (reinterpret_cast<uintptr_t>(ptr)&15)==0) {
            #pragma unroll
            for(int g=0;g<VEC/4;g++) {
                const float4 x=*reinterpret_cast<const float4*>(ptr+g*4);
                p.pair[g*2]=static_cast<uint32_t>(__half_as_ushort(__float2half(x.x))) |
                    (static_cast<uint32_t>(__half_as_ushort(__float2half(x.y)))<<16);
                p.pair[g*2+1]=static_cast<uint32_t>(__half_as_ushort(__float2half(x.z))) |
                    (static_cast<uint32_t>(__half_as_ushort(__float2half(x.w)))<<16);
            }
            return p;
        }
    } else {
        const uint16_t* ptr=static_cast<const uint16_t*>(input)+i;
        if(stride==1 && (reinterpret_cast<uintptr_t>(ptr)&(VEC*2-1))==0) {
            p=load_u16(ptr);
            if constexpr(TYPE==2) {
                #pragma unroll
                for(int g=0;g<VEC/2;g++) {
                    const uint16_t lo=static_cast<uint16_t>(p.pair[g]);
                    const uint16_t hi=static_cast<uint16_t>(p.pair[g]>>16);
                    const uint16_t a=__half_as_ushort(__float2half(__bfloat162float(__ushort_as_bfloat16(lo))));
                    const uint16_t b=__half_as_ushort(__float2half(__bfloat162float(__ushort_as_bfloat16(hi))));
                    p.pair[g]=static_cast<uint32_t>(a)|(static_cast<uint32_t>(b)<<16);
                }
            }
            return p;
        }
    }
    #pragma unroll
    for(int g=0;g<VEC/2;g++) {
        const uint16_t a=scalar_half<TYPE>(input,i+(g*2)*stride);
        const uint16_t b=scalar_half<TYPE>(input,i+(g*2+1)*stride);
        p.pair[g]=static_cast<uint32_t>(a)|(static_cast<uint32_t>(b)<<16);
    }
    return p;
}
template<int TYPE,int D>
__launch_bounds__(256)
__global__ void pack_vector(
    const void* q,const void* k,const void* v,uint16_t* qo,uint16_t* ko,uint16_t* vo,
    int H,int NQ,int NK,int qtiles,int ktiles,IoStrides4 qs,IoStrides4 ks,IoStrides4 vs
) {
    // Concatenated tile ranges avoid launching padded Q tiles when Sq is much smaller than Sk.
    const int tile=blockIdx.x;
    const int which=tile<qtiles?0:(tile<qtiles+ktiles?1:2);
    const int local_tile=tile-(which==0?0:(which==1?qtiles:qtiles+ktiles));
    const int S=which==0?NQ:NK;
    const int i=(local_tile*256+threadIdx.x)*VEC;
    if(i>=S*D) return;
    const int bh=blockIdx.y;
    const int b=bh/H,h=bh%H;
    const int s=i/D,d=i%D;
    const void* input=which==0?q:(which==1?k:v);
    uint16_t* output=which==0?qo:(which==1?ko:vo);
    const IoStrides4 st=which==0?qs:(which==1?ks:vs);
    const int64_t offset=static_cast<int64_t>(b)*st.b+static_cast<int64_t>(h)*st.h+
        static_cast<int64_t>(s)*st.s+static_cast<int64_t>(d)*st.d;
    const Packed p=load_half<TYPE>(input,offset,st.d);
    store_u16(output+static_cast<int64_t>(bh)*S*D+i,p);
}
template<int TYPE,bool NHD,int D>
__launch_bounds__(256)
__global__ void unpack_vector(const uint16_t* input,void* output,int H,int S) {
    const int i=(blockIdx.x*256+threadIdx.x)*VEC;
    if(i>=S*D) return;
    const int bh=blockIdx.y;
    const int64_t source=static_cast<int64_t>(bh)*S*D+i;
    int64_t dest=source;
    if constexpr(NHD) {
        const int b=bh/H,h=bh%H,s=i/D,d=i%D;
        dest=((static_cast<int64_t>(b)*S+s)*H+h)*D+d;
    }
    const Packed p=load_u16(input+source);
    if constexpr(TYPE==1) store_u16(static_cast<uint16_t*>(output)+dest,p);
    else {
        float values[VEC];
        #pragma unroll
        for(int g=0;g<VEC/2;g++) {
            values[g*2]=__half2float(__ushort_as_half(static_cast<uint16_t>(p.pair[g])));
            values[g*2+1]=__half2float(__ushort_as_half(static_cast<uint16_t>(p.pair[g]>>16)));
        }
        if constexpr(TYPE==0) {
            #pragma unroll
            for(int g=0;g<VEC/4;g++) {
                *reinterpret_cast<float4*>(static_cast<float*>(output)+dest+g*4)=
                    make_float4(values[g*4],values[g*4+1],values[g*4+2],values[g*4+3]);
            }
        } else {
            Packed result;
            #pragma unroll
            for(int g=0;g<VEC/2;g++) {
                const uint16_t lo=__bfloat16_as_ushort(__float2bfloat16(values[g*2]));
                const uint16_t hi=__bfloat16_as_ushort(__float2bfloat16(values[g*2+1]));
                result.pair[g]=static_cast<uint32_t>(lo)|(static_cast<uint32_t>(hi)<<16);
            }
            store_u16(static_cast<uint16_t*>(output)+dest,result);
        }
    }
}
extern "C" int rdna2_pack_qkv_vec@VEC@_launch(
    const void* q,const void* k,const void* v,void* qo,void* ko,void* vo,
    int B,int H,int NQ,int NK,int D,int type,IoStrides4 qs,IoStrides4 ks,IoStrides4 vs,hipStream_t stream
) {
    if(!q||!k||!v||!qo||!ko||!vo||B<=0||H<=0||NQ<=0||NK<=0||
        (D!=64&&D!=128)||type<0||type>2||NQ>2147483647/D||NK>2147483647/D)return -1;
    const int qt=(NQ*D+256*VEC-1)/(256*VEC),kt=(NK*D+256*VEC-1)/(256*VEC);
    const dim3 grid(qt+2*kt,B*H);
    auto launch=[&](auto dt,auto dim) {
        hipLaunchKernelGGL((pack_vector<decltype(dt)::value,decltype(dim)::value>),
            grid,dim3(256),0,stream,q,k,v,static_cast<uint16_t*>(qo),static_cast<uint16_t*>(ko),
            static_cast<uint16_t*>(vo),H,NQ,NK,qt,kt,qs,ks,vs);
    };
    auto dispatch=[&](auto dt) {
        if(D==64)launch(dt,std::integral_constant<int,64>{});
        else launch(dt,std::integral_constant<int,128>{});
    };
    if(type==0)dispatch(std::integral_constant<int,0>{});
    else if(type==1)dispatch(std::integral_constant<int,1>{});
    else dispatch(std::integral_constant<int,2>{});
    return static_cast<int>(hipGetLastError());
}
extern "C" int rdna2_unpack_attention_vec@VEC@_launch(
    const void* input,void* output,int B,int H,int S,int D,int type,int nhd,hipStream_t stream
) {
    if(!input||!output||B<=0||H<=0||S<=0||(D!=64&&D!=128)||type<0||type>2||nhd<0||nhd>1||
        S>2147483647/D)return -1;
    const dim3 grid((S*D+256*VEC-1)/(256*VEC),B*H);
    auto launch=[&](auto dt,auto layout,auto dim) {
        hipLaunchKernelGGL((unpack_vector<decltype(dt)::value,decltype(layout)::value,decltype(dim)::value>),
            grid,dim3(256),0,stream,static_cast<const uint16_t*>(input),output,H,S);
    };
    auto dimension=[&](auto dt,auto layout) {
        if(D==64)launch(dt,layout,std::integral_constant<int,64>{});
        else launch(dt,layout,std::integral_constant<int,128>{});
    };
    auto dispatch=[&](auto dt) {
        if(nhd)dimension(dt,std::true_type{});
        else dimension(dt,std::false_type{});
    };
    if(type==0)dispatch(std::integral_constant<int,0>{});
    else if(type==1)dispatch(std::integral_constant<int,1>{});
    else dispatch(std::integral_constant<int,2>{});
    return static_cast<int>(hipGetLastError());
}
} // namespace io_vec
"""
def main():
    os.nice(10)
    cores=os.sched_getaffinity(0).intersection({12,13,14,15})
    if cores:os.sched_setaffinity(0,cores)
    cpp=HERE/"attention_io_vector_cpp.cpp"
    text=(HERE/"attention_io_cpp.cpp").read_text().replace(
        "if(D!=64 && D!=128) return false;","if((D!=64 && D!=128) || S>INT_MAX/D-32) return false;")
    cpp.write_text(text)
    torch_root=Path(torch.__file__).resolve().parent
    for vec in (4,8):
        name=f"vec{vec}"
        hip=HERE/f"attention_io_{name}.hip"
        hip.write_text(SOURCE.replace("@VEC@",str(vec)))
        library=HERE/f"libattention_io_{name}.so"
        meta={"variant":name,"torch":str(torch.__version__),"hip":torch.version.hip,
            "production_attention_sha256":sha(ROOT/"src/librdna2_attention_v3.so"),
            "source_sha256":{p.name:sha(p) for p in (HERE/"attention_io.h",hip,cpp)},"gpu_execution":False}
        cmd=["hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC","-Rpass-analysis=kernel-resource-usage",
             str(hip),"-o",str(library)]
        start=time.perf_counter()
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
        (HERE/f"hip_{name}.stdout.log").write_bytes(proc.stdout)
        (HERE/f"hip_{name}.stderr.log").write_bytes(proc.stderr)
        diag=(proc.stdout+proc.stderr).decode(errors="replace")
        gate={"command":cmd,"returncode":proc.returncode,"wall_s":time.perf_counter()-start,
            "kernels":diag.count("Function Name:"),"vgpr_spills":len(re.findall(r"VGPRs Spill: [1-9]",diag)),
            "sgpr_spills":len(re.findall(r"SGPRs Spill: [1-9]",diag)),
            "scratch":len(re.findall(re.escape("ScratchSize [bytes/lane]: ")+"[1-9]",diag)),
            "warnings":len(re.findall("warning:",diag,flags=re.I))}
        gate["pass"]=not any(gate[k] for k in ("returncode","vgpr_spills","sgpr_spills","scratch","warnings")) and gate["kernels"]>0
        meta["hip_build"]=gate
        (HERE/f"build_results_{name}.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(json.dumps({"variant":name,**gate}),flush=True)
        if not gate["pass"]:continue
        extension=HERE/(f"attention_io_{name}_cpp"+sysconfig.get_config_var("EXT_SUFFIX"))
        cmd=[os.environ.get("CXX","g++"),"-O3","-shared","-fPIC","-fvisibility=hidden","-std=c++17",
            "-D__HIP_PLATFORM_AMD__","-DUSE_ROCM",f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-DTORCH_EXTENSION_NAME=attention_io_{name}_cpp",
            f"-Drdna2_pack_qkv_launch=rdna2_pack_qkv_{name}_launch",
            f"-Drdna2_unpack_attention_launch=rdna2_unpack_attention_{name}_launch",
            "-Wall","-Wextra","-Werror","-Wno-unused-parameter"]
        for path in (sysconfig.get_path("include"),torch_root/"include",torch_root/"include/torch/csrc/api/include"):
            cmd.extend(["-isystem",str(path)])
        if Path("/opt/rocm/include").is_dir():cmd.extend(["-isystem","/opt/rocm/include"])
        cmd.extend([str(cpp),"-L"+str(HERE),f"-lattention_io_{name}","-L"+str(ROOT/"src"),"-lrdna2_attention_v3",
            "-L"+str(torch_root/"lib"),"-ltorch","-ltorch_python","-lc10","-lc10_hip",
            "-Wl,-rpath,$ORIGIN","-Wl,-rpath,$ORIGIN/../../src","-Wl,-rpath,"+str(torch_root/"lib"),"-o",str(extension)])
        start=time.perf_counter()
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
        (HERE/f"cpp_{name}.stdout.log").write_bytes(proc.stdout)
        (HERE/f"cpp_{name}.stderr.log").write_bytes(proc.stderr)
        cgate={"command":cmd,"returncode":proc.returncode,"stderr_bytes":len(proc.stderr),"wall_s":time.perf_counter()-start}
        cgate["pass"]=proc.returncode==0 and not proc.stderr
        meta["cpp_build"]=cgate;meta["pass"]=gate["pass"] and cgate["pass"]
        if cgate["pass"]:
            meta["extension"]=extension.name;meta["extension_sha256"]=sha(extension)
            meta["io_library"]=library.name;meta["io_library_sha256"]=sha(library)
        (HERE/f"build_results_{name}.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(json.dumps({"variant":name,**cgate}),flush=True)
if __name__=="__main__":main()
