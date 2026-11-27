"""Accepted attention-scale domain, raw launch rejection, and extreme regressions."""
from __future__ import annotations
import argparse,ctypes,json,math,struct,traceback
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
MAX_ABS_SCALE=float(2**85)
NEXT_FP32_SCALE=math.ldexp(1.0+2.0**-23,85)
FP32_MAX=struct.unpack("!f",bytes.fromhex("7f7fffff"))[0]

def cpu_scale_proof():
    h=65536.0;d=128;log2e=math.log2(math.e)
    derived=FP32_MAX/(8*d*h*h*log2e)
    assert MAX_ABS_SCALE<=derived<2*MAX_ABS_SCALE
    sage_max=2*d*h*h*MAX_ABS_SCALE*log2e
    assert sage_max<FP32_MAX/4 and 2*sage_max<FP32_MAX/2
    qk=64*(2.0**-10)**2
    reference_logit=ctypes.c_float(qk*FP32_MAX).value
    old_base2_scale=ctypes.c_float(FP32_MAX*log2e).value
    assert math.isfinite(reference_logit) and math.isinf(old_base2_scale)
    old_sentinel_score=-64*(65504.0**2)*MAX_ABS_SCALE*log2e
    assert math.isfinite(old_sentinel_score) and old_sentinel_score<-1e30
    return {"max_abs_scale":MAX_ABS_SCALE,"derived_ceiling":derived,
            "next_fp32_rejected":NEXT_FP32_SCALE,"base2_sage_logit_envelope":sage_max,
            "small_qk_old_overflow":{"d":64,"q":2.0**-10,"k":2.0**-10,
                "scale":FP32_MAX,"fp32_reference_logit":reference_logit,
                "old_base2_scale_overflow":True,"exact_softmax_for_two_equal_keys":[.5,.5]},
            "old_idol_sentinel_score":old_sentinel_score}

def raw_call(lib,kind,mode,q,k,v,scale):
    import torch
    P=ctypes.c_void_p;I=ctypes.c_int;F=ctypes.c_float
    b,h,nq,d=q.shape;nk=k.shape[2];bh=b*h
    out=torch.empty_like(q)
    if kind=="general":
        name="rdna2_sage_v3_launch" if mode=="sage" else "rdna2_flash_v3_launch"
    else:
        name="rdna2_idol_sage_d64_v3_launch" if mode=="sage" else "rdna2_idol_flash_d64_v3_launch"
    fun=getattr(lib,name)
    fun.argtypes=[P]*(9 if kind=="general" and mode=="sage" else 8 if mode=="sage" else 5)+[I]*(5 if kind=="general" else 3)+[F,P]
    fun.restype=I
    args=[q.data_ptr(),k.data_ptr(),v.data_ptr()]
    if mode=="sage":
        qq=torch.empty_like(q,dtype=torch.int8);kq=torch.empty_like(k,dtype=torch.int8)
        qs=torch.empty((bh,(nq+63)//64),device=q.device)
        ks=torch.empty((bh,(nk+63)//64),device=q.device)
        mean=torch.empty((bh,d),device=q.device)
        args += [x.data_ptr() for x in (qq,kq,qs,ks)]
        if kind=="general":args += [mean.data_ptr()]
        args += [out.data_ptr()]
    else:args += [out.data_ptr(),0]
    args += [bh,nq,nk]
    if kind=="general":args += [d,0]
    args += [scale,int(torch.cuda.current_stream().cuda_stream)]
    return fun(*args),out

def run_gpu(rows):
    from upstream_readonly import ensure_upstream_readonly
    ensure_upstream_readonly()
    import sys,torch
    sys.path.insert(0,str(REPO/"src"))
    import rdna2_hip_ops as hops
    libs={"general":ctypes.CDLL(str(REPO/"src/librdna2_attention_v3.so")),
          "idol":ctypes.CDLL(str(REPO/"src/librdna2_idol_attention_v3.so"))}
    for kind,d in (("general",64),("general",128),("idol",64)):
        q=torch.full((1,2,1,d),65504.0,device="cuda",dtype=torch.float16)
        k=torch.full((1,2,2,d),-65504.0,device="cuda",dtype=torch.float16)
        v=torch.zeros_like(k);v[:,:,1]=1
        expected=torch.full_like(q,.5)
        tinyq=torch.full_like(q,2.0**-10);tinyk=torch.full_like(k,2.0**-10)
        for mode in ("flash","sage"):
            fn=getattr(hops,("hip_idol_" if kind=="idol" else "hip_")+mode+"_attention")
            for scale in (MAX_ABS_SCALE,-MAX_ABS_SCALE):
                y=fn(q,k,v,scale)
                rc,raw=raw_call(libs[kind],kind,mode,q,k,v,scale)
                ok=y is not None and rc==0 and torch.equal(y,expected) and torch.equal(raw,expected)
                row={"kind":kind,"mode":mode,"d":d,"scale":scale,"raw_rc":rc,
                     "extreme_constant_logit_uniform":bool(ok)}
                rows.append(row)
                assert ok,row
            for scale in (NEXT_FP32_SCALE,-NEXT_FP32_SCALE,FP32_MAX,-FP32_MAX):
                y=fn(tinyq,tinyk,v,scale)
                rc,_=raw_call(libs[kind],kind,mode,tinyq,tinyk,v,scale)
                row={"kind":kind,"mode":mode,"d":d,"scale":scale,
                     "cpp_rejected":y is None,"raw_rc":rc}
                rows.append(row)
                assert y is None and rc==-1,row
    return rows

def main(cpu_only=False,out=None):
    result={"pass":False,"cpu":cpu_scale_proof(),"rows":[]}
    try:
        if not cpu_only:run_gpu(result["rows"])
        result["pass"]=True
    except Exception:
        result["failure"]=traceback.format_exc()
        raise
    finally:
        path=Path(out) if out else REPO/"results/v3_attention_scale_guards.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+"\n")
    print("PASS: attention scale-domain "+("CPU proof" if cpu_only else "CPU/raw/C++ guards"),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cpu-only",action="store_true");p.add_argument("--out")
    a=p.parse_args();main(a.cpu_only,a.out)
