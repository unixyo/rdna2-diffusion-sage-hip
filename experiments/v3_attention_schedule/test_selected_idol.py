#!/usr/bin/env python3
"""Root's serial GPU queue: selected Idol D64 raw ABI and optional C++ guards."""
from __future__ import annotations
import argparse,ctypes,hashlib,json,traceback
from pathlib import Path
from bench_candidates import Candidate,torch,HERE,REPO,P,I,F

class IdolCandidate(Candidate):
    def __init__(self):
        self.name="selected_idol_v3";self.path=REPO/"src/librdna2_idol_attention_v3.so";self.kind="v2"
        self.lib=ctypes.CDLL(str(self.path))
        self.flash=self.lib.rdna2_idol_flash_d64_v3_launch
        self.sage=self.lib.rdna2_idol_sage_d64_v3_launch
        self.flash.argtypes=[P]*5+[I]*3+[F,P]
        self.sage.argtypes=[P]*8+[I]*3+[F,P]
        self.flash.restype=self.sage.restype=I
    def call(self,q,k,v,mode,scale=None):
        b,h,nq,d=q.shape;nk=k.shape[2];bh=b*h
        scale=d**-.5 if scale is None else scale
        out=torch.empty_like(q)
        stream=int(torch.cuda.current_stream().cuda_stream)
        if mode=="flash":
            rc=self.flash(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),0,bh,nq,nk,scale,stream)
        else:
            qq=torch.empty_like(q,dtype=torch.int8);kq=torch.empty_like(k,dtype=torch.int8)
            qs=torch.empty((bh,(nq+63)//64),device=q.device);ks=torch.empty((bh,(nk+63)//64),device=q.device)
            rc=self.sage(*[x.data_ptr() for x in (q,k,v,qq,kq,qs,ks,out)],bh,nq,nk,scale,stream)
        if rc:raise RuntimeError(f"{mode} rc={rc}")
        return out

def ref(q,k,v,scale):
    return ((q.float()@k.float().transpose(-1,-2))*scale).softmax(-1)@v.float()

def metrics(y,r):
    return {"finite":bool(torch.isfinite(y).all()),
            "nrmse":float(((y.float()-r).square().mean().sqrt()/(r.square().mean().sqrt()+1e-12)).item())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cpp",action="store_true")
    ap.add_argument("--out",default="results/v3_idol_selected_guards.json");a=ap.parse_args()
    torch.manual_seed(20261127);torch.set_num_threads(2)
    candidate=IdolCandidate()
    control={mode:Candidate(name,HERE/("lib"+name+".so"),"v2") for mode,name in
             (("flash","d64_v2_bn128"),("sage","d64_v2_unroll2"))}
    result={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"pass":False,
            "library_sha256":hashlib.sha256(candidate.path.read_bytes()).hexdigest(),"rows":[]}
    try:
        for nq,nk in ((1,1),(31,67),(65,33),(129,65),(33,129),(129,33),(257,259)):
            q=torch.randn(1,2,nq,64,device="cuda",dtype=torch.float16)
            k=torch.randn(1,2,nk,64,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
            r=ref(q,k,v,.125)
            for mode in ("flash","sage"):
                y=candidate.call(q,k,v,mode);m=metrics(y,r)
                base=control[mode].prepare(q,k,v,mode)()
                row={"mode":mode,"shape":[1,2,nq,nk,64],**m,
                     "vs_selected_experiment_bitwise":bool(torch.equal(y,base))}
                assert m["finite"] and m["nrmse"]<=(.001 if mode=="flash" else .02),row
                assert row["vs_selected_experiment_bitwise"],row
                if nq==129 and nk==65:
                    for _ in range(16):assert torch.equal(y,candidate.call(q,k,v,mode))
                    row["repeat_equal_16"]=True
                result["rows"].append(row)
        q=torch.randn(1,2,129,64,device="cuda",dtype=torch.float16)
        k=torch.randn(1,2,67,64,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
        for mode in ("flash","sage"):
            for scale in (0.0,-.125):
                y=candidate.call(q,k,v,mode,scale);m=metrics(y,ref(q,k,v,scale))
                assert m["finite"] and m["nrmse"]<=(.001 if mode=="flash" else .02),(mode,scale,m)
                result["rows"].append({"mode":mode,"scale":scale,**m})
            qn=q.clone();qn[0,0,2,5]=float("nan")
            y=candidate.call(qn,k,v,mode)
            assert torch.isnan(y[0,0,2]).all() and torch.isfinite(y[0,1]).all()
            healthy=torch.cat((y[0,0,:2],y[0,0,3:]),0)
            assert torch.isfinite(healthy).all(),("bad Q poisoned healthy queries",mode)
            kn=k.clone();kn[0,0,60,7]=float("nan")
            y=candidate.call(q,kn,v,mode)
            assert torch.isnan(y[0,0]).all() and torch.isfinite(y[0,1]).all()
            vn=v.clone();vn[0,0,3,9]=float("nan")
            y=candidate.call(q,k,vn,mode)
            assert torch.isnan(y[0,0,:,9]).all() and torch.isfinite(y[0,1]).all()
            result["rows"].append({"mode":mode,"nan_guards":"Q row, K head, V channel; healthy head/queries preserved"})
        stream=int(torch.cuda.current_stream().cuda_stream);o=torch.empty_like(q)
        args=[q.data_ptr(),k.data_ptr(),v.data_ptr(),o.data_ptr(),0,2,129,67,.125,stream]
        for index,bad in ((0,q.data_ptr()+2),(5,0),(6,2147483647),(7,2147483647),(8,float("nan"))):
            altered=args.copy();altered[index]=bad
            assert candidate.flash(*altered)==-1,(index,bad)
        result["rows"].append({"raw_launch_rejections":"alignment/empty/overflow/nonfinite scale"})
        if a.cpp:
            import sys
            sys.path.insert(0,str(REPO/"src"))
            import rdna2_hip_ops as hops
            for mode,fn in (("flash",hops.hip_idol_flash_attention),("sage",hops.hip_idol_sage_attention)):
                y=fn(q,k,v)
                assert y is not None and torch.equal(y,candidate.call(q,k,v,mode))
                assert fn(q.float(),k.float(),v.float()) is None
                assert fn(q.cpu(),k.cpu(),v.cpu()) is None
                assert fn(q.transpose(1,2),k,v) is None
                assert fn(q,k[:,:,:0],v[:,:,:0]) is None
                assert fn(q,k,v,float("inf")) is None
                q128=torch.empty(1,2,129,128,device="cuda",dtype=torch.float16)
                assert fn(q128,q128,q128) is None
                result["rows"].append({"mode":mode,"cpp_guards":"raw equality/dtype/device/layout/empty/scale/D64"})
        result["pass"]=True
    except Exception:
        result["failure"]=traceback.format_exc()
        raise
    finally:
        out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"pass":True,"cases":len(result["rows"]),"out":a.out}),flush=True)

if __name__=="__main__":main()
