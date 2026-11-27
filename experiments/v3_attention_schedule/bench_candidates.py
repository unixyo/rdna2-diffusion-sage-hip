#!/usr/bin/env python3
"""Root-owned serial GPU A/B runner for isolated attention schedule candidates."""
from __future__ import annotations
import argparse,ctypes,hashlib,json,statistics,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/"bench"))
from upstream_readonly import ensure_upstream_readonly,runtime_environment
ensure_upstream_readonly()
runtime_environment(REPO/"results"/"v3_schedule_runtime")
import torch
P=ctypes.c_void_p; I=ctypes.c_int; F=ctypes.c_float

class Candidate:
    def __init__(self,name,path,kind):
        self.name,self.path,self.kind=name,Path(path),kind
        self.lib=ctypes.CDLL(str(path))
        if kind=="v3":
            self.flash=self.lib.rdna2_flash_v3_launch
            self.sage=self.lib.rdna2_sage_v3_launch
            self.flash.argtypes=[P]*5+[I]*5+[F,P]
            self.sage.argtypes=[P]*9+[I]*5+[F,P]
        else:
            self.flash=self.lib.rdna2_flash_d64_128x64_launch
            self.sage=self.lib.rdna2_sage_d64_128x64_launch
            self.flash.argtypes=[P]*5+[I]*3+[F,P]
            self.sage.argtypes=[P]*8+[I]*3+[F,P]
        self.flash.restype=self.sage.restype=I
    def prepare(self,q,k,v,mode):
        B,H,NQ,D=q.shape; NK=k.shape[2]; BH=B*H
        o=torch.empty_like(q)
        qq=torch.empty_like(q,dtype=torch.int8)
        kq=torch.empty_like(k,dtype=torch.int8)
        qs=torch.empty((BH,(NQ+63)//64),device=q.device)
        ks=torch.empty((BH,(NK+63)//64),device=q.device)
        mean=torch.empty((BH,D),device=q.device)
        stream=int(torch.cuda.current_stream().cuda_stream)
        qkv=[x.data_ptr() for x in (q,k,v)]
        if mode=="flash":
            args=qkv+[o.data_ptr(),0]+[BH,NQ,NK]
            if self.kind=="v3": args += [D,0]
            args += [D**-.5,stream]
            fun=self.flash
        else:
            args=qkv+[x.data_ptr() for x in (qq,kq,qs,ks)]
            if self.kind=="v3":args += [mean.data_ptr()]
            args += [o.data_ptr(),BH,NQ,NK]
            if self.kind=="v3":args += [D,0]
            args += [D**-.5,stream]
            fun=self.sage
        keep=(q,k,v,o,qq,kq,qs,ks,mean)
        def run():
            rc=fun(*args)
            if rc:raise RuntimeError(f"{self.name}/{mode} launch rc={rc}")
            _=keep
            return o
        return run

def timing(fn,reps):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(reps):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record();fn();b.record();b.synchronize()
        samples.append(a.elapsed_time(b))
    return {"median_ms":statistics.median(samples),"raw_ms":samples}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reps",type=int,default=7)
    p.add_argument("--out",default="results/v3_attention_schedule.json")
    p.add_argument("--only",choices=["all","d64","d128"],default="all")
    p.add_argument("--long-idol",action="store_true")
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(20261127)
    builds=json.loads((HERE/"build_results.json").read_text())
    candidates=[Candidate("production_v2",REPO/"src"/"librdna2_sage_flash_d64_v2.so","v2"),
                Candidate("production_v3",REPO/"src"/"librdna2_attention_v3.so","v3")]
    for item in builds:
        if item["gate_pass"]:
            name=item["name"]
            candidates.append(Candidate(name,HERE/("lib"+name+".so"),"v3" if name.startswith("v3") else "v2"))
    shapes=[]
    if a.only in ("all","d64"):
        shapes += [("idol_self",16,4096,4096,64),("idol_cross",16,4096,4101,64)]
        if a.long_idol:shapes += [("idol_joint",16,12294,12294,64),("idol_latent",16,8192,8192,64),("idol_condition",16,4101,4101,64)]
    if a.only in ("all","d128"):
        shapes += [("qwen_actual_main",32,2400,4964,128),("qwen_actual_small",32,2400,2408,128),
                   ("qwen_960_handoff",32,2656,2656,128),("qwen_2ref",32,7168,7168,128)]
    report={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"builds":builds,
            "libraries":{c.name:{"path":str(c.path),"sha256":hashlib.sha256(c.path.read_bytes()).hexdigest()} for c in candidates},"rows":[]}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    for label,H,NQ,NK,D in shapes:
        q=torch.randn(1,H,NQ,D,device="cuda",dtype=torch.float16)
        k=torch.randn(1,H,NK,D,device="cuda",dtype=torch.float16)
        v=torch.randn_like(k)
        nr=min(129,NQ)
        scores=(q[:,:,:nr].float()@k.float().transpose(-1,-2))*(D**-.5)
        ref=scores.softmax(-1)@v.float()
        del scores
        baseline={}
        row={"shape_name":label,"shape":[1,H,NQ,NK,D],"reference_query_rows":nr,"results":[]}
        for c in candidates:
            if D!=64 and c.kind=="v2":continue
            for mode in ("flash","sage"):
                fn=c.prepare(q,k,v,mode)
                y=fn().clone();torch.cuda.synchronize()
                diff=y[:,:,:nr].float()-ref
                stats={"candidate":c.name,"mode":mode,"finite":bool(torch.isfinite(y).all()),
                       "nrmse":float((diff.square().mean().sqrt()/ref.square().mean().sqrt()).item())}
                z=fn();torch.cuda.synchronize()
                stats["repeat_bitwise"]=bool(torch.equal(y,z))
                if c.name=="production_v2":baseline[mode]=y
                if mode in baseline:
                    bd=y.float()-baseline[mode].float()
                    stats["vs_v2_max_abs"]=float(bd.abs().max().item())
                    stats["vs_v2_bitwise"]=bool(torch.equal(y,baseline[mode]))
                if not stats["finite"] or not stats["repeat_bitwise"] or (mode=="flash" and stats["nrmse"]>0.001):
                    stats["rejected"]="numerical gate"
                else:stats.update(timing(fn,a.reps))
                row["results"].append(stats)
                print(json.dumps({"shape":label,**stats}),flush=True)
                del fn,y,z
        report["rows"].append(row);out.write_text(json.dumps(report,indent=2)+"\n")
        del q,k,v,ref,baseline
        torch.cuda.empty_cache()
if __name__=="__main__":main()
