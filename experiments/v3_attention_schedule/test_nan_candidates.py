#!/usr/bin/env python3
"""Root GPU queue only: compare isolated causal nonfinite-key guard libraries."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from bench_candidates import Candidate,torch,HERE,REPO

def prepare(candidate,q,k,v,mode,causal):
    b,h,nq,d=q.shape;nk=k.shape[2];bh=b*h
    out=torch.empty_like(q)
    qq=torch.empty_like(q,dtype=torch.int8);kq=torch.empty_like(k,dtype=torch.int8)
    qs=torch.empty((bh,(nq+63)//64),device=q.device)
    ks=torch.empty((bh,(nk+63)//64),device=q.device)
    mean=torch.empty((bh,d),device=q.device)
    stream=int(torch.cuda.current_stream().cuda_stream)
    args=[x.data_ptr() for x in (q,k,v)]
    if mode=="flash":
        args += [out.data_ptr(),0,bh,nq,nk,d,int(causal),d**-.5,stream]
        fun=candidate.flash
    else:
        args += [x.data_ptr() for x in (qq,kq,qs,ks,mean,out)]
        args += [bh,nq,nk,d,int(causal),d**-.5,stream]
        fun=candidate.sage
    keep=(q,k,v,out,qq,kq,qs,ks,mean)
    def run():
        rc=fun(*args)
        if rc:raise RuntimeError(f"{candidate.name}/{mode}: launch rc={rc}")
        _=keep
        return out
    return run

def reference(q,k,v,causal):
    scores=(q.float()@k.float().transpose(-1,-2))*(q.shape[-1]**-.5)
    if causal:
        valid=torch.ones(q.shape[-2],k.shape[-2],device=q.device,dtype=torch.bool).tril()
        scores=scores.masked_fill(~valid,float("-inf"))
    return scores.softmax(-1)@v.float()

def nrmse(y,r):
    if not torch.isfinite(y).all():return None
    return float(((y.float()-r).square().mean().sqrt()/(r.square().mean().sqrt()+1e-12)).item())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidates",default="v3_nan_guard,v3_bm128_nan_guard")
    p.add_argument("--out",default="results/v3_attention_nan_candidates.json")
    args=p.parse_args()
    names=["production_v3"]+args.candidates.split(",")
    candidates=[]
    for name in dict.fromkeys(names):
        path=REPO/"src/librdna2_attention_v3.so" if name=="production_v3" else HERE/("lib"+name+".so")
        candidates.append(Candidate(name,path,"v3"))
    torch.set_num_threads(2);torch.manual_seed(20261127)
    report={"torch":torch.__version__,"device":torch.cuda.get_device_name(),
            "production_is_control":True,"pass":True,
            "libraries":{c.name:{"path":str(c.path),"sha256":hashlib.sha256(c.path.read_bytes()).hexdigest()} for c in candidates},"rows":[]}
    for d in (64,128):
        q=torch.randn(1,2,129,d,device="cuda",dtype=torch.float16)
        k=torch.randn(1,2,67,d,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
        badk=k.clone();badk[0,0,60,7]=float("nan")
        ref=reference(q,badk,v,True)
        baseline={}
        for c in candidates:
            for mode in ("flash","sage"):
                # Finite-input equality isolates any accidental arithmetic change.
                normal=prepare(c,q,k,v,mode,False)().clone()
                if c.name=="production_v3":baseline[mode]=normal
                fn=prepare(c,q,badk,v,mode,True)
                y=fn().clone();again=fn();torch.cuda.synchronize()
                prefix_error=nrmse(y[0,0,:60],ref[0,0,:60])
                row={"candidate":c.name,"mode":mode,"shape":[1,2,129,67,d],
                     "nan_key":[0,0,60,7],"prefix_finite":bool(torch.isfinite(y[0,0,:60]).all()),
                     "prefix_nrmse":prefix_error,"visible_rows_all_nan":bool(torch.isnan(y[0,0,60:]).all()),
                     "unaffected_head_finite":bool(torch.isfinite(y[0,1]).all()),
                     "repeat_equal_nan":bool(torch.allclose(y,again,atol=0,rtol=0,equal_nan=True)),
                     "finite_input_vs_production_bitwise":bool(torch.equal(normal,baseline[mode]))}
                row["pass"]=(row["prefix_finite"] and prefix_error is not None and prefix_error<=(.001 if mode=="flash" else .02)
                             and row["visible_rows_all_nan"] and row["unaffected_head_finite"] and row["repeat_equal_nan"])
                report["rows"].append(row)
                if c.name!="production_v3":report["pass"] &= row["pass"]
                print(json.dumps(row),flush=True)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    if not report["pass"]:raise SystemExit(1)

if __name__=="__main__":main()
