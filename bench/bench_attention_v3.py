"""Attention v3 versus current v2/PyTorch paths, raw timings and precision saved."""
from __future__ import annotations
import argparse,json,statistics,sys,time
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly,runtime_environment
ensure_upstream_readonly()
import torch
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"src"))
import rdna2_hip_ops as hops

def timing(fn,reps):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    samples=[]; walls=[]
    for _ in range(reps):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        t=time.perf_counter();a.record();fn();b.record();b.synchronize()
        samples.append(a.elapsed_time(b));walls.append((time.perf_counter()-t)*1000)
    return {"median_ms":statistics.median(samples),"raw_ms":samples,"wall_ms":walls}

def error(y,r):
    e=y.float()-r.float()
    return {"max_abs":float(e.abs().max().item()),
            "rmse":float(e.square().mean().sqrt().item()),
            "nrmse":float((e.square().mean().sqrt()/(r.float().square().mean().sqrt()+1e-12)).item())}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="results/v3_attention_micro.json");p.add_argument("--reps",type=int,default=9);p.add_argument("--only",choices=["all","d128","d64"],default="all")
    a=p.parse_args();out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    runtime=runtime_environment(REPO/"results"/"v3_micro_runtime")
    torch.set_num_threads(2);torch.manual_seed(20261127)
    result={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"runtime":runtime,"rows":[]}
    def save():out.write_text(json.dumps(result,indent=2)+"\n")
    if a.only in ("all","d128"):
        for name,s,h in [("qwen_960x640",2656,32),("qwen_1152x768_2ref",7168,32),("moss_512",1061,24),("moss_768x1152",3493,24)]:
            q,k,v=[torch.randn(1,s,h*128,device="cuda")*.2 for _ in range(3)]
            sc=128**-.5
            qh,kh,vh=[x.reshape(1,s,h,128).permute(0,2,1,3).to(torch.float16).contiguous() for x in (q,k,v)]
            ref=hops.ic_head_chunked_attention(q,k,v,h,sc)
            base=lambda:hops.ic_head_chunked_attention(q,k,v,h,sc)
            row={"name":name,"shape":[1,h,s,s,128],"reference":"FP32 head_chunked","baseline":timing(base,a.reps),"modes":{}}
            for mode,fn in (("flash",hops.hip_flash_attention),("sage",hops.hip_sage_attention)):
                def total(fn=fn):
                    xq,xk,xv=[x.reshape(1,s,h,128).permute(0,2,1,3).to(torch.float16).contiguous() for x in (q,k,v)]
                    y=fn(xq,xk,xv,sc,False)
                    assert y is not None
                    return y.permute(0,2,1,3).reshape(1,s,h*128).float()
                y=total()
                row["modes"][mode]={"raw_hnd_fp16":timing(lambda:fn(qh,kh,vh,sc,False),a.reps),
                                  "total_fp32_nhd":timing(total,a.reps),**error(y,ref)}
            result["rows"].append(row);print(json.dumps(row),flush=True);save()
            del q,k,v,qh,kh,vh,ref,y
            torch.cuda.empty_cache()
    if a.only in ("all","d64"):
        from bench_idol_50step_ab import make_sdpa
        for name,nq,nk in [("idol_self",4096,4096),("idol_cross",4096,4101)]:
            q=torch.randn(1,16,nq,64,device="cuda",dtype=torch.float16)
            k=torch.randn(1,16,nk,64,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
            row={"name":name,"shape":[1,16,nq,nk,64],"modes":{}}
            for mode in ("hip_flash_v2","hip_sage_v2","hip_flash_v3","hip_sage_v3"):
                fn=make_sdpa(mode)
                row["modes"][mode]=timing(lambda:fn(q,k,v),a.reps)
            result["rows"].append(row);print(json.dumps(row),flush=True);save()
    result["library"]=hops.library_metadata();save()
if __name__=="__main__":main()
