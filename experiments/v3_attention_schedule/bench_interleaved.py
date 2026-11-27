#!/usr/bin/env python3
"""Randomized multi-round GPU comparisons. Owner runs this in the serial GPU queue."""
from __future__ import annotations
import argparse,hashlib,json,random,statistics,time
from pathlib import Path
from bench_candidates import Candidate,torch,HERE,REPO

def measure(fn,iters):
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    times=[]
    for _ in range(iters):
        a.record();fn();b.record();b.synchronize();times.append(a.elapsed_time(b))
    return times

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iters",type=int,default=9)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--warmup-ms",type=float,default=1000)
    p.add_argument("--only",choices=["all","d64","d128"],default="all")
    p.add_argument("--candidates",default="")
    p.add_argument("--extra-build",action="append",default=[])
    p.add_argument("--long-idol",action="store_true")
    p.add_argument("--out",default="results/v3_attention_interleaved.json")
    args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(20261127)
    builds=json.loads((HERE/"build_results.json").read_text())
    for path in args.extra_build:
        builds.extend(json.loads(Path(path).read_text()))
    candidates=[Candidate("production_v2",REPO/"src/librdna2_sage_flash_d64_v2.so","v2"),
                Candidate("production_v3",REPO/"src/librdna2_attention_v3.so","v3")]
    for item in builds:
        if item["gate_pass"]:
            name=item["name"]
            candidates.append(Candidate(name,HERE/("lib"+name+".so"),"v3" if name.startswith("v3") else "v2"))
    if args.candidates:
        allowed=set(args.candidates.split(","))
        candidates=[c for c in candidates if c.name in allowed]
    shapes=[]
    if args.only in ("all","d64"):
        shapes += [("idol_self",16,4096,4096,64),("idol_cross",16,4096,4101,64)]
        if args.long_idol:shapes += [("idol_joint",16,12294,12294,64),
                                    ("idol_latent",16,8192,8192,64),
                                    ("idol_condition",16,4101,4101,64)]
    if args.only in ("all","d128"):
        shapes += [("qwen_actual_main",32,2400,4964,128),("qwen_actual_small",32,2400,2408,128),
                   ("moss_512",24,1061,1061,128),("moss_768x1152",24,3493,3493,128),
                   ("qwen_handoff_2656",32,2656,2656,128),("qwen_2ref",32,7168,7168,128)]
    report={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"random_seed":20261127,
            "rounds":args.rounds,"warmup_ms_per_shape":args.warmup_ms,"builds":builds,
            "libraries":{c.name:{"path":str(c.path),"sha256":hashlib.sha256(c.path.read_bytes()).hexdigest()} for c in candidates},"rows":[]}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2)+"\n")
    for shape_index,(label,H,NQ,NK,D) in enumerate(shapes):
        q=torch.randn(1,H,NQ,D,device="cuda",dtype=torch.float16)
        k=torch.randn(1,H,NK,D,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
        nr=min(129,NQ)
        ref=((q[:,:,:nr].float()@k.float().transpose(-1,-2))*(D**-.5)).softmax(-1)@v.float()
        entries={};results={};outputs={}
        for c in candidates:
            if D!=64 and c.kind=="v2":continue
            for mode in ("flash","sage"):
                key=c.name+"/"+mode
                fn=c.prepare(q,k,v,mode);y=fn().clone();torch.cuda.synchronize()
                e=y[:,:,:nr].float()-ref
                row={"candidate":c.name,"mode":mode,"finite":bool(torch.isfinite(y).all()),
                     "nrmse":float((e.square().mean().sqrt()/ref.square().mean().sqrt()).item()),
                     "repeat_bitwise":bool(torch.equal(y,fn())),"rounds":[]}
                results[key]=row;outputs[key]=y
                if row["finite"] and row["repeat_bitwise"] and (mode!="flash" or row["nrmse"]<=.001):
                    entries[key]=fn
                else:row["rejected"]="numerical gate"
        for key,y in outputs.items():
            mode=results[key]["mode"]
            for baseline in ("production_v2","production_v3"):
                bk=baseline+"/"+mode
                if bk in outputs:
                    results[key]["vs_"+baseline+"_bitwise"]=bool(torch.equal(y,outputs[bk]))
                    results[key]["vs_"+baseline+"_max_abs"]=float((y.float()-outputs[bk].float()).abs().max().item())
        del outputs
        if not entries:raise RuntimeError("No valid candidates")
        for fn in entries.values():
            for _ in range(3):fn()
        torch.cuda.synchronize()
        base_name="production_v2" if D==64 else "production_v3"
        warm_key=base_name+"/flash"
        if warm_key not in entries:raise RuntimeError("Required baseline omitted: "+warm_key)
        start=time.perf_counter()
        while (time.perf_counter()-start)*1000<args.warmup_ms:
            for _ in range(8):entries[warm_key]()
            torch.cuda.synchronize()
        row={"shape_name":label,"shape":[1,H,NQ,NK,D],"reference_query_rows":nr,
             "baseline":base_name,"round_orders":[],"results":list(results.values())}
        report["rows"].append(row)
        for ri in range(args.rounds):
            order=list(entries)
            random.Random(20261127+shape_index*100+ri).shuffle(order)
            row["round_orders"].append(order)
            for key in order:
                samples=measure(entries[key],args.iters)
                results[key]["rounds"].append({"round":ri,"median_ms":statistics.median(samples),"raw_ms":samples})
            save()
        for key,stats in results.items():
            if not stats["rounds"]:continue
            raw=[x for r in stats["rounds"] for x in r["raw_ms"]]
            baseline=results[base_name+"/"+stats["mode"]]["rounds"]
            ratios=[b["median_ms"]/r["median_ms"] for b,r in zip(baseline,stats["rounds"])]
            stats.update({"median_ms":statistics.median(raw),"raw_ms":raw,
                          "paired_round_speedups":ratios,"speedup":statistics.median(ratios)})
            print(json.dumps({"shape":label,**{k:v for k,v in stats.items() if k not in ("raw_ms","rounds")}}),flush=True)
        save()
        del entries,results,q,k,v,ref,y,fn
        torch.cuda.empty_cache()

if __name__=="__main__":main()
