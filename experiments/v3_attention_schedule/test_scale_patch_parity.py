#!/usr/bin/env python3
"""Root GPU queue only: strict normal-input parity across the bounds/sentinel patch."""
from __future__ import annotations
import argparse,ctypes,hashlib,json
from pathlib import Path
from bench_candidates import Candidate,torch,HERE,REPO,P,I,F
from test_nan_candidates import prepare as general_prepare

def idol_candidate(name,path):
    c=object.__new__(Candidate)
    c.name=name;c.path=Path(path);c.kind="v2";c.lib=ctypes.CDLL(str(path))
    c.flash=c.lib.rdna2_idol_flash_d64_v3_launch;c.sage=c.lib.rdna2_idol_sage_d64_v3_launch
    c.flash.argtypes=[P]*5+[I]*3+[F,P];c.sage.argtypes=[P]*8+[I]*3+[F,P]
    c.flash.restype=c.sage.restype=I
    return c

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results/v3_scale_patch_normal_parity.json")
    a=p.parse_args()
    pre=HERE/"scale_guard_patch/prepatch/src"
    current=REPO/"src"
    candidates={
      "general":(Candidate("prepatch",pre/"librdna2_attention_v3.so","v3"),
                 Candidate("patched",current/"librdna2_attention_v3.so","v3")),
      "idol":(idol_candidate("prepatch",pre/"librdna2_idol_attention_v3.so"),
              idol_candidate("patched",current/"librdna2_idol_attention_v3.so"))}
    torch.manual_seed(20261127);torch.set_num_threads(2)
    report={"pass":True,"libraries":{},"rows":[]}
    for kind,pair in candidates.items():
        report["libraries"][kind]={c.name:{"path":str(c.path),"sha256":hashlib.sha256(c.path.read_bytes()).hexdigest()} for c in pair}
    shapes=[("general",1,2,129,67,64,False),("general",1,2,129,67,64,True),
            ("general",1,2,129,67,128,False),("general",1,2,129,67,128,True),
            ("general",1,32,2400,4964,128,False),("general",1,24,1061,1061,128,False),
            ("idol",1,2,129,67,64,False),("idol",1,16,12294,12294,64,False)]
    for kind,b,h,nq,nk,d,causal in shapes:
        q=torch.randn(b,h,nq,d,device="cuda",dtype=torch.float16)
        k=torch.randn(b,h,nk,d,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
        for mode in ("flash","sage"):
            ys=[]
            for c in candidates[kind]:
                fn=general_prepare(c,q,k,v,mode,causal) if kind=="general" else c.prepare(q,k,v,mode)
                ys.append(fn().clone())
            equal=bool(torch.equal(ys[0],ys[1]))
            row={"kind":kind,"mode":mode,"shape":[b,h,nq,nk,d],"causal":causal,
                 "bitwise_equal":equal,"max_abs":float((ys[0].float()-ys[1].float()).abs().max().item()),
                 "sha256":[hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest() for y in ys]}
            report["rows"].append(row);report["pass"] &= equal
            print(json.dumps(row),flush=True)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    if not report["pass"]:raise SystemExit(1)

if __name__=="__main__":main()
