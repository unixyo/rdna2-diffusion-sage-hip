"""Production-only guards for the dedicated noncausal Idol D64 C++ API.

Requires ./build.sh; no experimental source, binary, or benchmark is imported.
The general causal D64/D128 API remains covered by test_attention_v3.py.
"""
from __future__ import annotations
import json,sys,traceback
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"src"))
import rdna2_hip_ops as hops
RESULT=REPO/"results/v3_idol_attention_guards.json"

def reference(q,k,v,scale):
    scores=torch.matmul(q.float(),k.float().transpose(-1,-2))*scale
    return torch.matmul(scores.softmax(-1),v.float())

def metrics(y,r):
    e=y.float()-r
    return {"finite":bool(torch.isfinite(y).all().item()),
            "nrmse":float((e.square().mean().sqrt()/(r.square().mean().sqrt()+1e-12)).item()),
            "max_abs":float(e.abs().max().item())}

def checked(mode,fn,q,k,v,scale=.125):
    y=fn(q,k,v,scale)
    assert y is not None,(mode,"supported request rejected",list(q.shape),list(k.shape))
    m=metrics(y,reference(q,k,v,scale))
    assert m["finite"],(mode,m)
    assert m["nrmse"]<=(.001 if mode=="flash" else .02),(mode,m)
    return y,m

def run(rows):
    torch.manual_seed(20261127)
    torch.set_num_threads(2)
    functions=(("flash",hops.hip_idol_flash_attention),("sage",hops.hip_idol_sage_attention))
    # Both tile boundaries and multiple independent batch/head offsets.
    for b,h,nq,nk in ((1,1,1,1),(1,3,31,67),(2,2,65,33),(1,2,129,65),
                      (1,2,33,129),(1,1,129,33),(1,2,257,259)):
        q=torch.randn(b,h,nq,64,device="cuda",dtype=torch.float16)
        k=torch.randn(b,h,nk,64,device="cuda",dtype=torch.float16)
        v=torch.randn_like(k)
        for mode,fn in functions:
            y,m=checked(mode,fn,q,k,v)
            row={"mode":mode,"shape":[b,h,nq,nk,64],**m}
            if nq==129 and nk==65:
                for _ in range(16):
                    assert torch.equal(y,fn(q,k,v)),("non-deterministic output",mode)
                row["repeat_equal_16"]=True
            rows.append(row)
            print(json.dumps(row),flush=True)

    q=torch.randn(1,2,129,64,device="cuda",dtype=torch.float16)
    k=torch.randn(1,2,67,64,device="cuda",dtype=torch.float16)
    v=torch.randn_like(k)
    for mode,fn in functions:
        for scale in (0.0,-.125):
            _,m=checked(mode,fn,q,k,v,scale)
            rows.append({"mode":mode,"scale":scale,**m})

        for dtype in (torch.float32,torch.bfloat16,torch.int8):
            assert fn(q.to(dtype),k.to(dtype),v.to(dtype)) is None,(mode,"dtype",dtype)
        assert fn(q.cpu(),k.cpu(),v.cpu()) is None,(mode,"CPU")
        assert fn(q,k.cpu(),v) is None,(mode,"mixed device")
        assert fn(q[:,:,:0],k,v) is None,(mode,"empty Q")
        assert fn(q,k[:,:,:0],v[:,:,:0]) is None,(mode,"empty KV")
        assert fn(q,k,v[:,:,:-1]) is None,(mode,"KV token mismatch")
        assert fn(q,k[:,:1].contiguous(),v[:,:1].contiguous()) is None,(mode,"head mismatch")
        assert fn(q.transpose(1,2),k,v) is None,(mode,"layout")
        assert fn(q.reshape(2,129,64),k,v) is None,(mode,"rank")
        q128=torch.empty(1,2,129,128,device="cuda",dtype=torch.float16)
        assert fn(q128,q128,q128) is None,(mode,"D!=64")
        for scale in (float("nan"),float("inf"),float("-inf")):
            assert fn(q,k,v,scale) is None,(mode,"invalid scale",scale)
        raw=torch.empty(q.numel()+1,device=q.device,dtype=q.dtype)
        misaligned=raw[1:].view_as(q);misaligned.copy_(q)
        assert misaligned.is_contiguous() and misaligned.data_ptr()%16!=0
        assert fn(misaligned,k,v) is None,(mode,"Q alignment")
        raw_k=torch.empty(k.numel()+1,device=k.device,dtype=k.dtype)
        misaligned_k=raw_k[1:].view_as(k);misaligned_k.copy_(k)
        assert fn(q,misaligned_k,v) is None,(mode,"K alignment")

        qn=q.clone();qn[0,0,2,5]=float("nan")
        yn=fn(qn,k,v)
        assert yn is not None and torch.isnan(yn[0,0,2]).all().item(),(mode,"Q NaN hidden")
        healthy=torch.cat((yn[0,0,:2],yn[0,0,3:]),dim=0)
        assert torch.isfinite(healthy).all().item(),(mode,"Q NaN escaped its row")
        assert torch.isfinite(yn[0,1]).all().item(),(mode,"Q NaN escaped its head")

        kn=k.clone();kn[0,0,60,7]=float("nan")
        yn=fn(q,kn,v)
        assert yn is not None and torch.isnan(yn[0,0]).all().item(),(mode,"K NaN hidden")
        assert torch.isfinite(yn[0,1]).all().item(),(mode,"K NaN escaped its head")

        vn=v.clone();vn[0,0,3,9]=float("nan")
        yn=fn(q,k,vn)
        assert yn is not None and torch.isnan(yn[0,0,:,9]).all().item(),(mode,"V NaN hidden")
        assert torch.isfinite(yn[0,1]).all().item(),(mode,"V NaN escaped its head")
        rows.append({"mode":mode,"guards":"dtype/device/rank/layout/empty/mismatch/D64/alignment/scale",
                     "nan":"Q row, K head, V channel; other Q rows and heads preserved"})

        # Distinct streams exercise the C++ registry's scratch ownership.
        streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        torch.cuda.synchronize()
        outputs=[]
        for index,stream in enumerate(streams):
            with torch.cuda.stream(stream):
                qi=q*(index+1)
                for _ in range(4):
                    out=fn(qi,k,v)
                    assert out is not None
                outputs.append((qi,out))
        torch.cuda.synchronize()
        for qi,out in outputs:
            assert torch.equal(out,fn(qi,k,v)),(mode,"cross-stream scratch contamination")
        rows.append({"mode":mode,"per_stream_scratch_equal":True})
    return rows

def main():
    report={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"pass":False,"rows":[]}
    try:
        run(report["rows"])
        report["pass"]=True
    except Exception:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        RESULT.parent.mkdir(parents=True,exist_ok=True)
        RESULT.write_text(json.dumps(report,indent=2)+"\n")
    print("PASS: dedicated Idol D64 C++ guards, FP32 accuracy, NaNs, streams",flush=True)

if __name__=="__main__":main()
