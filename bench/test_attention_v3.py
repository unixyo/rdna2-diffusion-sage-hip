"""Strict D64/D128 v3 raw attention contract and FP32 accuracy gates."""
from __future__ import annotations
import json, sys, traceback
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import rdna2_hip_ops as hops

RESULT = Path(__file__).resolve().parents[1]/"results/v3_attention_guards.json"

def reference(q,k,v,scale,causal=False):
    s=torch.matmul(q.float(),k.float().transpose(-1,-2))*scale
    if causal:
        mask=torch.ones(q.shape[-2],k.shape[-2],device=q.device,dtype=torch.bool).tril()
        s=s.masked_fill(~mask,float("-inf"))
    return torch.matmul(s.softmax(-1),v.float())

def metrics(y,r):
    e=y.float()-r
    return {"nrmse":float((e.square().mean().sqrt()/(r.square().mean().sqrt()+1e-12)).item()),
            "max_abs":float(e.abs().max().item()),"finite":bool(torch.isfinite(y).all().item())}

def run(rows):
    torch.manual_seed(20261127)
    torch.set_num_threads(2)
    for d in (64,128):
        for b,h,nq,nk,causal in ((1,1,1,1,False),(1,3,31,67,False),
                (2,2,65,33,False),(1,2,129,65,False),(1,2,33,129,True),
                (1,1,129,33,True),(1,2,256,257,False)):
            q=torch.randn(b,h,nq,d,device="cuda",dtype=torch.float16)
            k=torch.randn(b,h,nk,d,device="cuda",dtype=torch.float16)
            v=torch.randn_like(k)
            scale=d**-.5
            ref=reference(q,k,v,scale,causal)
            for mode,fn in (("flash",hops.hip_flash_attention),("sage",hops.hip_sage_attention)):
                y=fn(q,k,v,scale,causal)
                assert y is not None,(mode,d,b,h,nq,nk)
                m=metrics(y,ref)
                row={"mode":mode,"shape":[b,h,nq,nk,d],"causal":causal,**m}
                rows.append(row)
                print(json.dumps(row),flush=True)
                assert m["finite"],row
                assert m["nrmse"] <= (.001 if mode=="flash" else .02),row
                if nq==129 and nk==65:
                    for _ in range(16):
                        assert torch.equal(y,fn(q,k,v,scale,causal)),("nondeterminism",row)
                    row["repeat_equal_16"]=True
        q=torch.randn(1,2,129,d,device="cuda",dtype=torch.float16)
        k=torch.randn(1,2,67,d,device="cuda",dtype=torch.float16)
        v=torch.randn_like(k)
        for mode,fn in (("flash",hops.hip_flash_attention),("sage",hops.hip_sage_attention)):
            # Zero scale is well-defined uniform attention.
            y=fn(q,k,v,0.0,False)
            assert y is not None and torch.allclose(y.float(),v.float().mean(-2,keepdim=True).expand_as(y),atol=.001,rtol=.001)
            for dtype in (torch.float32,torch.bfloat16,torch.int8):
                assert fn(q.to(dtype),k.to(dtype),v.to(dtype),d**-.5,False) is None
            assert fn(q.cpu(),k.cpu(),v.cpu(),d**-.5,False) is None
            assert fn(q,k[:,:,:0],v[:,:,:0],d**-.5,False) is None
            assert fn(q,k,v[:,:,:-1],d**-.5,False) is None
            assert fn(q[:,:,:,:-1],k,v,d**-.5,False) is None
            assert fn(q.transpose(1,2),k,v,d**-.5,False) is None
            assert fn(q,k,v,float("nan"),False) is None
            assert fn(q,k,v,float("inf"),False) is None
            raw=torch.empty(q.numel()+1,device="cuda",dtype=torch.float16)
            misaligned=raw[1:].view_as(q);misaligned.copy_(q)
            assert misaligned.is_contiguous() and misaligned.data_ptr()%16!=0
            assert fn(misaligned,k,v,d**-.5,False) is None
            # NaNs must not be converted silently to finite quantized data.
            qn=q.clone();qn[0,0,2,5]=float("nan")
            yn=fn(qn,k,v,d**-.5,False)
            assert yn is not None and torch.isnan(yn[0,0,2]).any().item(),("q NaN hidden",mode,d)
            assert torch.isfinite(yn[0,1]).all().item(),("NaN escaped head",mode,d)
            kn=k.clone();kn[0,0,3,7]=float("nan")
            yn=fn(q,kn,v,d**-.5,False)
            assert yn is not None and torch.isnan(yn[0,0]).any().item(),("k NaN hidden",mode,d)
            vn=v.clone();vn[0,0,3,9]=float("nan")
            yn=fn(q,k,vn,d**-.5,False)
            assert yn is not None and torch.isnan(yn[0,0,:,9]).all().item(),("v NaN hidden",mode,d)
            # A masked future NaN key must not poison earlier causal rows.
            kn=k.clone();kn[0,0,60,7]=float("nan")
            yn=fn(q,kn,v,d**-.5,True)
            rn=reference(q,kn,v,d**-.5,True)
            assert yn is not None and torch.isfinite(yn[0,0,:60]).all().item(),("future masked k NaN leaked",mode,d)
            assert torch.isnan(yn[0,0,60:]).all().item(),("visible k NaN hidden",mode,d)
            nm=metrics(yn[0,0,:60],rn[0,0,:60])
            assert nm["nrmse"] <= (.001 if mode=="flash" else .02),("causal NaN prefix error",mode,d,nm)
            rows.append({"mode":mode,"d":d,"guards":"dtype/device/empty/mismatch/layout/alignment/scale","nan":"Q/K/V propagated; other head finite; masked future K does not poison causal prefix","causal_nan_prefix":nm})
        # A large key mean should be removed before INT8 quantization.
        km=(k.float()+torch.linspace(-8,8,d,device="cuda").view(1,1,1,d)).half()
        y=hops.hip_sage_attention(q,km,v,d**-.5,False)
        m=metrics(y,reference(q,km,v,d**-.5))
        assert m["nrmse"]<=.02,("K mean smoothing",d,m)
        rows.append({"mode":"sage","d":d,"k_mean_shift":True,**m})
        # Two independent streams reuse different scratch buffers.
        streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        torch.cuda.synchronize()
        outputs=[]
        for i,s in enumerate(streams):
            with torch.cuda.stream(s):
                qi=q*(i+1)
                for _ in range(4): out=hops.hip_sage_attention(qi,k,v,d**-.5,False)
                outputs.append((qi,out))
        torch.cuda.synchronize()
        for qi,out in outputs:
            assert torch.equal(out,hops.hip_sage_attention(qi,k,v,d**-.5,False))
        rows.append({"d":d,"per_stream_scratch_equal":True})
    return rows

def main():
    result={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"pass":False,"rows":[]}
    try:
        run(result["rows"])
        result["pass"]=True
    except Exception:
        result["failure"]=traceback.format_exc()
        raise
    finally:
        RESULT.parent.mkdir(parents=True,exist_ok=True)
        RESULT.write_text(json.dumps(result,indent=2)+"\n")
    print("PASS: v3 D64/D128 strict guards and FP32 accuracy",flush=True)
if __name__=="__main__": main()
