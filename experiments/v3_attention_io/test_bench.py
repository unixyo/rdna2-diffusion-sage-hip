#!/usr/bin/env python3
"""Owner-run conversion-bit-parity guards plus original-vs-fused I/O microbench."""
from __future__ import annotations
import argparse,json,random,statistics,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch
sys.path.insert(0,str(ROOT/"src"))
import rdna2_hip_ops as hops
import attention_io as aio

def bits_equal(a,b):
    return a is not None and a.dtype==b.dtype and a.shape==b.shape and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def hnd(x,heads,layout):
    if layout=="nhd":
        return x.reshape(x.shape[0],x.shape[1],heads,x.shape[-1]//heads).permute(0,2,1,3)
    return x
def original(q,k,v,heads=0,layout="hnd",scale=None,causal=False,sage=False):
    qs,ks,vs=(hnd(x,heads,layout).to(torch.float16).contiguous() for x in (q,k,v))
    # Already-contiguous FP16 offset views keep their misaligned storage pointer.
    # Clone only those reference buffers to satisfy the raw kernel alignment contract.
    qs,ks,vs=(x.clone() if x.data_ptr()%16 else x for x in (qs,ks,vs))
    fn=hops.hip_sage_attention if sage else hops.hip_flash_attention
    result=fn(qs,ks,vs,scale,causal)
    if layout=="nhd": result=result.permute(0,2,1,3).reshape(q.shape)
    return result.to(q.dtype)
def tensor(B,H,S,D,dtype,layout,kind):
    shape=(B,S,H*D) if layout=="nhd" else (B,H,S,D)
    if kind=="strided":
        result=torch.randn(*shape[:-1],shape[-1]*2,device="cuda",dtype=dtype)[...,::2]
    elif kind=="offset":
        result=torch.randn(__import__("math").prod(shape)+1,device="cuda",dtype=dtype)[1:].view(shape)
    elif kind=="expanded":
        if layout=="nhd": result=torch.randn(1,S,H*D,device="cuda",dtype=dtype).expand(shape)
        else: result=torch.randn(1,1,S,D,device="cuda",dtype=dtype).expand(shape)
    elif kind=="nhd_storage" and layout=="hnd":
        result=torch.randn(B,S,H,D,device="cuda",dtype=dtype).permute(0,2,1,3)
    else: result=torch.randn(shape,device="cuda",dtype=dtype)
    return result
def guards():
    rows=[]
    for D in (64,128):
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for layout in ("hnd","nhd"):
                for kind in ("contiguous","strided","offset","expanded","nhd_storage"):
                    q=tensor(2,3,31,D,dtype,layout,kind)
                    k=tensor(2,3,67,D,dtype,layout,kind)
                    v=tensor(2,3,67,D,dtype,layout,kind)
                    packed=aio.pack(q,k,v,heads=3,layout=layout)
                    assert packed is not None
                    for src,got in zip((q,k,v),packed):
                        ref=hnd(src,3,layout).to(torch.float16).contiguous()
                        assert bits_equal(got,ref),("pack",D,dtype,layout,kind)
                    for target in (torch.float16,torch.bfloat16,torch.float32):
                        got=aio.unpack(packed[0],dtype=target,layout=layout)
                        ref=packed[0]
                        if layout=="nhd": ref=ref.permute(0,2,1,3).reshape(q.shape)
                        ref=ref.to(target)
                        assert bits_equal(got,ref),("unpack",D,dtype,target,layout,kind)
                    for sage in (False,True):
                        for causal,scale in ((False,D**-.5),(True,-D**-.5),(False,0.0)):
                            ref=original(q,k,v,heads=3,layout=layout,scale=scale,causal=causal,sage=sage)
                            got=aio.attention(q,k,v,heads=3,layout=layout,scale=scale,causal=causal,sage=sage)
                            assert bits_equal(got,ref),("attention",D,dtype,layout,kind,sage,causal,scale)
                    rows.append({"D":D,"dtype":str(dtype),"layout":layout,"storage":kind,
                                 "pack_bitwise":True,"unpack_bitwise":True,"attention_bitwise":True})
    # All 16-bit patterns cover NaN payloads, infinities, signed zero and denormals.
    for dtype in (torch.float16,torch.bfloat16):
        x=torch.arange(65536,device="cuda",dtype=torch.int32).to(torch.int16).view(dtype).view(1,1,512,128)
        got=aio.pack(x,x,x)[0]
        ref=x.to(torch.float16).contiguous()
        assert bits_equal(got,ref),("all16bits_pack",dtype)
        for target in (torch.float16,torch.bfloat16,torch.float32):
            assert bits_equal(aio.unpack(got,target),got.to(target)),("all16bits_unpack",dtype,target)
        rows.append({"all_65536_patterns":str(dtype),"bitwise":True})
    patterns=[0,0x80000000,1,0x80000001,0x33800000,0x33000000,0x33c00000,
              0x477fe000,0x477ff000,0xc77ff000,0x7f800000,0xff800000,
              0x7fc00000,0x7f800001,0xff800001,0x7fffffff,0xffffffff]
    signed=[v if v<2**31 else v-2**32 for v in patterns]
    raw=torch.tensor(signed,device="cuda",dtype=torch.int32).repeat(128).view(torch.float32)
    x=raw[:128].view(1,1,1,128)
    got=aio.pack(x,x,x)[0]
    assert bits_equal(got,x.half()),"f32 special conversion"
    rows.append({"fp32_special_values":True,"bitwise":True})
    q=torch.randn(1,2,65,128,device="cuda")
    k=torch.randn(1,2,33,128,device="cuda")
    v=torch.randn_like(k)
    assert aio.pack(q.double(),k.double(),v.double()) is None
    assert aio.pack(q.cpu(),k.cpu(),v.cpu()) is None
    assert aio.pack(q,k[:,:,:0],v[:,:,:0]) is None
    assert aio.pack(q,k,v[:,:,:-1]) is None
    assert aio.pack(q,k.half(),v) is None
    assert aio.pack(q,k,v,heads=3) is None
    assert aio.attention(q,k,v,scale=float("nan")) is None
    assert aio.attention(q,k,v,scale=float("inf")) is None
    assert aio.unpack(q) is None
    assert aio.unpack(q.half().transpose(1,2)) is None
    assert aio.unpack(q.half(),torch.float64) is None
    # Different streams must not overwrite packed/sage/temporary-output workspaces.
    streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    torch.cuda.synchronize()
    outputs=[]
    for i,stream in enumerate(streams):
        with torch.cuda.stream(stream):
            qi=q*(i+1)
            for _ in range(16): out=aio.attention(qi,k,v,sage=True)
            outputs.append((qi,out))
    torch.cuda.synchronize()
    for qi,out in outputs: assert bits_equal(out,original(qi,k,v,sage=True))
    rows.append({"guards":True,"streams_equal":True,"repeat_equal_16":True})
    return rows
def bench(fn,iters):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    samples=[]
    start=time.perf_counter()
    for _ in range(iters):
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        samples.append(a.elapsed_time(b))
    return samples,(time.perf_counter()-start)*1000/iters
def benchmark(iters,rounds):
    rows=[]
    for label,NQ,NK,H,D,layout in (
        ("Qwen2400x2408",2400,2408,32,128,"nhd"),
        ("Qwen2400x4964",2400,4964,32,128,"nhd"),
        ("Qwen2656",2656,2656,32,128,"nhd"),("Qwen7168",7168,7168,32,128,"nhd"),
        ("MOSS1061",1061,1061,24,128,"hnd"),("MOSS4500",4500,4500,24,128,"hnd"),
        ("Idol4096",4096,4096,16,64,"hnd")):
        dtype=torch.float16 if label.startswith("Idol") else torch.float32
        kind="contiguous" if layout=="nhd" or dtype==torch.float16 else "nhd_storage"
        q=tensor(1,H,NQ,D,dtype,layout,kind)
        k=tensor(1,H,NK,D,dtype,layout,kind)
        v=tensor(1,H,NK,D,dtype,layout,kind)
        for sage in (False,True):
            kwargs=dict(heads=H,layout=layout,sage=sage)
            ref=original(q,k,v,**kwargs)
            got=aio.attention(q,k,v,**kwargs)
            assert bits_equal(got,ref),("large",label,sage)
            funcs={"original":lambda:original(q,k,v,**kwargs),"fused_io":lambda:aio.attention(q,k,v,**kwargs)}
            times={key:[] for key in funcs};walls={key:[] for key in funcs}
            for n in range(rounds):
                order=list(funcs)
                random.Random(n+20261127).shuffle(order)
                for key in order:
                    measured,wall=bench(funcs[key],iters)
                    times[key].extend(measured);walls[key].append(wall)
            old=statistics.median(times["original"]);new=statistics.median(times["fused_io"])
            row={"name":label,"NQ":NQ,"NK":NK,"H":H,"D":D,"sage":sage,"layout":layout,"dtype":str(dtype),
                 "original_ms":old,"fused_io_ms":new,"speedup":old/new,
                 "bitwise_eq":True,"raw_ms":times,"wall_ms_per_call":walls}
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ("raw_ms","wall_ms_per_call")}),flush=True)
    return rows
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default=None)
    ap.add_argument("--guard-only",action="store_true")
    ap.add_argument("--variant",choices=("scalar","vec4","vec8"),default="scalar")
    ap.add_argument("--iters",type=int,default=9)
    ap.add_argument("--rounds",type=int,default=3)
    args=ap.parse_args()
    aio.DEFAULT_VARIANT=args.variant
    if args.out is None:
        suffix="" if args.variant=="scalar" else "_"+args.variant
        args.out=str(ROOT/f"results/v3_attention_io{suffix}.json")
    torch.manual_seed(20261127)
    torch.set_num_threads(2)
    result={"kind":"conversion_and_microbenchmark_not_e2e","torch":str(torch.__version__),"pass":False,
            "variant":args.variant,"build":aio.build_metadata()}
    try:
        result["guards"]=guards()
        if not args.guard_only: result["benchmarks"]=benchmark(args.iters,args.rounds)
        result["pass"]=True
    except Exception:
        result["failure"]=traceback.format_exc()
        raise
    finally:
        out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(result,indent=2)+"\n")
    print("PASS: fused attention I/O conversion parity",flush=True)
if __name__=="__main__": main()
