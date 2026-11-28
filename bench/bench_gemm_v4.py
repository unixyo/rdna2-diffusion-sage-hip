#!/usr/bin/env python3
"""Serial owner-run exact v4 GEMM guards and balanced raw-kernel ABBA.

This is a preallocated operator benchmark, not model E2E evidence.
No C++ extension is imported and neither ABI allocates persistent scratch.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import threading
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment

SHAPES = [
    ("Qwen_proj_2400", 2400,4096,4096,False),
    ("Qwen_up_2400", 2400,24576,4096,False),
    ("Qwen_down_2400", 2400,4096,12288,False),
    ("Qwen_proj_4964", 4964,4096,4096,False),
    ("Qwen_up_4964", 4964,24576,4096,False),
    ("Qwen_down_4964", 4964,4096,12288,False),
    ("MOSS_qkv_3493", 3493,9216,3072,True),
    ("MOSS_proj_3493", 3493,3072,3072,True),
    ("MOSS_up_3493", 3493,16384,3072,True),
    ("MOSS_down_3493", 3493,3072,8192,True),
    ("MOSS_qkv_1061", 1061,9216,3072,True),
    ("MOSS_proj_1061", 1061,3072,3072,True),
    ("MOSS_up_1061", 1061,16384,3072,True),
    ("MOSS_down_1061", 1061,3072,8192,True),
]
CANDIDATES = {0:"P2",1:"lookahead_xor",2:"rolling_xor",3:"lookahead_pad",4:"rolling_pad",
              5:"wide_m_xor_u4",6:"wide_m_pad_u2",7:"wide_n_xor_u4",8:"wide_n_pad_u2",9:"wide_mn_xor_u4",10:"p2_lds_only"}
POINTERS = [ctypes.c_void_p] * 9
INTEGERS = [ctypes.c_int] * 9

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def vram_used():
    p = Path("/sys/class/drm/card1/device/mem_info_vram_used")
    return int(p.read_text()) if p.is_file() else None

def load_library(path, candidate):
    lib = ctypes.CDLL(str(path))
    name = "rdna2_int8_gemm_v4_tuned_launch" if candidate else "rdna2_int8_gemm_launch"
    fn = getattr(lib,name)
    fn.argtypes = POINTERS + INTEGERS + ([ctypes.c_int] if candidate else []) + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return lib, fn

def read_telemetry():
    dev = Path("/sys/class/drm/card1/device")
    item = {"time_unix":time.time()}
    for field,name in (("busy_percent","gpu_busy_percent"),("vram_bytes","mem_info_vram_used")):
        try:item[field]=int((dev/name).read_text().strip())
        except (OSError,ValueError):pass
    for hwmon in (dev/"hwmon").glob("hwmon*"):
        for freq in hwmon.glob("freq*_input"):
            try:
                label=freq.with_name(freq.name.replace("_input","_label")).read_text().strip()
                if label.lower()=="sclk":item["sclk_mhz"]=int(freq.read_text())/1e6
            except (OSError,ValueError):pass
        for power in hwmon.glob("power*_average"):
            try:item["power_w"]=int(power.read_text())/1e6
            except (OSError,ValueError):pass
    return item

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", default=str(ROOT/"src/librdna2_diffusion.so"))
    p.add_argument("--reference-library", default=str(ROOT/"results/v4_p2_reference/librdna2_diffusion.so"))
    p.add_argument("--candidates", default="1,2,3,4")
    p.add_argument("--shapes", default="")
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--guards-only", action="store_true")
    p.add_argument("--scalar-b", action="store_true", help="Use scalar weight scale in timed rows")
    p.add_argument("--with-bias", action="store_true", help="Include bias in both timed epilogues")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ensure_upstream_readonly()
    out = Path(args.out).resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Output must stay in the dedicated workspace")
    env = runtime_environment(out.parent/"runtime")
    before = vram_used()
    if before is not None and before >= 100*1024**2:
        raise RuntimeError(f"Exclusive GPU preflight failed: {before/1024**2:.1f} MiB")
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    ids = [int(x) for x in args.candidates.split(",")]
    if not ids or any(x not in CANDIDATES for x in ids):
        raise ValueError("Candidate ID is outside the compiled v4 range")
    shape_names = {x for x in args.shapes.split(",") if x}
    shapes = [s for s in SHAPES if not shape_names or s[0] in shape_names]
    if shape_names and shape_names != {s[0] for s in shapes}:
        raise ValueError("Unknown shape name")
    if args.blocks < 2 or args.reps < 1:
        raise ValueError("At least two blocks and one repetition are required")
    library, reference = Path(args.library).resolve(), Path(args.reference_library).resolve()
    libs = [load_library(reference,False),load_library(library,True)]
    p2, v4 = libs[0][1], libs[1][1]
    paths = [library,reference,ROOT/"src/rdna2_diffusion.hip",ROOT/"src/rdna2_gemm_v4.inc",ROOT/"src/rdna2_gemm_wide_v4.inc",ROOT/"src/rdna2_gemm_lds_only_v4.inc"]
    provenance = {str(path):sha(path) for path in paths}
    result = {"kind":"preallocated_operator_abba_not_e2e","torch":str(torch.__version__),
              "hip":torch.version.hip,"device":torch.cuda.get_device_name(),
              "provenance":provenance,"environment":env,"vram_before_bytes":before,
              "candidates":{str(i):CANDIDATES[i] for i in ids},
              "timing_epilogue":{"scalar_b":args.scalar_b,"has_bias":args.with_bias},
              "guards":[],"rows":[],"pass":False,
              "scratch_protocol":"Raw C ABI allocates no scratch. No C++ extension loaded; persistent C++ scratch is absent.",
              "start_time_unix":time.time()}
    def save():
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp = out.with_suffix(out.suffix+".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n")
        tmp.replace(out)
    def equal(a,b):
        return bool(torch.equal(a.view(torch.uint8),b.view(torch.uint8)))
    def pointer(t):
        return t.data_ptr() if t is not None else None
    def call(fn, tensors, shape, scalar=False, bias=False, residual=False, sf=False,
             dt=0, split=1, candidate=None):
        M,N,K=shape
        A,B,C,sa,sb,b,r,rs,ws=tensors
        argv=[pointer(t) for t in tensors] + [M,N,K,int(scalar),int(bias),int(residual),int(sf),dt,split]
        if candidate is not None:
            argv += [candidate]
        rc=fn(*argv,ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream)))
        if rc:
            raise RuntimeError(f"launch rc={rc} shape={shape} candidate={candidate}")
    def data(M,N,K,scalar=False,dt=0):
        a=torch.randint(-128,128,(M,K),device="cuda",dtype=torch.int8)
        b=torch.randint(-128,128,(N,K),device="cuda",dtype=torch.int8)
        sa=torch.rand(M,device="cuda",dtype=torch.float32)*0.03+0.0001
        sb=torch.rand(1 if scalar else N,device="cuda",dtype=torch.float32)*0.03+0.0001
        bias=torch.randn(N,device="cuda",dtype=torch.float32)
        residual=torch.randn(M,N,device="cuda",dtype=torch.float32)
        rs=torch.rand(N,device="cuda",dtype=torch.float32)
        dtype=(torch.float32,torch.float16,torch.bfloat16)[dt]
        c0=torch.empty(M,N,device="cuda",dtype=dtype)
        c1=torch.empty_like(c0)
        ws=torch.empty(2*M*N,device="cuda",dtype=torch.int32)
        return (a,b,c0,sa,sb,bias,residual,rs,ws),(a,b,c1,sa,sb,bias,residual,rs,ws)
    def cleanup():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    def abba(fa,fb):
        samples=[]
        stop=threading.Event()
        def collect():
            while not stop.is_set():
                samples.append(read_telemetry())
                stop.wait(0.05)
        sampler=threading.Thread(target=collect,daemon=True)
        sampler.start()
        for _ in range(args.warmup):
            fa();fb()
        torch.cuda.synchronize()
        events=[torch.cuda.Event(enable_timing=True) for _ in range(8)]
        raw=[]
        for block in range(args.blocks):
            order="ABBA" if block%2==0 else "BAAB"
            times={"A":[],"B":[]}
            for j,mode in enumerate(order):
                events[2*j].record()
                f=fa if mode=="A" else fb
                for _ in range(args.reps):f()
                events[2*j+1].record()
            torch.cuda.synchronize()
            for j,mode in enumerate(order):
                times[mode].append(events[2*j].elapsed_time(events[2*j+1])/args.reps)
            am,bm=statistics.mean(times["A"]),statistics.mean(times["B"])
            raw.append({"block":block,"order":order,"a_slots_ms":times["A"],
                        "b_slots_ms":times["B"],"a_ms":am,"b_ms":bm,"ratio":am/bm})
        stop.set()
        sampler.join(timeout=1.0)
        am=statistics.median(x["a_ms"] for x in raw)
        bm=statistics.median(x["b_ms"] for x in raw)
        return {"blocks":args.blocks,"reps_per_slot":args.reps,"a_median_ms":am,"b_median_ms":bm,
                "speedup":am/bm,"paired_ratio_median":statistics.median(x["ratio"] for x in raw),
                "b_block_wins":sum(x["b_ms"]<x["a_ms"] for x in raw),"raw_blocks":raw,
                "telemetry_samples":samples,
                "sampled_sclk_mhz_median":statistics.median(x["sclk_mhz"] for x in samples if "sclk_mhz" in x) if any("sclk_mhz" in x for x in samples) else None}

    try:
        # All actual epilogues, odd M/N tails, K32 fallback, residual, low precision, Split-K.
        for M,N,K in [(17,19,64),(129,133,192),(31,67,96)]:
            for scalar in (False,True):
                t0,t1=data(M,N,K,scalar)
                for hb in (False,True):
                    for sf in (False,True):
                        kw=dict(scalar=scalar,bias=hb,sf=sf)
                        call(p2,t0,(M,N,K),**kw)
                        for candidate in ids:
                            call(v4,t1,(M,N,K),candidate=candidate,**kw)
                            ok=equal(t0[2],t1[2])
                            row={"shape":[M,N,K],"candidate":candidate,"scalar":scalar,
                                 "bias":hb,"separate_fma":sf,"bitwise_eq":ok}
                            result["guards"].append(row)
                            if not ok:raise AssertionError(row)
                if M==17 and not scalar:
                    # Independent int64 CPU accumulation, avoiding comparison-only correctness.
                    acc=t0[0].cpu().to(torch.int64) @ t0[1].cpu().to(torch.int64).T
                    ref=acc.to(torch.float32)*(t0[3].cpu()[:,None]*t0[4].cpu()[None,:])
                    for candidate in ids:
                        call(v4,t1,(M,N,K),candidate=candidate,sf=True)
                        ok=equal(t1[2].cpu(),ref)
                        row={"candidate":candidate,"independent_int64_reference":True,"bitwise_eq":ok}
                        result["guards"].append(row)
                        if not ok:raise AssertionError(row)
                del t0,t1
            cleanup()
        for dt,hr,split in [(0,True,1),(1,False,1),(2,False,1),(0,False,2)]:
            t0,t1=data(65,67,128,dt=dt)
            for candidate in ids:
                kw=dict(dt=dt,residual=hr,split=split)
                call(p2,t0,(65,67,128),**kw)
                call(v4,t1,(65,67,128),candidate=candidate,**kw)
                ok=equal(t0[2],t1[2])
                row={"candidate":candidate,"dtype_id":dt,"residual":hr,"split_k":split,"fallback_bitwise_eq":ok}
                result["guards"].append(row)
                if not ok:raise AssertionError(row)
            del t0,t1
            cleanup()
        # Invalid inputs must return before a GPU access.
        for candidate,M,N,K,expected in [
            (11,1,1,64,-2),(1,0,1,64,-1),(1,1,1,48,-1),(1,1,1,131072,-1),
            (1,2147483647,128,64,-1),(1,128,2147483647,64,-1),
            # Rounded wide-grid global work-item counts would exceed UINT32_MAX.
            # These valid host dimensions must reject before touching dummy pointers.
            (5,1,2147483392,64,-1),(6,1,2147483392,64,-1),
            (7,2147483392,1,64,-1),(8,2147483392,1,64,-1),
            (9,1,2147483392,64,-1),(9,2147483392,1,64,-1)]:
            dummy=[ctypes.c_void_p(16)]*9
            rc=v4(*dummy,M,N,K,0,0,0,0,0,1,candidate,None)
            row={"invalid":[candidate,M,N,K],"rc":rc,"expected":expected}
            result["guards"].append(row)
            if rc!=expected:raise AssertionError(row)
        save()
        if not args.guards_only:
            for name,M,N,K,sf in shapes:
                t0,t1=data(M,N,K,args.scalar_b)
                # Retain only the requested bias; residual and Split-K are absent.
                t0=(*t0[:5],t0[5] if args.with_bias else None,None,None,None)
                t1=(*t1[:5],t1[5] if args.with_bias else None,None,None,None)
                for candidate in ids:
                    cleanup()
                    fa=lambda:call(p2,t0,(M,N,K),sf=sf,scalar=args.scalar_b,bias=args.with_bias)
                    fb=lambda:call(v4,t1,(M,N,K),sf=sf,scalar=args.scalar_b,bias=args.with_bias,candidate=candidate)
                    fa();fb()
                    if not equal(t0[2],t1[2]):
                        raise AssertionError((name,candidate,"pre-bitwise"))
                    stats=abba(fa,fb)
                    fa();fb()
                    ok=equal(t0[2],t1[2])
                    row={"name":name,"shape":[M,N,K],"candidate":candidate,"candidate_name":CANDIDATES[candidate],
                         "separate_fma":sf,"scalar_b":args.scalar_b,"has_bias":args.with_bias,"bitwise_eq":ok,
                         "a_tops":2*M*N*K/(stats["a_median_ms"]*1e9),
                         "b_tops":2*M*N*K/(stats["b_median_ms"]*1e9),
                         "peak_alloc_mib":torch.cuda.max_memory_allocated()/1024**2,**stats}
                    result["rows"].append(row)
                    save()
                    print(json.dumps({k:v for k,v in row.items() if k not in ("raw_blocks","telemetry_samples")}),flush=True)
                    if not ok:raise AssertionError((name,candidate,"post-bitwise"))
                del t0,t1,fa,fb
                cleanup()
        result["provenance_stable"]={str(path):sha(path)==provenance[str(path)] for path in paths}
        if not all(result["provenance_stable"].values()):
            raise RuntimeError("Source or binary changed during run")
        result["pass"]=True
    except Exception as exc:
        result["failure"]={"type":type(exc).__name__,"message":str(exc)}
        raise
    finally:
        result["finish_time_unix"]=time.time()
        result["vram_in_process_end_bytes"]=vram_used()
        result["end_note"]="Owner checks VRAM below 50 MiB after this process exits."
        save()
    print(json.dumps({"pass":result["pass"],"guard_count":len(result["guards"]),
                      "row_count":len(result["rows"]),"out":str(out)}),flush=True)

if __name__=="__main__":
    main()
