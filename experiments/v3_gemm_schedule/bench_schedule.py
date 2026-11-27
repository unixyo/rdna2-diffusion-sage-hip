#!/usr/bin/env python3
"""Owner-run serial GPU A/B for inactive GEMM scheduling candidates (never an E2E claim)."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch
sys.path.insert(0, str(ROOT / "src"))
import rdna2_hip_ops as hops

SHAPES = [
    ("Qwen_proj_2400", 2400, 4096, 4096),
    ("Qwen_up_4964", 4964, 24576, 4096),
    ("Qwen_down_4964", 4964, 4096, 12288),
    ("MOSS_up_1061", 1061, 16384, 3072),
    ("MOSS_down_1061", 1061, 3072, 8192),
]
ADOPTED_EXTRA_SHAPES = [
    ("Qwen_up_2400", 2400, 24576, 4096),
    ("Qwen_down_2400", 2400, 4096, 12288),
    ("MOSS_up_3493", 3493, 16384, 3072),
    ("MOSS_down_3493", 3493, 3072, 8192),
]

def bitwise_equal(a, b):
    return a is not None and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))

def latency(fn, warmup, iters):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    values = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end))
    return values

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/v3_gemm_schedule_bench.json"))
    ap.add_argument("--iters", type=int, default=9)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--include-swizzle", action="store_true")
    ap.add_argument("--adopted-only", action="store_true", help="Compare only baseline and the selected production source snapshot")
    ap.add_argument("--production", action="store_true", help="With --adopted-only, validate the actual src library against the selected build report")
    ap.add_argument("--build-report", default=str(ROOT / "results/v3_build/final_build.json"),
                    help="Production source/binary provenance JSON; used only with --production")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261127)
    build = json.loads((HERE / "build_results.json").read_text())
    if args.include_swizzle:
        swizzle = json.loads((HERE / "swizzle_build_results.json").read_text())
        build["variants"].extend(swizzle["variants"])
        build["swizzle_hypothesis"] = swizzle["hypothesis"]
    if args.adopted_only:
        if args.include_swizzle:
            raise ValueError("--adopted-only and --include-swizzle are mutually exclusive")
        if args.production:
            report_path = Path(args.build_report).resolve()
            report_bytes = report_path.read_bytes()
            provenance = json.loads(report_bytes)
            build["production_build_report"] = {
                "path": str(report_path), "sha256": hashlib.sha256(report_bytes).hexdigest(),
            }
            row = next(item for item in provenance["hip"] if Path(item["source"]["path"]).name == "rdna2_diffusion.hip")
            adopted = {
                "name": "production_dispatch", "source": row["source"]["path"],
                "source_sha256": row["source"]["sha256"], "library": row["binary"]["path"],
                "library_sha256": row["binary"]["sha256"], "kernel_count": row["resources"]["kernel_count"],
                "pass": provenance["pass"] and row["resources"]["pass"],
            }
            for field in ("source", "library"):
                if hashlib.sha256(Path(adopted[field]).read_bytes()).hexdigest() != adopted[field + "_sha256"]:
                    raise RuntimeError("Production artifact changed since " + str(report_path) + ": " + field)
        else:
            adopted = json.loads((HERE / "adopted_dispatch_build.json").read_text())
        if not adopted.get("pass"):
            raise RuntimeError("The selected dispatch must pass its CPU build gate first")
        build["variants"] = [v for v in build["variants"] if v["name"] == "baseline"] + [adopted]
    elif args.production:
        raise ValueError("--production requires --adopted-only")
    candidates = [v for v in build["variants"] if v["pass"]]
    libraries = {}
    for v in candidates:
        hops._SO_PATH = Path(v["library"])
        hops._LIB = None
        libraries[v["name"]] = hops._get_lib()
    if "baseline" not in libraries:
        raise RuntimeError("A zero-spill baseline library is required")
    def select(name):
        hops._LIB = libraries[name]
    gemm = hops._ctypes_int8_gemm_dequant
    result = {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
              "kind": "operator_microbenchmark_not_e2e", "build": build, "guards": [], "rows": []}
    out = Path(args.out)
    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2)+"\n")

    # All compiled epilogue modes plus K32/tail/Split-K paths must remain bitwise identical.
    for M,N,K in [(129,130,96), (64,130,8192)]:
        a=torch.randint(-128,128,(M,K),dtype=torch.int8,device="cuda")
        w=torch.randint(-128,128,(N,K),dtype=torch.int8,device="cuda")
        sa=torch.rand(M,device="cuda")*.01
        sb=torch.rand(N,device="cuda")*.01
        bias=torch.randn(N,device="cuda")
        residual=torch.randn(M,N,device="cuda")
        rs=torch.rand(N,device="cuda")
        cases = [
            {"separate_fma":False},
            {"separate_fma":True},
            {"bias":bias, "separate_fma":True},
            {"residual":residual,"residual_scale":rs,"separate_fma":True},
            {"out_dtype":torch.float16},
            {"out_dtype":torch.bfloat16},
        ]
        for case_index,kwargs in enumerate(cases):
            select("baseline")
            ref=gemm(a,w,sa,sb,**kwargs)
            for name in libraries:
                select(name)
                y=gemm(a,w,sa,sb,**kwargs)
                row={"variant":name,"M":M,"N":N,"K":K,"case":case_index,
                     "bitwise_eq":bool(y is not None and bitwise_equal(y,ref))}
                if not row["bitwise_eq"]:
                    result["guards"].append(row);save()
                    raise AssertionError(row)
                for _ in range(16):
                    assert bitwise_equal(y,gemm(a,w,sa,sb,**kwargs)),("repeatability",row)
                row["repeat_equal_16"]=True
                result["guards"].append(row)
        # Scalar weight scales and bias follow their own dispatch branches.
        select("baseline")
        scalar=torch.rand(1,device="cuda")*.01
        ref=gemm(a,w,sa,scalar,bias=bias,separate_fma=True)
        for name in libraries:
            select(name)
            y=gemm(a,w,sa,scalar,bias=bias,separate_fma=True)
            row={"variant":name,"shape":[M,N,K],"scalar_bias_eq":bool(bitwise_equal(y,ref))}
            result["guards"].append(row)
            assert row["scalar_bias_eq"],row
    save()

    shapes = SHAPES + ADOPTED_EXTRA_SHAPES if args.adopted_only else SHAPES
    for label,M,N,K in shapes:
        timing_sf = label in ("MOSS_up_3493", "MOSS_down_3493")
        a=torch.randint(-127,127,(M,K),dtype=torch.int8,device="cuda")
        w=torch.randint(-127,127,(N,K),dtype=torch.int8,device="cuda")
        sa=torch.rand(M,device="cuda")*.05
        sb=torch.rand(N,device="cuda")*.05
        select("baseline")
        ref=gemm(a,w,sa,sb,separate_fma=timing_sf)
        stats={name:[] for name in libraries}
        exact={}
        for name in libraries:
            select(name)
            y=gemm(a,w,sa,sb,separate_fma=timing_sf)
            exact[name]=bool(bitwise_equal(y,ref))
            assert exact[name],(label,name)
        if args.adopted_only:
            # Exercise the optimized dispatch at real dimensions with the exact
            # epilogue, including scalar/per-column weight scale and bias.
            bias = torch.randn(N, device="cuda")
            for scalar in (False, True):
                exact_sb = sb[:1].clone() if scalar else sb
                select("baseline")
                strict_ref = gemm(a, w, sa, exact_sb, bias=bias, separate_fma=True)
                for name in libraries:
                    select(name)
                    strict_y = gemm(a, w, sa, exact_sb, bias=bias, separate_fma=True)
                    guard = {"variant": name, "shape": [M,N,K], "exact_epilogue": True,
                             "scalar_b": scalar, "bias": True,
                             "bitwise_eq": bool(bitwise_equal(strict_y, strict_ref))}
                    result["guards"].append(guard)
                    if not guard["bitwise_eq"]:
                        save()
                        raise AssertionError(guard)
                del strict_ref, strict_y
            del bias
        for round_index in range(args.rounds):
            order=list(libraries)
            random.Random(20261127+round_index).shuffle(order)
            for name in order:
                select(name)
                stats[name].extend(latency(lambda:gemm(a,w,sa,sb,separate_fma=timing_sf),3,args.iters))
        base=statistics.median(stats["baseline"])
        for name,values in stats.items():
            med=statistics.median(values)
            row={"name":label,"variant":name,"M":M,"N":N,"K":K,"separate_fma":timing_sf,
                 "median_ms":med,"baseline_ms":base,"speedup":base/med,
                 "tops":2*M*N*K/(med*1e9),"bitwise_eq":exact[name],
                 "max_abs":0.0,"raw_ms":values}
            result["rows"].append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="raw_ms"}),flush=True)
        save()
    result["pass"]=True
    save()

if __name__=="__main__":
    main()
