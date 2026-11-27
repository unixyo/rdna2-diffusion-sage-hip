#!/usr/bin/env python3
"""Bounded owner-run GEMM probe for dominant shapes missed by the first dispatch."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = (
    ("Qwen_up_2400", 2400, 24576, 4096, False, 224),
    ("Qwen_down_2400", 2400, 4096, 12288, False, 224),
    ("MOSS_up_3493", 3493, 16384, 3072, True, 168),
    ("MOSS_down_3493", 3493, 3072, 8192, True, 168),
)
DEFAULT_VARIANTS = ("baseline", "unroll2", "swizzle_unroll4")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/v3_gemm_actual_shapes.json")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=9)
    args = ap.parse_args()
    if args.rounds < 1 or args.iters < 1:
        ap.error("rounds and iters must be positive")
    # This module activates the upstream read-only launcher before torch import.
    from bench_schedule import torch, hops, latency, bitwise_equal
    torch.set_num_threads(2)
    torch.manual_seed(20261127)
    builds = [json.loads((HERE / name).read_text()) for name in ("build_results.json", "swizzle_build_results.json")]
    available = {row["name"]: row for b in builds for row in b["variants"]}
    selected = [available[name] for name in DEFAULT_VARIANTS]
    libraries = {}
    for row in selected:
        if not row["pass"]:
            raise RuntimeError("CPU build gate failed: " + row["name"])
        path = Path(row["library"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["library_sha256"]:
            raise RuntimeError("Candidate binary changed: " + row["name"])
        hops._SO_PATH = path
        hops._LIB = None
        libraries[row["name"]] = hops._get_lib()
    # Explicit ctypes call: no C++ extension load or current production manifest.
    gemm = hops._ctypes_int8_gemm_dequant
    def select(name):
        hops._LIB = libraries[name]
    result = {
        "kind": "profile_bounded_operator_probe_not_E2E", "pass": False,
        "variants": selected, "cases": [], "guards": [],
        "profile_evidence": {
            "qwen": "results/v3_qwen_profile/profile_2_hip_full_sage_v3.json",
            "moss": "owner-reported final MOSS profile: M3493 up/down each168 calls",
        },
        "notes": [
            "Only two dominant missed MLP shapes per model; no new kernel or production source change.",
            "Qwen timings use separate_fma=False to match its existing baseline epilogue; MOSS uses True.",
            "Both epilogue settings and bias/scalar scale are also checked against the frozen baseline.",
            "No activation/quantization/conversion timing is included.",
        ],
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
    }
    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2)+"\n")
    try:
        for label,m,n,k,sf,calls in CASES:
            a=torch.randint(-128,128,(m,k),device="cuda",dtype=torch.int8)
            w=torch.randint(-128,128,(n,k),device="cuda",dtype=torch.int8)
            sa=torch.rand(m,device="cuda")*.01
            sb=torch.rand(n,device="cuda")*.01
            bias=torch.randn(n,device="cuda")
            def invoke(name, separate=sf, use_bias=False, scalar=False):
                select(name)
                return gemm(a,w,sa,sb[:1] if scalar else sb,bias=bias if use_bias else None,separate_fma=separate)
            for separate,use_bias,scalar in ((False,False,False),(True,False,False),(True,True,False),(True,True,True)):
                ref=invoke("baseline",separate,use_bias,scalar)
                for name in DEFAULT_VARIANTS:
                    y=invoke(name,separate,use_bias,scalar)
                    row={"shape":[m,n,k],"variant":name,"separate_fma":separate,"bias":use_bias,
                         "scalar_b":scalar,"bitwise_eq":bitwise_equal(y,ref)}
                    result["guards"].append(row)
                    if not row["bitwise_eq"]:
                        save()
                        raise AssertionError(row)
                del ref,y
            ref=invoke("baseline")
            timings={name:[] for name in DEFAULT_VARIANTS}
            for round_index in range(args.rounds):
                order=list(DEFAULT_VARIANTS)
                random.Random(20261127+round_index).shuffle(order)
                for name in order:
                    timings[name].extend(latency(lambda name=name:invoke(name),3,args.iters))
            base=statistics.median(timings["baseline"])
            case={"name":label,"shape":[m,n,k],"separate_fma":sf,"observed_calls":calls,"rows":[]}
            for name in DEFAULT_VARIANTS:
                y=invoke(name)
                row={"variant":name,"median_ms":statistics.median(timings[name]),
                     "raw_ms":timings[name],"bitwise_eq":bitwise_equal(y,ref)}
                row["speedup"]=base/row["median_ms"]
                row["tops"]=2*m*n*k/(row["median_ms"]*1e9)
                row["max_abs"]=float((y-ref).abs().max().item())
                case["rows"].append(row)
                if not row["bitwise_eq"]:
                    save()
                    raise AssertionError(row)
            result["cases"].append(case)
            save()
            print(json.dumps({**case,"rows":[{key:value for key,value in row.items() if key!="raw_ms"} for row in case["rows"]]}),flush=True)
            del a,w,sa,sb,bias,ref,y
        result["pass"]=True
    except Exception:
        result["failure"]=traceback.format_exc()
        raise
    finally:
        save()

if __name__=="__main__":
    main()
