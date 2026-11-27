#!/usr/bin/env python3
"""One bounded, interleaved GPU recheck of three uncertain GEMM dispatches.

Run only through the single local GPU owner. No source or binary is rebuilt.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
import torch
sys.path.insert(0, str(ROOT / "src"))
import rdna2_hip_ops as hops

SHAPES = (
    ("Qwen_proj_2400", 2400, 4096, 4096, False),
    ("Qwen_down_4964", 4964, 4096, 12288, False),
    ("MOSS_down_3493", 3493, 3072, 8192, True),
)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def same_bits(a, b):
    return a is not None and a.shape == b.shape and a.dtype == b.dtype and bool(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

def percentile(values, frac):
    values = sorted(values)
    point = (len(values) - 1) * frac
    lower = int(point)
    return values[lower] + (values[min(lower + 1, len(values)-1)] - values[lower]) * (point-lower)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/v3_gemm_focused_recheck.json"))
    ap.add_argument("--build-report", default=str(ROOT / "results/v3_build/actual_shape_build.json"))
    ap.add_argument("--blocks", type=int, default=24)
    args = ap.parse_args()
    if args.blocks < 4 or args.blocks % 2:
        raise ValueError("--blocks must be an even integer >=4")
    torch.set_num_threads(2)
    torch.manual_seed(20261127)
    report_path = Path(args.build_report).resolve()
    report = json.loads(report_path.read_text())
    if not report["pass"]:
        raise RuntimeError("Production build report failed")
    row = next(x for x in report["hip"] if Path(x["source"]["path"]).name == "rdna2_diffusion.hip")
    production = {
        "name": "production", "source": row["source"]["path"],
        "source_sha256": row["source"]["sha256"],
        "library": row["binary"]["path"], "library_sha256": row["binary"]["sha256"],
    }
    baseline = next(v for v in json.loads((HERE / "build_results.json").read_text())["variants"]
                    if v["name"] == "baseline")
    if not baseline["pass"]:
        raise RuntimeError("Baseline build report failed")
    libraries = {}
    for variant in (baseline, production):
        for field in ("source", "library"):
            if digest(variant[field]) != variant[field + "_sha256"]:
                raise RuntimeError("Source/library provenance mismatch: " + variant["name"] + " " + field)
        hops._SO_PATH = Path(variant["library"])
        hops._LIB = None
        libraries[variant["name"]] = hops._get_lib()
    result = {
        "kind": "focused_operator_recheck_not_e2e",
        "method": "24 balanced ABBA/BAAB blocks by default; one launch/event sample; no samples removed",
        "limitations": [
            "GPU event spans include API submission gaps and output allocation.",
            "Per-block pairing reduces slow drift; no clock/temperature telemetry is captured.",
            "One run does not establish model E2E benefit or a hardware peak.",
        ],
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
        "build_report": {"path": str(report_path), "sha256": digest(report_path)},
        "variants": [baseline, production], "guards": [], "rows": [],
    }
    out = Path(args.out)
    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
    gemm = hops._ctypes_int8_gemm_dequant
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for name, M, N, K, sf in SHAPES:
        a = torch.randint(-127, 127, (M, K), dtype=torch.int8, device="cuda")
        w = torch.randint(-127, 127, (N, K), dtype=torch.int8, device="cuda")
        sa = torch.rand(M, device="cuda") * .05
        sb = torch.rand(N, device="cuda") * .05
        def launch(which):
            hops._LIB = libraries[which]
            return gemm(a, w, sa, sb, separate_fma=sf)
        ref = launch("baseline")
        candidate = launch("production")
        torch.cuda.synchronize()
        guard = {"name": name, "shape": [M, N, K], "separate_fma": sf,
                 "bitwise_eq": same_bits(candidate, ref)}
        result["guards"].append(guard)
        if not guard["bitwise_eq"]:
            save()
            raise AssertionError(guard)
        del candidate
        for _ in range(8):
            launch("baseline")
            launch("production")
        torch.cuda.synchronize()
        raw = {"baseline": [], "production": []}
        blocks = []
        # Shuffle equal counts of each order. Every block has two samples of
        # each variant and mirrored order, reducing a one-sided thermal drift.
        orders = [("baseline", "production", "production", "baseline"),
                  ("production", "baseline", "baseline", "production")] * (args.blocks // 2)
        random.Random(20261127).shuffle(orders)
        for block_index, order in enumerate(orders):
            samples = []
            for which in order:
                hops._LIB = libraries[which]
                start.record()
                output = gemm(a, w, sa, sb, separate_fma=sf)
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)
                raw[which].append(elapsed)
                samples.append({"variant": which, "ms": elapsed})
                del output
            medians = {which: statistics.median(s["ms"] for s in samples if s["variant"] == which)
                       for which in libraries}
            blocks.append({"index": block_index, "order": list(order), "samples": samples,
                           "median_ms": medians, "speedup": medians["baseline"] / medians["production"]})
        candidate = launch("production")
        torch.cuda.synchronize()
        post = {"name": name, "stage": "after_timing", "bitwise_eq": same_bits(candidate, ref)}
        result["guards"].append(post)
        if not post["bitwise_eq"]:
            save()
            raise AssertionError(post)
        medians = {which: statistics.median(raw[which]) for which in libraries}
        ratios = [b["speedup"] for b in blocks]
        item = {
            "name": name, "M": M, "N": N, "K": K, "separate_fma": sf,
            "median_ms": medians,
            "aggregate_median_speedup": medians["baseline"] / medians["production"],
            "paired_median_speedup": statistics.median(ratios),
            "paired_speedup_p10_p90": [percentile(ratios, .1), percentile(ratios, .9)],
            "blocks_production_faster": sum(x > 1 for x in ratios),
            "blocks_count": len(blocks), "raw_ms": raw, "blocks": blocks,
        }
        result["rows"].append(item)
        print(json.dumps({k: v for k, v in item.items() if k not in ("raw_ms", "blocks")}), flush=True)
        save()
        del ref, candidate, a, w, sa, sb
    result["pass"] = True
    save()

if __name__ == "__main__":
    main()
