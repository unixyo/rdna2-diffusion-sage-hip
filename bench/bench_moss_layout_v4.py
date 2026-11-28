#!/usr/bin/env python3
"""Proposed exact MOSS output-layout experiment; no inference source mutation.

Both arms call frozen P2 Sage v3. Only output storage layout changes. The timed
consumer includes the real upstream transpose(1,2).reshape(B,S,H*D), so output
materialization is not accidentally omitted from this microbenchmark.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment


def describe(x):
    return {"shape": list(x.shape), "stride": list(x.stride()),
            "dtype": str(x.dtype), "storage_offset": x.storage_offset()}


def main():
    ensure_upstream_readonly()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[37, 210, 1061, 3493, 3666])
    ap.add_argument("--layouts", nargs="+", choices=("mixed_qkv", "dense_bshd"), default=["mixed_qkv"])
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--reps", type=int, default=8)
    cfg = ap.parse_args()
    cfg.out = cfg.out.resolve()
    if not cfg.out.is_relative_to(ROOT) or cfg.blocks < 1 or cfg.reps < 1 or min(cfg.lengths) < 1:
        ap.error("Output must be in the dedicated repository; all counts must be positive")
    runtime_environment(cfg.out)
    import torch
    import rdna2_hip_ops as hops
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    report = {
        "schema_version": 1,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": "alternating ABBA/BAAB; every slot retained; both attention and upstream output reshape timed",
        "arithmetic": "frozen P2 Sage v3 in both arms; logical output identical, physical output storage changes",
        "input_scope": "synthetic values with actual-model-inspired Q/K fresh BSHD and V fused-QKV slice; full-model 0-ULP is separate",
        "library": hops.library_metadata(),
        "rows": [],
    }
    for length in cfg.lengths:
        for layout in cfg.layouts:
            q, k = (torch.randn(1, length, 24, 128, device="cuda", dtype=torch.float32).permute(0, 2, 1, 3)
                    for _ in range(2))
            packed = None
            if layout == "mixed_qkv":
                packed = torch.randn(1, length, 3 * 24 * 128, device="cuda", dtype=torch.float32)
                v = packed[..., 2 * 24 * 128:].view(1, length, 24, 128).permute(0, 2, 1, 3)
            else:
                v = torch.randn(1, length, 24, 128, device="cuda", dtype=torch.float32).permute(0, 2, 1, 3)

            def execute(bshd_output):
                value = hops.hip_sage_attention_strided(q, k, v, scale=128 ** -0.5,
                                                       causal=False, bshd_output=bshd_output)
                if value is None:
                    raise AssertionError("Supported MOSS case fell back")
                return value.transpose(1, 2).reshape(1, length, 24 * 128)

            raw_a = hops.hip_sage_attention_strided(q, k, v, bshd_output=False)
            raw_b = hops.hip_sage_attention_strided(q, k, v, bshd_output=True)
            if raw_a is None or raw_b is None:
                raise AssertionError("Supported MOSS layout fell back")
            raw_descriptors = {"a": describe(raw_a), "b": describe(raw_b)}
            a, b = execute(False), execute(True)
            exact = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            if not exact or not finite:
                raise AssertionError(("Output layout 0-ULP/finite gate", length, layout))
            shared_a = raw_a.transpose(1, 2).reshape(1, length, 24 * 128)
            shared_b = raw_b.transpose(1, 2).reshape(1, length, 24 * 128)
            consumer_aliases = {"a": shared_a.data_ptr() == raw_a.data_ptr(),
                                "b": shared_b.data_ptr() == raw_b.data_ptr()}
            if consumer_aliases["a"] or not consumer_aliases["b"]:
                raise AssertionError(("Unexpected output-copy contract", consumer_aliases))
            row = {"length": length, "layout": layout, "q": describe(q), "k": describe(k), "v": describe(v),
                   "raw_output": raw_descriptors, "consumer_aliases_input_storage": consumer_aliases,
                   "bitwise_equal": exact, "finite": finite, "blocks": []}
            del a, b, raw_a, raw_b, shared_a, shared_b
            for block in range(cfg.blocks):
                order = (False, True, True, False) if block % 2 == 0 else (True, False, False, True)
                slots = []
                for candidate in order:
                    hops.release_cpp_scratch()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    value = execute(candidate)
                    torch.cuda.synchronize()
                    cold_ms = 1000 * (time.perf_counter() - started)
                    del value
                    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    started = time.perf_counter()
                    start_event.record()
                    for _ in range(cfg.reps):
                        value = execute(candidate)
                    end_event.record()
                    torch.cuda.synchronize()
                    wall_ms = 1000 * (time.perf_counter() - started) / cfg.reps
                    slots.append({"candidate": candidate, "cold_wall_ms": cold_ms,
                                  "steady_gpu_ms": start_event.elapsed_time(end_event) / cfg.reps,
                                  "steady_wall_ms": wall_ms,
                                  "peak_alloc_mib": torch.cuda.max_memory_allocated() / 1048576,
                                  "scratch_mib": sum(x[8] for x in hops.cpp_scratch_snapshot()) / 1048576})
                    del value
                am = statistics.mean(x["steady_gpu_ms"] for x in slots if not x["candidate"])
                bm = statistics.mean(x["steady_gpu_ms"] for x in slots if x["candidate"])
                row["blocks"].append({"block": block, "a_ms": am, "b_ms": bm, "ratio": am / bm, "slots": slots})
            row.update(a_median_ms=statistics.median(x["a_ms"] for x in row["blocks"]),
                       b_median_ms=statistics.median(x["b_ms"] for x in row["blocks"]),
                       paired_ratio_median=statistics.median(x["ratio"] for x in row["blocks"]),
                       candidate_wins=sum(x["b_ms"] < x["a_ms"] for x in row["blocks"]))
            report["rows"].append(row)
            (cfg.out / "layout_micro.json").write_text(json.dumps(report, indent=2) + "\n")
            print("MOSS_LAYOUT_MICRO", json.dumps({k: row[k] for k in
                  ("length", "layout", "bitwise_equal", "a_median_ms", "b_median_ms", "paired_ratio_median", "candidate_wins")}), flush=True)
            del q, k, v, packed
            hops.release_cpp_scratch()
            torch.cuda.empty_cache()
    report["scratch_after_release"] = hops.cpp_scratch_snapshot()
    if report["scratch_after_release"]:
        raise AssertionError("Scratch registry was not released")
    (cfg.out / "layout_micro.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
