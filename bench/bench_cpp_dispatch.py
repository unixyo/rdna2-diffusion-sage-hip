#!/usr/bin/env python3
"""Owner-run serial comparison of the real C++ and ctypes GEMM APIs; no E2E claim."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SHAPES = (
    ("small", 64, 128, 64),
    ("deep_splitk_unaligned_n", 64, 130, 8192),
    ("qwen_projection_2400", 2400, 4096, 4096),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3_cpp_dispatch.json")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    args = parser.parse_args()
    if args.rounds < 1 or args.iters < 1 or args.warmup < 1:
        parser.error("rounds, iters and warmup must be positive")
    from upstream_readonly import ensure_upstream_readonly, readonly_status
    ensure_upstream_readonly()
    os.environ["RDNA2_HIP_BACKEND"] = "cpp"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    import rdna2_hip_ops as hops
    from rdna2_cpp_loader import get_extension
    torch.set_num_threads(2)
    torch.manual_seed(20261127)
    # All import, DSO loading, HIP initialization and scratch warmup precede timing.
    get_extension()
    hops._get_lib()
    result = {
        "kind": "GEMM_API_microbenchmark_not_E2E",
        "measurement": {
            "inputs": "preallocated identical INT8 tensors and FP32 scales; no conversion or quantization",
            "outputs": "both APIs allocate FP32 outputs; separate_fma=True",
            "host_enqueue_us": "CPU time for a batch of complete API calls, excluding final synchronization",
            "gpu_stream_span_ms": "GPU event span of the batch, including possible host submission gaps",
            "synchronized_wall_ms": "complete batch wall time through its final event synchronization",
            "limits": "stream-span time is not isolated kernel execution time; host time includes allocation and API guards",
        },
        "rounds": args.rounds, "iters": args.iters, "warmup": args.warmup,
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
        "readonly_upstreams": readonly_status(), "library": hops.library_metadata(),
        "cases": [], "pass": False,
    }

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")

    def identical(a, b):
        return a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype and bool(
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def measure(fn):
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        started = time.perf_counter_ns()
        output = None
        for _ in range(args.iters):
            output = fn()
        enqueued = time.perf_counter_ns()
        end.record()
        end.synchronize()
        finished = time.perf_counter_ns()
        return output, {
            "host_enqueue_us": (enqueued - started) / (args.iters * 1000),
            "gpu_stream_span_ms": begin.elapsed_time(end) / args.iters,
            "synchronized_wall_ms": (finished - started) / (args.iters * 1e6),
        }

    for label, m, n, k in SHAPES:
        a = torch.randint(-128, 128, (m,k), device="cuda", dtype=torch.int8)
        weight = torch.randint(-128, 128, (n,k), device="cuda", dtype=torch.int8)
        sa = torch.rand(m, device="cuda") * 0.01
        sb = torch.rand(n, device="cuda") * 0.01
        functions = {
            "ctypes": lambda: hops._ctypes_int8_gemm_dequant(a, weight, sa, sb, separate_fma=True),
            "cpp": lambda: hops.hip_int8_gemm_dequant(a, weight, sa, sb, separate_fma=True),
        }
        reference = functions["ctypes"]()
        candidate = functions["cpp"]()
        case = {"name": label, "shape": [m,n,k], "exact_bitwise_equal": identical(reference, candidate),
                "expected_split_k": 2 if k >= 8192 else 1, "raw_rounds": []}
        result["cases"].append(case)
        if not case["exact_bitwise_equal"]:
            save()
            raise AssertionError(f"{label}: C++/ctypes FP32 output differs")
        case.update(max_abs=float((reference-candidate).abs().max().item()),
                    ctypes_sha256=digest(reference), cpp_sha256=digest(candidate))
        del candidate
        for fn in functions.values():
            for _ in range(args.warmup):
                warm = fn()
            if not identical(reference, warm):
                save()
                raise AssertionError(f"{label}: warmup output differs")
            del warm
        for round_index in range(args.rounds):
            order = ["ctypes", "cpp"]
            random.Random(20261127 + round_index).shuffle(order)
            for backend in order:
                value, row = measure(functions[backend])
                row.update(round=round_index, backend=backend, exact_bitwise_equal=identical(reference, value))
                case["raw_rounds"].append(row)
                del value
                if not row["exact_bitwise_equal"]:
                    save()
                    raise AssertionError(f"{label}/{backend}: timed output differs")
        fields = ("host_enqueue_us", "gpu_stream_span_ms", "synchronized_wall_ms")
        case["median"] = {
            backend: {field: statistics.median(row[field] for row in case["raw_rounds"] if row["backend"] == backend)
                      for field in fields}
            for backend in ("ctypes", "cpp")
        }
        case["ctypes_over_cpp_ratio"] = {
            field: case["median"]["ctypes"][field] / case["median"]["cpp"][field] for field in fields
        }
        print(json.dumps({key:value for key,value in case.items() if key != "raw_rounds"}), flush=True)
        save()
        del reference, a, weight, sa, sb
    result["pass"] = True
    save()


if __name__ == "__main__":
    main()
