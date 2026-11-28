#!/usr/bin/env python3
"""Opt-in Sage2-style INT8-PV correctness and unfiltered 24-block ABBA.

The 0.03 FP32 NRMSE gate is an operator sanity gate, not an image-quality
sign-off. E2E PSNR/visual sheets and the Idol 0.45 RGB gate remain mandatory.
All ABBA slots release C++ scratch, empty cache, and reset peak statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

from upstream_readonly import ensure_upstream_readonly

if __name__ == "__main__":
    ensure_upstream_readonly()

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import rdna2_hip_ops as hops


def fingerprint():
    names = ("librdna2_diffusion.so", "librdna2_attention_v3.so",
             "librdna2_idol_attention_v3.so", "librdna2_attention_v4.so")
    result = {}
    for name in names:
        path = REPO / "src" / name
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["cpp_extension"] = hops.extension_metadata()
    return result


def immutable_build_hashes(metadata):
    """Keep runtime loaded-state metadata as evidence, compare artifact hashes only."""
    cpp = metadata["cpp_extension"]
    assert cpp["extension_matches_manifest"], "C++ binary does not match its manifest"
    assert cpp["source_files_match_manifest"], "C++ source does not match its manifest"
    return {
        "hip_libraries": {name: value for name, value in metadata.items()
                          if name != "cpp_extension"},
        "cpp_extension_sha256": cpp["actual_extension_sha256"],
        "cpp_manifest_sha256": cpp["manifest_sha256"],
        "cpp_source_files_sha256": cpp["actual_source_files_sha256"],
    }


def clean_scratch():
    torch.cuda.synchronize()
    hops.release_cpp_scratch()
    assert hops.cpp_scratch_snapshot() == [], "release_cpp_scratch left live buffers"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def ref_attention(q, k, v, scale, causal=False):
    # Explicit FP32 reference avoids an implicit lower-precision SDPA backend.
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    if causal:
        mask = torch.ones(q.shape[-2], k.shape[-2], device=q.device,
                          dtype=torch.bool).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return s.softmax(-1) @ v.float()


def metrics(y, ref):
    assert y is not None, "unsupported v4 request in a supported case"
    y, ref = y.float(), ref.float()
    err = y - ref
    rmse = float(err.square().mean().sqrt())
    rms = float(ref.square().mean().sqrt())
    maximum = float(err.abs().max())
    peak = float(ref.abs().max())
    return {"rmse": rmse, "nrmse": rmse / max(rms, 1e-12),
            "max_abs": maximum, "psnr_peak_ref_db":
            (math.inf if rmse == 0 else 20 * math.log10(max(peak, 1e-12) / rmse)),
            "finite": bool(torch.isfinite(y).all())}


def rand_bhsd(b, h, n, d, dtype):
    return torch.randn(b, n, h, d, device="cuda", dtype=dtype).permute(0, 2, 1, 3)


def emit(rows, row):
    rows.append(row)
    print(json.dumps(row, allow_nan=True), flush=True)


def run_guards(rows):
    torch.manual_seed(20261128)
    torch.set_num_threads(2)
    fn = hops.hip_sage2_attention_strided
    p2 = hops.hip_sage_attention_strided

    # Exhaustive scalar identity checks the sign of the unsigned correction.
    assert all((u - 128) * v + 128 * v == u * v
               for u in range(256) for v in range(-127, 128))
    emit(rows, {"guard": "unsigned_shift_identity", "cases": 256 * 255, "pass": True})

    for d in (64, 128):
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            for b, h, nq, nk, causal in (
                (1, 1, 1, 1, False), (1, 3, 31, 67, False),
                (2, 2, 65, 33, False), (1, 2, 129, 65, False),
                (1, 2, 33, 129, True), (1, 1, 129, 33, True),
                (1, 2, 129, 257, False),
            ):
                q, k, v = (rand_bhsd(b, h, n, d, dtype)
                           for n in (nq, nk, nk))
                scale = d ** -0.5
                ref = ref_attention(q, k, v, scale, causal)
                base = p2(q, k, v, scale=scale, causal=causal)
                got = fn(q, k, v, scale=scale, causal=causal)
                m = metrics(got, ref)
                row = {"guard": "fp32_accuracy", "D": d, "dtype": str(dtype),
                       "shape": [b, h, nq, nk], "causal": causal,
                       "v4_vs_fp32": m, "p2_vs_fp32": metrics(base, ref),
                       "v4_vs_p2": metrics(got, base)}
                emit(rows, row)
                assert m["finite"] and m["nrmse"] <= 0.03, row
                assert torch.equal(got, fn(q, k, v, scale=scale, causal=causal)), "nondeterminism"
                if nq == 129 and nk == 257 and not causal:
                    pk, pv = k[:, :, :65], v[:, :, :65]
                    split = fn(q, k[:, :, 65:], v[:, :, 65:], prefix_k=pk,
                               prefix_v=pv, bshd_output=True)
                    assert split is not None and torch.equal(got, split), "split-prefix mismatch"
                    assert split.permute(0, 2, 1, 3).is_contiguous(), "BSHD output copy remains"
                    # Mixed FP16 prefix matches the same effective FP16 input.
                    mixed = fn(q, k[:, :, 65:], v[:, :, 65:],
                               prefix_k=pk.half().contiguous(),
                               prefix_v=pv.half().contiguous())
                    assert torch.equal(got, mixed), "mixed-prefix conversion mismatch"

            q, k = rand_bhsd(1, 2, 65, d, dtype), rand_bhsd(1, 2, 129, d, dtype)
            channel = torch.linspace(-8, 8, d, device="cuda").to(dtype)
            constant = channel.view(1, 1, 1, d).expand(1, 2, 129, d).contiguous()
            y = fn(q, k, constant)
            target = channel.half().to(dtype).view(1, 1, 1, d).expand_as(y)
            cm = metrics(y, target)
            emit(rows, {"guard": "constant_v_mean_mass", "D": d, "dtype": str(dtype), **cm})
            assert torch.equal(y, target), "constant V mass changed by quantized P"

            residual = (torch.randn(1, 2, 129, d, device="cuda") * .04).to(dtype)
            shift = torch.linspace(-16, 16, d, device="cuda").view(1, 1, 1, d).to(dtype)
            shifted = (residual + shift).contiguous()
            ys, yr = fn(q, k, shifted), fn(q, k, residual)
            sr = ref_attention(q, k, shifted, d ** -0.5)
            sm = metrics(ys, sr)
            dm = metrics(ys.float() - yr.float(), shift.float().expand_as(ys))
            emit(rows, {"guard": "high_mean_low_residual", "D": d, "dtype": str(dtype),
                        "fp32": sm, "shift_difference": dm})
            assert sm["max_abs"] <= .13 and dm["max_abs"] <= .13, "large V mean amplified P mass error"

        q = torch.zeros(1, 1, 33, d, device="cuda", dtype=torch.float16)
        q[..., 0] = 1
        k = torch.zeros(1, 1, 193, d, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        for block, level in enumerate((-32, 16, 32, -16)):
            k[:, :, block * 64:(block + 1) * 64, 0] = level
        for reverse in (False, True):
            kk = k.flip(2).contiguous() if reverse else k
            vv = v.flip(2).contiguous() if reverse else v
            y, r = fn(q, kk, vv, scale=1.0), ref_attention(q, kk, vv, 1.0)
            m = metrics(y, r)
            emit(rows, {"guard": "tile_max_rescale", "D": d, "reverse": reverse, **m})
            assert m["finite"] and m["nrmse"] <= .03

        q = torch.randn(1, 4, 65, d, device="cuda", dtype=torch.float32)
        for bad_rank in (q[0, 0, 0], q[0, 0], q[0]):
            assert fn(q, q, q, prefix_k=bad_rank, prefix_v=bad_rank) is None
            assert fn(bad_rank, q, q) is None
        assert fn(q.cpu(), q.cpu(), q.cpu()) is None
        assert fn(q, q, q.half()) is None
        assert fn(q, q, q, prefix_k=q, prefix_v=None) is None
        assert fn(q, q[:, :, :0], q[:, :, :0]) is None
        for bad_scale in (float("nan"), float("inf"), 2.0 ** 86):
            assert fn(q, q, q, scale=bad_scale) is None
        raw = torch.empty(q.numel() + 1, device="cuda", dtype=q.dtype)
        assert fn(raw[1:].view_as(q), q, q) is None
        buf = torch.zeros(4 * 70 * (d + 2), device="cuda", dtype=q.dtype)
        bad_stride = torch.as_strided(buf, (1, 4, 65, d),
                                    (4 * 65 * (d + 2), 65 * (d + 2), d + 2, 1))
        assert buf.data_ptr() % 16 == 0 and fn(bad_stride, q, q) is None
        assert fn(q, bad_stride, q) is None
        zero = q[:, :, :1].expand_as(q)
        assert fn(zero, q, q) is None
        # Materialized batch/head guards prove geometry checks independently of stride=0.
        for shape in ((40000, 1, 1, d), (1, 65536, 1, d)):
            large = torch.zeros(shape, device="cuda", dtype=q.dtype)
            assert fn(large, large, large) is None
            del large
        unit = torch.zeros(1, 1, 1, d, device="cuda")
        huge = unit.expand(1, 1, 16777216, d)
        assert fn(huge, huge, huge) is None

        for component in ("Q", "K", "V"):
            a = torch.randn(1, 2, 65, d, device="cuda", dtype=torch.bfloat16)
            b, c = torch.randn_like(a), torch.randn_like(a)
            {"Q": a, "K": b, "V": c}[component].view(torch.uint16)[0, 0, 3, 4] = 0xFFFF
            out = fn(a, b, c)
            nan = torch.isnan(out)
            assert nan.any() and torch.isfinite(out[0, 1]).all()
            if component == "Q":
                assert nan[0, 0, 3].all() and torch.isfinite(out[0, 0, :3]).all()
            if component == "V":
                assert nan[0, 0, :, 4].all()
            assert (out.cpu().view(torch.int16)[nan.cpu()] == 0x7FC0).all(), "BF16 NaN is not canonical"
            emit(rows, {"guard": "bf16_negative_nan", "component": component, "D": d, "pass": True})
        a = torch.randn(1, 2, 129, d, device="cuda", dtype=torch.float16)
        b = torch.randn(1, 2, 67, d, device="cuda", dtype=torch.float16)
        c = torch.randn_like(b)
        b[0, 0, 60, 7] = float("nan")
        out = fn(a, b, c, causal=True)
        assert torch.isfinite(out[0, 0, :60]).all() and torch.isnan(out[0, 0, 60:]).all()
        emit(rows, {"guard": "ranks_strides_grid_scales_and_causal_nan", "D": d, "pass": True})

    idol = hops.hip_idol_sage2_attention_strided
    for dtype in (torch.float16, torch.float32, torch.bfloat16):
        qkv = torch.randn(1, 129, 3, 8, 64, device="cuda", dtype=dtype)
        q, k, v = (x.permute(0, 2, 1, 3) for x in qkv.unbind(2))
        got = idol(q, k, v)
        base = hops.hip_idol_sage_attention_strided(q, k, v)
        m = metrics(got, ref_attention(q, k, v, .125))
        emit(rows, {"guard": "idol_qkv_unbind", "dtype": str(dtype), "fp32": m,
                    "p2": metrics(got, base)})
        assert m["finite"] and m["nrmse"] <= .03
        assert torch.equal(got, fn(q, k, v, center_k=False, bshd_output=True))
        assert got.permute(0, 2, 1, 3).is_contiguous()
        assert idol(q.cpu(), k.cpu(), v.cpu()) is None
        assert idol(q[:, :, :0], k, v) is None

    clean_scratch()
    streams = [torch.cuda.Stream() for _ in range(3)]
    q = rand_bhsd(1, 4, 129, 128, torch.float32)
    k, v = rand_bhsd(1, 4, 67, 128, torch.float32), rand_bhsd(1, 4, 67, 128, torch.float32)
    qi, ki, vi = (rand_bhsd(1, 8, 129, 64, torch.float16) for _ in range(3))
    torch.cuda.synchronize()
    cases = []
    for index, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            qq, qii = q * (index + 1) * .5, qi * (index + 1) * .5
            for _ in range(4):
                out = fn(qq, k, v)
                out_id = idol(qii, ki, vi)
            cases.append((qq, qii, out, out_id))
    torch.cuda.synchronize()
    snapshot = hops.cpp_scratch_snapshot()
    assert len(snapshot) == 3 and len({int(row[1]) for row in snapshot}) == 3, snapshot
    for qq, qii, out, out_id in cases:
        assert torch.equal(out, fn(qq, k, v)), "cross-stream general scratch contamination"
        assert torch.equal(out_id, idol(qii, ki, vi)), "cross-stream Idol scratch contamination"
    clean_scratch()
    emit(rows, {"guard": "three_stream_isolation_and_release", "snapshot": snapshot, "pass": True})


def slot(fn, reps):
    clean_scratch()
    start = time.perf_counter()
    warm = fn()
    torch.cuda.synchronize()
    first_wall_ms = (time.perf_counter() - start) * 1000
    assert warm is not None
    del warm
    fn()
    torch.cuda.synchronize()
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    start_event.record()
    for _ in range(reps):
        out = fn()
    end_event.record()
    torch.cuda.synchronize()
    result = {"gpu_ms": start_event.elapsed_time(end_event) / reps,
              "wall_ms": (time.perf_counter() - start) * 1000 / reps,
              "first_cold_wall_ms": first_wall_ms,
              "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
              "scratch": hops.cpp_scratch_snapshot()}
    del out
    clean_scratch()
    return result


def run_bench(rows, blocks, reps):
    torch.manual_seed(20261128)
    for name, h, nq, nk, d, pref, idol_mode in (
        ("Qwen_cached_2400x4964_D128", 32, 2400, 4964, 128, 2564, False),
        ("MOSS512_S1061_D128", 24, 1061, 1061, 128, 0, False),
        ("MOSS768_S3493_D128", 24, 3493, 3493, 128, 0, False),
        ("Idol_S12294_D64", 16, 12294, 12294, 64, 0, True),
    ):
        dtype = torch.float16 if idol_mode else torch.float32
        q, k, v = (rand_bhsd(1, h, n, d, dtype) for n in (nq, nk, nk))
        if idol_mode:
            af = lambda: hops.hip_idol_sage_attention_strided(q, k, v)
            bf = lambda: hops.hip_idol_sage2_attention_strided(q, k, v)
        else:
            kwargs = {"bshd_output": True}
            if pref:
                kwargs.update(prefix_k=k[:, :, :pref], prefix_v=v[:, :, :pref])
                ck, cv = k[:, :, pref:], v[:, :, pref:]
            else:
                ck, cv = k, v
            af = lambda: hops.hip_sage_attention_strided(q, ck, cv, **kwargs)
            bf = lambda: hops.hip_sage2_attention_strided(q, ck, cv, **kwargs)
        a, b = af(), bf()
        accuracy = metrics(b, a)
        assert accuracy["finite"], (name, accuracy)
        del a, b
        samples, pa, pb = [], [], []
        for block in range(blocks):
            order = "ABBA" if block % 2 == 0 else "BAAB"
            records = []
            for mode in order:
                record = {"block": block, "slot": len(records), "mode": mode,
                          **slot(af if mode == "A" else bf, reps)}
                records.append(record)
            am = statistics.mean(x["gpu_ms"] for x in records if x["mode"] == "A")
            bm = statistics.mean(x["gpu_ms"] for x in records if x["mode"] == "B")
            pa.append(am); pb.append(bm)
            samples.append({"block": block, "order": order, "a_ms": am, "b_ms": bm,
                            "ratio": am / bm, "slots": records})
        row = {"workload": name, "A": "P2", "B": "Sage2-style v4",
               "shape": [1, h, nq, nk, d], "blocks": blocks, "reps": reps,
               "accuracy_vs_p2": accuracy,
               "a_median_ms": statistics.median(pa),
               "b_median_ms": statistics.median(pb),
               "paired_ratio_median": statistics.median(a / b for a, b in zip(pa, pb)),
               "b_block_wins": sum(b < a for a, b in zip(pa, pb)),
               "all_samples": samples}
        emit(rows, row)
        del q, k, v, af, bf
        clean_scratch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "results/v4_sage2_guards_and_abba.json")
    parser.add_argument("--guards-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--reps", type=int, default=4)
    args = parser.parse_args()
    if args.guards_only and args.bench_only:
        parser.error("choose at most one of --guards-only / --bench-only")
    if args.blocks < 1 or args.reps < 1:
        parser.error("blocks and reps must be positive")
    result = {"torch": torch.__version__, "hip": torch.version.hip,
              "guards_pass": None, "bench_completed": False, "pass": False,
              "guard_rows": [], "bench_rows": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        result["device"] = torch.cuda.get_device_name()
        result["build_before"] = fingerprint()
        if not args.bench_only:
            run_guards(result["guard_rows"])
            result["guards_pass"] = True
        if not args.guards_only:
            run_bench(result["bench_rows"], args.blocks, args.reps)
            result["bench_completed"] = True
        clean_scratch()
        result["build_after"] = fingerprint()
        result["immutable_hashes_before"] = immutable_build_hashes(result["build_before"])
        result["immutable_hashes_after"] = immutable_build_hashes(result["build_after"])
        assert result["immutable_hashes_before"] == result["immutable_hashes_after"], "build artifact hash changed during run"
        result["pass"] = True
    except Exception:
        result["failure"] = traceback.format_exc()
        raise
    finally:
        if torch.cuda.is_initialized():
            clean_scratch()
        args.out.write_text(json.dumps(result, indent=2, allow_nan=True, default=str) + "\n")
    print("PASS: Sage2-style v4 requested guard/ABBA sections", flush=True)


if __name__ == "__main__":
    main()
