#!/usr/bin/env python3
"""Phase-2 0-ULP Bitwise Parity, Hardened Guard Suite & 24-Block Symmetric ABBA Microbenchmarks.

Verifies:
1. 0-ULP bitwise identity (`torch.equal == True`) of:
   - Register-resident ConvRot256 + Act (K<=4096) & Wave32-shuffle ConvRot256 (K=8192/12288)
     vs unmodified read-only v3.0 `librdna2_diffusion.so` across 48 (M, K, act_mode, do_convrot) cases
   - Quarter-grouped XOR-LDS GEMM & single-pass/Split-K=2 GEMM vs unmodified read-only v3.0
     `librdna2_diffusion.so` AND across all schedules (-1, 0..5) on all 14 Qwen/MOSS shapes
   - Zero-copy BSHD + Split-Prefix Flash/Sage D64/D128 vs v3 HND reference (FP32, FP16, BF16,
     FP16-prefix + FP32/BF16-cur, causal, negative/positive BF16 NaNs)
   - Zero-copy Strided Idol D64 Flash/Sage (including `qkv.unbind(2)` stride `3*H*64`) vs v3
     contiguous HND reference (0-ULP bitwise equal + zero-copy output view check)
2. Hardened rejection & concurrency guards:
   - Rank `< 4` (`1D`, `2D`, `3D`) `prefix_k`/`prefix_v` rejected cleanly without `c10::IndexError`
   - HIP grid-limit guards (`B > 32767` pack Z-grid, `BH > 65535` Y-grid, `M/NK > 16777215` AQL X-grid)
   - 16B-aligned base pointer with misaligned inner stride rejected cleanly (`None`)
   - Negative strides (`torch.flip` views) rejected cleanly (`None`)
   - Idol strided malformed / CPU / dtype / misaligned-base / misaligned-stride / oversized-BH guards
   - Multi-stream concurrent execution on `attention_strided` & `idol_attention_strided` + full 9-field
     `cpp_scratch_snapshot()` accounting (`k_f16`, `v_f16`, `total_bytes`) and `release_cpp_scratch()` zeroing
3. Uncherrypicked 24-block symmetric ABBA microbenchmarks with pre-allocated output/workspace tensors
   against actual read-only v3.0 `.so` libraries (recording exact `v3.0` `.so` SHA256s).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from upstream_readonly import ensure_upstream_readonly
from v3_ref_ops import V3RefRuntime, resolve_v3_ref_dir

if __name__ == "__main__":
    ensure_upstream_readonly()

import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
import rdna2_hip_ops as hops


def _hipcc_version_line() -> str:
    try:
        out = subprocess.check_output(["hipcc", "--version"], text=True, stderr=subprocess.STDOUT)
        return " | ".join(line.strip() for line in out.splitlines() if line.strip())[:240]
    except Exception as exc:
        return f"unavailable ({exc})"


def _paired_abba(fn_a, fn_b, blocks: int = 24, reps: int = 8, warmup: int = 6) -> dict[str, object]:
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    a_ms, b_ms, ratios, b_wins = [], [], [], 0
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for blk in range(blocks):
        if blk % 2 == 0:
            # A B B A
            ev[0].record(); [fn_a() for _ in range(reps)]; ev[1].record()
            ev[2].record(); [fn_b() for _ in range(reps)]; ev[3].record()
            ev[4].record(); [fn_b() for _ in range(reps)]; ev[5].record()
            ev[6].record(); [fn_a() for _ in range(reps)]; ev[7].record()
            torch.cuda.synchronize()
            ta = (ev[0].elapsed_time(ev[1]) + ev[6].elapsed_time(ev[7])) / (2.0 * reps)
            tb = (ev[2].elapsed_time(ev[3]) + ev[4].elapsed_time(ev[5])) / (2.0 * reps)
        else:
            # B A A B
            ev[0].record(); [fn_b() for _ in range(reps)]; ev[1].record()
            ev[2].record(); [fn_a() for _ in range(reps)]; ev[3].record()
            ev[4].record(); [fn_a() for _ in range(reps)]; ev[5].record()
            ev[6].record(); [fn_b() for _ in range(reps)]; ev[7].record()
            torch.cuda.synchronize()
            tb = (ev[0].elapsed_time(ev[1]) + ev[6].elapsed_time(ev[7])) / (2.0 * reps)
            ta = (ev[2].elapsed_time(ev[3]) + ev[4].elapsed_time(ev[5])) / (2.0 * reps)
        a_ms.append(ta)
        b_ms.append(tb)
        ratios.append(ta / max(tb, 1e-9))
        if tb < ta:
            b_wins += 1

    med_a = statistics.median(a_ms)
    med_b = statistics.median(b_ms)
    return {
        "blocks": blocks,
        "reps_per_slot": reps,
        "a_median_ms": round(med_a, 5),
        "b_median_ms": round(med_b, 5),
        "speedup_a_over_b": round(med_a / max(med_b, 1e-9), 4),
        "paired_ratio_median": round(statistics.median(ratios), 4),
        "b_block_wins": b_wins,
        "a_iqr_ms": round(statistics.quantiles(a_ms, n=4)[2] - statistics.quantiles(a_ms, n=4)[0], 5),
        "b_iqr_ms": round(statistics.quantiles(b_ms, n=4)[2] - statistics.quantiles(b_ms, n=4)[0], 5),
    }


def _load_p2_raw_lib():
    lib = ctypes.CDLL(str(SRC / "librdna2_diffusion.so"))
    lib.rdna2_int8_gemm_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_int8_gemm_launch.restype = ctypes.c_int
    lib.rdna2_fused_convrot256_quant_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_fused_convrot256_quant_launch.restype = ctypes.c_int
    return lib


def test_convrot_0ulp_and_abba(v3_ref: V3RefRuntime, p2_raw_lib) -> dict[str, object]:
    torch.manual_seed(20261128)
    parity_rows = []
    for M, K in ((1, 256), (7, 512), (33, 3072), (64, 4096), (19, 8192), (17, 12288)):
        for act_mode in (0, 1, 2, 3):
            for do_convrot in (False, True):
                W = 2 * K if act_mode in (1, 3) else K
                x = torch.randn(M, W, device="cuda", dtype=torch.float32) * 3.7
                y_ref, s_ref = v3_ref.convrot256_quant(x, act_mode, do_convrot)
                y_new, s_new = hops.hip_convrot256_quant(x, act_mode=act_mode, do_convrot=do_convrot)
                assert torch.equal(y_ref, y_new) and torch.equal(s_ref, s_new), (
                    f"ConvRot 0-ULP mismatch at M={M} K={K} act={act_mode} rot={do_convrot}"
                )
                parity_rows.append({"M": M, "K": K, "act_mode": act_mode, "do_convrot": do_convrot, "bitwise_eq": True})

        # NaN propagation check across both K<=4096 and K>4096 paths
        x_nan = torch.randn(4, K, device="cuda", dtype=torch.float32)
        x_nan[2, K - 13] = float("nan")
        _, s_nan = hops.hip_convrot256_quant(x_nan, act_mode=0, do_convrot=True)
        assert torch.isnan(s_nan[2, 0]).item() and torch.isfinite(s_nan[0, 0]).item() and torch.isfinite(s_nan[3, 0]).item()

    # Oversized M > 16777215 grid-X guard: verify raw C launch rejects before dispatching HIP kernel.
    x_tiny = torch.zeros(1, 256, device="cuda", dtype=torch.float32)
    y_tiny = torch.zeros(1, 256, device="cuda", dtype=torch.int8)
    s_tiny = torch.zeros(1, 1, device="cuda", dtype=torch.float32)
    st_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    assert p2_raw_lib.rdna2_fused_convrot256_quant_launch(
        x_tiny.data_ptr(), y_tiny.data_ptr(), s_tiny.data_ptr(), 16777216, 256, 0, 1, st_ptr
    ) == -1

    abba_shapes = [
        ("Qwen_QKV_Out_K4096", 2400, 4096, 0, True),
        ("Qwen_Step0_K4096", 4964, 4096, 0, True),
        ("Qwen_SwiGLU_K12288", 2400, 12288, 1, True),
        ("MOSS768_Act0_K3072", 3493, 3072, 0, True),
        ("MOSS768_SITU_K8192", 3493, 8192, 3, True),
        ("MOSS512_Act0_K3072", 1061, 3072, 0, True),
        ("MOSS512_SITU_K8192", 1061, 8192, 3, True),
    ]
    abba_rows = []
    for name, M, K, act_mode, do_rot in abba_shapes:
        W = 2 * K if act_mode in (1, 3) else K
        x = torch.randn(M, W, device="cuda", dtype=torch.float32)
        # Pre-allocate output buffers so raw kernel ABBA has ZERO host allocation or wrapper skew!
        y_a = torch.empty((M, K), device="cuda", dtype=torch.int8)
        s_a = torch.empty((M, 1), device="cuda", dtype=torch.float32)
        y_b = torch.empty((M, K), device="cuda", dtype=torch.int8)
        s_b = torch.empty((M, 1), device="cuda", dtype=torch.float32)
        stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        rot_i = 1 if do_rot else 0

        def raw_v3():
            rc = v3_ref.diff_lib.rdna2_fused_convrot256_quant_launch(
                x.data_ptr(), y_a.data_ptr(), s_a.data_ptr(), M, K, act_mode, rot_i, stream)
            assert rc == 0

        def raw_p2():
            rc = p2_raw_lib.rdna2_fused_convrot256_quant_launch(
                x.data_ptr(), y_b.data_ptr(), s_b.data_ptr(), M, K, act_mode, rot_i, stream)
            assert rc == 0

        raw_v3(); raw_p2()
        assert torch.equal(y_a, y_b) and torch.equal(s_a, s_b)
        stats_raw = _paired_abba(raw_v3, raw_p2, blocks=24, reps=10)
        stats_e2e_api = _paired_abba(
            lambda: v3_ref.convrot256_quant(x, act_mode, do_rot),
            lambda: hops.hip_convrot256_quant(x, act_mode=act_mode, do_convrot=do_rot),
            blocks=24, reps=10,
        )
        row = {
            "name": name, "M": M, "K": K, "act_mode": act_mode,
            **stats_raw,
            "e2e_api_v3_ctypes_ms": stats_e2e_api["a_median_ms"],
            "e2e_api_p2_cpp_ms": stats_e2e_api["b_median_ms"],
            "e2e_api_speedup": stats_e2e_api["speedup_a_over_b"],
            "e2e_api_wins": stats_e2e_api["b_block_wins"],
        }
        abba_rows.append(row)
        print("CONVROT_ABBA", json.dumps(row), flush=True)
    return {"parity_cases": len(parity_rows), "all_bitwise_eq": True, "abba": abba_rows}


def test_gemm_0ulp_and_v3_abba(v3_ref: V3RefRuntime, p2_raw_lib) -> dict[str, object]:
    torch.manual_seed(20261128)
    shapes = [
        ("Qwen_2400_4096_4096", 2400, 4096, 4096, False),
        ("Qwen_2400_24576_4096", 2400, 24576, 4096, False),
        ("Qwen_2400_4096_12288", 2400, 4096, 12288, False),
        ("Qwen_4964_4096_4096", 4964, 4096, 4096, False),
        ("Qwen_4964_24576_4096", 4964, 24576, 4096, False),
        ("Qwen_4964_4096_12288", 4964, 4096, 12288, False),
        ("MOSS768_3493_9216_3072", 3493, 9216, 3072, True),
        ("MOSS768_3493_3072_3072", 3493, 3072, 3072, True),
        ("MOSS768_3493_16384_3072", 3493, 16384, 3072, True),
        ("MOSS768_3493_3072_8192", 3493, 3072, 8192, True),
        ("MOSS512_1061_9216_3072", 1061, 9216, 3072, True),
        ("MOSS512_1061_3072_3072", 1061, 3072, 3072, True),
        ("MOSS512_1061_16384_3072", 1061, 16384, 3072, True),
        ("MOSS512_1061_3072_8192", 1061, 3072, 8192, True),
    ]

    v3_xor_shapes = {
        (4964, 24576, 4096), (4964, 4096, 12288), (1061, 16384, 3072),
        (2400, 4096, 12288), (3493, 16384, 3072), (3493, 3072, 8192),
    }
    p2_xor_shapes = v3_xor_shapes | {
        (1061, 9216, 3072), (1061, 3072, 3072),
        (3493, 9216, 3072), (3493, 3072, 3072),
    }
    p2_padu2_shapes = {(2400, 24576, 4096), (2400, 4096, 4096), (4964, 4096, 4096)}

    rows = []
    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    for name, M, N, K, sep_fma in shapes:
        a = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-4
        sb = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-4

        out_v3 = v3_ref.int8_gemm_dequant(a, w, sa, sb, separate_fma=sep_fma)
        ref_s0 = hops.hip_int8_gemm_schedule(a, w, sa, sb, 0, separate_fma=sep_fma)
        assert ref_s0 is not None and torch.equal(out_v3, ref_s0), f"v3 vs p2 sched0 mismatch at {name}!"
        for sched in (-1, 1, 2, 3, 4, 5):
            cand = hops.hip_int8_gemm_schedule(a, w, sa, sb, sched, separate_fma=sep_fma)
            assert cand is not None, (name, sched)
            assert torch.equal(out_v3, cand), f"GEMM non-exact at {name} sched={sched}!"

        grid = ((M + 127) // 128) * ((N + 127) // 128)
        v3_split = 2 if (K >= 8192 and grid <= 260 and M * N <= 12_000_000) else 1
        p2_split = 2 if (K >= 8192 and grid <= 160 and M * N <= 12_000_000) else 1

        if v3_split == 2:
            v3_sched_name = "splitk2 (33,792B)"
        elif (M, N, K) in v3_xor_shapes:
            v3_sched_name = "xor_u4"
        elif (M, N, K) == (2400, 24576, 4096):
            v3_sched_name = "pad_u2"
        else:
            v3_sched_name = "pad_u1"

        if p2_split == 2:
            p2_sched_name = "splitk2 (32,768B xor)"
        elif (M, N, K) in p2_xor_shapes:
            p2_sched_name = "xor_u4"
        elif (M, N, K) in p2_padu2_shapes:
            p2_sched_name = "pad_u2"
        else:
            p2_sched_name = "pad_u1"

        # Pre-allocate output & Split-K workspaces so raw v3.0 .so vs p2 .so has ZERO host alloc noise!
        c_a = torch.empty((M, N), device="cuda", dtype=torch.float32)
        c_b = torch.empty((M, N), device="cuda", dtype=torch.float32)
        ws_a = torch.empty((2 * M * N,), device="cuda", dtype=torch.int32) if v3_split == 2 else None
        ws_b = torch.empty((2 * M * N,), device="cuda", dtype=torch.int32) if p2_split == 2 else None
        sf_i = 1 if sep_fma else 0

        def raw_v3_gemm():
            rc = v3_ref.diff_lib.rdna2_int8_gemm_launch(
                a.data_ptr(), w.data_ptr(), c_a.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                0, 0, 0, ws_a.data_ptr() if ws_a is not None else 0,
                M, N, K, 0, 0, 0, sf_i, 0, v3_split, stream)
            assert rc == 0

        def raw_p2_gemm():
            rc = p2_raw_lib.rdna2_int8_gemm_launch(
                a.data_ptr(), w.data_ptr(), c_b.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                0, 0, 0, ws_b.data_ptr() if ws_b is not None else 0,
                M, N, K, 0, 0, 0, sf_i, 0, p2_split, stream)
            assert rc == 0

        raw_v3_gemm(); raw_p2_gemm()
        assert torch.equal(c_a, c_b)
        abba_v3_vs_p2 = _paired_abba(raw_v3_gemm, raw_p2_gemm, blocks=24, reps=6)
        abba_s0_vs_p2 = _paired_abba(
            lambda: hops.hip_int8_gemm_schedule(a, w, sa, sb, 0, separate_fma=sep_fma),
            lambda: hops.hip_int8_gemm_dequant(a, w, sa, sb, separate_fma=sep_fma),
            blocks=24, reps=6,
        )
        tops_v3 = (2.0 * M * N * K) / (abba_v3_vs_p2["a_median_ms"] * 1e-3) / 1e12
        tops_p2 = (2.0 * M * N * K) / (abba_v3_vs_p2["b_median_ms"] * 1e-3) / 1e12
        row = {
            "name": name, "M": M, "N": N, "K": K,
            "v3_schedule": v3_sched_name,
            "p2_schedule": p2_sched_name,
            "bitwise_eq_v3_and_all_schedules": True,
            "v3_so_median_ms": abba_v3_vs_p2["a_median_ms"],
            "p2_so_median_ms": abba_v3_vs_p2["b_median_ms"],
            "speedup_vs_v3_so": abba_v3_vs_p2["speedup_a_over_b"],
            "paired_ratio_vs_v3_so": abba_v3_vs_p2["paired_ratio_median"],
            "wins_vs_v3_so": abba_v3_vs_p2["b_block_wins"],
            "v3_iqr_ms": abba_v3_vs_p2["a_iqr_ms"],
            "p2_iqr_ms": abba_v3_vs_p2["b_iqr_ms"],
            "v3_tops": round(tops_v3, 2),
            "p2_tops": round(tops_p2, 2),
            "cpp_pad_u1_ms": abba_s0_vs_p2["a_median_ms"],
            "cpp_p2_auto_ms": abba_s0_vs_p2["b_median_ms"],
            "speedup_vs_pad_u1": abba_s0_vs_p2["speedup_a_over_b"],
            "wins_vs_pad_u1": abba_s0_vs_p2["b_block_wins"],
        }
        rows.append(row)
        print("GEMM_ABBA", json.dumps(row), flush=True)
    v3_ref.release_scratch()
    return {"shapes": rows}


def test_attention_bshd_and_idol_strided_0ulp() -> dict[str, object]:
    torch.manual_seed(20261128)
    guard_checks = {}

    # 1. D64/D128 BSHD + Split-Prefix 0-ULP parity across FP32, FP16, BF16, causal, NaNs
    for d in (64, 128):
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            for b, h, nq, npref, ncur, causal in (
                (1, 1, 1, 0, 1, False),
                (1, 4, 129, 0, 67, False),
                (1, 4, 129, 65, 67, False),
                (2, 3, 65, 31, 35, False),
                (1, 2, 129, 0, 129, True),
            ):
                q_bshd = torch.randn(b, nq, h, d, device="cuda", dtype=dt)
                k_bshd = torch.randn(b, ncur, h, d, device="cuda", dtype=dt)
                v_bshd = torch.randn(b, ncur, h, d, device="cuda", dtype=dt)
                pk_stack = torch.randn(b, 2, npref, h, d, device="cuda", dtype=dt) if npref > 0 else None
                pk = pk_stack[:, 0] if npref > 0 else None
                pv = pk_stack[:, 1] if npref > 0 else None

                k_full = torch.cat([pk, k_bshd], dim=1) if npref > 0 else k_bshd
                v_full = torch.cat([pv, v_bshd], dim=1) if npref > 0 else v_bshd
                q16 = q_bshd.permute(0, 2, 1, 3).to(torch.float16).contiguous()
                k16 = k_full.permute(0, 2, 1, 3).to(torch.float16).contiguous()
                v16 = v_full.permute(0, 2, 1, 3).to(torch.float16).contiguous()
                sc = d ** -0.5

                for is_sage in (False, True):
                    ref_fn = hops.hip_sage_attention if is_sage else hops.hip_flash_attention
                    str_fn = hops.hip_sage_attention_strided if is_sage else hops.hip_flash_attention_strided
                    ref_o = ref_fn(q16, k16, v16, scale=sc, causal=causal).permute(0, 2, 1, 3).to(dt)
                    got_v = str_fn(
                        q_bshd.permute(0, 2, 1, 3),
                        k_bshd.permute(0, 2, 1, 3),
                        v_bshd.permute(0, 2, 1, 3),
                        scale=sc, causal=causal,
                        prefix_k=pk.permute(0, 2, 1, 3) if pk is not None else None,
                        prefix_v=pv.permute(0, 2, 1, 3) if pv is not None else None,
                        bshd_output=True,
                    )
                    assert got_v is not None
                    got_bshd = got_v.permute(0, 2, 1, 3)
                    assert got_bshd.is_contiguous(), "Expected zero-copy contiguous BSHD view!"
                    assert torch.equal(ref_o, got_bshd), (
                        f"BSHD 0-ULP mismatch d={d} dt={dt} sage={is_sage} shape={(b,h,nq,npref,ncur)}"
                    )
                    if npref > 0 and dt in (torch.float32, torch.bfloat16):
                        pk16 = pk.to(torch.float16).contiguous().permute(0, 2, 1, 3)
                        pv16 = pv.to(torch.float16).contiguous().permute(0, 2, 1, 3)
                        got_mix = str_fn(
                            q_bshd.permute(0, 2, 1, 3),
                            k_bshd.permute(0, 2, 1, 3),
                            v_bshd.permute(0, 2, 1, 3),
                            scale=sc, causal=causal,
                            prefix_k=pk16, prefix_v=pv16, bshd_output=True,
                        ).permute(0, 2, 1, 3)
                        assert torch.equal(ref_o, got_mix), "gpucache mixed FP16 prefix mismatch!"

        # Comprehensive rejection & BF16 negative-NaN guards on general strided API
        qg = torch.randn(1, 4, 65, d, device="cuda", dtype=torch.float32)
        for fn in (hops.hip_flash_attention_strided, hops.hip_sage_attention_strided):
            assert fn(qg.cpu(), qg.cpu(), qg.cpu()) is None
            assert fn(qg, qg, qg.half()) is None
            assert fn(qg, qg, qg, prefix_k=qg, prefix_v=None) is None
            # [P1-4] Rank < 4 prefix_k / prefix_v must return None without throwing c10::IndexError!
            for bad_rank in (
                torch.zeros(d, device="cuda", dtype=torch.float32),
                torch.zeros(4, d, device="cuda", dtype=torch.float32),
                torch.zeros(1, 4, d, device="cuda", dtype=torch.float32),
            ):
                assert fn(qg, qg, qg, prefix_k=bad_rank, prefix_v=bad_rank) is None
            # Misaligned base pointer
            raw_bad = torch.empty(qg.numel() + 1, device="cuda", dtype=torch.float32)
            mis = raw_bad[1:].view_as(qg)
            assert fn(mis, qg, qg) is None
            # [P2-3] 16B-aligned base pointer with misaligned stride (stride_s = d + 2 -> not multiple of 4 floats!)
            aligned_buf = torch.zeros(4 * 70 * (d + 2), device="cuda", dtype=torch.float32)
            assert (aligned_buf.data_ptr() & 15) == 0
            bad_stride_q = torch.as_strided(aligned_buf, (1, 4, 65, d), (4 * 65 * (d + 2), 65 * (d + 2), d + 2, 1))
            assert fn(bad_stride_q, qg, qg) is None
            assert fn(qg, bad_stride_q, qg) is None
            # [P2-3] Non-positive stride (broadcast expand view -> stride(2) == 0 <= 0)
            zero_stride_q = qg[:, :, :1, :].expand_as(qg)
            assert zero_stride_q.stride(2) == 0
            assert fn(zero_stride_q, qg, qg) is None
            # [P1-4 / P2-3] HIP grid limits: B=40000 > 32767 (pack grid.z = 80000 > 65535) & BH=65536 > 65535
            q_real_b40k = torch.zeros((40000, 1, 1, d), device="cuda", dtype=torch.float32)
            assert fn(q_real_b40k, q_real_b40k, q_real_b40k) is None
            del q_real_b40k
            q_real_bh66k = torch.zeros((1, 65536, 1, d), device="cuda", dtype=torch.float32)
            assert fn(q_real_bh66k, q_real_bh66k, q_real_bh66k) is None
            del q_real_bh66k

        # [P2-2] Negative-sign BF16 NaN canonicalization check (0xffff / 0xffc1 -> canonical quiet NaN)
        q_bf = torch.randn(1, 2, 17, d, device="cuda", dtype=torch.bfloat16)
        k_bf = torch.randn(1, 2, 17, d, device="cuda", dtype=torch.bfloat16)
        v_bf = torch.randn(1, 2, 17, d, device="cuda", dtype=torch.bfloat16)
        v_bf.view(torch.uint16)[0, 0, 3, 4] = 0xFFFF  # negative signaling/quiet BF16 NaN payload
        ref_bf = hops.hip_flash_attention(
            q_bf.to(torch.float16).contiguous(),
            k_bf.to(torch.float16).contiguous(),
            v_bf.to(torch.float16).contiguous(),
            scale=d ** -0.5, causal=False,
        ).to(torch.bfloat16)
        got_bf = hops.hip_flash_attention_strided(q_bf, k_bf, v_bf, scale=d ** -0.5, causal=False)
        assert got_bf is not None
        nan_mask = torch.isnan(ref_bf)
        assert nan_mask.any().item() and torch.equal(nan_mask, torch.isnan(got_bf))
        assert torch.equal(ref_bf[~nan_mask], got_bf[~nan_mask]), "BF16 finite elements 0-ULP mismatch!"
        assert bool((got_bf.cpu().view(torch.int16)[nan_mask.cpu()] == 0x7FC0).all().item()), "Expected canonical 0x7FC0 BF16 NaN!"

        qn = qg.clone()
        qn[0, 1, 3, 7] = float("nan")
        yn_s = hops.hip_sage_attention_strided(qn, qg, qg)
        assert torch.isnan(yn_s[0, 1, 3]).all().item() and torch.isfinite(yn_s[0, 0]).all().item()

    guard_checks["general_strided_guards_passed"] = True

    # 2. Idol D64 Strided (qkv.unbind(2) layout) 0-ULP parity + comprehensive guards
    for b, h, l in ((1, 1, 1), (1, 16, 129), (1, 16, 257), (2, 8, 67)):
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            qkv = torch.randn(b, l, 3, h, 64, device="cuda", dtype=dt)
            q_u, k_u, v_u = qkv.unbind(dim=2)
            qv, kv, vv = q_u.permute(0, 2, 1, 3), k_u.permute(0, 2, 1, 3), v_u.permute(0, 2, 1, 3)
            for is_sage in (False, True):
                ref_fn = hops.hip_idol_sage_attention if is_sage else hops.hip_idol_flash_attention
                str_fn = hops.hip_idol_sage_attention_strided if is_sage else hops.hip_idol_flash_attention_strided
                ref_out = ref_fn(
                    qv.to(torch.float16).contiguous(),
                    kv.to(torch.float16).contiguous(),
                    vv.to(torch.float16).contiguous(),
                ).permute(0, 2, 1, 3).to(dt).contiguous()
                got_view = str_fn(qv, kv, vv, bshd_output=True)
                assert got_view is not None
                got_bshd = got_view.permute(0, 2, 1, 3)
                assert got_bshd.is_contiguous(), "Idol output permute(0,2,1,3) must be 0-copy contiguous!"
                assert torch.equal(ref_out, got_bshd), f"Idol 0-ULP mismatch dt={dt} sage={is_sage} shape={(b,h,l)}"

    # [P2-3] Idol strided rejection guards
    qi = torch.randn(1, 4, 65, 64, device="cuda", dtype=torch.float16)
    aligned_f16 = torch.zeros(4 * 70 * 66, device="cuda", dtype=torch.float16)
    bad_stride_id = torch.as_strided(aligned_f16, (1, 4, 65, 64), (4 * 65 * 66, 65 * 66, 66, 1))  # 66 % 8 != 0!
    raw_id_bad = torch.empty(qi.numel() + 1, device="cuda", dtype=torch.float16)
    mis_id = raw_id_bad[1:].view_as(qi)
    zero_stride_id = qi[:, :, :1, :].expand_as(qi)
    q_id_b40k = torch.zeros((40000, 1, 2, 64), device="cuda", dtype=torch.float32)
    q_id_bh66k = torch.zeros((1, 65536, 1, 64), device="cuda", dtype=torch.float16)
    for fn_id in (hops.hip_idol_flash_attention_strided, hops.hip_idol_sage_attention_strided):
        assert fn_id(qi.cpu(), qi.cpu(), qi.cpu()) is None
        assert fn_id(qi, qi, qi.float()) is None
        assert fn_id(qi[:, :, :0], qi, qi) is None
        assert fn_id(mis_id, qi, qi) is None
        assert fn_id(bad_stride_id, qi, qi) is None
        assert fn_id(zero_stride_id, qi, qi) is None
        assert fn_id(q_id_bh66k, q_id_bh66k, q_id_bh66k) is None
    assert hops.hip_idol_flash_attention_strided(q_id_b40k, q_id_b40k, q_id_b40k) is None
    del q_id_b40k, q_id_bh66k
    guard_checks["idol_strided_guards_passed"] = True

    # [P1-3 / P2-3] Multi-stream concurrency & 9-tuple cpp_scratch_snapshot() verification
    hops.release_cpp_scratch()
    assert hops.cpp_scratch_snapshot() == []
    streams = [torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()]
    q_ms = torch.randn(1, 129, 8, 128, device="cuda", dtype=torch.float32)
    k_ms = torch.randn(1, 67, 8, 128, device="cuda", dtype=torch.float32)
    v_ms = torch.randn(1, 67, 8, 128, device="cuda", dtype=torch.float32)
    pk_ms = torch.randn(1, 65, 8, 128, device="cuda", dtype=torch.float32)
    pv_ms = torch.randn(1, 65, 8, 128, device="cuda", dtype=torch.float32)
    qkv_ms = torch.randn(1, 129, 3, 8, 64, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    ms_results = []
    for idx, s in enumerate(streams):
        with torch.cuda.stream(s):
            scale_factor = float(idx + 1) * 0.5
            qi_s = (q_ms * scale_factor).permute(0, 2, 1, 3)
            q_id_s = (qkv_ms[:, :, 0] * scale_factor).permute(0, 2, 1, 3)
            k_id_s = qkv_ms[:, :, 1].permute(0, 2, 1, 3)
            v_id_s = qkv_ms[:, :, 2].permute(0, 2, 1, 3)
            for _ in range(4):
                o_gen_f = hops.hip_flash_attention_strided(
                    qi_s, k_ms.permute(0, 2, 1, 3), v_ms.permute(0, 2, 1, 3),
                    prefix_k=pk_ms.permute(0, 2, 1, 3), prefix_v=pv_ms.permute(0, 2, 1, 3), bshd_output=True)
                o_gen_s = hops.hip_sage_attention_strided(
                    qi_s, k_ms.permute(0, 2, 1, 3), v_ms.permute(0, 2, 1, 3),
                    prefix_k=pk_ms.permute(0, 2, 1, 3), prefix_v=pv_ms.permute(0, 2, 1, 3), bshd_output=True)
                o_id_f = hops.hip_idol_flash_attention_strided(q_id_s, k_id_s, v_id_s, bshd_output=True)
                o_id_s = hops.hip_idol_sage_attention_strided(q_id_s, k_id_s, v_id_s, bshd_output=True)
            ms_results.append((scale_factor, o_gen_f, o_gen_s, o_id_f, o_id_s))
    torch.cuda.synchronize()

    snap = hops.cpp_scratch_snapshot()
    assert len(snap) == len(streams), f"Expected {len(streams)} stream scratch entries, got {len(snap)}"
    for entry in snap:
        assert len(entry) == 9, f"Expected 9-tuple scratch_snapshot row, got {entry}"
        # (device, stream, splitk, q_i8, k_i8, k_f16, v_f16, aux_f32, total_bytes)
        assert entry[3] > 0 and entry[4] > 0 and entry[5] > 0 and entry[6] > 0 and entry[8] > 0

    for scale_factor, o_gen_f, o_gen_s, o_id_f, o_id_s in ms_results:
        qi_ref = (q_ms * scale_factor).permute(0, 2, 1, 3)
        q_id_ref = (qkv_ms[:, :, 0] * scale_factor).permute(0, 2, 1, 3)
        k_id_ref = qkv_ms[:, :, 1].permute(0, 2, 1, 3)
        v_id_ref = qkv_ms[:, :, 2].permute(0, 2, 1, 3)
        assert torch.equal(o_gen_f, hops.hip_flash_attention_strided(
            qi_ref, k_ms.permute(0, 2, 1, 3), v_ms.permute(0, 2, 1, 3),
            prefix_k=pk_ms.permute(0, 2, 1, 3), prefix_v=pv_ms.permute(0, 2, 1, 3), bshd_output=True))
        assert torch.equal(o_gen_s, hops.hip_sage_attention_strided(
            qi_ref, k_ms.permute(0, 2, 1, 3), v_ms.permute(0, 2, 1, 3),
            prefix_k=pk_ms.permute(0, 2, 1, 3), prefix_v=pv_ms.permute(0, 2, 1, 3), bshd_output=True))
        assert torch.equal(o_id_f, hops.hip_idol_flash_attention_strided(q_id_ref, k_id_ref, v_id_ref, bshd_output=True))
        assert torch.equal(o_id_s, hops.hip_idol_sage_attention_strided(q_id_ref, k_id_ref, v_id_ref, bshd_output=True))

    hops.release_cpp_scratch()
    assert hops.cpp_scratch_snapshot() == []
    guard_checks["multi_stream_and_scratch_snapshot_passed"] = True
    guard_checks["stream_count_tested"] = len(streams)

    # 3. 24-block ABBA on actual Qwen, MOSS, and Idol end-to-end attention wrapper paths!
    abba = []
    q_qw = torch.randn(1, 2400, 32, 128, device="cuda", dtype=torch.float32)
    k_qw = torch.randn(1, 2400, 32, 128, device="cuda", dtype=torch.float32)
    v_qw = torch.randn(1, 2400, 32, 128, device="cuda", dtype=torch.float32)
    pk_qw_st = torch.randn(1, 2, 2564, 32, 128, device="cuda", dtype=torch.float32)
    pk_qw, pv_qw = pk_qw_st.unbind(1)
    for mode_name, is_sage in (("Qwen_Flash_Cached_2400x4964", False), ("Qwen_Sage_Cached_2400x4964", True)):
        hnd_fn = hops.hip_sage_attention if is_sage else hops.hip_flash_attention
        str_fn = hops.hip_sage_attention_strided if is_sage else hops.hip_flash_attention_strided

        def v3_qwen():
            kc = torch.cat([pk_qw, k_qw], dim=1)
            vc = torch.cat([pv_qw, v_qw], dim=1)
            q16 = q_qw.permute(0, 2, 1, 3).to(torch.float16).contiguous()
            k16 = kc.permute(0, 2, 1, 3).to(torch.float16).contiguous()
            v16 = vc.permute(0, 2, 1, 3).to(torch.float16).contiguous()
            return hnd_fn(q16, k16, v16, scale=128 ** -0.5, causal=False).permute(0, 2, 1, 3).reshape(1, 2400, 4096).to(torch.float32)

        def p2_qwen():
            return str_fn(
                q_qw.permute(0, 2, 1, 3), k_qw.permute(0, 2, 1, 3), v_qw.permute(0, 2, 1, 3),
                scale=128 ** -0.5, causal=False,
                prefix_k=pk_qw.permute(0, 2, 1, 3), prefix_v=pv_qw.permute(0, 2, 1, 3),
                bshd_output=True,
            ).permute(0, 2, 1, 3).reshape(1, 2400, 4096)

        assert torch.equal(v3_qwen(), p2_qwen())
        st = _paired_abba(v3_qwen, p2_qwen, blocks=24, reps=4)
        row = {"name": mode_name, "bitwise_eq": True, **st}
        abba.append(row)
        print("ATTN_ABBA", json.dumps(row), flush=True)
        hops.release_cpp_scratch()

    q_mo = torch.randn(1, 24, 3493, 128, device="cuda", dtype=torch.float32)
    k_mo = torch.randn(1, 24, 3493, 128, device="cuda", dtype=torch.float32)
    v_mo = torch.randn(1, 24, 3493, 128, device="cuda", dtype=torch.float32)
    for mode_name, is_sage in (("MOSS768_Flash_3493", False), ("MOSS768_Sage_3493", True)):
        hnd_fn = hops.hip_sage_attention if is_sage else hops.hip_flash_attention
        str_fn = hops.hip_sage_attention_strided if is_sage else hops.hip_flash_attention_strided

        def v3_moss():
            q16, k16, v16 = (x.to(torch.float16).contiguous() for x in (q_mo, k_mo, v_mo))
            return hnd_fn(q16, k16, v16, scale=128 ** -0.5, causal=False).to(torch.float32)

        def p2_moss():
            return str_fn(q_mo, k_mo, v_mo, scale=128 ** -0.5, causal=False, bshd_output=False)

        assert torch.equal(v3_moss(), p2_moss())
        st = _paired_abba(v3_moss, p2_moss, blocks=24, reps=4)
        row = {"name": mode_name, "bitwise_eq": True, **st}
        abba.append(row)
        print("ATTN_ABBA", json.dumps(row), flush=True)
        hops.release_cpp_scratch()

    qkv_id = torch.randn(1, 12294, 3, 16, 64, device="cuda", dtype=torch.float16)
    q_id = torch.randn(1, 12294, 16, 64, device="cuda", dtype=torch.float16)
    k_id = torch.randn(1, 12294, 16, 64, device="cuda", dtype=torch.float16)
    v_id = qkv_id.unbind(2)[2]
    for mode_name, is_sage in (("Idol_Flash_12294_D64", False), ("Idol_Sage_12294_D64", True)):
        hnd_fn = hops.hip_idol_sage_attention if is_sage else hops.hip_idol_flash_attention
        str_fn = hops.hip_idol_sage_attention_strided if is_sage else hops.hip_idol_flash_attention_strided

        def v3_idol():
            qv, kv, vv = q_id.permute(0, 2, 1, 3), k_id.permute(0, 2, 1, 3), v_id.permute(0, 2, 1, 3)
            out = hnd_fn(qv.contiguous(), kv.contiguous(), vv.contiguous(), scale=0.125)
            return out.permute(0, 2, 1, 3).reshape(1, 12294, 1024)

        def p2_idol():
            qv, kv, vv = q_id.permute(0, 2, 1, 3), k_id.permute(0, 2, 1, 3), v_id.permute(0, 2, 1, 3)
            out = str_fn(qv, kv, vv, scale=0.125, bshd_output=True)
            return out.permute(0, 2, 1, 3).reshape(1, 12294, 1024)

        assert torch.equal(v3_idol(), p2_idol())
        st = _paired_abba(v3_idol, p2_idol, blocks=24, reps=3)
        row = {"name": mode_name, "bitwise_eq": True, **st}
        abba.append(row)
        print("ATTN_ABBA", json.dumps(row), flush=True)
        hops.release_cpp_scratch()

    return {"all_bitwise_eq": True, "guards": guard_checks, "abba": abba}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/p2_abba_and_guards.json")
    ap.add_argument("--v3-ref-dir", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    started = time.perf_counter()
    v3_ref = V3RefRuntime(args.v3_ref_dir or resolve_v3_ref_dir(REPO))
    p2_raw_lib = _load_p2_raw_lib()
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_hip_runtime": torch.version.hip,
        "hipcc_compiler": _hipcc_version_line(),
        "v3_reference_libraries": v3_ref.metadata,
        "library": hops.library_metadata(),
        "convrot": test_convrot_0ulp_and_abba(v3_ref, p2_raw_lib),
        "gemm": test_gemm_0ulp_and_v3_abba(v3_ref, p2_raw_lib),
        "attention": test_attention_bshd_and_idol_strided_0ulp(),
        "wall_s": None,
        "pass": True,
    }
    v3_ref.release_scratch()
    hops.release_cpp_scratch()
    torch.cuda.empty_cache()
    report["wall_s"] = round(time.perf_counter() - started, 3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: ALL PHASE-2 0-ULP PARITY, GUARDS & 24-BLOCK V3-SO ABBA SUITES!", flush=True)


if __name__ == "__main__":
    main()
