#!/usr/bin/env python3
"""C++ v4 GEMM entry-point parity and guards; run only in the owner's serial GPU queue.

No build/JIT, model import, or benchmark timing is performed. The explicit
candidate path must preserve P2 outputs and None rejection semantics.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment


def vram_used():
    path = Path("/sys/class/drm/card1/device/mem_info_vram_used")
    return int(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="0,1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ids = [int(x) for x in args.candidates.split(",")]
    if not ids or len(set(ids)) != len(ids) or any(x < 0 or x > 10 for x in ids):
        raise ValueError("Select unique candidate IDs in 0..10")
    out = Path(args.out).resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Output must remain in the dedicated workspace")
    ensure_upstream_readonly()
    environment = runtime_environment(out.parent / "runtime")
    before = vram_used()
    if before is not None and before >= 100 * 1024**2:
        raise RuntimeError(f"Exclusive GPU preflight failed: {before / 1024**2:.1f} MiB")
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    sys.path.insert(0, str(ROOT / "src"))
    import rdna2_hip_ops as hops
    ext = hops.get_extension()
    metadata = hops.extension_metadata()
    if not metadata["source_files_match_manifest"] or not metadata["extension_matches_manifest"]:
        raise RuntimeError("C++ build provenance failed")
    paths = [ROOT / "src" / name for name in (
        "rdna2_diffusion.hip", "rdna2_gemm_v4.inc", "rdna2_gemm_wide_v4.inc",
        "rdna2_gemm_lds_only_v4.inc", "rdna2_hip_cpp.cpp", "rdna2_hip_ops.py",
        "librdna2_diffusion.so")]
    paths += [Path(metadata["extension_path"]), Path(metadata["manifest_path"])]
    def fingerprint():
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    provenance = fingerprint()
    result = dict(kind="cpp_v4_entry_guards_not_timing", candidates=ids,
                  torch=str(torch.__version__), hip=torch.version.hip,
                  device=torch.cuda.get_device_name(), environment=environment,
                  cpp_extension=metadata, provenance=provenance,
                  vram_before_bytes=before, start_time_unix=time.time(),
                  valid=[], rejected=[], invalid_candidates=[], auto_selection=[], cleanup_count=0, passed=False)
    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(out)
    def clean():
        torch.cuda.synchronize()
        hops.release_cpp_scratch()
        if hops.cpp_scratch_snapshot() != []:
            raise AssertionError("release_cpp_scratch left persistent buffers")
        gc.collect()
        torch.cuda.empty_cache()
        result["cleanup_count"] += 1
    def make(M=17, N=19, K=64, scalar=False):
        return dict(a=torch.randint(-128, 128, (M, K), device="cuda", dtype=torch.int8),
                    w=torch.randint(-128, 128, (N, K), device="cuda", dtype=torch.int8),
                    a_scale=torch.rand(M, device="cuda") * 0.013,
                    w_scale=torch.rand(1 if scalar else N, device="cuda") * 0.017,
                    bias=None, residual=None, residual_scale=None, out_code=0,
                    separate_fma=False)
    def call(case, candidate=None):
        values = [case[k] for k in ("a", "w", "a_scale", "w_scale", "bias",
                                    "residual", "residual_scale", "out_code", "separate_fma")]
        return ext.int8_gemm(*values) if candidate is None else ext.int8_gemm_v4(*values, candidate)
    def check_valid(name, case, expect_split=False):
        reference = call(case)
        if reference is None:
            raise AssertionError((name, "P2 unexpectedly rejected valid input"))
        ref_bytes = reference.cpu().contiguous().view(torch.uint8)
        ref_dtype = str(reference.dtype)
        if expect_split and not any(row[2] > 0 for row in hops.cpp_scratch_snapshot()):
            raise AssertionError((name, "P2 auto Split-K scratch absent"))
        del reference
        clean()
        for candidate in ids:
            actual = call(case, candidate)
            if actual is None:
                raise AssertionError((name, candidate, "v4 rejected valid input"))
            exact = bool(torch.equal(actual.cpu().contiguous().view(torch.uint8), ref_bytes))
            split_present = any(row[2] > 0 for row in hops.cpp_scratch_snapshot())
            row = dict(case=name, candidate=candidate, shape=list(actual.shape),
                       dtype=str(actual.dtype), bitwise_eq=exact)
            if expect_split:
                row["splitk_scratch_present"] = split_present
            result["valid"].append(row)
            if not exact or str(actual.dtype) != ref_dtype or (expect_split and not split_present):
                raise AssertionError(row)
            del actual
            clean()
        save()
    def check_rejected(name, case):
        if call(case) is not None:
            raise AssertionError((name, "P2 rejection expectation was wrong"))
        clean()
        for candidate in ids:
            rejected = call(case, candidate) is None
            row = dict(case=name, candidate=candidate, p2_none=True, v4_none=rejected)
            result["rejected"].append(row)
            if not rejected:
                raise AssertionError(row)
            clean()
        save()
    try:

        # Shape-only selector checks use real metadata tensors and allocate no GPU buffers.
        auto_shapes = [(2400,4096,4096,9), (4964,24576,4096,10),
                       (2400,24576,4096,0), (2400,4096,12288,0),
                       (4964,4096,4096,0), (4964,4096,12288,0),
                       (3493,9216,3072,0), (3493,3072,3072,0),
                       (3493,16384,3072,0), (3493,3072,8192,0),
                       (1061,9216,3072,0), (1061,3072,3072,0),
                       (1061,16384,3072,0), (1061,3072,8192,0), (17,19,64,0)]
        for M, N, K, expected in auto_shapes:
            a_meta = torch.empty((M,K), dtype=torch.int8, device="meta")
            w_meta = torch.empty((N,K), dtype=torch.int8, device="meta")
            actual = hops.gemm_v4_candidate_id(a_meta, w_meta)
            row = dict(shape=[M,N,K], expected=expected, actual=actual, policy="fp32_default")
            result["auto_selection"].append(row)
            if actual != expected:
                raise AssertionError(row)
            for policy, overrides in (
                ("fp16", dict(out_dtype=torch.float16)),
                ("bf16", dict(out_dtype=torch.bfloat16)),
                ("separate_fma", dict(separate_fma=True)),
                ("residual", dict(residual=torch.empty((), device="meta"))),
            ):
                actual = hops.gemm_v4_candidate_id(a_meta, w_meta, **overrides)
                row = dict(shape=[M,N,K], expected=0, actual=actual, policy=policy)
                result["auto_selection"].append(row)
                if actual != 0:
                    raise AssertionError(row)
        for a_shape, w_shape in (((1,2400,4096),(4096,4096)),
                                 ((2400,4096),(1,4096,4096))):
            actual = hops.gemm_v4_candidate_id(
                torch.empty(a_shape,device="meta"), torch.empty(w_shape,device="meta"))
            result["auto_selection"].append(dict(policy="rank_guard", expected=0, actual=actual))
            if actual != 0:
                raise AssertionError("AUTO rank guard failed")
        save()
        # Every scalar/per-column, bias and contraction combination, plus tails
        # on both axes of every experimental tile and a K32-only fallback.
        for M, N, K in ((1, 1, 64), (17, 19, 64), (129, 133, 192), (31, 67, 96)):
            for scalar in (False, True):
                case = make(M, N, K, scalar)
                bias = torch.randn(N, device="cuda") * 0.1
                for has_bias in (False, True):
                    for sf in (False, True):
                        check_valid(f"tail_{M}_{N}_{K}_scalar{int(scalar)}_bias{int(has_bias)}_sf{int(sf)}",
                                    dict(case, bias=bias if has_bias else None, separate_fma=sf))
                del case, bias
        # Supported low-precision and residual routes must delegate identically.
        for dtype_code in (1, 2):
            for scalar in (False, True):
                case = make(65, 67, 128, scalar)
                check_valid(f"output_dtype{dtype_code}_scalar{int(scalar)}",
                            dict(case, out_code=dtype_code, bias=torch.randn(67, device="cuda")))
        for sf in (False, True):
            case = make(65, 67, 128)
            check_valid(f"residual_sf{int(sf)}",
                        dict(case, residual=torch.randn(65, 67, device="cuda"),
                             residual_scale=torch.rand(67, device="cuda"), separate_fma=sf))
        check_valid("auto_splitk_tail", make(65, 67, 8192), expect_split=True)
        # C++ intentionally converts these metadata tensors to contiguous FP32.
        case = make()
        check_valid("accepted_scale_bias_conversion",
                    dict(case, a_scale=torch.rand(34, device="cuda", dtype=torch.float64)[::2],
                         w_scale=torch.rand(38, device="cuda", dtype=torch.float16)[::2],
                         bias=torch.randn(38, device="cuda", dtype=torch.bfloat16)[::2]))
        # All--128 products exercise the upper accumulation range while staying valid.
        case = make(1, 1, 131008)
        case["a"].fill_(-128); case["w"].fill_(-128)
        check_valid("large_k_signed_extrema", case, expect_split=True)

        good = make()
        M, K = good["a"].shape
        N = good["w"].shape[0]
        residual = torch.randn(M, N, device="cuda")
        rs = torch.rand(N, device="cuda")
        bad = [
            ("a_float", dict(good, a=good["a"].float())),
            ("w_float", dict(good, w=good["w"].float())),
            ("a_cpu", dict(good, a=good["a"].cpu())),
            ("w_cpu", dict(good, w=good["w"].cpu())),
            ("a_rank3", dict(good, a=good["a"].unsqueeze(0))),
            ("w_rank3", dict(good, w=good["w"].unsqueeze(0))),
            ("a_noncontiguous", dict(good, a=torch.empty((K, M), device="cuda", dtype=torch.int8).T)),
            ("w_noncontiguous", dict(good, w=torch.empty((K, N), device="cuda", dtype=torch.int8).T)),
            ("a_misaligned", dict(good, a=torch.empty(M*K+1, device="cuda", dtype=torch.int8)[1:].view(M, K))),
            ("w_misaligned", dict(good, w=torch.empty(N*K+1, device="cuda", dtype=torch.int8)[1:].view(N, K))),
            ("k_mismatch", dict(good, w=torch.empty(N, K+32, device="cuda", dtype=torch.int8))),
            ("k_not_multiple32", make(17, 19, 48)),
            ("k_accumulation_overflow_bound", make(1, 1, 131072)),
            ("m_zero", make(0, 19, 64)),
            ("n_zero", make(17, 0, 64)),
            ("k_zero", make(17, 19, 0)),
            ("a_scale_count", dict(good, a_scale=torch.ones(1, device="cuda"))),
            ("w_scale_count", dict(good, w_scale=torch.ones(2, device="cuda"))),
            ("a_scale_cpu", dict(good, a_scale=good["a_scale"].cpu())),
            ("w_scale_cpu", dict(good, w_scale=good["w_scale"].cpu())),
            ("bias_count", dict(good, bias=torch.ones(N+1, device="cuda"))),
            ("bias_cpu", dict(good, bias=torch.ones(N))),
            ("out_code_negative", dict(good, out_code=-1)),
            ("out_code_unknown", dict(good, out_code=3)),
            ("separate_fma_fp16", dict(good, out_code=1, separate_fma=True)),
            ("separate_fma_bf16", dict(good, out_code=2, separate_fma=True)),
            ("residual_missing_scale", dict(good, residual=residual)),
            ("residual_missing_value", dict(good, residual_scale=rs)),
            ("residual_scale_scalar", dict(good, residual=residual, residual_scale=torch.ones(1, device="cuda"))),
            ("residual_scale_count", dict(good, residual=residual, residual_scale=torch.ones(N+1, device="cuda"))),
            ("residual_scale_cpu", dict(good, residual=residual, residual_scale=rs.cpu())),
            ("residual_cpu", dict(good, residual=residual.cpu(), residual_scale=rs)),
            ("residual_fp16", dict(good, residual=residual.half(), residual_scale=rs)),
            ("residual_noncontiguous", dict(good, residual=torch.empty((N, M), device="cuda").T, residual_scale=rs)),
            ("residual_count", dict(good, residual=torch.empty(M, N+1, device="cuda"), residual_scale=rs)),
            ("residual_with_bias", dict(good, residual=residual, residual_scale=rs, bias=torch.zeros(N, device="cuda"))),
            ("residual_with_scalar_b", dict(good, residual=residual, residual_scale=rs, w_scale=torch.ones(1, device="cuda"))),
            ("residual_output_fp16", dict(good, residual=residual, residual_scale=rs, out_code=1)),
        ]
        for name, case in bad:
            check_rejected(name, case)
        for candidate in (-1, 11, 2147483647):
            rejected = call(good, candidate) is None
            row = dict(candidate=candidate, rejected=rejected)
            result["invalid_candidates"].append(row)
            if not rejected:
                raise AssertionError(row)
            clean()
        result["passed"] = True
    except Exception:
        result["error"] = traceback.format_exc()
        raise
    finally:
        clean()
        final = fingerprint()
        result["provenance_stable"] = {p: final[p] == value for p, value in provenance.items()}
        if not all(result["provenance_stable"].values()):
            result["passed"] = False
            result["provenance_error"] = "Source or binary changed during guard suite"
        result["finish_time_unix"] = time.time()
        result["vram_in_process_end_bytes"] = vram_used()
        result["scratch_at_end"] = hops.cpp_scratch_snapshot()
        result["end_note"] = "The owning serial launcher must verify VRAM below50MiB after process exit."
        save()
    if not result["passed"]:
        raise AssertionError("C++ v4 guards failed")
    print(json.dumps(dict(passed=True, valid=len(result["valid"]), rejected=len(result["rejected"]),
                          invalid_candidates=len(result["invalid_candidates"]), auto_selection=len(result["auto_selection"]),
                          cleanup_count=result["cleanup_count"]), sort_keys=True))


if __name__ == "__main__":
    main()
