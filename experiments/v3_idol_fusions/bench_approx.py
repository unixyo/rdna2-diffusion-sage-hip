"""One bounded approximate-Sage study; original byte-exact gates are unchanged."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment
ensure_upstream_readonly()
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--full-model", action="store_true")
args = ap.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
runtime = runtime_environment(out)

import torch
from fused_rope import rope, install
from bench_idol_50step_ab import LAB, make_sdpa, attention_metadata
sys.path[:0] = [str(LAB), str(LAB / "upstream"), str(LAB / "scripts")]
import idol.models.layers as layers

MODE = 6
VARIANT = "hip_sage_v3"
OP_NRMSE_LIMIT = 1e-4
MODEL_NRMSE_LIMIT = 1e-3
MIN_MODEL_WALL_SPEEDUP = 1.01
original = layers.apply_rotary_emb
torch.set_num_threads(2)
torch.manual_seed(20261103)
here = Path(__file__).resolve().parent
result = {
    "experiment": "isolated approximate Sage-only RoPE mode6",
    "track": "approximate_sage_only", "arithmetic": MODE,
    "variant": VARIANT, "condition_cache": True,
    "production_modified": False,
    "original_strict_gate": "results/v3_idol_rope_gate_matrix/result.json",
    "strict_gate_status_unchanged": "rejected_bitwise",
    "runtime": runtime,
    "source_sha256": hashlib.sha256((here / "rope.hip").read_bytes()).hexdigest(),
    "library_sha256": hashlib.sha256((here / "libidol_rope.so").read_bytes()).hexdigest(),
    "build": json.loads((here / "build.json").read_text()),
    "limits": {"operator_nrmse": OP_NRMSE_LIMIT, "full_model_nrmse": MODEL_NRMSE_LIMIT,
               "minimum_full_model_wall_speedup": MIN_MODEL_WALL_SPEEDUP,
               "max_ulp": "reported, not used alone to reject cancellation/near-zero values",
               "ultimate_gate": "one matched-input 50-step Sage run, 8-view mean RGB <=0.45 and valid finite PLY"},
    "operator_cases": [], "guards": {}, "micro_timings": {},
    "full_model": None, "eligible_for_50step": False,
}

def save():
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")

def metrics(y, ref):
    if y is None:
        return {"rejected": True, "classification_equal": False}
    yf, rf = y.float(), ref.float()
    finite = torch.isfinite(yf) & torch.isfinite(rf)
    dy = yf[finite] - rf[finite]
    rr = rf[finite]
    rmse = float(dy.square().mean().sqrt()) if dy.numel() else 0.0
    rms_ref = float(rr.square().mean().sqrt()) if rr.numel() else 0.0
    nrmse = rmse / max(rms_ref, 1e-30)
    same_nan = bool(torch.equal(torch.isnan(y), torch.isnan(ref)))
    same_posinf = bool(torch.equal(torch.isposinf(y), torch.isposinf(ref)))
    same_neginf = bool(torch.equal(torch.isneginf(y), torch.isneginf(ref)))
    report = {
        "dtype": str(y.dtype), "max_abs": float(dy.abs().max()) if dy.numel() else 0.0,
        "rmse": rmse, "reference_rms": rms_ref, "nrmse": nrmse,
        "classification_equal": same_nan and same_posinf and same_neginf,
        "same_nan": same_nan, "same_posinf": same_posinf, "same_neginf": same_neginf,
        "all_finite": bool(torch.isfinite(y).all() and torch.isfinite(ref).all()),
        "bitwise_equal": bool(torch.equal(y.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))),
    }
    if y.dtype == ref.dtype == torch.float16:
        a = y.contiguous().view(torch.int16).int() & 65535
        b = ref.contiguous().view(torch.int16).int() & 65535
        a = torch.where((a & 32768) != 0, 32768 - (a & 32767), 32768 + a)
        b = torch.where((b & 32768) != 0, 32768 - (b & 32767), 32768 + b)
        ulp = (a[finite] - b[finite]).abs()
        report["max_fp16_ulp"] = int(ulp.max()) if ulp.numel() else 0
        report["finite_ulp_mismatches"] = int((ulp != 0).sum())
    return report

def small_error(m, limit):
    return not m.get("rejected") and m["classification_equal"] and m["nrmse"] <= limit

def timed(fn, repeats):
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    t0 = time.perf_counter()
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return {"gpu_ms": start.elapsed_time(end) / repeats,
            "wall_ms": (time.perf_counter() - t0) * 1000 / repeats}

def interleaved_operator(x, freqs):
    functions = {"original": lambda: original(x, freqs), "mode6": lambda: rope(x, freqs, MODE)}
    for fn in functions.values():
        for _ in range(3):
            fn()
    rows = []
    rng = random.Random(20261103 + x.shape[1])
    for round_index in range(3):
        order = list(functions)
        rng.shuffle(order)
        for name in order:
            rows.append({"round": round_index, "path": name, **timed(functions[name], 10)})
    summary = {}
    for name in functions:
        rr = [x for x in rows if x["path"] == name]
        summary[name] = {key: statistics.median(v[key] for v in rr) for key in ("gpu_ms", "wall_ms")}
    return {"rows": rows, "medians": summary,
            "wall_speedup": summary["original"]["wall_ms"] / summary["mode6"]["wall_ms"]}

def operator_case(name, x, freqs):
    ref = original(x, freqs)
    y = rope(x, freqs, MODE)
    m = metrics(y, ref)
    passed = small_error(m, OP_NRMSE_LIMIT)
    result["operator_cases"].append({"name": name, "shape": list(x.shape),
        "strides": list(x.stride()), "error": m, "passed": passed})
    save()
    print("ROPE_APPROX_OPERATOR", json.dumps(result["operator_cases"][-1]), flush=True)
    return passed

with torch.no_grad():
    passed = True
    for n in (1, 127, 129, 4101, 8192, 12294):
        packed = torch.randn(1, n, 3, 16, 64, device="cuda", dtype=torch.float16)
        x = packed[:, :, 1]
        angle = torch.randn(1, n, 16, 32, device="cuda") * 30
        freqs = torch.polar(torch.ones_like(angle), angle)
        passed &= operator_case(f"packed_qkv_N{n}", x, freqs)
        if n >= 4101:
            result["micro_timings"][str(n)] = interleaved_operator(x, freqs)
            save()

    x = torch.randn(2, 129, 16, 64, device="cuda", dtype=torch.float16)
    angle = torch.randn(1, 1, 1, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angle), angle)
    passed &= operator_case("broadcast_B2", x, freqs)
    first = rope(x, freqs, MODE)
    repeat = all(torch.equal(first.contiguous().view(torch.uint8),
                 rope(x, freqs, MODE).contiguous().view(torch.uint8)) for _ in range(16))
    result["guards"]["repeat_16_bitwise"] = bool(repeat)
    passed &= bool(repeat)

    values = torch.tensor([0., -0., 2**-24, -(2**-24), 2**-14, -(2**-14),
                           .25, -.25, 1., -1., 128., -128., 4096., -4096., 65504., -65504.],
                          device="cuda", dtype=torch.float16)
    special = values.repeat(1 * 127 * 16 * 64 // len(values)).reshape(1, 127, 16, 64)
    phases = torch.tensor([1+0j, -1+0j, 1j, -1j, complex(2**-.5, 2**-.5),
                           complex(2**-.5, -(2**-.5)), 0+0j, 2-2j],
                          device="cuda", dtype=torch.complex64).repeat(4).reshape(1, 1, 1, 32)
    passed &= operator_case("finite_extremes_zero_subnormal_cancellation", special, phases)
    passed &= operator_case("all_zero", torch.zeros_like(x), freqs)
    nonfinite = x.clone()
    nonfinite[0, 0, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")],
                                        device="cuda", dtype=torch.float16)
    passed &= operator_case("nonfinite_input", nonfinite, freqs)
    bad_phases = freqs.clone()
    bad_phases[0, 0, 0, 0] = complex(float("nan"), 1)
    bad_phases[0, 0, 0, 1] = complex(float("inf"), 0)
    passed &= operator_case("nonfinite_phase", x, bad_phases)
    storage = torch.empty(x.numel() + 1, device="cuda", dtype=torch.float16)
    invalid = {
        "cpu": rope(x.cpu(), freqs.cpu(), MODE),
        "bf16": rope(x.to(torch.bfloat16), freqs, MODE),
        "real_phase": rope(x, torch.view_as_real(freqs), MODE),
        "wrong_dim": rope(x[..., :32], freqs, MODE),
        "unaligned": rope(storage[1:].reshape(x.shape), freqs, MODE),
        "wrong_broadcast": rope(x, torch.empty(1, 1, 3, 32, device="cuda", dtype=torch.complex64), MODE),
        "zero_sequence": rope(x[:, :0], freqs, MODE),
        "invalid_mode": rope(x, freqs, 9),
    }
    result["guards"]["unsupported_return_none"] = {k: v is None for k, v in invalid.items()}
    passed &= all(v is None for v in invalid.values())
    result["operator_gate_passed"] = bool(passed)
    save()
    if not passed:
        result["status"] = "rejected_approx_operator_gate"
        result["full_model_skipped_reason"] = "Operator approximation or special-value/guard gate failed."
        save()
        raise SystemExit(2)

    if args.full_model:
        from safetensors.torch import load_file
        from tensordict import TensorDict
        from idol.models import LatentSeqMMFlowModel
        from idol_condition_cache import ConditionContextCache
        import scripts.rdna2_sage_attention as sage
        cfg = json.loads((LAB / "weights/authorized-local/config.json").read_text())["denoiser"]["args"]
        model = LatentSeqMMFlowModel(**cfg)
        model.load_state_dict(load_file(str(LAB / "weights/authorized-local/denoiser.safetensors")), strict=True)
        model.eval().requires_grad_(False).to("cuda")
        layers.ATTN_BACKEND = "sage_rdna2"
        sage.sdpa = make_sdpa(VARIANT)
        torch.manual_seed(20261103)
        noise = TensorDict({"latent": torch.randn(1, model.q_token_length, model.in_channels, device="cuda"),
                           "camera": torch.randn(1, 1, model.cam_channels, device="cuda")}, batch_size=1, device="cuda")
        cond = TensorDict({"feature1": torch.randn(1, 4101, cfg["cond_channels"], device="cuda"),
                          "feature2": torch.randn(1, 4101, cfg["cond2_channels"], device="cuda")}, batch_size=1, device="cuda")
        t = torch.tensor([500.], device="cuda")

        def path_call(candidate, measure=False):
            cache = ConditionContextCache(backend_token=lambda: (VARIANT, id(layers.apply_rotary_emb), id(sage.sdpa)))
            with install(MODE) if candidate else nullcontext({}) as hits:
                with cache.install(model):
                    y = model(noise, t, cond)
                    repeat_y = model(noise, t, cond)
                    repeat_equal = all(torch.equal(y[k].contiguous().view(torch.uint8),
                                       repeat_y[k].contiguous().view(torch.uint8)) for k in ("latent", "camera"))
                    timing = timed(lambda: model(noise, t, cond), 2) if measure else None
                stats = dict(hits)
            return y, timing, repeat_equal, stats, cache.report()

        ref, _, _, _, _ = path_call(False)
        y, _, rep, hits, cache_stats = path_call(True)
        errs = {key: metrics(y[key], ref[key]) for key in ("latent", "camera")}
        full_pass = all(small_error(e, MODEL_NRMSE_LIMIT) and e["all_finite"] for e in errs.values())
        full_pass &= rep and hits.get("hit", 0) > 0
        full = {"outputs": errs, "repeat_bitwise": rep, "rope_hits": hits,
                "condition_cache": cache_stats, "numerical_gate_passed": bool(full_pass)}
        result["full_model"] = full
        save()
        if full_pass:
            samples = []
            rng = random.Random(20261103)
            for round_index in range(3):
                order = [False, True]
                rng.shuffle(order)
                for candidate in order:
                    _, timing, rep, hit_count, _ = path_call(candidate, measure=True)
                    samples.append({"round": round_index, "path": "mode6" if candidate else "original",
                                    "repeat_bitwise": rep, "rope_hits": hit_count, **timing})
            medians = {name: {key: statistics.median(row[key] for row in samples if row["path"] == name)
                              for key in ("gpu_ms", "wall_ms")} for name in ("original", "mode6")}
            speedup = medians["original"]["wall_ms"] / medians["mode6"]["wall_ms"]
            full.update({"timing_samples": samples, "timing_medians": medians, "wall_speedup": speedup,
                         "timing_scope": "cached-condition complete denoiser forward; cache build/warm-up excluded",
                         "performance_gate_passed": speedup >= MIN_MODEL_WALL_SPEEDUP and
                             medians["mode6"]["gpu_ms"] < medians["original"]["gpu_ms"] and
                             all(row["repeat_bitwise"] for row in samples)})
            result["eligible_for_50step"] = bool(full["performance_gate_passed"])
        else:
            full["timing_skipped_reason"] = "Full-model approximate numerical/repeatability gate failed."
        result["attention_runtime_after_model"] = attention_metadata(VARIANT)
        result["attention_runtime_after_model"]["snapshot_phase"] = "after_full_model_probe"
        save()

result["status"] = ("approx_gate_pass_needs_one_50step_E2E" if result["eligible_for_50step"]
                    else "rejected_or_full_model_not_run")
save()
print("ROPE_APPROX_GATE", json.dumps({"status": result["status"], "eligible_for_50step": result["eligible_for_50step"],
                                    "full_model": result["full_model"]}), flush=True)
if args.full_model and not result["eligible_for_50step"]:
    raise SystemExit(2)
