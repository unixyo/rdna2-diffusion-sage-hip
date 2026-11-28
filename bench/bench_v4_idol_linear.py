#!/usr/bin/env python3
"""Actual-input byte gate and low-overhead ABBA for opt-in Idol RePo pairing.

Run only through the root-owned serialized GPU runner. The initial profile
bounds the opportunity at about 14.7 ms/pass, so this isolated experiment is
rejected immediately if a single paired FP32 projection changes any output bit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment


def sha_tensor(x):
    import torch
    raw = x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def output_metrics(a, b):
    import torch
    result = {}
    for key in ("latent", "camera"):
        x, y = a[key].detach().float().cpu(), b[key].detach().float().cpu()
        sa, sb = sha_tensor(x), sha_tensor(y)
        result[key] = {"shape": list(x.shape), "baseline_sha256": sa, "candidate_sha256": sb,
                       "bitwise_equal": sa == sb, "max_abs": float((x-y).abs().max()),
                       "finite": bool(torch.isfinite(y).all())}
    return result


def main():
    ensure_upstream_readonly()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scope", choices=("all", "main"), default="all")
    ap.add_argument("--micro-blocks", type=int, default=24)
    ap.add_argument("--micro-reps", type=int, default=16)
    ap.add_argument("--full-blocks", type=int, default=2)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(REPO):
        ap.error("--out must be inside the dedicated repository")
    if min(args.micro_blocks, args.micro_reps) <= 0 or args.full_blocks < 0:
        ap.error("micro blocks/reps must be positive and full blocks nonnegative")
    runtime_environment(args.out)

    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from tensordict import TensorDict
    devspace = Path(os.environ.get("DEVSPACE_DIR", str(Path.home() / "DevSpace")))
    lab = Path(os.environ.get("IDOL_LAB_DIR", str(devspace / "idol-rdna2-lab01")))
    for p in (lab, lab / "upstream", lab / "scripts", REPO / "src"):
        sys.path.insert(0, str(p))
    from idol.models import LatentSeqMMFlowModel, layers
    import scripts.rdna2_sage_attention as sage
    from bench_idol_50step_ab import make_sdpa
    from v4_idol_linear import RePoPairLinearFusion, tensor_bytes_equal
    import rdna2_hip_ops as hops

    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    conf = json.loads((lab / "weights/authorized-local/config.json").read_text())
    model = LatentSeqMMFlowModel(**conf["denoiser"]["args"])
    model.load_state_dict(load_file(str(lab / "weights/authorized-local/denoiser.safetensors")), strict=True)
    model.eval().requires_grad_(False).to("cuda")
    noise = TensorDict({"latent": torch.randn(1, model.q_token_length, model.in_channels, device="cuda"),
                        "camera": torch.randn(1, 1, model.cam_channels, device="cuda")},
                       batch_size=1, device="cuda")
    cond = TensorDict({"feature1": torch.randn(1, 4101, conf["denoiser"]["args"]["cond_channels"], device="cuda"),
                       "feature2": torch.randn(1, 4101, conf["denoiser"]["args"]["cond2_channels"], device="cuda")},
                      batch_size=1, device="cuda")
    timestep = torch.tensor([500.0], device="cuda")
    layers.ATTN_BACKEND = "sage_rdna2"
    sage.sdpa = make_sdpa("hip_sage_v3")
    report = {"candidate": "RePo gate/content paired FP32 Linear", "accepted": False,
              "seed": 20261103, "timestep": 500.0, "scope": args.scope,
              "library": hops.library_metadata(), "micro": [], "full": None,
              "timing_scope": "official model shape synthetic-input forward; not 50-step sample_flow"}

    def save():
        (args.out / "idol_linear_pair.json").write_text(json.dumps(report, indent=2) + "\n")

    def clean():
        hops.release_cpp_scratch()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        # Baseline compiles/warms the actual full model before any pair candidate.
        baseline = model(noise, timestep, cond)
        torch.cuda.synchronize()
        baseline = {k: baseline[k].detach().float().cpu() for k in ("latent", "camera")}
        fusion = RePoPairLinearFusion(scope=args.scope, capture_representatives=True)
        with fusion.install(model):
            fusion.mode = "validate"
            checked = model(noise, timestep, cond)
            torch.cuda.synchronize()
            report["calibration_output"] = output_metrics(baseline, checked)
            del checked
            report["calibration"] = fusion.report()
            exact = report["calibration"]["all_actual_pairs_passed"] and all(
                v["bitwise_equal"] and v["max_abs"] == 0 and v["finite"]
                for v in report["calibration_output"].values())
            if exact:
                # Benchmark raw paired projections on inputs produced by this model.
                # Weight packing is lifecycle setup and excluded from all arm timers.
                for shape, captured in list(fusion.representatives.items()):
                    rec, x = captured["record"], captured["input"]
                    def reference_pair():
                        return F.linear(x, rec["gate"].weight), F.linear(x, rec["content"].weight)
                    def candidate_pair():
                        return F.linear(x, rec["packed"]).split(128, dim=-1)
                    reference, candidate = reference_pair(), candidate_pair()
                    pair_exact = all(tensor_bytes_equal(a, b) for a, b in zip(reference, candidate))
                    if not pair_exact:
                        raise AssertionError("Repeated representative projection failed byte gate")
                    del reference, candidate
                    for fn in (reference_pair, candidate_pair):
                        for _ in range(4):
                            warm = fn()
                        torch.cuda.synchronize()
                        del warm
                    rows = []
                    for block in range(args.micro_blocks):
                        order = (False, True, True, False) if block % 2 == 0 else (True, False, False, True)
                        slots = []
                        for use_pair in order:
                            clean()
                            fn = candidate_pair if use_pair else reference_pair
                            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            started = time.perf_counter()
                            start.record()
                            for _ in range(args.micro_reps):
                                value = fn()
                            end.record()
                            torch.cuda.synchronize()
                            slots.append({"candidate": use_pair, "gpu_ms": start.elapsed_time(end)/args.micro_reps,
                                          "host_ms": (time.perf_counter()-started)*1000/args.micro_reps,
                                          "peak_alloc_mib": torch.cuda.max_memory_allocated()/1048576})
                            del value
                        a = statistics.mean(s["gpu_ms"] for s in slots if not s["candidate"])
                        b = statistics.mean(s["gpu_ms"] for s in slots if s["candidate"])
                        rows.append({"block": block, "a_ms": a, "b_ms": b, "ratio": a/b, "slots": slots})
                    report["micro"].append({
                        "module": rec["name"], "input_shape": list(shape), "dtype": str(x.dtype),
                        "N_before": 128, "N_after": 256, "K": 1024, "byte_gate": pair_exact,
                        "blocks": args.micro_blocks, "reps": args.micro_reps,
                        "a_median_ms": statistics.median(r["a_ms"] for r in rows),
                        "b_median_ms": statistics.median(r["b_ms"] for r in rows),
                        "paired_ratio_median": statistics.median(r["ratio"] for r in rows),
                        "wins": sum(r["b_ms"]<r["a_ms"] for r in rows), "rows": rows})
                    save()
                # Drop captured intermediate activations before both full-forward arms.
                fusion.representatives.clear()
                captured = rec = x = None
                for mode in ("disabled", "enabled"):
                    fusion.mode = mode
                    warm = model(noise, timestep, cond)
                    torch.cuda.synchronize()
                    warm_error = output_metrics(baseline, warm)
                    if not all(v["bitwise_equal"] for v in warm_error.values()):
                        raise AssertionError("Full-forward warm byte gate failed")
                    del warm
                rows = []
                for block in range(args.full_blocks):
                    order = ("disabled", "enabled", "enabled", "disabled") if block % 2 == 0 else (
                        "enabled", "disabled", "disabled", "enabled")
                    slots = []
                    for mode in order:
                        fusion.mode = mode
                        clean()
                        before = int(fusion.counts["fused_gate_calls"])
                        started = time.perf_counter()
                        value = model(noise, timestep, cond)
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-started
                        errors = output_metrics(baseline, value)
                        if not all(v["bitwise_equal"] and v["finite"] for v in errors.values()):
                            raise AssertionError("Full-forward measured byte gate failed")
                        slots.append({"mode": mode, "wall_s": elapsed,
                                      "fused_gate_calls": int(fusion.counts["fused_gate_calls"])-before,
                                      "peak_alloc_mib": torch.cuda.max_memory_allocated()/1048576,
                                      "output_errors": errors})
                        del value
                    a = statistics.mean(s["wall_s"] for s in slots if s["mode"] == "disabled")
                    b = statistics.mean(s["wall_s"] for s in slots if s["mode"] == "enabled")
                    rows.append({"block": block, "a_s": a, "b_s": b, "ratio": a/b, "slots": slots})
                    report["full"] = {"blocks": len(rows),
                                      "a_median_s": statistics.median(r["a_s"] for r in rows),
                                      "b_median_s": statistics.median(r["b_s"] for r in rows),
                                      "paired_ratio_median": statistics.median(r["ratio"] for r in rows),
                                      "wins": sum(r["b_s"]<r["a_s"] for r in rows), "rows": rows}
                    save()
                report["accepted"] = True
                report["acceptance_scope"] = "actual-input and full-forward bytes only; speed adoption and 50-step sample_flow remain separate"
            else:
                report["rejection_reason"] = "Actual paired projection or full-forward output changed bits; no candidate timing/adoption"
            report["before_exit"] = fusion.report()
        report["after_exit"] = fusion.report()
        clean()
    save()
    print("V4_IDOL_LINEAR_PAIR", json.dumps({k: report[k] for k in
          ("accepted", "calibration", "calibration_output", "full")}), flush=True)


if __name__ == "__main__":
    main()
