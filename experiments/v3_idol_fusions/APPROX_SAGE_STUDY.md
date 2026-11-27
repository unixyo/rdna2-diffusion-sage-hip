# Separate approximate Sage study: existing RoPE arithmetic mode 6

The original byte-exact experiment remains rejected. Its original three-mode and nine-mode results, strict harnesses, kernel source and binary are unchanged. That result establishes ineligibility for the exact fusion contract; it does not, by itself, decide the user's separate Sage 50-step visual contract.

This bounded follow-up tests **only existing arithmetic mode 6**, with the production Idol Sage-v3 Attention API and immutable condition cache. It introduces no new kernel schedule or production dispatch. Flash defaults and exact GEMM are unchanged.

## Internal advance gates

The operator study records NRMSE, RMSE, maximum absolute error, maximum FP16 ULP distance and byte equality independently. It covers packed QKV strides, sequence boundaries, the actual N4101/N8192/N12294 shapes, broadcasting, sixteen repeated launches, signed zero, FP16 subnormal/extreme values, cancellation, NaN/Inf input and phase classifications, and unsupported requests.

Advancing to the model requires NRMSE <=1e-4 for each operator case, matching NaN/positive-infinity/negative-infinity classifications, repeatability and input guards. Maximum ULP distance is reported, not used alone as a rejection threshold: cancellation and near-zero values can have a large ULP count despite a small absolute error.

Only then is the complete denoiser loaded. A synthetic fixed-input t=500 comparison requires finite latent and camera outputs with NRMSE <=1e-3, repeatability, and actual fused-RoPE hits. The timing probe uses immutable condition reuse on both paths, excluding cache construction and warm-up from timing. Three rounds interleave baseline/candidate order; the candidate must improve median synchronized wall time by at least 1% and also reduce the median CUDA-event interval. These are explicit internal advance criteria, not replacements for the user's full-50-step visual gate.

A single model forward at one timestep is not a full-trajectory quality test. If any gate fails or the complete-model gain is insufficient, this bounded study stops and preserves the failure result.

## Serialized root-owned GPU commands

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B experiments/v3_idol_fusions/bench_approx.py \
  --out results/v3_idol_rope6_approx_gate --full-model
```

Only if result.json has eligible_for_50step=true:

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B experiments/v3_idol_fusions/e2e_approx.py \
  --gate results/v3_idol_rope6_approx_gate/result.json \
  --out results/v3_idol_sage_v3_rope6_approx
```

The runner fixes Sage-v3, condition cache, arithmetic6, 50 steps, the historical prepared RGB1024 lunchbox image and the fresh matched Triton reference. It verifies the gate's RoPE source/library and dedicated Attention library hashes. The existing official harness enforces mean eight-view RGB difference <=0.45, matched input pixels and valid finite PLY; it also preserves the denoiser and prepared-pipeline wall times. The process-local RoPE patch is restored on exit and its actual hits and source hashes are written separately to rope_fusion_approx.json.

**Final status: rejected at the internal complete-model numerical gate.** All eleven operator cases and input/repeat guards passed (maximum NRMSE 5.953104539e-6, maximum one FP16 ULP). The synthetic complete-denoiser latent NRMSE was 0.0234424927410 and camera NRMSE 0.0138362406649, exceeding the predeclared 1e-3 criterion. Full-model timing and the 50-step visual/PLY experiment were skipped; this is not an observed 50-step visual failure. No threshold was changed and no production path was adopted. [Original GPU result](../../results/v3_idol_rope6_approx_gate/result.json) and [complete final interpretation](../../results/V3_IDOL_ROPE_APPROX.md) preserve the failed study, including the faster isolated operator timings.
