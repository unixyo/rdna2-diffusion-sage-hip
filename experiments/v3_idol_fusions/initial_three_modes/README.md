# Isolated Idol complex RoPE fusion candidate

This experiment changes no production kernel, shim or upstream file. It is a candidate for the measured 3.8223% RoPE category in the complete 50-step Sage-v2 denoiser profile.

## Why this operation

The actual denoiser calls apply_rotary_emb on Q and K before MultiHeadRMSNorm. Its eager path explicitly converts a strided FP16 QKV view to FP32, multiplies its complex64 view by learned complex64 phase, then converts to FP16. These are three separate tensor operations in the current eager/no_compile path. The fused kernel performs the same FP32 complex multiplication and rounds to FP16 only at the end.

At each complex pair, nominal tensor traffic drops from 48 bytes (12-byte cast + 24-byte multiply + 12-byte cast) to 16 bytes (4-byte input + 8-byte phase + 4-byte output). For B1,N12294,H16,D64 that removes about 201.4 MB per Q/K application. These are traffic estimates, not performance results; caches and launch overhead affect real timing.

LayerNorm32/MultiHeadRMSNorm were not selected for this first candidate because matching PyTorch's reduction order and sqrt/divide behavior would introduce additional numerical variables. The chosen RoPE operation has no reduction.

## Arithmetic contract

The installed PyTorch c10 complex multiplication source computes real=a*c-b*d and imag=a*d+b*c in FP32. Compiler contraction may affect intermediate rounding, so the experimental library contains three explicitly controlled evaluation orders: 0 separate FP32 operations, 1 FMA on the first product, 2 FMA on the second product. All are built with -ffp-contract=off except explicit fmaf calls. No mode is eligible unless actual GPU output bytes match the installed PyTorch operation, including full denoiser latent and camera outputs. This is one fusion candidate, not three different approximation tracks.

Supported inputs are CUDA FP16 [B,N,H,64] with contiguous final dimension and positive/even outer strides, and contiguous CUDA complex64 [B or1,N or1,H or1,32] phases. Odd-aligned views, incompatible shapes/dtypes and real-valued RoPE fall back. QKV-strided views are supported directly; there is no input-contiguous copy.

## Build and gates

The CPU-only build.py uses the existing AMD clang23 compiler and writes its exact version, command, source/library SHA, full compiler logs, and a warning/spill/scratch gate in build.json. All three kernels built with VGPR spill0, SGPR spill0, scratch0 and warning0 on gfx1030.

GPU tests are not run by the implementing subagent. The main worker must serialize them with every other GPU job:

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B experiments/v3_idol_fusions/bench.py \
  --out results/v3_idol_rope_gate --full-model
```

The micro gate covers boundaries, noncontiguous packed QKV views, broadcast phases, repeated output, NaN/Inf propagation, alignment and unsupported input rejection. Timing includes output allocation and Python/ctypes wrapper cost. It tests actual N4101/N8192/N12294 sizes. Only micro-byte-exact modes proceed to the actual full model; no full-model pass is substituted for 50-step visual/time acceptance.

If a mode is exact and shows a meaningful gain, an isolated actual 50-step run can use e2e.py. Example arguments are shown with arithmetic0 only as syntax; choose the measured passing mode:

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B experiments/v3_idol_fusions/e2e.py \
  --arithmetic 0 --variant hip_sage_v2 --steps 50 \
  --prepared-input ~/DevSpace/idol-rdna2-lab01/outputs/triton_rdna2_full50_20261103/obj-lunchbox_input.png \
  --reference results/v3_idol_triton_ref_fixed_input/preview \
  --out results/v3_idol_rope_50step
```

The runner temporarily replaces only the in-process layers.apply_rotary_emb function, calls the existing benchmark, restores the function on exit, and writes source/library hashes and all hit/fallback counts to rope_fusion.json. Prepared-input timing semantics, PLY validation, matched-input check and the original Flash/Sage visual thresholds remain those of the official harness.

Status: CPU build gate passed; GPU parity, performance, and full-50-step acceptance pending.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
