# Isolated Idol complex RoPE fusion candidate

This experiment changes no production kernel, shim or upstream file. It is a candidate for the measured 3.8223% RoPE category in the complete 50-step Sage-v2 denoiser profile.

## Why this operation

The actual denoiser calls apply_rotary_emb on Q and K before MultiHeadRMSNorm. Its eager path explicitly converts a strided FP16 QKV view to FP32, multiplies its complex64 view by learned complex64 phase, then converts to FP16. These are three separate tensor operations in the current eager/no_compile path. The fused kernel performs the same FP32 complex multiplication and rounds to FP16 only at the end.

At each complex pair, nominal tensor traffic drops from 48 bytes (12-byte cast + 24-byte multiply + 12-byte cast) to 16 bytes (4-byte input + 8-byte phase + 4-byte output). For B1,N12294,H16,D64 that removes about 201.4 MB per Q/K application. These are traffic estimates, not performance results; caches and launch overhead affect real timing.

LayerNorm32/MultiHeadRMSNorm were not selected for this first candidate because matching PyTorch's reduction order and sqrt/divide behavior would introduce additional numerical variables. The chosen RoPE operation has no reduction.

## Arithmetic contract

The installed PyTorch c10 complex multiplication source computes real=a*c-b*d and imag=a*d+b*c in FP32. Compiler contraction may affect intermediate rounding, so the experimental library covers all nine independent real/imaginary combinations of three explicitly controlled component evaluation orders: separate FP32 operations, FMA on the first product, and FMA on the second product. Mode IDs 0/1/2 preserve the original matching choices (0,0)/(1,1)/(2,2); modes 3..8 are (0,1)/(0,2)/(1,0)/(1,2)/(2,0)/(2,1). All are built with -ffp-contract=off except explicit fmaf calls. No mode is eligible unless actual GPU output bytes match the installed PyTorch operation, including full denoiser latent and camera outputs. This remains one fusion candidate with a strict byte equality contract.

Supported inputs are CUDA FP16 [B,N,H,64] with contiguous final dimension and positive/even outer strides, and contiguous CUDA complex64 [B or1,N or1,H or1,32] phases. Odd-aligned views, incompatible shapes/dtypes and real-valued RoPE fall back. QKV-strided views are supported directly; there is no input-contiguous copy.

## Build and gates

The CPU-only build.py uses the existing AMD clang23 compiler and writes its exact version, command, source/library SHA, full compiler logs, and a warning/spill/scratch gate in build.json. All nine kernels built with VGPR spill0, SGPR spill0, scratch0 and warning0 on gfx1030.

GPU tests are not run by the implementing subagent. The main worker must serialize them with every other GPU job:

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B experiments/v3_idol_fusions/bench.py \
  --out results/v3_idol_rope_gate_matrix --full-model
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

## Final result: rejected by the unchanged byte gate

Both the initial three-mode experiment and the bounded nine-mode retry failed micro byte equality against the installed PyTorch complex operation. The CPU build/resource gate passed, but that does not satisfy the numerical contract. No mode was eligible; the harness therefore skipped full-model loading/timing and no 50-step fusion result or adoption is claimed.

Original three-mode source/library/build logs remain in `initial_three_modes/`, with the original raw GPU result at [v3_idol_rope_gate/result.json](../../results/v3_idol_rope_gate/result.json). The complete independent-component retry is retained at [v3_idol_rope_gate_matrix/result.json](../../results/v3_idol_rope_gate_matrix/result.json); [compact_summary.json](../../results/v3_idol_rope_gate_matrix/compact_summary.json) retains exact failing operands and their input/reference/candidate bit patterns.

Counts below sum real/imaginary output-bit mismatches across the finite micro shape cases. Maximum absolute output error is **0.001953125** in every mode.

| Mode | Real evaluation | Imaginary evaluation | Real mismatches | Imaginary mismatches | Failing sequence sizes |
| ---: | --- | --- | ---: | ---: | --- |
| 0 | Separate | Separate | 1421 | 1487 | 127, 129, 4101, 8192, 12294 |
| 1 | First-product FMA | First-product FMA | 727 | 2091 | 127, 129, 4101, 8192, 12294 |
| 2 | Second-product FMA | Second-product FMA | 1875 | 789 | 1, 127, 129, 4101, 8192, 12294 |
| 3 | Separate | First-product FMA | 1421 | 2091 | 127, 129, 4101, 8192, 12294 |
| 4 | Separate | Second-product FMA | 1421 | 789 | 127, 129, 4101, 8192, 12294 |
| 5 | First-product FMA | Separate | 727 | 1487 | 127, 129, 4101, 8192, 12294 |
| 6 | First-product FMA | Second-product FMA | 727 | 789 | 127, 129, 4101, 8192, 12294 |
| 7 | Second-product FMA | Separate | 1875 | 1487 | 1, 127, 129, 4101, 8192, 12294 |
| 8 | Second-product FMA | First-product FMA | 1875 | 2091 | 1, 127, 129, 4101, 8192, 12294 |

The separability of these counts confirms that testing the previously missing mixed FMA placements did not recover byte equality. The observed disagreements occur at FP16 rounding boundaries, including small cancellation results. The exact installed-library arithmetic sequence was not established by this bounded experiment; no unsupported compiler/phase-data root cause is asserted. A fast candidate with even one differing output bit remains rejected under this experiment's exact contract.

The user's separate approximate Sage track permits a full-50-step visual error bound rather than byte equality for every non-Attention operation. [APPROX_SAGE_STUDY.md](APPROX_SAGE_STUDY.md) documents one isolated follow-up using only the existing mode6. It has separate operator/full-model/performance gates and must still pass the matched 8-view <=0.45 and valid-PLY gate. This follow-up does not alter or reinterpret the strict failures above.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
