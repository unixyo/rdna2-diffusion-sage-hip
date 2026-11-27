# MOSS SITU prologue: experiment and adoption

Status: CPU resources, all 29 isolated GPU guard rows, and the complete two-resolution MOSS E2E comparison passed. Root reviewed the generated text/image outputs and authorized adoption. The minimal HIP patch is applied and the production C++/Python route is connected. The final integrated build and corrected production guards passed; final native model runs are recorded separately by the root GPU queue.

## Canonical guard and obsolete staging copy

The adjacent [test_situ_prologue_v3.py](test_situ_prologue_v3.py) is an **obsolete historical staging draft** that still contains the incorrect Sylvester reference. It is retained only as development history and must not be used as the production validation entry point. The later failed production source and logs are separately preserved in [failed_sylvester_guard/](failed_sylvester_guard/).

Use [bench/test_situ_prologue_v3.py](../../bench/test_situ_prologue_v3.py), whose regular ConvRot reference and 14 GPU guard rows passed, or the complete [bench/test_guards.py](../../bench/test_guards.py). The isolated candidate's independent [test_micro.py](test_micro.py) imports the actual upstream reference and is a different, valid experiment.

## Why this operation

The selected 768x1152 MOSS profile records 1102.237 ms in the combined activation/rotation/quantization category out of 4634.693 ms of instrumented denoising (23.782%). That category includes other prologues and is not a SITU-only timing. The shape record contains 168 FFN-down calls with input [3493,16384], reduced to K=8192. SITU was absent from the admitted activation list, so those calls use the original multi-operation path. [Profile](../../results/v3_moss_profile/profile_2_hip_full_sage_v3.json).

The 512-square counterpart uses M=1061. The experiment measures both shapes; only measured wall-clock improvement in complete MOSS generation can justify adoption.

## Formula and layout

The input is a contiguous FP32 matrix with two equal halves, **[hidden | gate]**. For output coordinate j:

```
gated = (4 * tanh(gate[j] / 4)) * sigmoid(gate[j])
value = (25 * tanh(hidden[j] / 25)) * gated
```

This ordering matches the upstream eager SITU source's separate FP32 operations. The new device helper uses gate*0.25f and hidden*0.04f, then tanhf/expf. These elementary-function and transform reductions can differ in rounding from PyTorch, so mode 3 belongs only to the approximate hip_full path. It does not alter the exact GEMM track.

After activation, each group of 256 values is multiplied by the normalized regular Hadamard transform R4^tensor4/16 used by ConvRot using the existing radix-4 butterfly. The same workgroup keeps activated/transformed values in LDS, computes one absmax over the complete row, and writes RNE INT8 with scale=max(absmax/127,1e-30). No activated or rotated FP32 tensor is materialized in global memory.

SITU's magnitude is at most 100 in real arithmetic: the two tanh factors are bounded by 4 and 25, and sigmoid lies in [0,1]. Each normalized H256 output is consequently bounded by 1600. Finite inputs and infinite hidden/gate saturation therefore do not require unbounded output arithmetic; NaN inputs still propagate through the scale of the affected row. This is a range argument, not a claim of bitwise equality to the eager transform.

## ABI and scope

```cpp
int rdna2_fused_convrot256_quant_launch(
    const float* X, int8_t* Y, float* S,
    int M, int K, int act_mode, int do_convrot, hipStream_t stream);
```

For SITU, act_mode=3 and K is the output width; the FP32 input row stride is 2*K. K is at most 12288, divisible by 256 with rotation or by 4 without rotation. Input/output alignment remains 16/4 bytes. Both rotation choices are instantiated. Modes 0, 1, and 2 retain their original expressions and launch paths.

The isolated library contains a snapshot of the surrounding GEMM code, but this experiment calls only its prologue symbol. Later production GEMM dispatch changes must be retained: adoption must apply the small mode-3 diff, never replace the current production file with this snapshot.

## CPU resource evidence

Built with /usr/bin/hipcc -O3 --offload-arch=gfx1030 -shared -fPIC and kernel-resource remarks, without fast-math. [Build result](build_results.json), [compiler log](build.txt).

| New kernel | VGPR | SGPR | Static LDS | Dynamic LDS at K8192 | VGPR/SGPR spills | Scratch |
|---|---:|---:|---:|---:|---:|---:|
| SITU + H256 + INT8 | 45 | 21 | 36 B | 32768 B | 0 / 0 | 0 |
| SITU + INT8 | 40 | 21 | 36 B | 32768 B | 0 / 0 | 0 |

All 69 kernel instantiations in the isolated library compiled without warnings, spills, or scratch. The static 36 bytes plus the dynamic row buffer total 32804 bytes at K8192; this allocation crosses 32 KiB. Compiler wave occupancy is not an achieved-throughput measurement. No additional tile or LDS experiment is being inferred from this build.

## Root-owned GPU gate and E2E

From repository root:

```bash
~/DevSpace/moss-image-rdna2-lab01/.venv-moss/bin/python -B experiments/v3_situ_prologue/test_micro.py --out results/v3_situ_prologue_micro.json
```

The script re-enters with all three upstream labs mounted read-only and directs caches into its results directory. It imports the original eager functions, caches the Hadamard matrix before timing, and tests:

- Rotation group limits, non-rotation vector boundaries, maximum K, zero input, NaN isolation, infinite saturation, and 16-call repeatability.
- Existing modes 0/1/2 against the production library, requiring bitwise INT8 and scale equality in 12 cases.
- Unsupported shape/layout/dtype/alignment rejection.
- FP32 reference scale relative error <=1e-4, INT8 element agreement >=99.9%, and dequantized NRMSE <=0.001 on finite rows.
- M1061 and M3493 timing with three randomized interleaved rounds; raw GPU-event and synchronized wall-time samples are retained.

The measured micro result is written even on a numerical gate failure after setup. A passing micro result still requires the isolated *_situ complete-model modes implemented in [e2e.py](e2e.py) and [bench/situ_experiment.py](../../bench/situ_experiment.py). The exact tracks and the old hip_full controls retain production behavior during that comparison.

## Isolated GPU result

All 29 guard rows passed, including NaN/Inf behavior, existing-mode bitwise parity, and rejected inputs. Minimum INT8 element agreement was 0.9999856353; maximum dequantized NRMSE was 0.0001200669. [Raw metrics and all interleaved samples](../../results/v3_situ_prologue_micro.json).

| M | Original eager GPU ms | Fused GPU ms | GPU speed ratio | Original synchronized wall ms | Fused synchronized wall ms |
|---:|---:|---:|---:|---:|---:|
| 1061 | 1.067947 | 0.119592 | 8.9299x | 1.071574 | 0.123389 |
| 3493 | 6.033577 | 0.558745 | 10.7985x | 6.039041 | 0.563850 |

These are prologue microbench medians, not complete-image speedups. The original Hadamard matrix is cached outside timing. The isolated fused result buffers are reused, matching the intended C++ scratch-cache behavior.

At M3493, K8192, reading two FP32 halves and writing INT8 plus row scales accounts for a minimum payload of 9*M*K + 4*M = 257,545,876 bytes. Dividing that payload by the measured 0.558745 ms gives approximately 461 GB/s of effective payload rate. This is a calculated ratio, not a physical DRAM counter or a measured roofline; it excludes internal LDS traffic, cache effects, and additional machine memory transactions.

## Production integration

[apply_mode3.py](apply_mode3.py) was applied after root's explicit release following E2E acceptance. It preserved the old production source/binary in pre_adoption/ and recorded before/after hashes in [apply_manifest.json](apply_manifest.json). The reviewed [production_mode3.patch](production_mode3.patch) contains only the activation extension. Its original-source hash precondition intentionally prevents replay against the now-patched tree.

The patch adds the SITU helper, two compile-time activation branches, and two mode-3 launches while preserving the updated GEMM dispatch. The shim integration separately admits mode 3 and applies the same even-width/half-width rules as mode 1 in C++ and legacy ctypes. The later removal of a nonwinning Qwen projection dispatch is a separate change and does not alter the SITU body. [Production-only SITU guard](../../bench/test_situ_prologue_v3.py) is called by bench/test_guards.py and requires no experimental library or upstream package.

## Complete-model adoption evidence

Both isolated model runs retained 13 modes: warm-up, initial/final base controls, both exact GEMM modes, the old full path, SITU-only, v3 Flash/Sage controls, and two repeats of the Flash/Sage SITU combinations. Raw requests, PNGs, runtime/library provenance, and base-relative latent/image errors are retained in [512 runs](../../results/v3_moss_situ_512/runs.json) and [768x1152 runs](../../results/v3_moss_situ_768x1152/runs.json).

The following paired rows hold the attention choice constant and isolate the SITU addition. Candidate values are the mean of two completed denoising runs. Full request time includes loading/decoding/serialization and host timing variation, so the raw request samples are retained separately.

| Resolution | Attention | Old prologue denoise s | SITU denoise s | Paired PNG pixel RMSE, 0–255 |
|---|---|---:|---:|---:|
| 512x512 | v3 Flash | 1.219233 | 1.057583 | 23.093557 |
| 512x512 | v3 Sage | 1.217193 | 1.062929 | 29.182851 |
| 768x1152 | v3 Flash | 4.807992 | 4.023726 | 20.706193 |
| 768x1152 | v3 Sage | 4.611799 | 3.871363 | 25.322358 |

SITU alone with the old attention path reduced denoising from 1.235934 to 1.076592 s at 512, and from 5.643694 to 4.932335 s at 768x1152. Combining SITU with the new attention is a separate combined gain and should not be attributed solely to this prologue.

The approximate output is numerically different from the no-SITU control despite the small prologue NRMSE. The two candidate repeats produce identical PNG pixel bytes; both exact GEMM controls and the repeated base preserve their SHA equality. Root's visual review found the OPEN 7 DAYS text intact and no gross quality loss at either resolution. This observation is limited to the retained prompt/seed outputs; it is not pixel equality or a general perceptual guarantee. [Paired PNG metrics](../../results/v3_moss_situ_pairwise_png_metrics.json).

The run preserved each mode's latent RMSE against base, but did not retain a direct old-prologue-versus-SITU latent difference. That missing pairwise latent value is explicitly null in the paired report and is not reconstructed from two base-relative RMSE values.

## Production-guard reference correction

The first standalone production guard used a Sylvester H2 tensor power, which is the wrong basis for ConvRot. Upstream instead uses regular R4 with rows [1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1], then R4^tensor4/16. The HIP radix-4 sum-minus-two-element helper already implemented that correct regular transform; no kernel change was required. The normalized regular transform preserves an all-ones vector, a useful basis check.

The incorrect guard failed its first rotated case (INT8 agreement 0.00390625, dequantized NRMSE 1.361313224). The [failed test, JSON, and stderr](failed_sylvester_guard/README.md) are retained. The corrected guard matches the actual upstream H256 and 3D matmul grouping. A [CPU proof](../../results/v3_situ_reference_cpu_proof.json) verified the matrix, SITU stage order, rotated values, INT8/scales, and zero-row 1e-30 floor bitwise against eager. The corrected production guard passed all 14 rows on the GPU, with unchanged thresholds: minimum INT8 agreement 0.9999856353 and maximum dequantized NRMSE 0.0001200669. All six finite cases matched raw/C++/legacy-ctypes outputs bitwise, and both independent C++ stream cases passed. [Production guard result](../../results/v3_situ_prologue_guards.json), [complete corrected guard stdout](../../results/v3_queue14/00_corrected_full_guards.stdout.txt).

## Final integrated resource and guard gate

[Final build provenance](../../results/v3_build/final_build.json) verifies all 89 HIP kernels have zero VGPR/SGPR spills, zero scratch, and zero compiler warnings. C++ compile and link stderr are both zero bytes. The production SITU resource entries match the isolated candidate: 45/40 VGPRs for rotation/no-rotation, 21 SGPRs, 36 static LDS bytes, plus the dynamic row buffer. The existing general/Idol attention library hashes are unchanged from the verified post-scale builds.

The complete bench/test_guards.py suite passed after the reference correction. The old exact/attention tests remain intact; [bench/test_situ_prologue_v3.py](../../bench/test_situ_prologue_v3.py) adds independent production coverage for the new mode. The earlier failed guard was a test-basis error and remains archived, rather than being removed from the experiment history.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
