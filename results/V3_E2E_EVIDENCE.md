# V3 E2E evidence: initial and selected builds, matched Idol reference

**Final native production diffusion measurements:** [V3_FINAL_NATIVE_E2E.md](V3_FINAL_NATIVE_E2E.md) records the later queue15 build, all 36 original rows, exact/base-repeat gates, native SITU/C++ evidence, actual PNG review, and timing variability. The historical tables in this file remain distinct from that final build.

This is supporting evidence, not the final adoption report. The initial diffusion tables used the **initial, pre-selection D128 BM64/BN64 Attention build and baseline Direct HIP GEMM schedule**; the later selected-build tables are explicitly separated below. They must not be relabelled as the later selected schedule, vector-I/O build, or final production result.

Every value below is read from the original run JSON. Source JSON, request graphs and original PNGs remain in their run directories. The derived machine-readable extract is [v3_e2e_evidence_extract.json](v3_e2e_evidence_extract.json). Initial Attention source is preserved in [attention_v3_initial_313bb5.hip.txt](v3/kernel_snapshots/attention_v3_initial_313bb5.hip.txt), whose dispatcher selects BM64 for D128 and BN64.

The GEMM shared object recorded by all three diffusion runs has SHA-256 `3937e8d32e07a51f662117915c067dd57518c913f0a5f71a3c08e608ee7c6eb3`. These early row.library records identify the GEMM library; they do not independently hash the Attention shared object. Later provenance additions cannot retroactively fill that gap.

## Measurement definitions and comparison limits

- `wall.denoise`: synchronized elapsed time around the complete KSampler.sample call. It includes work/model movement inside that call and all input-layout/dtype conversions used by the selected Attention path; it excludes the later latent CPU copy.
- `wall.vae`: synchronized VAE decode call, excluding the later image CPU copy.
- `request_wall_s`: elapsed time from graph/request preparation to observing completed history. It includes work outside KSampler/VAE, image saving and polling delay. The client polls at 0.2-second intervals, so small request-time differences are not precise kernel-performance evidence. Server process startup precedes this timer.
- `peak_alloc_mib`: PyTorch peak allocated memory measured over the sampler scope. It is not total board VRAM usage.
- Row 0, named `warm`, is the first request in a fresh benchmark process. It contains cold first-use work and is preserved separately. Subsequent rows share the process and caches. Initial candidates have one observed row; selected full-Flash/full-Sage cases have two sequential observations. Neither is a statistical confidence interval or a fully repeated cross-process experiment.
- The first post-warm-up `base` is the reference for all tensor errors. A final `base` checks output repeatability and gives a timing-drift bracket. It is not used to cherry-pick the fastest baseline.
- Image RMSE below uses the decoded image tensor's normalized units; latent RMSE uses native latent units. Idol's view error is separately measured in 0..255 RGB units.
- `sha256_eq` compares saved-in-memory FP32 tensor bytes. PNG container hashes can differ even when image pixels/tensors are exact, because the saved workflow/filename metadata differs between modes.

Exact tracks are `hip_gemm_nocache` and `hip_gemm`: both retain the original activation/rotation/quantization path and original Attention. D128 Flash/Sage and `hip_full*` belong to separate non-bit-exact E2E comparisons. Flash's unquantized QK algorithm does not imply bit-identical output to the pipeline's FP32 baseline after FP16 conversions and multiple diffusion steps.

`hip_full` is the existing fused ConvRot/input-activation quantization + GEMM + IC Attention path. The incremental gain from adding D128 Attention should therefore also be compared with this existing path, not solely with base.

## Initial diffusion run tables

The mode links open each original PNG. Warm and first-base rows have no recorded error comparison; they are shown as em dashes rather than invented zeroes.

### Qwen-Image-2.1, 960×640, 8 steps, seed 20261106

Source: [runs.json](v3_qwen_first_960x640/runs.json). JSON SHA-256: `2ce87113dc6bd77e6d76d9b43e0610bfc42cc8af1fbd033f7126ce2850b3f5ff`. Request graphs: `v3_qwen_first_960x640/request_*.json`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_qwen_first_960x640/images/qwen_ab_0_warm_00001_.png) | 38.5333513 | 29.0339496 | 100.207295 | 3735.146 |
| 1 | [base](v3_qwen_first_960x640/images/qwen_ab_1_base_00001_.png) | 19.8852407 | 2.65455591 | 22.8593835 | 3736.4585 |
| 2 | [hip_gemm_nocache](v3_qwen_first_960x640/images/qwen_ab_2_hip_gemm_nocache_00001_.png) | 15.8416909 | 2.88180231 | 19.032492 | 3736.4585 |
| 3 | [hip_gemm](v3_qwen_first_960x640/images/qwen_ab_3_hip_gemm_00001_.png) | 15.8744091 | 2.6167359 | 18.8126207 | 3745.84277 |
| 4 | [hip_full](v3_qwen_first_960x640/images/qwen_ab_4_hip_full_00001_.png) | 12.1423907 | 2.61857942 | 15.0881916 | 905.956055 |
| 5 | [hip_flash_v3](v3_qwen_first_960x640/images/qwen_ab_5_hip_flash_v3_00001_.png) | 11.7873471 | 2.60375056 | 14.7084719 | 1235.43311 |
| 6 | [hip_sage_v3](v3_qwen_first_960x640/images/qwen_ab_6_hip_sage_v3_00001_.png) | 11.2443757 | 2.62566354 | 14.1745198 | 1264.229 |
| 7 | [hip_full_flash_v3](v3_qwen_first_960x640/images/qwen_ab_7_hip_full_flash_v3_00001_.png) | 10.9692344 | 2.59298587 | 13.8732274 | 935.482422 |
| 8 | [hip_full_sage_v3](v3_qwen_first_960x640/images/qwen_ab_8_hip_full_sage_v3_00001_.png) | 10.4314801 | 2.62316278 | 13.3939379 | 935.482422 |
| 9 | [base](v3_qwen_first_960x640/images/qwen_ab_9_base_00001_.png) | 20.4795258 | 2.66682047 | 23.4734087 | 3765.04736 |

Tensor accuracy against the first post-warm-up base:

| Index | Mode | Latent RMSE | Image RMSE | Latent SHA equal | Image SHA equal | Exact-track gate |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 0 | warm | — | — | — | — | not this track |
| 1 | base | — | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | true | PASS |
| 3 | hip_gemm | 0 | 0 | true | true | PASS |
| 4 | hip_full | 0.241288453 | 0.025953928 | false | false | not this track |
| 5 | hip_flash_v3 | 0.175017461 | 0.0169262066 | false | false | not this track |
| 6 | hip_sage_v3 | 0.304063797 | 0.0301701222 | false | false | not this track |
| 7 | hip_full_flash_v3 | 0.142897278 | 0.0155726792 | false | false | not this track |
| 8 | hip_full_sage_v3 | 0.272379547 | 0.0282441098 | false | false | not this track |
| 9 | base | 0 | 0 | true | true | not this track |

Baseline denoiser timing bracket: 19.8852407 → 20.4795258s. Final-base latent/image SHA equal is true in both fields.

Observed D128 call shapes (full-Flash; full-Sage has the same counts): `direct_d128_H32_Sq2400_Sk2408` ×32, `direct_d128_H32_Sq2400_Sk4964` ×256.

Direct hits: 288; fallbacks: 64.

### MOSS-Image, 512×512, 4 steps, seed 42

Source: [runs.json](v3_moss_first_512/runs.json). JSON SHA-256: `6b5e1edd78f3bee86ea5dfc21c6577a7c703e0d6f47fc39bb750bad92f9e6626`. Request graphs: `v3_moss_first_512/request_*.json`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_moss_first_512/images/moss_ab_0_warm_00001_.png) | 7.63547266 | 5.91191421 | 22.1772099 | 880.893066 |
| 1 | [base](v3_moss_first_512/images/moss_ab_1_base_00001_.png) | 2.10498785 | 0.048141307 | 2.21054456 | 362.698242 |
| 2 | [hip_gemm_nocache](v3_moss_first_512/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 1.73981097 | 0.046117611 | 2.01310956 | 386.335938 |
| 3 | [hip_gemm](v3_moss_first_512/images/moss_ab_3_hip_gemm_00001_.png) | 1.51222768 | 0.048018407 | 1.6109479 | 402.581543 |
| 4 | [hip_full](v3_moss_first_512/images/moss_ab_4_hip_full_00001_.png) | 1.26895753 | 0.04770508 | 1.40933034 | 235.335449 |
| 5 | [hip_flash_v3](v3_moss_first_512/images/moss_ab_5_hip_flash_v3_00001_.png) | 1.38662838 | 0.048861451 | 1.6086953 | 236.975586 |
| 6 | [hip_sage_v3](v3_moss_first_512/images/moss_ab_6_hip_sage_v3_00001_.png) | 1.39368799 | 0.053189831 | 1.74918217 | 243.208008 |
| 7 | [hip_full_flash_v3](v3_moss_first_512/images/moss_ab_7_hip_full_flash_v3_00001_.png) | 1.2460009 | 0.047271803 | 1.40864083 | 243.208008 |
| 8 | [hip_full_sage_v3](v3_moss_first_512/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 1.27061421 | 0.048368075 | 1.40927396 | 243.208008 |
| 9 | [base](v3_moss_first_512/images/moss_ab_9_base_00001_.png) | 2.11261259 | 0.04764726 | 2.21364789 | 393.364746 |

Tensor accuracy against the first post-warm-up base:

| Index | Mode | Latent RMSE | Image RMSE | Latent SHA equal | Image SHA equal | Exact-track gate |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 0 | warm | — | — | — | — | not this track |
| 1 | base | — | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | true | PASS |
| 3 | hip_gemm | 0 | 0 | true | true | PASS |
| 4 | hip_full | 0.524067461 | 0.0853956118 | false | false | not this track |
| 5 | hip_flash_v3 | 0.575351834 | 0.125754237 | false | false | not this track |
| 6 | hip_sage_v3 | 0.605565846 | 0.124188498 | false | false | not this track |
| 7 | hip_full_flash_v3 | 0.619629025 | 0.119634949 | false | false | not this track |
| 8 | hip_full_sage_v3 | 0.463819236 | 0.0801970288 | false | false | not this track |
| 9 | base | 0 | 0 | true | true | not this track |

Baseline denoiser timing bracket: 2.10498785 → 2.11261259s. Final-base latent/image SHA equal is true in both fields.

Observed D128 call shapes (full-Flash; full-Sage has the same counts): `direct_d128_H24_Sq37_Sk37` ×8, `direct_d128_H24_Sq1061_Sk1061` ×168.

Direct hits: 176; fallbacks: 0.

Neither MOSS exact-GEMM row records a QKV-cache hit; timing differences between nocache/cache labels are not evidence of QKV reuse in this workload.

### MOSS-Image, 768×1152, 4 steps, seed 42

Source: [runs.json](v3_moss_first_768x1152/runs.json). JSON SHA-256: `85cdec9cc09df8d31d9bff377817c229bf2a6aa011b450ef0fcff5c6559cbb77`. Request graphs: `v3_moss_first_768x1152/request_*.json`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_moss_first_768x1152/images/moss_ab_0_warm_00001_.png) | 14.9044015 | 13.4866265 | 36.3619326 | 2662.42969 |
| 1 | [base](v3_moss_first_768x1152/images/moss_ab_1_base_00001_.png) | 9.81615882 | 0.161953496 | 10.308897 | 2662.59375 |
| 2 | [hip_gemm_nocache](v3_moss_first_768x1152/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 7.73682532 | 0.158333452 | 8.2326536 | 2662.59375 |
| 3 | [hip_gemm](v3_moss_first_768x1152/images/moss_ab_3_hip_gemm_00001_.png) | 7.83526082 | 0.159469004 | 8.36249713 | 2713.77441 |
| 4 | [hip_full](v3_moss_first_768x1152/images/moss_ab_4_hip_full_00001_.png) | 5.68919289 | 0.157442618 | 6.02608247 | 615.089844 |
| 5 | [hip_flash_v3](v3_moss_first_768x1152/images/moss_ab_5_hip_flash_v3_00001_.png) | 5.40055467 | 0.169226565 | 5.90421814 | 615.409668 |
| 6 | [hip_sage_v3](v3_moss_first_768x1152/images/moss_ab_6_hip_sage_v3_00001_.png) | 5.10870397 | 0.159036797 | 5.42304954 | 636.057129 |
| 7 | [hip_full_flash_v3](v3_moss_first_768x1152/images/moss_ab_7_hip_full_flash_v3_00001_.png) | 5.04465052 | 0.16001195 | 5.58041381 | 636.057129 |
| 8 | [hip_full_sage_v3](v3_moss_first_768x1152/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 4.77680293 | 0.157749567 | 5.22233176 | 636.057129 |
| 9 | [base](v3_moss_first_768x1152/images/moss_ab_9_base_00001_.png) | 9.81046155 | 0.178354879 | 10.3600282 | 2683.56104 |

Tensor accuracy against the first post-warm-up base:

| Index | Mode | Latent RMSE | Image RMSE | Latent SHA equal | Image SHA equal | Exact-track gate |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 0 | warm | — | — | — | — | not this track |
| 1 | base | — | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | true | PASS |
| 3 | hip_gemm | 0 | 0 | true | true | PASS |
| 4 | hip_full | 0.572142124 | 0.0960947722 | false | false | not this track |
| 5 | hip_flash_v3 | 0.564060748 | 0.0947043896 | false | false | not this track |
| 6 | hip_sage_v3 | 0.585382402 | 0.107652582 | false | false | not this track |
| 7 | hip_full_flash_v3 | 0.525596142 | 0.0835101083 | false | false | not this track |
| 8 | hip_full_sage_v3 | 0.595437288 | 0.0978004038 | false | false | not this track |
| 9 | base | 0 | 0 | true | true | not this track |

Baseline denoiser timing bracket: 9.81615882 → 9.81046155s. Final-base latent/image SHA equal is true in both fields.

Observed D128 call shapes (full-Flash; full-Sage has the same counts): `direct_d128_H24_Sq37_Sk37` ×8, `direct_d128_H24_Sq3493_Sk3493` ×168.

Direct hits: 176; fallbacks: 0.

Neither MOSS exact-GEMM row records a QKV-cache hit; timing differences between nocache/cache labels are not evidence of QKV reuse in this workload.

## Incremental observed effect of D128 on the existing hip_full path

These are arithmetic comparisons of individual rows from the initial build, not repeated-run confidence intervals. Positive percentages mean less time.

| Case | Existing hip_full denoise s | Candidate | Candidate denoise s | Denoise reduction | Request reduction |
| --- | ---: | --- | ---: | ---: | ---: |
| v3_qwen_first_960x640 | 12.1423907 | hip_full_flash_v3 | 10.9692344 | 9.662% | 8.052% |
| v3_qwen_first_960x640 | 12.1423907 | hip_full_sage_v3 | 10.4314801 | 14.090% | 11.229% |
| v3_moss_first_512 | 1.26895753 | hip_full_flash_v3 | 1.2460009 | 1.809% | 0.049% |
| v3_moss_first_512 | 1.26895753 | hip_full_sage_v3 | 1.27061421 | -0.131% | 0.004% |
| v3_moss_first_768x1152 | 5.68919289 | hip_full_flash_v3 | 5.04465052 | 11.329% | 7.396% |
| v3_moss_first_768x1152 | 5.68919289 | hip_full_sage_v3 | 4.77680293 | 16.037% | 13.338% |

The 512×512 full-Flash change is only about 1.8% and full-Sage is slightly slower than existing hip_full in this first sequence. Those observations do not justify a strong small-resolution speedup claim. Larger-resolution results show a clearer observed wall-time reduction, still requiring the final selected-build runs.

## Exact GEMM contract

| Case | Mode | Latent max_abs | Image max_abs | Both tensor SHA equal |
| --- | --- | ---: | ---: | --- |
| v3_qwen_first_960x640 | hip_gemm_nocache | 0.0 | 0.0 | true |
| v3_qwen_first_960x640 | hip_gemm | 0.0 | 0.0 | true |
| v3_moss_first_512 | hip_gemm_nocache | 0.0 | 0.0 | true |
| v3_moss_first_512 | hip_gemm | 0.0 | 0.0 | true |
| v3_moss_first_768x1152 | hip_gemm_nocache | 0.0 | 0.0 | true |
| v3_moss_first_768x1152 | hip_gemm | 0.0 | 0.0 | true |

All six exact-track E2E checks pass. Approximate-track image RMSE is never substituted for that contract.

## Initial-build visual review and its limits

The main worker inspected the six MOSS images comprising base, full-Flash and full-Sage at both resolutions. All six retain legible **OPEN 7 DAYS** lettering, with no gross blur or corruption observed. Background arrangements and window reflections differ. This is a visual finding for these saved single-seed outputs, not a general text-rendering or image-quality guarantee.

For the Qwen 960×640 example, the full-Flash image has smaller measured differences from base than full-Sage. The observed Sage difference includes the left character's facial highlight. The inspection does not establish broad quality equivalence across prompts, identities, seeds or edit instructions. A separate two-reference/text-readability case is prepared but is not an executed result in this initial table.

Raw PNGs and the numerical error tables are retained together so the perceptual observations do not replace the actual deviation measurements.

## Matched Idol reference and current v2 Flash baseline

Both rows use 50 steps, CFG 3, 262144 Gaussians, seed 42 and the exact same historical prepared RGB 1024 lunchbox PNG. BiRefNet/crop/resize is explicitly excluded. The pipeline wall includes model loading, encoding, denoising, decoding and writing the sample artifacts; CPU PLY validation and eight-view rendering follow that timer. Their denoiser times remain directly comparable.

The canonical comparison uses 448×448, eight yaw angles from 0° to 315° in 45° increments, pitch 15°, radius 2.5, FOV 34°, background 27 and X flip 180°. All settings are recorded in each bench_meta.json.


| Variant | Denoise s | Prepared-input pipeline s | Mean view RGB diff /255 | Gate | PLY |
| --- | ---: | ---: | ---: | --- | --- |
| [triton_ref](v3_idol_triton_ref_fixed_input/bench_meta.json) | 263.279398 | 287.119976 | 0 | reference reproduction | 262144 points, finite |
| [hip_flash_v2](v3_idol_flash_v2_fixed/bench_meta.json) | 118.008756 | 138.141695 | 0.385429744 | PASS ≤0.4 | 262144 points, finite |

- `v3_idol_triton_ref_fixed_input`: PLY SHA-256 `d20cee347e7abea515762a184ccd80554d3b5c54832b017e9bb3e8fc9df9a9a0`; raw [visual_metrics.json](v3_idol_triton_ref_fixed_input/visual_metrics.json), [validation.json](v3_idol_triton_ref_fixed_input/validation.json), [original PLY](v3_idol_triton_ref_fixed_input/obj-lunchbox.ply), [view00](v3_idol_triton_ref_fixed_input/preview/orbit_00_000.png).

- `v3_idol_flash_v2_fixed`: PLY SHA-256 `814e39c0224f162a3456d981497e6098307b24655f217174a8571f6e78ec409b`; raw [visual_metrics.json](v3_idol_flash_v2_fixed/visual_metrics.json), [validation.json](v3_idol_flash_v2_fixed/validation.json), [original PLY](v3_idol_flash_v2_fixed/obj-lunchbox.ply), [view00](v3_idol_flash_v2_fixed/preview/orbit_00_000.png).


The fresh Triton PLY is byte-identical to the historical Triton PLY and all eight reference PNGs are pixel-identical. This validates the fixed-input replay and renderer protocol. The current v2 Flash baseline passes the user's mean RGB threshold of 0.40 with a valid finite 262144-point PLY; it is not labelled a new optimization.

An earlier Sage-v2 profile used a slightly different BiRefNet-prepared image and failed its visual comparison. That failed experiment is preserved and is not substituted for a matched candidate result. See [the reproduction investigation](v3_idol_profile_and_reproduction.md), including compiler/input confounders and the recovered 512/pitch14 diagnostic protocol.

## Profiling harness review

CPU review of bench/idol_profile.py, bench/diffusion_profile.py and the Qwen/MOSS sampling hooks found no remaining obvious blocking instrumentation issue after the model-specific shape parser correction.

- Child-inclusive CUDA intervals are subtracted from the enclosing category, avoiding double-counting the wrapped prologue/GEMM within int8_linear_overhead.
- Qwen flattened 3D, MOSS HND and Idol packed/NHD shapes are handled separately. A CPU metadata check covers non-square cases and GEMM dimensions: [v3_profile_metadata_cpu_check.json](v3_profile_metadata_cpu_check.json).
- Wrappers are restored at finish; profile aggregation/JSON time is separately recorded as wall.profile_postprocess.
- A CUDA event interval is an envelope on a stream, not a sum of active GPU kernel durations. It can include host dispatch gaps; overlapping asynchronous transfer work cannot be exactly apportioned by this method.
- Base-mode int8_linear_overhead contains the original Triton GEMM. Fused norm/RoPE remains a combined category; missing wrappers stay in the explicit unclassified remainder. Callable shape counts across nested categories are not additive.
- Profiling adds Python/event overhead and is labelled diagnostic. Its wall times must not be used as speedup evidence.

No GPU profiling was performed by the report-writing worker. Full trace-level verification, if needed, must use a serialized GPU run.

## Later selected/final runs

No later run is silently merged into the initial tables above. Final-build E2E results will be appended with their own source JSON, library/build identities, fixed case definition, original PNGs, exact/approximate gates and timing labels after those runs complete.

### Completed isolated Idol candidate: Flash BN128 + condition cache

This later row is an isolated candidate measurement, kept separate from both the initial diffusion tables and final production adoption. Source: [v3_idol_flash_bn128_cache/bench_meta.json](v3_idol_flash_bn128_cache/bench_meta.json), SHA-256 `f6782ae02a6783f18702874f15d26143c369dd9a1bea34ba580404f9468da16d`.

| Candidate | Denoise s | Prepared-input pipeline s | Mean view RGB diff /255 | Result |
| --- | ---: | ---: | ---: | --- |
| Flash BN128 + condition cache | 114.3508357160 | 134.1418036640 | 0.3858642615 | Visual PASS ≤0.40; 262144 finite points |

Relative to the matched current v2 Flash baseline, the observed denoiser reduction is **3.657920 s (3.100%)**; pipeline reduction is **3.999891 s**. Both Attention schedule and condition reuse changed together, so this row does not isolate their individual contributions. It is one uninstrumented full-50-step measurement, not a repeated-run confidence interval.

- Selected experimental library: `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/experiments/v3_attention_schedule/libd64_v2_bn128.so`.
- Selected library SHA-256: `ff02b2d0aec13d3cd8b6ff9455e3d16845ebaa9cf05e72d62d60d9490f0a4777`.
- Cache: 2 misses / 98 hits, 160.195312 MiB retained, lifecycle clear=True.
- Actual Attention calls: 2668; matched prepared input equality=True.
- PLY SHA-256: `a1ebb8ace86ed756fa5112b2578421c1f301725223b954463838ee6e3cf1ebb2`.
- Original [PLY](v3_idol_flash_bn128_cache/obj-lunchbox.ply), [view00 PNG](v3_idol_flash_bn128_cache/preview/orbit_00_000.png), [8-view metrics](v3_idol_flash_bn128_cache/visual_metrics.json), [cache stats](v3_idol_flash_bn128_cache/condition_cache.json).


## Subsequent matched Sage v2 and isolated schedule-plus-cache candidate

These later runs use the same RGB1024 prepared image and fresh Triton 448/pitch15 reference as the matched Flash results. They remain isolated v2-compatible library experiments, not the final v3 C++ dispatch measurements. BiRefNet preprocessing is excluded and explicitly labelled in both raw files.

| Run | Denoise seconds | Prepared pipeline seconds | 8-view mean RGB diff /255 | Gate |
| --- | ---: | ---: | ---: | --- |
| Matched Sage v2 | 101.904620997 | 121.854677672 | 0.411743577570 | PASS (<=0.45) |
| Sage unroll2 + immutable condition cache | 99.315064254 | 119.066178486 | 0.411743577570 | PASS (<=0.45) |

The combined candidate removes **2.589556743 seconds (2.541157%)** from the matched baseline denoiser. This single uninstrumented pair measures the combined schedule plus cache path; it does not identify their separate contributions. Both PLYs are byte-identical to each other and to the historical Sage-v2 PLY: SHA-256 231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae. All eight rendered PNG file hashes also match each other. Both PLYs contain 262144 finite Gaussians.

This fixed-input Sage reproduction resolves the earlier image mismatch without an error-threshold change. Compiler binaries differ, but the current compiler/library reproduces the historical Sage output for this controlled input; a compiler-caused quality change is not supported by this result.

Candidate cache statistics: 98 hits, 2 misses, peak 160.195312 MiB, lifecycle cleared=True. Attention calls fall from 2864 to 2668; repeated immutable context-refiner attention is avoided.

Baseline selected library: ~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/src/librdna2_sage_flash_d64_v2.so, SHA-256 443511698723946a353fb225dc7d9ddb57a2c20a95c571d4aec44bcefcaef360.
Candidate selected library: ~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/experiments/v3_attention_schedule/libd64_v2_unroll2.so, SHA-256 0f6d780e38efe393012c34e6a123707b23d2e3fb380efc7ed7ca0f244b5f24f7.

Raw evidence:

- [Matched baseline JSON](v3_idol_sage_v2_fixed/bench_meta.json)
- [Unroll2 plus cache JSON](v3_idol_sage_unroll2_cache/bench_meta.json)
- [Matched baseline views](v3_idol_sage_v2_fixed/preview)
- [Candidate views](v3_idol_sage_unroll2_cache/preview)

## Selected diffusion build: queue05 observations

These runs completed after schedule selection and C++ integration, and before the subsequent bounds-only Attention scale-guard patch. They are identified by the actual loaded binaries below; they must not be silently relabelled as a later rebuilt binary. All three single-reference/standard cases are uninstrumented timing runs. Each preserves cold first-use work and the beginning/end baseline bracket.

| Component | SHA-256 |
| --- | --- |
| diffusion | `64821fecf02b9ebe2b1feb111bf580f78604bbd51e6c52fec4e13216649b1e05` |
| attention_v3 | `4b694bbaef6ef2fd21028fbe9e1249629f5052de65338c19c41d1288be216098` |
| idol_attention_v3 | `609ed4f54d62f3cfc2328b1dab761fcb688e16a982ba52b4f4f9aef9e8e8a327` |
| C++ extension | `29b6ab4d8c6a76a0ce9bbe76431e6ef3df424cae1f8785a94d5ea13e65d87553` |

All recorded backends in these selected rows are C++. Complete compile/link commands, source/library hashes and ABI metadata are retained in every original runs.json.

### Qwen 960×640, 8 steps, seed 20261106

Source: [runs.json](v3_qwen_final_960x640/runs.json), SHA-256 `2b1539450704b25980930691fdb0ba9233566070cf3294de794f1fc4c611a3ac`. Original request graphs, runtime configuration and every PNG remain in `v3_qwen_final_960x640/`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_qwen_final_960x640/images/qwen_ab_0_warm_00001_.png) | 38.332823056 | 29.225642164 | 100.687276284 | 3735.145996 |
| 1 | [base](v3_qwen_final_960x640/images/qwen_ab_1_base_00001_.png) | 19.961252007 | 2.649423171 | 22.951835898 | 3736.458496 |
| 2 | [hip_gemm_nocache](v3_qwen_final_960x640/images/qwen_ab_2_hip_gemm_nocache_00001_.png) | 15.936021493 | 2.619960609 | 18.871051638 | 3736.458496 |
| 3 | [hip_gemm](v3_qwen_final_960x640/images/qwen_ab_3_hip_gemm_00001_.png) | 15.689116794 | 2.642868096 | 18.663807888 | 3745.842773 |
| 4 | [hip_full](v3_qwen_final_960x640/images/qwen_ab_4_hip_full_00001_.png) | 12.424664235 | 2.633612463 | 15.386417551 | 905.956055 |
| 5 | [hip_full_flash_v3](v3_qwen_final_960x640/images/qwen_ab_5_hip_full_flash_v3_00001_.png) | 10.467963682 | 2.622329173 | 13.408477228 | 906.249023 |
| 6 | [hip_full_sage_v3](v3_qwen_final_960x640/images/qwen_ab_6_hip_full_sage_v3_00001_.png) | 10.113360877 | 2.648523226 | 13.071341049 | 935.044922 |
| 7 | [hip_full_sage_v3](v3_qwen_final_960x640/images/qwen_ab_7_hip_full_sage_v3_00001_.png) | 10.171503405 | 2.609339084 | 13.114455393 | 935.482422 |
| 8 | [hip_full_flash_v3](v3_qwen_final_960x640/images/qwen_ab_8_hip_full_flash_v3_00001_.png) | 10.468191841 | 2.598686400 | 13.376725953 | 935.482422 |
| 9 | [base](v3_qwen_final_960x640/images/qwen_ab_9_base_00001_.png) | 20.607579433 | 2.636938099 | 23.564154665 | 3765.047363 |

| Index | Mode | Latent RMSE | Image RMSE | Both FP32 tensor SHA equal | Exact contract |
| ---: | --- | ---: | ---: | --- | --- |
| 0 | warm | — | — | — | not this track |
| 1 | base | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | PASS; both max_abs=0 |
| 3 | hip_gemm | 0 | 0 | true | PASS; both max_abs=0 |
| 4 | hip_full | 0.241288453341 | 0.0259539280087 | false | not this track |
| 5 | hip_full_flash_v3 | 0.14289727807 | 0.0155726792291 | false | not this track |
| 6 | hip_full_sage_v3 | 0.272379547358 | 0.0282441098243 | false | not this track |
| 7 | hip_full_sage_v3 | 0.272379547358 | 0.0282441098243 | false | not this track |
| 8 | hip_full_flash_v3 | 0.14289727807 | 0.0155726792291 | false | not this track |
| 9 | base | 0 | 0 | true | not this track |

Baseline denoiser bracket: **19.961252007 → 20.607579433 s**. Both final-base tensor hashes equal the first base; both exact GEMM modes also have max_abs=0.0 and SHA equality for latent and image.

Actual Direct D128 shapes: `direct_d128_H32_Sq2400_Sk2408` ×32, `direct_d128_H32_Sq2400_Sk4964` ×256. Direct hits=288, fallbacks=64.

### MOSS 512×512, 4 steps, seed 42

Source: [runs.json](v3_moss_final_512/runs.json), SHA-256 `243ce2fa8aab9699b0e66f843df18cb7bc254a10f8e47b096eedfab842aa7f0c`. Original request graphs, runtime configuration and every PNG remain in `v3_moss_final_512/`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_moss_final_512/images/moss_ab_0_warm_00001_.png) | 7.227467964 | 5.702699047 | 21.537737626 | 880.893066 |
| 1 | [base](v3_moss_final_512/images/moss_ab_1_base_00001_.png) | 2.107763112 | 0.047158115 | 2.214847272 | 362.698242 |
| 2 | [hip_gemm_nocache](v3_moss_final_512/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 1.478359386 | 0.056821347 | 1.611648690 | 386.335938 |
| 3 | [hip_gemm](v3_moss_final_512/images/moss_ab_3_hip_gemm_00001_.png) | 1.495975881 | 0.048497156 | 1.611430502 | 402.581543 |
| 4 | [hip_full](v3_moss_final_512/images/moss_ab_4_hip_full_00001_.png) | 1.238000681 | 0.048357567 | 1.407968945 | 235.335449 |
| 5 | [hip_full_flash_v3](v3_moss_final_512/images/moss_ab_5_hip_full_flash_v3_00001_.png) | 1.219916908 | 0.047392923 | 1.408161584 | 236.975586 |
| 6 | [hip_full_sage_v3](v3_moss_final_512/images/moss_ab_6_hip_full_sage_v3_00001_.png) | 1.240054825 | 0.048228008 | 1.410010971 | 243.208008 |
| 7 | [hip_full_sage_v3](v3_moss_final_512/images/moss_ab_7_hip_full_sage_v3_00001_.png) | 1.221926424 | 0.057370404 | 1.597073923 | 243.208008 |
| 8 | [hip_full_flash_v3](v3_moss_final_512/images/moss_ab_8_hip_full_flash_v3_00001_.png) | 1.224010619 | 0.057140745 | 1.410475407 | 243.208008 |
| 9 | [base](v3_moss_final_512/images/moss_ab_9_base_00001_.png) | 2.106917477 | 0.061467444 | 2.413102787 | 393.364746 |

| Index | Mode | Latent RMSE | Image RMSE | Both FP32 tensor SHA equal | Exact contract |
| ---: | --- | ---: | ---: | --- | --- |
| 0 | warm | — | — | — | not this track |
| 1 | base | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | PASS; both max_abs=0 |
| 3 | hip_gemm | 0 | 0 | true | PASS; both max_abs=0 |
| 4 | hip_full | 0.565528333187 | 0.116141289473 | false | not this track |
| 5 | hip_full_flash_v3 | 0.560389459133 | 0.111340433359 | false | not this track |
| 6 | hip_full_sage_v3 | 0.685403466225 | 0.184467494488 | false | not this track |
| 7 | hip_full_sage_v3 | 0.685403466225 | 0.184467494488 | false | not this track |
| 8 | hip_full_flash_v3 | 0.560389459133 | 0.111340433359 | false | not this track |
| 9 | base | 0 | 0 | true | not this track |

Baseline denoiser bracket: **2.107763112 → 2.106917477 s**. Both final-base tensor hashes equal the first base; both exact GEMM modes also have max_abs=0.0 and SHA equality for latent and image.

Actual Direct D128 shapes: `direct_d128_H24_Sq37_Sk37` ×8, `direct_d128_H24_Sq1061_Sk1061` ×168. Direct hits=176, fallbacks=0.

### MOSS 768×1152, 4 steps, seed 42

Source: [runs.json](v3_moss_final_768x1152/runs.json), SHA-256 `7b0e4c0461c1465e3cb8ba769b70c45d9bbf39d3eb0965b89e01ba6a6a338543`. Original request graphs, runtime configuration and every PNG remain in `v3_moss_final_768x1152/`.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | [warm](v3_moss_final_768x1152/images/moss_ab_0_warm_00001_.png) | 14.034435439 | 13.396618553 | 33.832285754 | 2662.429688 |
| 1 | [base](v3_moss_final_768x1152/images/moss_ab_1_base_00001_.png) | 9.823457223 | 0.158518926 | 10.317031542 | 2662.593750 |
| 2 | [hip_gemm_nocache](v3_moss_final_768x1152/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 7.708109504 | 0.157984449 | 8.232962382 | 2662.593750 |
| 3 | [hip_gemm](v3_moss_final_768x1152/images/moss_ab_3_hip_gemm_00001_.png) | 7.891010768 | 0.158885643 | 8.438268977 | 2713.774414 |
| 4 | [hip_full](v3_moss_final_768x1152/images/moss_ab_4_hip_full_00001_.png) | 5.710171064 | 0.157250745 | 6.027477494 | 615.089844 |
| 5 | [hip_full_flash_v3](v3_moss_final_768x1152/images/moss_ab_5_hip_full_flash_v3_00001_.png) | 4.829544949 | 0.170141814 | 5.346568732 | 615.409668 |
| 6 | [hip_full_sage_v3](v3_moss_final_768x1152/images/moss_ab_6_hip_full_sage_v3_00001_.png) | 4.639679726 | 0.157465193 | 5.021388229 | 636.057129 |
| 7 | [hip_full_sage_v3](v3_moss_final_768x1152/images/moss_ab_7_hip_full_sage_v3_00001_.png) | 4.642868333 | 0.161884302 | 5.140070866 | 636.057129 |
| 8 | [hip_full_flash_v3](v3_moss_final_768x1152/images/moss_ab_8_hip_full_flash_v3_00001_.png) | 4.826124534 | 0.157684492 | 5.221917037 | 636.057129 |
| 9 | [base](v3_moss_final_768x1152/images/moss_ab_9_base_00001_.png) | 9.822112203 | 0.164441544 | 10.324492289 | 2683.561035 |

| Index | Mode | Latent RMSE | Image RMSE | Both FP32 tensor SHA equal | Exact contract |
| ---: | --- | ---: | ---: | --- | --- |
| 0 | warm | — | — | — | not this track |
| 1 | base | — | — | — | not this track |
| 2 | hip_gemm_nocache | 0 | 0 | true | PASS; both max_abs=0 |
| 3 | hip_gemm | 0 | 0 | true | PASS; both max_abs=0 |
| 4 | hip_full | 0.554190039635 | 0.0903678014874 | false | not this track |
| 5 | hip_full_flash_v3 | 0.585204362869 | 0.105022966862 | false | not this track |
| 6 | hip_full_sage_v3 | 0.573810756207 | 0.101672463119 | false | not this track |
| 7 | hip_full_sage_v3 | 0.573810756207 | 0.101672463119 | false | not this track |
| 8 | hip_full_flash_v3 | 0.585204362869 | 0.105022966862 | false | not this track |
| 9 | base | 0 | 0 | true | not this track |

Baseline denoiser bracket: **9.823457223 → 9.822112203 s**. Both final-base tensor hashes equal the first base; both exact GEMM modes also have max_abs=0.0 and SHA equality for latent and image.

Actual Direct D128 shapes: `direct_d128_H24_Sq37_Sk37` ×8, `direct_d128_H24_Sq3493_Sk3493` ×168. Direct hits=176, fallbacks=0.

### Incremental effect on the existing hip_full path

The candidate value here is the arithmetic mean of the two observed rows, compared with the single same-process hip_full row. The original observations and baseline drift bracket are above; these means do not create a confidence interval. Positive percentages mean less time.

| Case | Candidate | Existing hip_full denoise s | Candidate mean denoise s | Denoise reduction | Existing request s | Candidate mean request s | Request reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 960×640 | hip_full_flash_v3 | 12.424664 | 10.468078 | 15.748% | 15.386418 | 13.392602 | 12.958% |
| Qwen 960×640 | hip_full_sage_v3 | 12.424664 | 10.142432 | 18.369% | 15.386418 | 13.092898 | 14.906% |
| MOSS 512×512 | hip_full_flash_v3 | 1.238001 | 1.221964 | 1.295% | 1.407969 | 1.409318 | -0.096% |
| MOSS 512×512 | hip_full_sage_v3 | 1.238001 | 1.230991 | 0.566% | 1.407969 | 1.503542 | -6.788% |
| MOSS 768×1152 | hip_full_flash_v3 | 5.710171 | 4.827835 | 15.452% | 6.027477 | 5.284243 | 12.331% |
| MOSS 768×1152 | hip_full_sage_v3 | 5.710171 | 4.641274 | 18.719% | 6.027477 | 5.080730 | 15.707% |

MOSS 512×512 has no persuasive incremental D128 gain: differences are small and request timing is limited by 0.2-second polling. The large MOSS and Qwen cases show clearer uninstrumented reductions. All four shapes/call counts are measured; the originally anticipated nominal sequence lengths are not substituted for observed Sq/Sk.

### Selected-build accuracy, visual review and reproducibility limits

Qwen 960×640 selected base/full/full-Flash/full-Sage PNG pixels are identical to their initial-build counterparts; [v3_qwen_final_visual_reuse.json](v3_qwen_final_visual_reuse.json) records this comparison. The earlier single-example visual findings therefore apply to the identical pixels: full-Flash has smaller measured differences than Sage, with a changed facial highlight in Sage. This is not a broad quality guarantee.

MOSS was inspected again because its first-versus-selected base images differ across processes. All six selected base/full-Flash/full-Sage PNGs at 512×512 and 768×1152 retain readable OPEN / 7 DAYS lettering. No gross corruption or broad new blur was observed. At 512×512, Sage introduces a white separator line and tighter lower-line spacing; its image RMSE is **0.184467494488**, which must not be replaced by the initial run's lower value. Reflections, interior pictures, foliage and lighting vary. At 768×1152 all three retain legible lettering, with visible scene-detail differences. These observations are limited to the saved prompt/seed outputs.

The MOSS within-process beginning/end base and exact GEMM equality gates pass. Across processes, otherwise identical request graphs produced different base pixels: normalized pixel RMSE **0.140030702032** at 512×512 and **0.089340628660** at 768×1152. The complete cause remains unresolved; source/log/weight-header/cache evidence and the bounded investigation are retained in [V3_MOSS_REPRODUCIBILITY.md](V3_MOSS_REPRODUCIBILITY.md). It is unsound to attribute the change in initial-versus-selected approximate RMSE solely to the new kernels. Optional --fingerprint instrumentation now records conditioning, noise, initial latent, sampler output and VAE input/output raw tensor hashes, and explicitly labels its timing as diagnostic.

### Qwen 1152×768 two-reference/text case: accuracy comparison confounded

Source: [runs.json](v3_qwen_final_1152x768_2ref_text/runs.json). The actual run used two staged reference images and the saved NIGHT LIBRARY / OPEN 21:00 prompt. Its first/end base outputs are not equal: final-base latent RMSE **0.783700466156**, image RMSE **0.0890424996614**. Consequently this sequence is retained as a performance/coverage observation with an unresolved baseline-repeatability failure; it does not establish a candidate quality gate. No exact-GEMM-only mode was executed in this sequence.

| Index | Mode | Denoise s | Request s | Latent RMSE to first base | Image RMSE to first base |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | warm | 67.321278923 | 191.410818580 | — | — |
| 1 | base | 45.792384894 | 50.135136896 | — | — |
| 2 | hip_full | 33.885861024 | 38.362060099 | 0.614549815655 | 0.0806149914861 |
| 3 | hip_full_flash_v3 | 24.723271514 | 29.067105938 | 0.510754525661 | 0.0541072152555 |
| 4 | hip_full_sage_v3 | 21.715036658 | 26.197288981 | 0.771464109421 | 0.0967029780149 |
| 5 | base | 47.212369894 | 51.634244884 | 0.783700466156 | 0.0890424996614 |

Actual H32,D128 Direct Attention: `direct_d128_H32_Sq3456_Sk3464` ×32, `direct_d128_H32_Sq3420_Sk6890` ×32, `direct_d128_H32_Sq3456_Sk10539` ×256. Direct hits=320; fallback=96. In particular the largest measured rectangular call is Sq3456, Sk10539; reporting this run as S7168 would be incorrect.

## Complete diffusion profiler budgets: diagnostic only

These nested CUDA-event profiles cover the complete KSampler invocation (all diffusion steps), with child intervals subtracted from parents. They include wrapper/dispatch overhead and stream envelopes, so their wall times are not used for speedup claims. Base-mode int8_linear_overhead contains the original Triton GEMM. Shape counts in nested categories are not additive.

### QWEN selected full-Sage profile

Source: [v3_qwen_profile/profile_2_hip_full_sage_v3.json](v3_qwen_profile/profile_2_hip_full_sage_v3.json). Event-envelope total **10335.172852 ms**, host span **10.337176940 s**, 7673 recorded regions.

| Exclusive category | Calls | ms | Share of event envelope |
| --- | ---: | ---: | ---: |
| direct_int8_gemm | 1536 | 5271.586912 | 51.006277% |
| attention | 352 | 2967.939210 | 28.716880% |
| denoiser_unclassified | 1 | 1408.315395 | 13.626433% |
| activation_rotation_quant | 1024 | 272.918768 | 2.640679% |
| norm_modulation | 1096 | 122.482086 | 1.185100% |
| residual | 512 | 118.032089 | 1.142043% |
| fused_norm_rope | 256 | 107.473619 | 1.039882% |
| float_linear | 1352 | 46.810145 | 0.452921% |
| int8_linear_overhead | 1536 | 19.079609 | 0.184609% |
| norm | 8 | 0.535018 | 0.005177% |

Actual Direct INT8 GEMM shapes (M,N,K) and counts: `(2400,4096,4096)` ×896, `(2400,4096,12288)` ×224, `(2400,24576,4096)` ×224, `(4964,4096,4096)` ×128, `(4964,4096,12288)` ×32, `(4964,24576,4096)` ×32.

### MOSS selected full-Sage profile

Source: [v3_moss_profile/profile_2_hip_full_sage_v3.json](v3_moss_profile/profile_2_hip_full_sage_v3.json). Event-envelope total **4634.692871 ms**, host span **4.636558238 s**, 3617 recorded regions.

| Exclusive category | Calls | ms | Share of event envelope |
| --- | ---: | ---: | ---: |
| direct_int8_gemm | 672 | 1973.728330 | 42.585957% |
| attention | 176 | 1257.524934 | 27.132864% |
| activation_rotation_quant | 1008 | 1102.236766 | 23.782304% |
| denoiser_unclassified | 1 | 124.219344 | 2.680207% |
| fused_norm_rope | 176 | 85.375179 | 1.842089% |
| norm_modulation | 340 | 41.607850 | 0.897748% |
| float_linear | 572 | 39.771181 | 0.858119% |
| int8_linear_overhead | 672 | 10.229287 | 0.220711% |

Actual Direct INT8 GEMM shapes (M,N,K) and counts: `(3493,3072,3072)` ×168, `(3493,3072,8192)` ×168, `(3493,9216,3072)` ×168, `(3493,16384,3072)` ×168.

### Decisions supported by these profiles

Qwen's remaining budget is concentrated in Direct GEMM (51.0063%) and Attention (28.7169%). Fused Norm/RoPE is 1.0399%, modulation 1.1851% and residual 1.1420%. Even eliminating all three categories would remove only about 0.348 seconds from this instrumented envelope; a new fusion must first demonstrate real uninstrumented E2E benefit. The 13.6264% unclassified remainder includes layout, loading and host gaps, so it is not automatically an unexplored GPU-kernel budget.

MOSS at 768×1152 has a larger measured prologue category: activation/rotation/quantization is 1.102237 seconds (23.7823%). Source inspection identifies 168 SITU FFN-down prologues that still take the original multi-operation path, alongside 504 existing HIP prologues. The aggregate 1.102237 seconds includes both sets and must not be reported as pure SITU time. The actual input is FP32 [hidden | gate], output width 8192, at M3493 (M1061 for 512×512). An isolated act_mode=3 experiment and same-process *_situ A/B wrapper were prepared; adoption still requires the separate numerical/resource gate and uninstrumented E2E results. Exact GEMM modes continue to use the original prologue.

The MOSS eager SITU formula is hidden.div(25).tanh_().mul_(25).mul_(gate.div(4).tanh_().mul_(4).mul_(sigmoid(gate))), with stage-by-stage FP32 rounding and [hidden | gate] split order. Source: moss venv comfy_kitchen/backends/_activations.py, lines 66–72. The original model-level formula agrees. This source observation motivates the experiment; it is not itself an accuracy or speed result.

## Idol RoPE fusion: bounded experiment rejected

The complete Sage-v2 50-step profile measured Attention 62.2768%, Linear 26.9562%, Norm 4.2701%, RoPE 3.8223%, MLP 0.7292% and an explicit unclassified remainder. The isolated RoPE candidate reduced nominal cast/multiply/cast traffic, but all original three arithmetic modes and all nine independent real/imaginary FMA-placement combinations failed byte equality. Maximum absolute FP16 output difference in the nine-mode matrix is 0.001953125. No mode was eligible, so the harness skipped full-model loading/timing; there is no adopted RoPE fusion or 50-step fusion speed claim.

Raw initial failures: [v3_idol_rope_gate/result.json](v3_idol_rope_gate/result.json). Bounded retry: [v3_idol_rope_gate_matrix/result.json](v3_idol_rope_gate_matrix/result.json), with [compact operand/count summary](v3_idol_rope_gate_matrix/compact_summary.json). The exact arithmetic/library cause is not established; the failed byte gate was preserved. A separately labelled approximate-Sage mode6 study was subsequently authorized under the user's <=0.45 full-50-step visual contract; its [protocol](../experiments/v3_idol_fusions/APPROX_SAGE_STUDY.md) and future results remain separate from this strict rejection. [Experiment README](../experiments/v3_idol_fusions/README.md) contains the per-mode real/imaginary mismatch counts and source/build identities.


## Final Idol v3 production API: full 50-step acceptance

These are the post-scale-guard production-library runs through the dedicated Idol C++ APIs, with the selected D64 Flash BN128 / Sage unroll2 schedules and immutable condition cache. Both use the exact prepared RGB1024 historical input, 50 steps, CFG3, seed42 and 262144 Gaussians. Preprocessing is excluded. The reference is the freshly reproduced Triton PLY and canonical 448×448 eight-view render described above.

| Variant | Matched v2 denoise s | Final v3 denoise s | Denoise reduction | Matched v2 prepared pipeline s | Final v3 prepared pipeline s | Pipeline change | 8-view mean RGB diff /255 | Visual gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [hip_flash_v3](v3_idol_flash_v3_final/bench_meta.json) | 118.008756139 | 114.546986665 | 2.933485% | 138.141694690 | 142.576154626 | +4.434459936 s | 0.385864261538 | PASS <= 0.4 |
| [hip_sage_v3](v3_idol_sage_v3_final/bench_meta.json) | 101.904620997 | 98.826237207 | 3.020848% | 121.854677672 | 119.244456376 | -2.610221296 s | 0.411743577570 | PASS <= 0.45 |

A positive pipeline change means slower. The reported denoiser improvement must not be described as a full cold-pipeline improvement when the prepared-pipeline wall regresses. wall_total_s covers idol_sample.main(), including model loading, image encoding, sample_flow, both decoders, and writing PLY/input PNG/camera JSON. It excludes later CPU PLY validation and eight-view rendering. denoise_s covers synchronized sample_flow only.

| Variant | Baseline time outside denoiser s | Final time outside denoiser s | Difference |
| --- | ---: | ---: | ---: |
| hip_flash_v3 | 20.132938551 | 28.029167961 | +7.896229410 s |
| hip_sage_v3 | 19.950056675 | 20.418219169 | +0.468162494 s |

The current harness does not separately time model loading, image encoding, decoding and artifact writing, so the extra outside-denoiser time cannot be assigned to one stage from these observations. Metadata/SHA snapshots are taken before wall_total starts. src/rdna2_cpp_loader.py verifies the already-built ABI-specific shared object and manifest and imports it through importlib; it has no JIT compiler or build subprocess. A compiler-cost explanation for this pipeline difference is therefore unsupported.

### hip_flash_v3: artifact and execution evidence

- Actual API: `hip_idol_flash_attention`; backend `cpp`; recorded successful Attention hits **2668**, fallback **0**. Actual H16/D64 shapes and counts are in the raw JSON.
- Dedicated library: `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/src/librdna2_idol_attention_v3.so`, SHA-256 `bb2dffe7f9c7bf4892c01fa1319f504c098e7a06649ef64ec1baf5eef06189d2`.
- C++ extension on-disk SHA-256: `4de2bf8d2eb3d01786df8f56cb0d2fc1af744eadbcd267a67c9c835e15c52502`.
- The recorded cpp_extension.loaded=false is a **pre-first-call snapshot** taken before idol_sample.main. It is not a post-load state. Successful non-fallback API hits establish execution through the dedicated C++ path; the metadata must not be relabelled as a post-execution snapshot.
- PLY SHA-256: `a1ebb8ace86ed756fa5112b2578421c1f301725223b954463838ee6e3cf1ebb2`; **262144 Gaussians**, all fields finite=True. Matched prepared input pixels=True.
- PLY bytes equal the isolated selected-schedule candidate=True; all eight PNG file hashes equal that candidate=True.
- Cache: 98 hits / 2 misses, 160.195312 MiB peak, lifecycle cleared=True. The full-model cache parity gate remains [v3_condition_cache_exact.json](v3_condition_cache_exact.json).
- Original [bench metadata](v3_idol_flash_v3_final/bench_meta.json), [sample timing](v3_idol_flash_v3_final/sample_metrics.json), [PLY](v3_idol_flash_v3_final/obj-lunchbox.ply), [PLY validation](v3_idol_flash_v3_final/validation.json), [eight-view errors](v3_idol_flash_v3_final/visual_metrics.json), [view00 PNG](v3_idol_flash_v3_final/preview/orbit_00_000.png), [cache stats](v3_idol_flash_v3_final/condition_cache.json).
- bench_meta.json SHA-256: `619318f6800c02117fd75c872d5239e2bc9ff3c3fbc644616a17bacbbe0d9774`.

### hip_sage_v3: artifact and execution evidence

- Actual API: `hip_idol_sage_attention`; backend `cpp`; recorded successful Attention hits **2668**, fallback **0**. Actual H16/D64 shapes and counts are in the raw JSON.
- Dedicated library: `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/src/librdna2_idol_attention_v3.so`, SHA-256 `bb2dffe7f9c7bf4892c01fa1319f504c098e7a06649ef64ec1baf5eef06189d2`.
- C++ extension on-disk SHA-256: `4de2bf8d2eb3d01786df8f56cb0d2fc1af744eadbcd267a67c9c835e15c52502`.
- The recorded cpp_extension.loaded=false is a **pre-first-call snapshot** taken before idol_sample.main. It is not a post-load state. Successful non-fallback API hits establish execution through the dedicated C++ path; the metadata must not be relabelled as a post-execution snapshot.
- PLY SHA-256: `231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae`; **262144 Gaussians**, all fields finite=True. Matched prepared input pixels=True.
- PLY bytes equal the isolated selected-schedule candidate=True; all eight PNG file hashes equal that candidate=True.
- Cache: 98 hits / 2 misses, 160.195312 MiB peak, lifecycle cleared=True. The full-model cache parity gate remains [v3_condition_cache_exact.json](v3_condition_cache_exact.json).
- Original [bench metadata](v3_idol_sage_v3_final/bench_meta.json), [sample timing](v3_idol_sage_v3_final/sample_metrics.json), [PLY](v3_idol_sage_v3_final/obj-lunchbox.ply), [PLY validation](v3_idol_sage_v3_final/validation.json), [eight-view errors](v3_idol_sage_v3_final/visual_metrics.json), [view00 PNG](v3_idol_sage_v3_final/preview/orbit_00_000.png), [cache stats](v3_idol_sage_v3_final/condition_cache.json).
- bench_meta.json SHA-256: `89327a74a36a598e768d428ce0ac880331ed1a1e3a2ca45dc7ff94bf8770bbdf`.

These final denoiser gains are modest, measured full-50-step improvements rather than a dramatic removal of the approximately 118/100-second wall. The combined schedule/cache/C++ path is measured as a whole; individual contributions are not inferred from this pair. The failed generic D64 and RoPE experiments remain separate evidence, not adopted optimizations.


## MOSS SITU isolated E2E: accepted for native integration

The complete two-resolution, 26-row isolated comparison is retained in [V3_SITU_E2E_EVIDENCE.md](V3_SITU_E2E_EVIDENCE.md), including every original PNG link, exact/base repeatability gates, latent/image RMSE, direct old-new PNG differences, 168 prologue hits per candidate, and separate direct visual inspection. Native C++ production confirmation is a later measurement, not a relabelled isolated row.

| Resolution | Candidate | Old control denoise s | Candidate mean denoise s | SITU reduction |
| --- | --- | ---: | ---: | ---: |
| 512×512 | hip_full_situ | 1.235934 | 1.076592 | 12.892% |
| 512×512 | hip_full_flash_v3_situ | 1.219233 | 1.057583 | 13.258% |
| 512×512 | hip_full_sage_v3_situ | 1.217193 | 1.062929 | 12.674% |
| 768×1152 | hip_full_situ | 5.643694 | 4.932335 | 12.604% |
| 768×1152 | hip_full_flash_v3_situ | 4.807992 | 4.023726 | 16.312% |
| 768×1152 | hip_full_sage_v3_situ | 4.611799 | 3.871363 | 16.055% |

All twelve inspected base/old Flash/Sage/new SITU full/Flash/Sage images retain legible OPEN / 7 DAYS lettering. Visible scene and composition differences remain; the full report includes their numerical errors. Direct candidate-versus-control latent RMSE was not captured, so only the original latent RMSE against base and the separately computed direct PNG comparison are reported.


## Final bounded diagnostics

The completed native diffusion cases and controlled two-reference accuracy result are in [V3_FINAL_NATIVE_E2E.md](V3_FINAL_NATIVE_E2E.md). The final MOSS fingerprint pair localizes the first observed cross-process difference to positive/negative conditioning before sampling, while generated noise and initial solver x are identical; all thirteen stages repeat within each process. See [V3_MOSS_REPRODUCIBILITY.md](V3_MOSS_REPRODUCIBILITY.md).

The separate approximate-Sage RoPE6 follow-up is now **rejected at its internal full-model numerical gate**: operator NRMSE <=5.9531e-6 passed, but complete-denoiser latent/camera NRMSE 0.02344249/0.01383624 exceeded 1e-3. Complete-model timing and 50-step visual/PLY evaluation were not run. This is not a 50-step visual failure, and the strict nine-mode byte-exact rejection remains unchanged. [Final RoPE evidence](V3_IDOL_ROPE_APPROX.md).
