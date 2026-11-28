# V4 remainder investigation (evidence and implementation notes)

## Evidence read

- Full `HANDOFF_2_DIFFUSION_V4_FOR_GPT6PRO.md`, `REPORT_DIFFUSION_P2.md`, `bench/test_p2_guards_and_abba.py`, all four Qwen/MOSS/Idol E2E harnesses, `diffusion_profile.py`, `idol_profile.py`.
- Historical profile artifacts: `results/v3_qwen_profile/profile_2_hip_full_sage_v3.json`, `results/v3_moss_profile/profile_2_hip_full_sage_v3.json`, `results/v3_idol_sage_v2_profile/denoiser_profile.json`.
- Upstream files were read only: Qwen `comfy/sd.py`, `comfy/ops.py`, `comfy/ldm/wan/vae.py`, `comfy/ldm/wan/vae2_2.py`, `comfy/ldm/qwen_image21/model.py`, `PoseBranchCache`; Idol `models/layers.py`.

Historical Qwen attribution (instrumented, pre-P2) is GEMM 5271.59 ms, attention 2967.94 ms, unknown/host/layout 1408.32 ms, activation/rotation/quant 272.92 ms, norm/modulation 122.48 ms, residual 118.03 ms, fused norm/RoPE 107.47 ms. This does not measure current P2 and is not a speed baseline.

Historical Idol 100-pass attribution is Linear 27216.51 ms, Attention 62878.13 ms, Norm 4311.29 ms, RoPE 3859.17 ms, activation-only 736.22 ms. Linear is the largest remaining non-attention category; the new driver records actual M/N/K/dtype/stride for each call to decide a concrete follow-up.

## Decode candidate: eliminate a degenerate convolution dimension

The installed Qwen Image 2.1 detector in `comfy/sd.py` constructs Wan2.2 VAE with `temporal_kernel=1`, `patch_size=1`, `latent_channels=64`. The existing causal-zero path truncates temporal weights but still calls `F.conv3d`. The opt-in lab `conv3d_exact_tile.py` is an unrelated patch-embedding special case; it is disabled in the benchmark.

For input N,C,1,H,W and weight O,C,1,KH,KW, with temporal stride/dilation 1 and padding 0, the only temporal summand is index0. Consequently:

`Conv3d(x,w,b)[n,o,0,h,w] = Conv2d(x[:,:,0],w[:,:,0],b)[n,o,h,w]`

The same spatial stride/padding/dilation/groups and the same tensor dtype are preserved. No zero-valued contents are assumed. Reordering library algorithms can change FP32 accumulation and output rounding, so algebraic equality is not a byte-equality claim. The driver measures the decoded tensor's actual byte equality, max error, RMSE and unit-range PSNR, and saves both RGB/RGBA images.

The driver never applies this candidate to the original returned image. The new path runs inside a temporary context around decode-only calls on one identical latent. The original P2 image and wall metadata are restored before returning to ComfyUI. Production dispatch remains untouched until measured acceptance.

## New driver

`bench/profile_v4_remainders.py` supports:

1. `--target qwen` or `moss`: runs the existing E2E harness with extended diagnostic categories (prefix put/prefetch/take; cast/device-copy; concat/contiguous/stack). On the last selected mode it profiles VAE conv2d/conv3d, RMS-normalize/groupnorm, SiLU, upsample, padding and attention. Category timings are nested CUDA-event intervals; copies can include waits, so neither are hardware-only transfer times nor uninstrumented speed claims.
2. `--vae-abba-blocks N`: separately runs uninstrumented same-latent P2/Conv2d ABBA and BAAB after warming both algorithms. Each arm releases C++ scratch, synchronizes, empties the allocator cache, and resets peak-memory counters before timing. Every measured arm records tensor error. These dedicated VAE timings are independent of instrumented denoise/profile timings.
3. `--target idol`: loads the official 24-block model, warms one full pass, then profiles a full pass using P2 Sage. Linear matrix shapes and input/weight strides are recorded by nested F.linear regions.
4. `--target moss_attention`: balanced 24-block HND-versus-P2-strided comparison at chosen sequence lengths, for both contiguous BHSD and transposed BSHD views. Each arm reports a cold-call host time separately from subsequent GPU-event averages and asserts byte equality. This distinguishes a genuine short-sequence kernel penalty from scratch/allocator cold start.

Invocation through the root-owned single-GPU runner is required. The subagent did not execute GPU work or a build.

## MOSS512 interpretation

The P2 report's 61 ms regression came from two candidate rows (1.1206 and 1.0577 s), against 1.0281 s reference mean and one 1.0171 s HND row. It labels allocator/jitter as a hypothesis. The observed difference alone cannot justify a permanent sequence threshold. The new micro driver collects both cold and steady evidence; an explicit per-mode E2E ABBA remains necessary before adopting dispatch.

## Validation status

- Python AST parse: PASS, exit0, no stderr.
- Initial Qwen GPU profile and exploratory VAE results: see the dated evidence below. Final acceptance remains pending.
- No upstream writes were made. Changes are explicit process-local v4 benchmark modes.

## First current-P2 measurement: Qwen 960x640 (2026-11-28)

Evidence is in `results/v4_qwen_remainder01/`. These are one instrumented P2 pass and one instrumented GPU-cache pass, so category differences identify work rather than establish an uninstrumented speedup. Both complete all 8 denoise steps. Their latent SHA256 is identical (`76cb833a054db8417e76a75a8f303e4a6ebf0b567baedb9c3373f494f6be0783`), and decoded image tensor SHA256 is identical (`e23de61133e681c587d85dc64b0ddb92a030a761a9ec29f33d6d9457e0e2e44c`).

| Exclusive event attribution | P2 CPU FP32 cache, ms | Existing P2 GPU FP16 cache, ms |
|---|---:|---:|
| Entire denoiser event span | 9419.18 | 8543.10 |
| Direct INT8 GEMM | 5047.02 | 5121.01 |
| Attention | 2509.30 | 2526.26 |
| Cast/device-copy | 637.56 | 31.76 |
| Prefix put bookkeeping outside its nested copy | 100.14 | — |
| Prefix take | 22.35 | — |
| Prefix prefetch | 3.27 | — |
| Unclassified host/layout/other | 262.77 | 74.52 |
| Activation/rotation/quant | 259.30 | 235.15 |
| Norm/modulation | 122.83 | 120.23 |
| Residual | 123.48 | 120.88 |
| Fused norm/RoPE | 108.36 | 102.41 |
| Layout contiguous | 82.87 | 76.49 |
| Float-linear exclusive overhead | 59.16 | 58.46 |
| INT8-linear exclusive overhead | 53.49 | 48.50 |

Of the 637.56 ms copy category, 607.45 ms comes from the 32 GPU-to-CPU copies of FP32 prefix tensors shaped `[1,2,2564,32,128]`. Each block stores 80.125 MiB and the whole prefix uses 2564 MiB. Its FP16 equivalent is 40.0625 MiB per block / 1282 MiB total. This is a better bounded non-GEMM target than the 53.49 ms wrapper overhead. The event intervals include synchronization and are not pure PCIe bandwidth measurements.

The new `CpuHalfPrefixCache` preserves the production cache's pinning, transfer-stream waits, double staging and batch repetition while retaining and transferring FP16. It is enabled only by `hip_full_sage_v4_cpuhalf` or `hip_full_sage2_v4_cpuhalf`, with original-cache fallback for insufficient CPU RAM or a non-default cache dtype. It is freed at each sampler exit. The first current-v4 E2E run below verifies exact latent bytes and cache teardown. Frozen balanced speed measurement remains required; the earlier P2 GPU-cache result by itself was only justification for the dtype choice.

## VAE exploratory result and integration

In `vae_remainder_profile.json`, 716 Conv3d calls consume 2177.91 ms of the original 2628.78 ms instrumented VAE event span (82.85%). The candidate's first instrumented pass is 13.90 s because previously unused Conv2d configurations trigger library compilation/tuning. That cold diagnostic row must not be compared as steady-state performance. The current runner now warms both convolution ranks before diagnostic attribution as well as before clean timing.

Two exploratory symmetric blocks, one ABBA and one BAAB, after warmup produced:

| Metric | Original Conv3d | Guarded Conv2d |
|---|---:|---:|
| Median of block mean decode wrappers | 2.597236 s | 0.863517 s |
| Peak allocated tensor memory | 616.599 MiB | 419.724 MiB |
| Lowered actual Conv3d calls | 0 | 716 |

The paired median ratio is 3.007762 with 2/2 block wins. This initial runner timed the wrapper including its final CPU image capture; the final runner explicitly records decode-only `wall_s` and keeps `wrapper_wall_s` separately. These two exploratory blocks are not the required final 24-block acceptance run.

All four candidate arms produce the same finite image tensor hash `ec31a3443c7114c6fa11820aaee1b1847df45290832ad7d349f300a59f3a8373`. Against the identical P2 latent decoded by Conv3d: max absolute pixel error 0.022216796875, RMSE 0.0001535544930, unit-range PSNR 76.27474943 dB. This initial PSNR is over all four RGBA channels; the updated runner records RGB PSNR and alpha error separately. Both full-size PNGs are saved as `vae_baseline.png` and `vae_conv2d.png`. Visual inspection and final balanced timing are still required.

`bench/v4_vae.py` is the reusable temporary lowering context. `bench_qwen_e2e.py --vae-conv2d-v4` activates it only while decoding an explicit `_v4` mode; P2 arms retain their original decode. Candidate records include enabled/requested flags and actual lowering/fallback counts. The exact denoiser modes always enforce P2 latent bit equality. With VAE lowering off they also enforce image bit equality; with it on, image differences are recorded under a separate measured-quality contract. Sage2 remains an approximate attention mode with paired quality measurements.

The normal Qwen harness records first P2 Sage/Flash family references even if no `base` mode was requested. This preserves the original hip_gemm-vs-base guard while permitting direct P2-v4 paired hashes and errors. A missing P2 reference is explicitly marked unverified, never passed.

## Remaining evidence

- CPU parsing passes for all newly owned files and the modified Qwen harness.
- Root performed the first Qwen GPU profile and exploratory VAE run, then reported idle VRAM 16.4 MiB.
- Current Idol shape profiling, MOSS S1061/S3493 cold/steady profiling, and the exact Idol pair rejection are complete in the later entries below. CPU-half prefix E2E latent exactness and cache cleanup are verified in the later Qwen probe entry. Final frozen balanced timing and visual comparison remain pending root's serialized runs.

## Current Idol 24-block profile and exact pairing candidate

Evidence: `results/v4_idol_remainder01/idol_remainder_profile.json`. One complete P2 forward after warmup measures 984.086 ms of event span. Attention is 606.704 ms (61.65%), actual F.linear matrix work is 266.508 ms (27.08%), and Linear Python/module overhead outside the matrix calls is 1.912 ms. These event timings are diagnostic, not an E2E speed claim.

The main 24 blocks operate on 12294 tokens, width 1024. Their linear/activation costs are:

| Operation | M, N, K | Dtype | Calls | Total ms |
|---|---|---|---:|---:|
| MLP down projection | 12294, 1024, 4096 | FP16 | 24 | 80.109 |
| MLP up projection | 12294, 4096, 1024 | FP16 | 24 | 73.332 |
| QKV projection | 12294, 3072, 1024 | FP16 | 24 | 55.356 |
| Attention output | 12294, 1024, 1024 | FP16 | 24 | 20.290 |
| RePo gate and content projections | 12294, 128, 1024 | FP32 | 48 | 13.671 |
| GELU(tanh) | 12294 x 4096 | FP16 | 24 | 6.577 |
| RePo final map | 12294, 48, 128 | FP32 | 24 | 1.233 |

The original model already converts the 24 joint blocks and both noise/context refiners' Linear layers to FP16. Another blanket FP16 conversion cannot accelerate these MLPs. RePo projection modules remain FP32 and are outside that conversion.

A small exact candidate packs each RePo's two independent biasless weights along their output-channel axis: `[W_gate; W_content]`. One 1024->256 Linear produces the same real-number dot products as the two 1024->128 calls, then splits the channels. All original norm, SiLU, product, final-map and rotary arithmetic remain in place. Floating-point equality is conditional on the selected BLAS reduction schedule, so `bench/v4_idol_linear.py` requires direct byte checks on the actual normalized input of every RePo module before enabling a shape. Any failed projection retains its original output and rejects the experiment. Model-version, dtype, shape, math-mode and stream guards prevent reuse of an unvalidated setup.

`bench/bench_v4_idol_linear.py` runs the official 24-block model on the same synthetic shape/seed as the profile. It checks all 28 RePo modules (including the two noise and two context refiners), then, only on success, measures three captured real-input shapes in 24-block micro ABBA and optional full-forward ABBA. Full latent and camera outputs require identical hashes. The total main-plus-refiner pair opportunity is only 14.723 ms/pass, approximately 1.5% of total time; this bounds expectations even if pairing succeeds. No new approximate dtype was introduced.

CPU AST validation passes. The first actual-input GPU experiment completed and was rejected; details follow below.

## MOSS short-sequence cold and warm results

Evidence: `results/v4_moss_short01/moss_attention.json`. All four layout/length combinations preserve output bytes and win every one of 24 balanced blocks for the P2 strided path:

| S | Input layout | HND median block mean, ms | Strided median block mean, ms | Paired median ratio | Strided wins |
|---:|---|---:|---:|---:|---:|
| 1061 | BHSD contiguous | 0.938783 | 0.789332 | 1.193768 | 24/24 |
| 1061 | BSHD view | 1.022775 | 0.799845 | 1.281717 | 24/24 |
| 3493 | BHSD contiguous | 6.803578 | 6.481564 | 1.049039 | 24/24 |
| 3493 | BSHD view | 7.211205 | 6.603885 | 1.092069 | 24/24 |

Cold calls after explicit scratch release and allocator cache reset also favor strided. At S1061, BHSD median cold host time is 1.096433 -> 0.933754 ms, and BSHD-view is 1.190062 -> 0.943029 ms. Peak live allocated memory is 93.268 -> 80.834 MiB. At S3493, cold medians are 6.993429 -> 6.601852 ms and 7.328736 -> 6.822495 ms. Thus neither the kernel's warmed behavior nor this controlled cold path reproduces the earlier roughly 61 ms E2E regression. A hardcoded short-sequence HND fallback would regress this evidence. The final 512-square E2E balanced comparison remains the appropriate decision gate.

## First VAE visual inspection

Both saved 960x640 PNGs were opened at native size. No visible structural, color, line, or texture difference was found in the two faces, hair strands, book, vest trim, hands, sofa, or background shelving. This is an inspection of this case, not a claim of universal perceptual equivalence.

An independent CPU-only check of the saved 8-bit PNGs gives RGB MAE 0.0235878 on a 0..255 scale, maximum RGB difference 5, RGB PSNR 64.38997 dB, and 6.633789% of RGB pixels with at least one differing channel. The maximum differences occur at image coordinates (674,334) and (673,335), green channel. Alpha maximum is 1. These PNG metrics include 8-bit rounding and must not be substituted for the original floating tensor's RGBA PSNR 76.27475 dB. Final floating RGB PSNR is now recorded separately by the runner.

## Idol pair experiment: rejected by the 0-ULP gate

Evidence: `results/v4_idol_linear01/idol_linear_pair.json`. Root's serialized execution completed the experiment, but the candidate did **not** pass. All 28 RePo modules failed both their gate and content byte comparisons when replacing two N=128 calls by one N=256 call. The largest gate difference was 0.000021457672119140625 (`repo_layers.15`), and the largest content difference was 0.000013828277587890625 (`repo_layers.23`).

The guard returned the two original outputs at each failure. Therefore full-model latent and camera hashes still match the independent P2 profile exactly:
- Latent: `8b7516243fde97a1ae329663ff073167b54121f492857f1b171305c69095bb22`.
- Camera: `48fb492b15ad65415a9b955100a7aea4470c93c191aba05863ee50beb6e7254b`.

Those full-model hashes verify fail-closed fallback, **not** pair-fusion correctness. No candidate micro timing or full-forward timing was run, and no speedup is claimed. The 28 MiB packed-weight allocation was released at context exit, with zero pending pairs and zero retained packed bytes. No existing Idol benchmark mode enables this rejected transformation.

This failure is consistent with a different BLAS reduction schedule after changing N, despite identical real-number dot products. The experiment shows why a mathematically valid output-channel concatenation cannot be accepted as an unconditional bit-exact optimization. The original FP16 MLP/Linear paths remain in use. No further Linear transformations are being added for this pass.

## First Qwen v4 CPU-half cache and Sage2 E2E result

Evidence: `results/v4_qwen_probe02/runs.json`. This is an exploratory sequence, not balanced speed acceptance. It combines the integrated v4 exact GEMM dispatcher with CPU-half prefix storage, and optionally Sage2 attention and the separately enabled VAE lowering.

| Mode | Denoise, s | Decode, s | P2 latent exact? | RGB PSNR vs P2, dB |
|---|---:|---:|---|---:|
| P2 Sage v3 | 9.366289 | 2.602755 | Control | Infinity |
| Exact Sage v4 + CPU-half + VAE lowering | 8.770715 | 13.700823 cold compile/tune | Yes | 75.078287 |
| Sage2 v4 + CPU-half + VAE lowering | 8.508221 | 0.856249 | Approximate | 32.502681 |
| Sage2 v4 + existing GPU-half + VAE lowering | 8.213417 | 1.019230 | Approximate | 32.502681 |

The first lowering-enabled decode is a cold algorithm compile/tune row and is excluded from any steady-state claim. These single-mode denoise values cannot isolate the GEMM change from the cache change and are not final speedup evidence.

The exact Sage v4 CPU-half arm reproduces P2 latent SHA256 `76cb833a054db8417e76a75a8f303e4a6ebf0b567baedb9c3373f494f6be0783` with max_abs=0 and passes the exact denoiser gate. Its lowered image reproduces the prior same-latent VAE candidate hash `ec31a3443c7114c6fa11820aaee1b1847df45290832ad7d349f300a59f3a8373`: floating RGB PSNR 75.07828692 dB, RGBA PSNR 76.27474943 dB, RGB max_abs 0.022216796875 and alpha max_abs 0.001546263695.

Both CPU-half arms show exactly one cache fill and seven cache hits across eight steps; 32 stored block tensors, 224 prefetches and 224 takes. FP32 source tensor bytes total 2,688,548,864; stored half tensor bytes total 1,344,274,432. Half staging uses 84,017,152 bytes (two 40.0625 MiB buffers). Recorded H2D payload is 9,409,921,024 bytes. At sampler exit, stored bytes, staging bytes, retained slots and pending transfers all return to zero. The exact CPU-half arm's peak allocated memory remains 1012.314 MiB, matching P2's observed peak; no peak-memory reduction is claimed for this arm.

The two Sage2 arms, CPU-half and GPU-half, have identical latent hash `099bfb9c3702e7d2d532fcc0d331eb86677d63c24956a98970f8bb279edad556` and identical decoded-image hash `99a4b0260df8715189abe1f2801ec2a093e41f2a79d8351ef1f0e4c344845835`. Cache location therefore adds no observed numerical difference in this case. Their comparison to P2 is finite but approximate: latent RMSE 0.19373163, image RGBA PSNR 33.75142232 dB / RGB PSNR 32.50268069 dB, image max_abs 0.69297969.

Native-size inspection finds the same composition, faces, hair and lighting, without obvious corruption or blotching. Changes in the book's lower outline, right-hand fingers, shirt sleeve and vest boundaries are visible; this is more than the visually imperceptible VAE-only difference. The result should remain an explicitly selected approximate mode, with differences shown in the final comparison sheet. It must not be described as visually identical to P2.

All three candidate VAE decodes lower 716 actual Conv3d calls with zero fallback. The parent will supply frozen balanced timing and final visual acceptance; this note records the measured behavior and the successfully verified cache lifecycle.

## Frozen-build MOSS attention confirmation

Final evidence is `results/v4_final_moss_attention/moss_attention.json`, under frozen manifest SHA256 `a234e9894fb7609711df9418fbea8a449f4bae0f8c3335b754e0c6f3ff731d75`. This supersedes the exploratory timing values for final reporting. Every combination has 24 complete balanced blocks, 48 samples per arm, and identical output bytes.

| S | Layout | HND median block mean, ms | Strided median block mean, ms | Paired median ratio | Wins |
|---:|---|---:|---:|---:|---:|
| 1061 | BHSD contiguous | 0.959614 | 0.798027 | 1.205828 | 24/24 |
| 1061 | BSHD view | 1.027916 | 0.809329 | 1.270037 | 24/24 |
| 3493 | BHSD contiguous | 6.829989 | 6.497784 | 1.050866 | 24/24 |
| 3493 | BSHD view | 7.232306 | 6.625546 | 1.091307 | 24/24 |

Cold-call medians also favor strided: S1061 BHSD 1.087578 -> 0.933653 ms, S1061 BSHD-view 1.185792 -> 0.961689 ms; S3493 BHSD 7.040511 -> 6.635070 ms, S3493 BSHD-view 7.350040 -> 6.852533 ms. The final attention microbench again gives no evidence for a short-S HND fallback.

The predeclared final E2E row indices and analysis rules are saved in `results/v4_final_e2e_analysis_protocol.json`. The CPU-only `results/analyze_v4_final_e2e.py` preserves every repetition and raw timing while excluding only those warmup indices. It writes `results/v4_final_e2e_analysis.json`; partial results remain labelled pending, and runtime freeze/VRAM gates are separate from measured numerical results. No source or benchmark file is changed during this final analysis.

## Warning scope during final execution

`results/v4_final_build/final_build.json` records the owned 330-kernel HIP build passing its zero-warning and zero-spill resource gate; the owned C++ extension compile and link stderr files are empty under the configured warning-as-error flags. This is a scoped build result.

The first final Qwen warmup separately compiled upstream Triton's temporary `hip_utils.c`. Its stderr contains a `_POSIX_C_SOURCE` redefinition warning between CPython `pyconfig.h` (200809L) and the system `features.h` (202405L), alongside ordinary ComfyUI logs. Evidence is `results/v4_runs/final_qwen/stderr.log` around lines 342-354. Consequently the whole runtime and all third-party stderr are not warning-free. No upstream or frozen inference file was changed in response.

## Final frozen Qwen E2E: three predeclared balanced blocks

Evidence: `results/v4_final_qwen/runs.json`, runtime `results/v4_runs/final_qwen/run.json`, and the CPU-only extraction `results/v4_final_e2e_analysis.json`. All 18 rows completed successfully. Only the prespecified first six warmups are excluded. Each comparison below is one ABBA block (two A and two B observations); every timed observation is retained, with no outlier removal or cross-block pooling.

| Comparison | Timed indices | Denoise A -> B, s | VAE A -> B, s | Stage sum A -> B, s | Warm request A -> B, s |
|---|---|---:|---:|---:|---:|
| P2 CPU -> exact v4 CPU-half + VAE lowering | 6,7,8,9 | 9.446102 -> 8.816126 | 2.626213 -> 0.867547 | 12.072316 -> 9.683672 | 12.416395 -> 10.116757 |
| Exact v4 CPU-half -> Sage2 v4 CPU-half | 10,11,12,13 | 8.814900 -> 8.566103 | 0.889397 -> 0.904036 | 9.704297 -> 9.470139 | 10.180866 -> 9.803663 |
| P2 GPU-half -> Sage2 v4 GPU-half + VAE lowering | 14,15,16,17 | 8.515671 -> 8.236679 | 2.626772 -> 0.876686 | 11.142443 -> 9.113365 | 11.476084 -> 9.364483 |

The first comparison reduces measured denoise by 6.669%, the denoise-plus-decode stage sum by 19.786%, and warmed request wall by 18.521%. It combines exact GEMM dispatch and CPU-half caching; its denoise improvement cannot be assigned to either change separately. The second comparison keeps cache, GEMM and VAE implementation the same and changes attention: denoise decreases 2.822%. The third decreases denoise 3.276%, stages 18.210%, and warmed request wall 18.400%.

Stage sum means denoise plus decode only. Request wall is a warmed, same-process request with cached conditioning and includes API polling, image capture/save and request overhead. It is not fresh-process launch-to-result time. Cold warmup row 0 has VAE 28.734459 s and request 96.355922 s; the first Conv2d-lowered decode, row 2, has VAE 13.759400 s and request 23.040486 s. These compile/tune/startup costs are preserved as warmup evidence and must not be hidden inside a steady-state claim.

All exact CPU-half repeats preserve the P2 latent bytes, SHA256 `76cb833a054db8417e76a75a8f303e4a6ebf0b567baedb9c3373f494f6be0783`. The separately lowered VAE yields floating RGB PSNR 75.078287 dB / RGBA 76.274749 dB, maximum difference 0.022216796875 and alpha maximum 0.001546263695. All Sage2 CPU and GPU repeats share latent SHA256 `099bfb9c3702e7d2d532fcc0d331eb86677d63c24956a98970f8bb279edad556` and image SHA256 `99a4b0260df8715189abe1f2801ec2a093e41f2a79d8351ef1f0e4c344845835`. Their quality relative to P2 is RGB 32.502681 dB / RGBA 33.751422 dB, latent RMSE 0.19373163, image maximum 0.69297969 and alpha maximum 0.03287768. Thus the cache choices agree with each other while approximate attention changes the output.

Each v4 sample executes 1,536 exact GEMMs: 608 dispatcher candidate 0, 896 candidate 9 and 32 candidate 10. Every observed epilogue is `scalar0_bias0`, meaning vector weight scales with no bias. There are 288 direct attention hits, 64 guarded fallback calls and 224 split-prefix hits, matching P2 coverage. These are actual model hit counts, not synthetic dispatch coverage.

CPU-half lifecycle counts are consistently one fill, seven hits, 32 puts, 224 prefetches and 224 takes. Stored prefix allocation is 1,344,274,432 bytes (half of FP32 source bytes), staging is 84,017,152 bytes, and H2D payload is 9,409,921,024 bytes. Stored/staging bytes, slots and pending transfers all return to zero at sampler exit. Incremental PyTorch peak allocation is 1012.314 MiB for both P2 CPU and exact CPU-half, 1036.429 MiB for Sage2 CPU-half, 2296.588 MiB for P2 GPU cache and 2318.861 MiB for Sage2 GPU cache. This peak metric is not total device VRAM.

The runtime reports exit 0, unchanged libraries and source manifest, with device VRAM 17,182,720 bytes (16.387695 MiB) before and after. The fixed warmup/ABBA selection and source freeze both pass.

## Final MOSS 512 E2E: short-sequence regression remains

The final same-build ABBA indices 4–7 compare HND-materializing P2 and strided P2. HND denoise mean is 1.013029798 s and strided mean is 1.037797694 s: strided is slower by 24.7678955 ms, or 2.4449%. All four latent and image tensor hashes match. This reproduces the direction of the earlier short-sequence whole-model regression, despite the final standalone attention microbench favoring strided in every block. It is not fixed by warmup and must not be reported as resolved by the microbench.

The same modes execute identical operation counts: 672 GEMMs, 504 act0 prologues, 168 native SiTU prologues, and 176 attention calls (168 at S1061 and eight text self-attention calls at S37). No lost SiTU hit or attention fallback explains the discrepancy. Both paths return contiguous FP32 BHSD output; the upstream transpose-and-reshape materialization therefore occurs in both.

Two concrete diagnostic gaps remain. The synthetic microbench supplies independent dense q/k/v tensors with a shared layout. In the actual fused-QKV model, V is a chunk of the larger QKV projection and can retain a sequence stride of 3*H*D, while Q/K are newly produced by fused RMSNorm/RoPE. Actual inputs also interleave different sequence lengths and GEMM/MLP working sets. The C++ scratch allocator grows only when capacity is insufficient, so S37/S1061 alternation does not imply recurrent shrinking/reallocation.

A frozen, diagnostic-only full-model run can distinguish attention-inclusive cost from layout/cast and other categories:
```sh
/usr/bin/python3 -B bench/v4_runtime.py --kind gpu --name final_moss512_remainder --frozen-manifest results/v4_final_build/frozen_manifest.json -- ~/DevSpace/moss-image-rdna2-lab01/.venv-moss/bin/python -B bench/profile_v4_remainders.py --target moss --out results/v4_final_moss512_remainder --workflow sft_fast4_int8_512.json --modes warm,hip_full_sage_v3_hnd_situ,hip_full_sage_v3_situ,hip_full_sage_v3_hnd_situ,hip_full_sage_v3_situ,hip_full_sage_v3_situ,hip_full_sage_v3_hnd_situ --warmup-count 3 --vae-probe-mode disabled_diagnostic
```

This is a proposed root-serialized GPU invocation, not an execution by the analysis agent. Its event-instrumented times must not replace clean E2E timing. It records individual cast/layout operand shapes and strides. A concrete exact-layout opportunity is already supported by the kernel API: `bshd_output=True` would return the same logical BHSD tensor backed by BSHD storage, allowing upstream `out.transpose(1,2).reshape(B,S,H*D)` to become a view. That has not been enabled or timed under the current source freeze; it is a testable proposal, not a claimed fix.

## Final MOSS 768, anime and Idol per-pass results

All three runs completed with frozen-manifest identity preserved, exit 0 and device VRAM returning to 16.387695 MiB. The predeclared timed indices are preserved in `results/v4_final_e2e_analysis.json`.

| Workload | P2 denoise, s | Sage2 v4 denoise, s | Reduction | RGB tensor PSNR vs P2 | RGB mean difference, 0..255 |
|---|---:|---:|---:|---:|---:|
| MOSS 512 square | 1.038118 | 0.970452 | 6.518% | 18.324505 dB | 16.278724 |
| MOSS 768x1152 | 3.673619 | 3.571435 | 2.782% | 18.424141 dB | 17.378029 |
| MOSS anime 768x1152 | 3.957051 | 3.834039 | 3.109% | 17.786641 dB | 16.659564 |

Each row is a single A/B/B/A block with two values per arm, after fixed warmups. Candidate duplicates have identical latent/image tensor hashes. MOSS standard 768 uses 168 main attention calls at S3493 and eight text calls at S37; anime uses S3666 and S210 respectively. All have 672 GEMMs, 504 act0 prologues, 168 native SiTU hits, 176 direct attention hits and zero attention fallback. Despite invoking the v4 GEMM API, every MOSS GEMM retains candidate 0/P2: the harness always requests `separate_fma=True`, and the v4 selector returns 0 for that contract. No GEMM scheduling speedup is claimed for these MOSS results.

MOSS 768 peak allocation is 498.435 -> 510.048 MiB and scratch 61.422 -> 73.035 MiB; anime peak is 525.160 -> 538.229 MiB and scratch 64.464 -> 76.710 MiB. Standard 768 warmed request means are 4.213426 -> 4.024369 s; anime means are 4.515629 -> 4.225056 s. Their VAE implementation is unchanged, so small decode deltas are measurement variation, not a VAE optimization claim.

The MOSS PSNR values represent substantial pixel changes and do not establish image equivalence. The separate native-image review records visible typography/line/reflection and anime accessory/garment/hand changes. These modes remain explicit approximation experiments; performance does not override visual comparison.

For Idol the mean of the two per-row medians is **0.9793739385 -> 1.0655383935 s/pass**, a **8.7979% regression**. P2 row medians are 0.9775686110 and 0.9811792660 s; Sage2 medians are 1.0641249380 and 1.0669518490 s. All 12 raw pass timings remain in the analysis, including the 1.0731242570 s candidate pass. No pass is dropped, and these numbers are not presented as a measured 50-step sample.

Across each three-pass row, both modes have 84 direct hits and zero fallback: 72 main S12294, six noise S8192 and six context S4101 calls. P2 outputs match the prior profile hashes. The Sage2 repeats also match each other but differ from P2 (latent RMSE 0.030699, latent max 0.464867, camera mean absolute difference 0.017546). Peak allocation rises from 1182.1 to 1219.7 MiB, and scratch from 48.047 to 85.637 MiB. This path should not be adopted as an Idol performance improvement; full 50-step visual validation is a separate, still pending gate.

## Final same-latent VAE result: 24 balanced blocks

Evidence: `results/v4_final_vae/vae_remainder_profile.json` and `results/v4_runs/final_vae/run.json`. Both convolution ranks were warmed before attribution and clean timing. The final uninstrumented series contains exactly 24 alternating ABBA/BAAB blocks, 96 slots total, 48 observations per arm, with no removed observations. The candidate wins all 24 blocks.

The median of block-mean decode times is **2.6462900593 -> 0.9134713743 s**, with **median paired ratio 2.895999835**. The arithmetic means across all 48 individual slots are 2.6512809929 -> 0.9193993985 s. These are different estimators and are reported separately. Individual decode ranges are 2.6056072700–2.7598835350 s for P2 and 0.8567153980–1.0435167690 s for the candidate. Wrapper wall means are 2.6513199572 and 0.9194685635 s; the primary measure is the harness's synchronized decode-only timer.

All 48 controls reproduce image SHA256 `e23de61133e681c587d85dc64b0ddb92a030a761a9ec29f33d6d9457e0e2e44c` exactly. Every candidate reproduces `ec31a3443c7114c6fa11820aaee1b1847df45290832ad7d349f300a59f3a8373`, with 716 lowered convolutions, zero fallback and finite output. Quality is unchanged from the earlier probe: RGB PSNR 75.07828692 dB / RGBA 76.27474943 dB, maximum RGB difference 0.022216796875, alpha maximum 0.001546263695. The peak allocation is 616.599121 -> 419.724121 MiB in every slot. Real-number equivalence of unit-temporal Conv3d and Conv2d does not imply bit equality between their library implementations; VAE lowering remains explicitly selected.

The separately warmed event profile attributes 2182.596 ms to 716 Conv3d calls within a 2700.512 ms instrumented baseline. The candidate profile has 840 Conv2d calls (124 original plus 716 lowered) totaling 576.188 ms; its overall instrumented interval is 1281.896 ms because wrappers and unclassified dispatch gaps are substantial. These event profiles explain the target but do not replace the clean ABBA result.

Runtime exit is 0, original source/binary manifest unchanged, and device VRAM is 16.387695 MiB before and after.

## Bounded exact MOSS output-layout proposal

Root authorized preparing, but not applying, a minimal additional experiment while the original frozen queue finishes. The proposal is in `experiments/v4_moss_bshd/`: patch, baseline/proposed review snapshots, CPU AST-checked consumer microbenchmark, content manifest and exact trial argv. The current MOSS source SHA256 remains `1c2c1894f1db9f823fb8186f9c93f3587605543670918d690ffc78dc691305a4`.

The explicit proposed `hip_full_sage_v4_bshd_situ` mode selects existing P2 Sage with BSHD-backed output and the original P2 GEMM entry. Its actual output shape/dtype/stride, layout-hit coverage, and complete latent/image byte equality are guarded. It leaves all current P2 and Sage2 modes unchanged. Full-model diagnostic evidence must be reviewed first; any subsequent trial requires an explicit new harness manifest while preserving the old native-library hashes and original freeze record. The patch is not yet GPU-validated or accepted, and no short-overhead fix is claimed.

## Final Idol 50-step ABBA: candidate rejected

All four original arm paths are preserved in order: `v4_final_idol50_a1`, `v4_final_idol50_b1`, `v4_final_idol50_b2`, `v4_final_idol50_a2`. The original queue stopped on the first B visual failure. Root then executed B2 and A2 serially using their original arguments and manifest so the declared ABBA remained complete. Both B failures remain failures; no visual threshold or acceptance gate was relaxed.

| Arm | Mode | Denoise, s | Prepared-input wall, s | Historical mean RGB difference | Gate |
|---|---|---:|---:|---:|---|
| A1 | P2 Sage v3 | 99.0491253700 | 121.3925588370 | 0.4117435776 | Pass, <=0.45 |
| B1 | Sage2 v4 | 107.3311052690 | 127.6244218720 | 0.9243105873 | Fail, >0.45 |
| B2 | Sage2 v4 | 107.0600406100 | 127.1954614710 | 0.9243105873 | Fail, >0.45 |
| A2 | P2 Sage v3 | 99.0452934620 | 119.4257357300 | 0.4117435776 | Pass, <=0.45 |

The measured denoise means are **99.0472094160 -> 107.1955729395 s**, an **8.226747% regression**. Prepared-input replay wall means are 120.4091472835 -> 127.4099416715 s, a 5.814172% regression. The latter excludes source-image preprocessing and the later preview renderer; it is not an unqualified raw-input-to-visualization pipeline claim. These are actual 50-step runs, separate from the earlier single-pass experiment.

All four runs use prepared RGB input pixel hash `b5a1138002fd812cfc8e27783625847b91182fa8c8fb7e77704de02abd9ace10`, produce 262144 finite Gaussians, and have 2864 direct attention hits with zero fallback. The historical renderer configuration, renderer source hash and binary hash are identical. Both controls reproduce PLY SHA256 `231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae`; both candidates reproduce `ff0a0af4af450f3111c9ccd53c5e71979accd1b58084fdb71577c25e49c2e6f2`. Generation and repetition stability do not turn the failed visual result into acceptance.

Full-sample peak allocation is 6918.008301 MiB in all arms; the earlier per-pass peak increase does not increase this overall sample peak. Scratch is 48.047 MiB for P2 and 85.637 MiB for Sage2. Source/binary freeze and before/after VRAM conditions pass for every arm, but B1/B2 exit 1 because of the explicit visual gate. Their overall runtime acceptance is false. The analysis JSON separately records `isolation_and_freeze_gates_passed=true`, `gates_passed=false` and `acceptance_state=rejected_visual_gate` for both B rows.

Sage2 v4 is rejected for Idol on both measured speed and the existing visual criterion. P2 remains the accepted mode. The failed FP32 Linear pairing experiment is also not promoted.

## MOSS proposal review corrections

Independent review found that the standard freeze accepts bench Python paths rather than arbitrary experiment scripts, and that the existing image quality helper hashes RGB only. The proposal now requires adoption to `bench/bench_moss_layout_v4.py` with the repository locator adjusted to `parents[1]` before the new freeze is created. It adds full latent/image shape, dtype, all-channel SHA256 and max-absolute-zero acceptance fields, retaining existing RGB PSNR/MAE metrics unchanged.

The actual proposed AST guard block passed eight CPU-only cases, including rejection of alpha-only changes despite unchanged RGB metrics, a one-ULP latent change, signed-zero byte changes, shape-only and dtype-only changes, missing reference and missing layout-hit coverage. CUDA/HIP was never initialized. Evidence: `experiments/v4_moss_bshd/cpu_contract_review.json`. This validates the acceptance logic; the layout candidate itself remains unexecuted pending the original frozen diagnostic.

The bounded plan now covers micro lengths 37,210,1061,3493,3666 and full standard512, standard768x1152 and anime768x1152 workflows. All candidate modes will be compared against their unchanged P2 controls with exact full tensors. The original source/binary freeze remains intact.

## Completed original MOSS512 diagnostic and BSHD trial

This section supersedes the earlier proposal-only/pending status for the MOSS diagnostic and BSHD experiment. Evidence is `results/v4_final_moss512_diagnostic_summary.json`, `results/v4_moss_bshd_analysis.json`, and their referenced original run/profiler files. The original diagnostic used the preserved 62-file freeze. Root then explicitly created the 63-file BSHD freeze `0ca041312bdca34a1419ccc75403eb89de946f33b625969d20a99be27914ff57`: only the MOSS harness changed and one benchmark was added; all src/build/native files remained identical.

### What the diagnostic establishes

The two HND rows each record all 528 FP32-to-FP16 cast operands across 176 attention calls. At S1061, 336 operands have strides [3259392,128,3072,1] and 168 have [9778176,128,9216,1]. At S37 the corresponding counts are16 and8, with strides [113664,128,3072,1] and [340992,128,9216,1]. The profiler aggregation preserves the two-fresh/one-gapped layout groups but loses argument identity; assigning the first group to Q/K and the second to V is a source-based inference. The mixed-QKV fixture used in the bounded BSHD microbenchmark matches these observed groups.

Attention-inclusive GPU time is **193.119824 -> 141.863120 ms** (HND -> strided), a reduction of51.256704 ms. Thus slower strided attention is not the explanation for the clean whole-model regression. Direct INT8 GEMM inclusive time increases **638.881377 -> 698.793501 ms**, about59.912124 ms, consistently in both strided rows. The four GEMM shapes each have168 calls: (M,N,K)=(1061,3072,3072), (1061,3072,8192), (1061,9216,3072), (1061,16384,3072). The saved shape table contains counts, not per-shape timings, so this evidence cannot assign the60 ms increase to an individual GEMM.

The F.linear-inclusive category is essentially unchanged, 550.650948 ->549.596697 ms. Source inspection places the direct SiTU FFN-down projection outside F.linear, making it a plausible contributor to the different direct-GEMM total, but this is an inference, not measured shape attribution. Cache, allocator and working-set explanations remain hypotheses.

Total diagnostic means are1117.511963 ->1273.731079 ms and outside-attention means924.392139 ->1131.867960 ms. The second strided row includes a large unclassified event; its1426.750977 ms total is retained. Unclassified-exclusive means increase98.190426 ->249.042517 ms. Copy/contiguous categories overlap nested attention/projection events and must not be added again to inclusive totals. These instrumented numbers explain scope and candidate selection; they do not replace the clean ABBA timing.

### Exact BSHD output-storage result: not promoted

All five mixed-layout micro cases pass the pre-timing byte/finite check and all24 balanced blocks per shape favor BSHD storage after the actual transpose/reshape consumer. Median block times in ms are37:0.038785 ->0.034600;210:0.105676 ->0.096232;1061:0.845337 ->0.815404;3493:6.710888 ->6.698997;3666:7.376104 ->7.355474. Every one of the96 timed slots per shape is retained. Numerical checking occurs before timing per shape, not by hashing each timed slot.

The actual three-workflow full-model trial passes all same-process full latent and image shape/dtype/all-channel byte/max-absolute-zero gates, with176 BSHD-output hits,672 original P2 GEMMs,168 native SiTU calls and zero fallback per candidate. Every root runtime exits0 with source/native freeze and VRAM gates passed.

| Prespecified comparison | Control denoise mean, s | BSHD denoise mean, s | Candidate change |
|---|---:|---:|---:|
|512 P2 strided -> BSHD, indices4–7|1.0835889815|1.0459108890|3.4772% lower|
|512 HND -> BSHD, indices8–11|1.0135413725|1.0610833340|4.6907% higher|
|768 P2 strided -> BSHD, indices3–6|3.6649279885|3.6649586845|0.00084% higher|
|Anime P2 strided -> BSHD, indices3–6|3.9476994650|3.9505428215|0.07203% higher|

The first comparison includes a slow1.1203939700 s P2 row; it is kept and prevents treating3.48% as a robust isolated improvement. The separately balanced HND block remains decisively faster. BSHD does not close the short gap and has no long-workflow denoise gain in these samples. It is retained as an exact experiment, not promoted as the MOSS short-overhead fix. The API request timer is quantized by polling and has differences even when denoise is tied; its observed changes cannot override the targeted denoise result.

### Cross-process equality boundary

The original final512 P2 latent/image hashes differ from the original-freeze diagnostic512 P2 hashes, before any BSHD harness transition. The later BSHD process also differs before its candidate runs. Within each process, all matched exact arms reproduce the same full outputs. Request graphs, seed42 and model choices match after excluding output filename prefixes; PNG pixels genuinely differ across processes. Historical process-A/B fingerprint evidence is under separate CPU audit to locate earlier conditioning boundaries. These facts prohibit a cross-process P2-image identity claim and do not invalidate the directly checked same-process dispatch contract.

## Final bounded short-shape dispatch proposal

Root authorized one final exact dispatch trial, with no further GPU tuning afterward. `experiments/v4_moss_short/` contains the current c484 base, proposed7177 harness, patch5563572d, CPU review and complete argv plan. The new explicit modes route only H24/D128 with equal Q/K lengths37 or1061 to the existing P2 HND path; all other supported shapes use original P2 strided BHSD output. Every GEMM calls the original P2 separate-FMA API. Existing P2/v3, Sage2 and BSHD branches/guards remain unchanged.

The actual proposed AST passes140 original-mode routing comparisons,24 short-route boundary cases and14 full-tensor/coverage acceptance cases; CUDA/HIP was never initialized. These are checks of routing and guards, not GPU numerical or performance validation. Root must activate this harness under a new explicit manifest with all native/src/build hashes unchanged.

The predeclared512 process has four warmup rows, P2-versus-short ABBA indices4–7 and BAAB8–11, followed by HND-versus-short ABBA12–15. Standard768 and anime each have three warmups and one ABBA at3–6. Expected HND/strided call counts are176/0,8/168,0/176 respectively. All candidate samples require full P2 tensor bytes, zero max error,672 original P2 GEMM and168 native SiTU hits with zero fallback. The512 HND block also checks actual full latent/image metadata equality. `results/analyze_v4_moss_short.py` preserves every block, pooled512 values and all duplicates. Until those GPU results arrive, this remains an unvalidated dispatch proposal rather than a completed short-gap fix.
