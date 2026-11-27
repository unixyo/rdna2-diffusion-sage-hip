# MOSS cross-process reproduction and final-image review

**Completed final diagnosis:** the first recorded cross-process difference is in positive/negative conditioning before sampling; generated noise and the actual solver initial latent are identical. The final section records all thirteen boundaries and the remaining limit on internal root-cause attribution.

## Observed baseline change

The first and selected-build runs use identical request graphs, including model names, the four-step LoRA, sampler seed 42, Euler/simple sampler, CFG 1, resolution and the complete positive/negative prompts. Recursive comparison of both `request_1_base.json` pairs found no differing field. Within every process, the final base repeats the first base with latent/image FP32 `sha256_eq=true`, max_abs=0. Both exact GEMM modes also pass this within-process contract.

The first base PNG in a new process nevertheless changes. This change already occurs in the base path: its counters show 176 original Attention calls and 672 original int8-linear calls, without Direct HIP hits.

| Resolution | First-process base RGB SHA prefix | Selected-build process base RGB SHA prefix | Cross-process RGB RMSE, normalized | RMSE in 0..255 |
| --- | --- | --- | ---: | ---: |
| 512×512 | 40533e3c0fb5cc02 | 5e85255c8ad5c1f5 | 0.140030702032 | 35.7078290182 |
| 768×1152 | 4a3632b3af789b96 | 923affc66ef5e79f | 0.089340628660 | 22.7818603082 |

These are decoded PNG RGB comparisons. They are not cross-process latent comparisons: those latent snapshots were not persisted by the earlier harness. The complete pixel hashes, errors, graph comparisons, runtime differences and final rows are in [v3_moss_crossprocess_diagnostic.json](v3_moss_crossprocess_diagnostic.json).

The measured within-process A/B results remain useful. Comparing the numerical RMSE values from different processes as if they share one reference is confounded, so the higher or lower final RMSE must not be attributed to the selected kernel alone.

## Bounded CPU investigation

The investigation read source and existing results only; it executed no GPU work and changed no upstream file.

- MOSS denoiser source `runtime/ComfyUI/comfy/ldm/moss_image/model.py` contains no random forward/init buffers of its own; its trainable layers use the loaded operations module.
- The used Qwen3.5 text-encoder path has no unseeded sampling call. Its explicit generator is in the separate autoregressive sampling path. The conditioning path performs the full prompt forward.
- The Qwen3.5 checkpoint header contains all 24 `A_log` and 24 `dt_bias` entries. The corresponding constructor allocates empty storage, but the saved entries are present. This is not evidence of an uninitialized loaded model. [Header evidence](v3_moss_text_encoder_buffer_header.json).
- Initial/final stderr logs show the same model storage, precision, loaded-weight and LoRA-patch counts; no missing/unexpected-weight diagnostic was found. Relevant originals are `v3_gpu_queue_01/04_moss_first_512.stderr.txt`, `05_moss_first_768x1152.stderr.txt`, and `v3_gpu_queue_05/01_moss_final_512.stderr.txt`, `02_moss_final_768x1152.stderr.txt`.
- LoRA stochastic rounding uses `comfy.utils.string_to_seed(key)`, a deterministic CRC32 computation, and a generator explicitly seeded from it. It does not use Python's randomized `hash()`.
- Backend-list logging order differs because the listing enumerates a set. Dispatch uses an explicit priority list; logging order alone does not establish a different backend.
- Both recorded mutable-runtime environments differ only in their output-owned cache paths.

The MIOpen performance databases provide a narrower clue. At 512, all 16 shapes have the same fastest recorded solver in the two runs. The text encoder's two 8192-group FP32 Conv1d shapes select the same Direct solver in all four runs. At 768×1152, one VAE 32-channel 1×1 shape changes fastest recorded solver from `ConvBinWinogradRxSf3x2` to `GemmFwd1x1_0_1`; this could contribute to image differences, but it does not establish the source of the overall baseline change. A performance database is not a trace of every executed kernel. [Cache/solver evidence](v3_moss_miopen_cache_diagnostic.json) retains names, compiler options, binary hashes and timings without embedding binary blobs.

**Status: cross-process baseline variation is measured; its complete root cause remains unknown.** No process seed was added or claimed as a fix without evidence.

## Final PNG visual inspection

All six selected-build PNGs were directly inspected, separately from the initial images:

| Resolution / mode | Observation |
| --- | --- |
| 512 base | OPEN / 7 DAYS is clearly readable. |
| 512 fullFlash | Both lines stay clearly readable; storefront reflections, display photos and the central frame differ. |
| 512 fullSage | Both lines stay readable; a white separator line appears and the spacing in 7 DAYS becomes tighter. This is a visible layout change. |
| 768×1152 base | OPEN / 7 DAYS is clearly readable, bracketed by horizontal lines. |
| 768×1152 fullFlash | Text and line structure stay readable; reflected vehicles, foliage, interior lights and photo placements differ. |
| 768×1152 fullSage | Text remains readable; reflected vehicles, lighting and interior/photo details differ. |

No gross corruption or new broad blur was observed in these images. This limited inspection supports text legibility for this prompt; it does not establish image identity or a general quality guarantee. In particular, the 512 Sage layout change and normalized image RMSE 0.184467494 are retained, not hidden behind the earlier lower RMSE.

Original PNGs are linked in the final-run tables of the E2E evidence report and preserved in `v3_moss_final_512/images` and `v3_moss_final_768x1152/images`.

## Earlier diagnostic plan

`bench/tensor_fingerprint.py` is a standalone, opt-in raw-byte CPU hash helper. It preserves dtype, shape, stride metadata, BF16/FP16 bits, signed zero and NaN payloads. It neither changes tensors nor seeds RNGs.

After the active GPU queue releases the harness, an opt-in diagnostic run can record:

1. Positive/negative conditioning and the initial latent object at the KSampler node boundary.
2. Prepared noise immediately after the original `comfy.sample.prepare_noise` call.
3. Sampler output before conversion to the harness's FP32 comparison storage.
4. VAE input and decoded image output.

Comparing these boundary hashes across fresh processes distinguishes changed conditioning/noise from sampler output or VAE-only differences. Device-to-host copies and CPU hashing synchronize work, so the complete fingerprint-enabled run must be marked diagnostic and excluded from speed claims. Normal E2E timing remains the uninstrumented path. No active harness was changed while queue 05 was running.

## Completed two-process boundary diagnostic

Two fresh 512×512 processes ran warm, base, base with the opt-in fingerprints. All six original runs succeeded. The fingerprinted requests explicitly set timing_not_for_speedup=true; CPU hashing and device synchronization are not part of the uninstrumented performance result. Sources: [process A runs](v3_moss_fingerprint_process_a/runs.json), [process B runs](v3_moss_fingerprint_process_b/runs.json), and [complete boundary comparison](v3_moss_fingerprint_comparison.json).

**The earliest recorded cross-process difference is already in the positive and negative conditioning tensors entering KSampler.** Positive features have shape [1,37,4096], negative features [1,10,4096], both FP32. Their attention-mask tensor bytes match. Noise seed, original latent input, generated noise, the actual solver’s initial x after noise scaling, and sigmas all match byte-for-byte. Solver output, VAE input and VAE output differ downstream.

| Recorded boundary | A base1/base2 | B base1/base2 | A base1/B base1 |
| --- | --- | --- | --- |
| ksampler.positive | equal | equal | different |
| ksampler.negative | equal | equal | different |
| ksampler.latent_image | equal | equal | equal |
| ksampler.settings | equal | equal | equal |
| prepare_noise.latent_input | equal | equal | equal |
| prepare_noise.seed | equal | equal | equal |
| prepare_noise.output | equal | equal | equal |
| sampler.initial_x_after_noise_scaling | equal | equal | equal |
| sampler.sigmas | equal | equal | equal |
| sampler.output_before_inverse_noise_scaling | equal | equal | different |
| ksampler.output | equal | equal | different |
| vae.input | equal | equal | different |
| vae.output | equal | equal | different |

All thirteen captured stage fingerprints match within each process, and both processes’ second base passes latent/image max_abs=0 and SHA equality=True. Across processes, decoded PNG RGB RMSE is **0.108303414520** in 0..1 units (mean absolute RGB difference **14.156786601/255**). Thus the earlier process-to-process difference is reproduced by this diagnostic without any custom HIP hits in the base path.

| Conditioning tensor | Process A SHA-256 | Process B SHA-256 |
| --- | --- | --- |
| ksampler.positive, /0/0 | 42196a8d7e4a684c3932e86ea2c227f7336507f16bba6d2e527bbaa3d90c090d | 389e679a8c6b7cbe464c63fbe8fb128292d981bc95f1c80001b8df11f32bc139 |
| ksampler.negative, /0/0 | 3b2017dff047c35e42cb62209919b122e35088d8abf77c18ff0b87e6542ca030 | 7bf8beec8b92420e2223cf98966ed4dc410482f9c05e351cb2f3fa580529d3c2 |

This localizes the first observed discrepancy to conditioning produced before denoising. It rules out a change introduced only by custom Direct HIP/SITU dispatch or only after the VAE as a sufficient explanation of these particular process differences. It does **not** identify an internal text-encoder operation, initialization value, or library as the root cause: only boundary hashes, not every intermediate activation or the conditioning tensor values themselves, were saved. The magnitude of the conditioning difference therefore cannot be calculated from these hashes.

**Bounded diagnosis complete.** No process-wide seeding patch, checkpoint change, or upstream modification was introduced. The final native E2E uses within-process reference images and exact/end-base controls, which remain valid. Final native PNG inspection and 36 performance rows are in [V3_FINAL_NATIVE_E2E.md](V3_FINAL_NATIVE_E2E.md); these two fingerprint runs add diagnostic evidence only.

