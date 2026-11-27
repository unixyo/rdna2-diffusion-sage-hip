# Final native production E2E evidence

These are the final native C++ library runs from queue15, after the finite-scale bounds fixes, actual-shape GEMM selection, and SITU mode3 production integration. Earlier BM64 initial, queue05 selected, and isolated SITU results remain separately recorded in [V3_E2E_EVIDENCE.md](V3_E2E_EVIDENCE.md) and [V3_SITU_E2E_EVIDENCE.md](V3_SITU_E2E_EVIDENCE.md). No earlier result is relabelled as this build.

## Measurement scope

Denoise is synchronized wall time of the complete sampler, including dispatch, dtype/layout conversion, quantization and Attention. VAE and complete request wall are separate. The first warm request includes first-use work and is preserved below; steady requests follow in the same model process. Request completion is observed at 0.2-second polling intervals, so small differences in request wall are coarse. All rows here have profiling/fingerprinting disabled. Candidate repetitions are two observations, not confidence intervals. No timing variation is silently discarded.

The numeric error columns are the original FP32-comparison latent/image tensor RMSE to the beginning base. Both SHA means both tensor SHA equality fields, not PNG file equality: saved PNG metadata can differ while decoded pixels match. Raw JSON keeps max_abs and all individual values; the derived extract also verifies PNG artifacts and repeat pixels. Complete derived evidence: [v3_final_native_evidence_extract.json](v3_final_native_evidence_extract.json).

## Qwen 960×640

Original source: [runs.json](v3_qwen_native_final_960x640/runs.json), SHA-256 e329e2f9abe7dfc70017ff380f13d90e15377b8b488c29811fbb48f5e28fbe52. All 10 rows succeeded. Both exact GEMM modes and the final base have **latent/image max_abs=0, RMSE=0, and SHA equality=True**.

| Index | Mode / PNG | Denoise s | VAE s | Request s | Latent RMSE to base | Image RMSE to base | Both SHA |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_qwen_native_final_960x640/images/qwen_ab_0_warm_00001_.png) | 40.152347716 | 30.256260395 | 104.979056145 | — | — | — |
| 1 | [base](v3_qwen_native_final_960x640/images/qwen_ab_1_base_00001_.png) | 20.573029958 | 2.659488575 | 23.575234244 | — | — | — |
| 2 | [hip_gemm_nocache](v3_qwen_native_final_960x640/images/qwen_ab_2_hip_gemm_nocache_00001_.png) | 16.194992447 | 2.685691471 | 19.225689233 | 0.000000000000 | 0.000000000000 | true |
| 3 | [hip_gemm](v3_qwen_native_final_960x640/images/qwen_ab_3_hip_gemm_00001_.png) | 15.747449162 | 2.649969962 | 18.747988630 | 0.000000000000 | 0.000000000000 | true |
| 4 | [hip_full](v3_qwen_native_final_960x640/images/qwen_ab_4_hip_full_00001_.png) | 12.172242950 | 2.657956225 | 15.177978662 | 0.241288453341 | 0.025953928009 | false |
| 5 | [hip_full_flash_v3](v3_qwen_native_final_960x640/images/qwen_ab_5_hip_full_flash_v3_00001_.png) | 10.564466545 | 2.629316387 | 13.562579952 | 0.142897278070 | 0.015572679229 | false |
| 6 | [hip_full_sage_v3](v3_qwen_native_final_960x640/images/qwen_ab_6_hip_full_sage_v3_00001_.png) | 11.334374307 | 2.672315054 | 14.375278042 | 0.272379547358 | 0.028244109824 | false |
| 7 | [hip_full_sage_v3](v3_qwen_native_final_960x640/images/qwen_ab_7_hip_full_sage_v3_00001_.png) | 10.437412308 | 2.781369418 | 13.604039400 | 0.272379547358 | 0.028244109824 | false |
| 8 | [hip_full_flash_v3](v3_qwen_native_final_960x640/images/qwen_ab_8_hip_full_flash_v3_00001_.png) | 10.722562955 | 2.604944778 | 13.665024172 | 0.142897278070 | 0.015572679229 | false |
| 9 | [base](v3_qwen_native_final_960x640/images/qwen_ab_9_base_00001_.png) | 20.088907759 | 2.659509717 | 23.106591085 | 0.000000000000 | 0.000000000000 | true |

Base denoise bracket: **20.573029958 → 20.088907759 s**, with byte-identical latent/image output. Every repeated candidate has identical decoded PNG pixels in the two observations.

Flash denoise mean **10.643514750 s** (range 10.564466545–10.722562955); Sage mean **10.885893307 s** (range 10.437412308–11.334374307). Against this process’s old hip_full 12.172242950 s, the observed mean reductions are 12.559133% and 10.567893%. **Sage is not faster than Flash by the mean in this final run.** The earlier queue05 Sage advantage is a separate observation; its rows are preserved, not substituted for these more variable measurements.

Each candidate records 288 D128 Direct Attention hits and 64 fallback calls. Actual hit shapes are H32/D128, Sq2400/Sk2408 ×32 and Sq2400/Sk4964 ×256. This preserves the unsupported-path fallback cost in the measured complete sampler.

Root directly inspected the final idx5 Flash and idx6 Sage PNGs: linework, clothing, books and face structure remain recognizable, with no gross corruption or broad blur. Sage visibly changes the left face’s cheek highlight/expression. Flash has the smaller RMSE in this case. These observations do not establish quality equivalence for arbitrary prompts.

## MOSS 512×512

Original source: [runs.json](v3_moss_native_final_512/runs.json), SHA-256 01bb7444ef7836878a6045685cebe3e7c04b934d0a166e311214ac87d425f6c9. All 13 rows succeeded. Both exact GEMM modes and the final base have **latent/image max_abs=0, RMSE=0, and SHA equality=True**.

| Index | Mode / PNG | Denoise s | VAE s | Request s | Latent RMSE to base | Image RMSE to base | Both SHA |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_moss_native_final_512/images/moss_ab_0_warm_00001_.png) | 7.442471921 | 5.818247107 | 21.744571811 | — | — | — |
| 1 | [base](v3_moss_native_final_512/images/moss_ab_1_base_00001_.png) | 2.104405026 | 0.055978148 | 2.215032643 | — | — | — |
| 2 | [hip_gemm_nocache](v3_moss_native_final_512/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 1.485905706 | 0.051269481 | 1.614486441 | 0.000000000000 | 0.000000000000 | true |
| 3 | [hip_gemm](v3_moss_native_final_512/images/moss_ab_3_hip_gemm_00001_.png) | 1.496373835 | 0.063810646 | 1.617510820 | 0.000000000000 | 0.000000000000 | true |
| 4 | [hip_full](v3_moss_native_final_512/images/moss_ab_4_hip_full_00001_.png) | 1.271477905 | 0.050190928 | 1.412735324 | 0.603611648083 | 0.138393059373 | false |
| 5 | [hip_full_situ](v3_moss_native_final_512/images/moss_ab_5_hip_full_situ_00001_.png) | 1.108491205 | 0.056938963 | 1.415859163 | 0.544946849346 | 0.109497360885 | false |
| 6 | [hip_full_flash_v3](v3_moss_native_final_512/images/moss_ab_6_hip_full_flash_v3_00001_.png) | 1.258309755 | 0.058952769 | 1.647816954 | 0.646800577641 | 0.152946740389 | false |
| 7 | [hip_full_flash_v3_situ](v3_moss_native_final_512/images/moss_ab_7_hip_full_flash_v3_situ_00001_.png) | 1.071042410 | 0.047781354 | 1.213416271 | 0.622473239899 | 0.154236257076 | false |
| 8 | [hip_full_sage_v3](v3_moss_native_final_512/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 1.226244343 | 0.051539969 | 1.412782714 | 0.582028269768 | 0.116397917271 | false |
| 9 | [hip_full_sage_v3_situ](v3_moss_native_final_512/images/moss_ab_9_hip_full_sage_v3_situ_00001_.png) | 1.071468947 | 0.047907483 | 1.211399854 | 0.522672057152 | 0.109361954033 | false |
| 10 | [hip_full_sage_v3_situ](v3_moss_native_final_512/images/moss_ab_10_hip_full_sage_v3_situ_00001_.png) | 1.071547436 | 0.051626419 | 1.212532466 | 0.522672057152 | 0.109361954033 | false |
| 11 | [hip_full_flash_v3_situ](v3_moss_native_final_512/images/moss_ab_11_hip_full_flash_v3_situ_00001_.png) | 1.060004415 | 0.049645082 | 1.210817358 | 0.622473239899 | 0.154236257076 | false |
| 12 | [base](v3_moss_native_final_512/images/moss_ab_12_base_00001_.png) | 2.130220070 | 0.049959010 | 2.415339920 | 0.000000000000 | 0.000000000000 | true |

Base denoise bracket: **2.104405026 → 2.130220070 s**, with byte-identical latent/image output. Every repeated candidate has identical decoded PNG pixels in the two observations.

All native SITU candidate rows record **168 successful C++ mode3 calls**, backend cpp, cpp_extension_loaded=true, and metadata_snapshot_phase=after_request_completed. The combined Flash/Sage candidates also record **176 Direct D128 Attention hits, zero fallback**. The small text context is Sq37/Sk37 ×8; the main sequence is Sq1061/Sk1061 ×168, H24/D128.

| Candidate | Old corresponding denoise s | Native candidate mean s | Incremental reduction | Direct old/new PNG RMSE (0..1) |
| --- | ---: | ---: | ---: | ---: |
| hip_full_situ | 1.271477905 | 1.108491205 | 12.818681% | 0.125385641583 |
| hip_full_flash_v3_situ | 1.258309755 | 1.065523413 | 15.321056% | 0.084551725300 |
| hip_full_sage_v3_situ | 1.226244343 | 1.071508192 | 12.618705% | 0.103173052079 |

Direct paired PNG errors use decoded RGB8 values divided by 255. They are not the same measurement as the original image-tensor errors above. A paired candidate-versus-old-control latent RMSE is unavailable because only the base latent was retained; no paired latent value is inferred from the two errors to base.

The base, old Flash/Sage, and new SITU full/Flash/Sage PNGs were directly inspected. **OPEN / 7 DAYS remains clearly legible in all six images.** No broken glyphs, gross corruption, or broad new blur was observed. Old and new Flash both have a white separator between OPEN and 7 DAYS that the base lacks. Old and new Sage and SITU-only full retain the unruled two-line sign. Vehicles, reflections and the arrangement of interior photos differ. This is a visible content change, not an exact visual reproduction.

## MOSS 768×1152

Original source: [runs.json](v3_moss_native_final_768x1152/runs.json), SHA-256 353dce06e52be12a3223f0bc9d76bbeaf7d8eaa6027a03df3e8431d63d466e4e. All 13 rows succeeded. Both exact GEMM modes and the final base have **latent/image max_abs=0, RMSE=0, and SHA equality=True**.

| Index | Mode / PNG | Denoise s | VAE s | Request s | Latent RMSE to base | Image RMSE to base | Both SHA |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_moss_native_final_768x1152/images/moss_ab_0_warm_00001_.png) | 14.349410078 | 13.614098423 | 35.187399060 | — | — | — |
| 1 | [base](v3_moss_native_final_768x1152/images/moss_ab_1_base_00001_.png) | 9.998579523 | 0.161792059 | 10.661630250 | — | — | — |
| 2 | [hip_gemm_nocache](v3_moss_native_final_768x1152/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 7.686740309 | 0.163327239 | 8.042836354 | 0.000000000000 | 0.000000000000 | true |
| 3 | [hip_gemm](v3_moss_native_final_768x1152/images/moss_ab_3_hip_gemm_00001_.png) | 7.718360114 | 0.174231394 | 8.296318299 | 0.000000000000 | 0.000000000000 | true |
| 4 | [hip_full](v3_moss_native_final_768x1152/images/moss_ab_4_hip_full_00001_.png) | 5.658926242 | 0.160909715 | 6.036406581 | 0.576481163502 | 0.102449640632 | false |
| 5 | [hip_full_situ](v3_moss_native_final_768x1152/images/moss_ab_5_hip_full_situ_00001_.png) | 4.947909741 | 0.163456498 | 5.560411073 | 0.576461851597 | 0.098690338433 | false |
| 6 | [hip_full_flash_v3](v3_moss_native_final_768x1152/images/moss_ab_6_hip_full_flash_v3_00001_.png) | 4.814976075 | 0.164264412 | 5.234552110 | 0.573466777802 | 0.099462345243 | false |
| 7 | [hip_full_flash_v3_situ](v3_moss_native_final_768x1152/images/moss_ab_7_hip_full_flash_v3_situ_00001_.png) | 4.047230802 | 0.172509136 | 4.655860399 | 0.525349795818 | 0.086587592959 | false |
| 8 | [hip_full_sage_v3](v3_moss_native_final_768x1152/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 4.612019128 | 0.162440844 | 5.028166045 | 0.633671939373 | 0.109354227781 | false |
| 9 | [hip_full_sage_v3_situ](v3_moss_native_final_768x1152/images/moss_ab_9_hip_full_sage_v3_situ_00001_.png) | 3.835815050 | 0.162187566 | 4.224345776 | 0.566847443581 | 0.103315807879 | false |
| 10 | [hip_full_sage_v3_situ](v3_moss_native_final_768x1152/images/moss_ab_10_hip_full_sage_v3_situ_00001_.png) | 3.831598529 | 0.167677009 | 4.408901640 | 0.566847443581 | 0.103315807879 | false |
| 11 | [hip_full_flash_v3_situ](v3_moss_native_final_768x1152/images/moss_ab_11_hip_full_flash_v3_situ_00001_.png) | 4.024890854 | 0.176678527 | 4.425772415 | 0.525349795818 | 0.086587592959 | false |
| 12 | [base](v3_moss_native_final_768x1152/images/moss_ab_12_base_00001_.png) | 13.820665527 | 0.172157279 | 14.439905962 | 0.000000000000 | 0.000000000000 | true |

Base denoise bracket: **9.998579523 → 13.820665527 s**, with byte-identical latent/image output. Every repeated candidate has identical decoded PNG pixels in the two observations.

All native SITU candidate rows record **168 successful C++ mode3 calls**, backend cpp, cpp_extension_loaded=true, and metadata_snapshot_phase=after_request_completed. The combined Flash/Sage candidates also record **176 Direct D128 Attention hits, zero fallback**. The small text context is Sq37/Sk37 ×8; the main sequence is Sq3493/Sk3493 ×168, H24/D128.

| Candidate | Old corresponding denoise s | Native candidate mean s | Incremental reduction | Direct old/new PNG RMSE (0..1) |
| --- | ---: | ---: | ---: | ---: |
| hip_full_situ | 5.658926242 | 4.947909741 | 12.564513% | 0.095482140594 |
| hip_full_flash_v3_situ | 4.814976075 | 4.036060828 | 16.176929% | 0.109712638737 |
| hip_full_sage_v3_situ | 4.612019128 | 3.833706790 | 16.875740% | 0.094654525635 |

Direct paired PNG errors use decoded RGB8 values divided by 255. They are not the same measurement as the original image-tensor errors above. A paired candidate-versus-old-control latent RMSE is unavailable because only the base latent was retained; no paired latent value is inferred from the two errors to base.

The base, old Flash/Sage, and new SITU full/Flash/Sage PNGs were directly inspected. **OPEN / 7 DAYS remains clearly legible in all six images**, with the upper and lower white rules retained. No broken glyphs, gross corruption, or broad new blur was observed. Car shape/position, reflected ceiling lights, foliage and interior photo layout change, especially the left-side vehicle in Sage.

**Timing caveat:** the end base rose from 9.998579523 to 13.820665527 s, while native Flash and Sage candidate repetitions remained within 0.02234 and 0.00422 s. The cause of the base-time change is not established by these records. Report both base observations; do not turn one into a stable global throughput claim. Incremental SITU comparisons above use the corresponding same-process old control, which is still a single observation.

## Native library provenance

All three cases select the same production build. The rows contain full source/ABI/compile/link manifests; the values below identify the actual libraries used. Candidate rows record the C++ extension loaded after their completed requests.

| Library | SHA-256 |
| --- | --- |
| diffusion | 2cd7b0211ce8db0a46f725e0d35bd99425bfe76df97bd33ca565299659220ef2 |
| attention_v3 | 7329623860719b8347adae2310736c1f479109ecbbad9e91d2935c9fbbd2a3ba |
| idol_attention_v3 | bb2dffe7f9c7bf4892c01fa1319f504c098e7a06649ef64ec1baf5eef06189d2 |
| cpp_extension | 3403e9a9e22545e66e4e0946a3e50229afbc4b7fcb95b1787e91ed0bc5003791 |

The native SITU path is hip_convrot256_quant(..., act_mode=3), rather than the isolated-library ctypes adapter. Exact hip_gemm / hip_gemm_nocache keep the original quantization contract. The full/Flash/Sage controls without the _situ suffix retain their original prologue, so the incremental SITU comparison remains observable.

## Qwen 1152×768 two-reference controlled accuracy

Source: [runs.json](v3_qwen_2ref_controlled_accuracy/runs.json), SHA-256 f42485d1b2c62cd92297cf0542154930cee0ebcbd954f0379f15771eef6239c8. The original uncapped large-case comparison failed its repeated-base check; those raw results remain under [v3_qwen_final_1152x768_2ref_text](v3_qwen_final_1152x768_2ref_text/runs.json). This new eight-row run holds the original split-Attention memory decision at an explicit 2560 MiB cap. It is a **controlled accuracy experiment, with timing_not_for_speedup=true**; the timing values below are preserved for transparency and are not substituted into unrestricted performance claims.

The helper still calls original get_free_memory once and limits only the free-memory value seen within original attention_split calls. The effective free budget was 2,684,354,560 bytes on every recorded call, while original free memory varied. No OOM cache clearing, OOM step increase, or nonreturned call occurred. Every recorded unmasked call followed these actual shapes and partitions:

| Actual H32/D128 shape | Calls per base/exact row | Steps | Query slice |
| --- | ---: | ---: | ---: |
| Sq3456 / Sk3464 | 32 | 2 | 1728 |
| Sq3420 / Sk6890 | 32 | 4 | 855 |
| Sq3456 / Sk10539 | 256 | 8 | 432 |

The three masked groups each use one partition: Sq8/Sk8, Sq6/Sk3470 and Sq193/Sk7083, 32 calls each. Approximate full/Flash/Sage rows preserve these 96 original masked calls; the D128 Direct candidates handle the 320 unmasked calls. This case is not assumed to be square S=7168. Original free budgets, hypothetical uncapped steps, source SHA and all eight trace summaries are preserved in [v3_qwen_controlled_accuracy_extract.json](v3_qwen_controlled_accuracy_extract.json) and each split_trace JSON.

| Index | Mode / PNG | Diagnostic denoise s | Diagnostic request s | Latent RMSE to fixed base | Image RMSE to fixed base | Both SHA |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_0_warm_00001_.png) | 77.956605803 | 205.648886190 | — | — | — |
| 1 | [base](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_1_base_00001_.png) | 50.958806859 | 55.419616295 | — | — | — |
| 2 | [hip_gemm_nocache](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_2_hip_gemm_nocache_00001_.png) | 45.555309429 | 49.984004464 | 0.000000000000 | 0.000000000000 | true |
| 3 | [hip_gemm](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_3_hip_gemm_00001_.png) | 42.485688033 | 46.934355502 | 0.000000000000 | 0.000000000000 | true |
| 4 | [hip_full](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_4_hip_full_00001_.png) | 35.217583035 | 39.701933281 | 0.529652237892 | 0.069730095565 | false |
| 5 | [hip_full_flash_v3](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_5_hip_full_flash_v3_00001_.png) | 25.048000846 | 29.467817191 | 0.496803849936 | 0.042045649141 | false |
| 6 | [hip_full_sage_v3](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_6_hip_full_sage_v3_00001_.png) | 23.482629481 | 27.876596232 | 0.747676491737 | 0.092178441584 | false |
| 7 | [base](v3_qwen_2ref_controlled_accuracy/images/qwen_ab_7_base_00001_.png) | 48.237844740 | 52.645364569 | 0.000000000000 | 0.000000000000 | true |

Both exact GEMM modes and the end base retain latent/image max_abs=0, RMSE=0, and SHA equality=True. Beginning/end base decoded PNG pixels also match exactly. The controlled experiment therefore supplies a stable numerical reference for the approximate candidates.

**Text readability passes on the three inspected PNGs:** root directly inspected idx1 base, idx5 Flash and idx6 Sage, and NIGHT LIBRARY / OPEN 21:00 is correctly legible in all three. **Overall artifact-free image quality is not established.** Base and Flash visibly contain doubled/overlapping left-side faces and ghost contours. Sage changes the left-side face/pose/composition and has a different overlap pattern. These artifacts already occur in the base, yet that does not make the candidate images clean. This large-case quality limitation is reported separately from the primary 960×640 result; no replacement prompt or selected prettier seed is used.

## Remaining separate evidence

The controlled Qwen two-reference accuracy result is recorded above. Both MOSS fingerprint processes are now complete: their first cross-process difference is the positive/negative conditioning tensor before sampling, while noise and actual initial solver x match. All thirteen boundaries repeat exactly within each process. The complete analysis is in [V3_MOSS_REPRODUCIBILITY.md](V3_MOSS_REPRODUCIBILITY.md) and [v3_moss_fingerprint_comparison.json](v3_moss_fingerprint_comparison.json). Their timing is diagnostic and cannot be used for a speedup claim.

Cross-process MOSS base outputs have changed in earlier runs despite equal saved workflows and seed. Within-process exact/base brackets pass in the final cases here. See [V3_MOSS_REPRODUCIBILITY.md](V3_MOSS_REPRODUCIBILITY.md) for the bounded investigation; a different process’s image is not used as the numerical reference for these rows.

