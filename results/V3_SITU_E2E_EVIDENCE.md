# MOSS SITU: isolated complete-model acceptance evidence

**Later native production confirmation is complete:** [V3_FINAL_NATIVE_E2E.md](V3_FINAL_NATIVE_E2E.md) records both native C++ SITU resolutions, all 26 rows, 168 native hits per candidate, live loaded-extension SHA, exact/base gates, and a separate final PNG inspection. The tables below remain the original isolated-library adoption evidence.

These are the isolated SITU-library E2E comparisons that justified production integration. They are **not the later native C++ mode-3 E2E runs**. Both cases retain the previous hip_full/Flash/Sage controls in the same process, exact GEMM controls, a beginning/end base bracket, and two observations of each SITU+Flash/Sage candidate. All 26 original rows, PNGs and request graphs remain under their source directories.

## Gate and measured scope

The isolated build compiled all 69 kernel instantiations with no VGPR/SGPR spill, scratch or warning. All 29 GPU guard rows passed, including existing mode0/1/2 byte parity, NaN/Inf, rejected inputs and repeatability. Maximum dequantized NRMSE was 0.0001200669 and minimum INT8 element agreement was 0.9999856353. Source: [v3_situ_prologue_micro.json](v3_situ_prologue_micro.json), [build_results.json](../experiments/v3_situ_prologue/build_results.json), and [experiment source explanation](../experiments/v3_situ_prologue/README.md). These micro gates do not make SITU an exact GEMM path.

Denoise means synchronized complete KSampler wall time, including conversion/dispatch, with image VAE time and request wall reported separately. The first warm row includes first-use initialization. Request wall is observed with 0.2-second polling; small request differences are coarse. The two candidate rows are observations, not confidence intervals.

## 512×512: original 13-row sequence

Source: [runs.json](v3_moss_situ_512/runs.json), SHA-256 `b051e2db80701ef2374b78ce6c7c71ad33fc713cc8e958887ee073ffb7f0bf6a`. Four steps, seed42, the saved OPEN 7 DAYS storefront prompt.

Selected isolated SITU library: `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/experiments/v3_situ_prologue/libdiffusion_situ.so`, SHA-256 `f81ffa89233f218b209ae7b06b5e4e5d6dcb282fa5648748d58ce8942092cc37`. Only its mode3 prologue is called; GEMM and Attention use the production libraries recorded separately in each row.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Latent RMSE to base | Image RMSE to base | Both tensor SHA equal |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_moss_situ_512/images/moss_ab_0_warm_00001_.png) | 6.497267591 | 5.688347612 | 19.871162748 | — | — | — |
| 1 | [base](v3_moss_situ_512/images/moss_ab_1_base_00001_.png) | 2.105643526 | 0.047598183 | 2.212730388 | — | — | — |
| 2 | [hip_gemm_nocache](v3_moss_situ_512/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 1.486328636 | 0.049139872 | 1.614062183 | 0 | 0 | true |
| 3 | [hip_gemm](v3_moss_situ_512/images/moss_ab_3_hip_gemm_00001_.png) | 1.501313290 | 0.048330019 | 1.613459327 | 0 | 0 | true |
| 4 | [hip_full](v3_moss_situ_512/images/moss_ab_4_hip_full_00001_.png) | 1.235934197 | 0.049007443 | 1.408359958 | 0.577620387077 | 0.145509392023 | false |
| 5 | [hip_full_situ](v3_moss_situ_512/images/moss_ab_5_hip_full_situ_00001_.png) | 1.076591945 | 0.048494516 | 1.208977668 | 0.58234244585 | 0.154734089971 | false |
| 6 | [hip_full_flash_v3](v3_moss_situ_512/images/moss_ab_6_hip_full_flash_v3_00001_.png) | 1.219232865 | 0.051472646 | 1.409606089 | 0.557545900345 | 0.131644397974 | false |
| 7 | [hip_full_flash_v3_situ](v3_moss_situ_512/images/moss_ab_7_hip_full_flash_v3_situ_00001_.png) | 1.059370306 | 0.047726793 | 1.409870757 | 0.589393436909 | 0.141552090645 | false |
| 8 | [hip_full_sage_v3](v3_moss_situ_512/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 1.217192610 | 0.046784249 | 1.410994419 | 0.618157923222 | 0.154375597835 | false |
| 9 | [hip_full_sage_v3_situ](v3_moss_situ_512/images/moss_ab_9_hip_full_sage_v3_situ_00001_.png) | 1.065693782 | 0.047111887 | 1.209032118 | 0.553228974342 | 0.131120473146 | false |
| 10 | [hip_full_sage_v3_situ](v3_moss_situ_512/images/moss_ab_10_hip_full_sage_v3_situ_00001_.png) | 1.060163701 | 0.048405598 | 1.208726061 | 0.553228974342 | 0.131120473146 | false |
| 11 | [hip_full_flash_v3_situ](v3_moss_situ_512/images/moss_ab_11_hip_full_flash_v3_situ_00001_.png) | 1.055796171 | 0.049253552 | 1.208633621 | 0.589393436909 | 0.141552090645 | false |
| 12 | [base](v3_moss_situ_512/images/moss_ab_12_base_00001_.png) | 2.124832620 | 0.060682461 | 2.414924298 | 0 | 0 | true |

Base denoise bracket **2.105643526 → 2.124832620 s**; final-base latent/image max_abs=0 and SHA equality=True. Both exact GEMM modes also retain max_abs=0 and both SHA=True.

Every SITU candidate records **168 SITU hits**, at `M1061,K8192`. The combined Flash/Sage rows record **176 Direct D128 hits and zero fallback**. Candidate repetitions have identical PNG pixel bytes and identical recorded latent/image error values. The baseline reference tensor is retained; individual old-control latents are not, so a direct candidate-versus-control latent RMSE cannot be recovered.

## 768×1152: original 13-row sequence

Source: [runs.json](v3_moss_situ_768x1152/runs.json), SHA-256 `6b14455d1a3d7b3e009635c52c40cf58ab6b3df76148f6d93c797401093b15f5`. Four steps, seed42, the saved OPEN 7 DAYS storefront prompt.

Selected isolated SITU library: `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/experiments/v3_situ_prologue/libdiffusion_situ.so`, SHA-256 `f81ffa89233f218b209ae7b06b5e4e5d6dcb282fa5648748d58ce8942092cc37`. Only its mode3 prologue is called; GEMM and Attention use the production libraries recorded separately in each row.

| Index | Mode / original PNG | Denoise s | VAE s | Request s | Latent RMSE to base | Image RMSE to base | Both tensor SHA equal |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | [warm](v3_moss_situ_768x1152/images/moss_ab_0_warm_00001_.png) | 13.781784202 | 13.440065070 | 33.911068185 | — | — | — |
| 1 | [base](v3_moss_situ_768x1152/images/moss_ab_1_base_00001_.png) | 10.345270471 | 0.169493161 | 10.870743424 | — | — | — |
| 2 | [hip_gemm_nocache](v3_moss_situ_768x1152/images/moss_ab_2_hip_gemm_nocache_00001_.png) | 7.856551655 | 0.162615550 | 8.239744505 | 0 | 0 | true |
| 3 | [hip_gemm](v3_moss_situ_768x1152/images/moss_ab_3_hip_gemm_00001_.png) | 7.678311067 | 0.165302601 | 8.215145999 | 0 | 0 | true |
| 4 | [hip_full](v3_moss_situ_768x1152/images/moss_ab_4_hip_full_00001_.png) | 5.643694208 | 0.168271749 | 6.033611180 | 0.580667972565 | 0.0984933003783 | false |
| 5 | [hip_full_situ](v3_moss_situ_768x1152/images/moss_ab_5_hip_full_situ_00001_.png) | 4.932335290 | 0.159414483 | 5.487127076 | 0.586394011974 | 0.101577833295 | false |
| 6 | [hip_full_flash_v3](v3_moss_situ_768x1152/images/moss_ab_6_hip_full_flash_v3_00001_.png) | 4.807992468 | 0.159132492 | 5.228415903 | 0.573509514332 | 0.0971713140607 | false |
| 7 | [hip_full_flash_v3_situ](v3_moss_situ_768x1152/images/moss_ab_7_hip_full_flash_v3_situ_00001_.png) | 4.024678903 | 0.160375653 | 4.613047309 | 0.576160728931 | 0.0961467549205 | false |
| 8 | [hip_full_sage_v3](v3_moss_situ_768x1152/images/moss_ab_8_hip_full_sage_v3_00001_.png) | 4.611798818 | 0.159277852 | 5.028918078 | 0.62402421236 | 0.116262935102 | false |
| 9 | [hip_full_sage_v3_situ](v3_moss_situ_768x1152/images/moss_ab_9_hip_full_sage_v3_situ_00001_.png) | 3.875082704 | 0.159015053 | 4.235774560 | 0.643048405647 | 0.117478378117 | false |
| 10 | [hip_full_sage_v3_situ](v3_moss_situ_768x1152/images/moss_ab_10_hip_full_sage_v3_situ_00001_.png) | 3.867643196 | 0.159318311 | 4.392336130 | 0.643048405647 | 0.117478378117 | false |
| 11 | [hip_full_flash_v3_situ](v3_moss_situ_768x1152/images/moss_ab_11_hip_full_flash_v3_situ_00001_.png) | 4.022772567 | 0.160648732 | 4.423262213 | 0.576160728931 | 0.0961467549205 | false |
| 12 | [base](v3_moss_situ_768x1152/images/moss_ab_12_base_00001_.png) | 9.822055742 | 0.160594292 | 10.355711442 | 0 | 0 | true |

Base denoise bracket **10.345270471 → 9.822055742 s**; final-base latent/image max_abs=0 and SHA equality=True. Both exact GEMM modes also retain max_abs=0 and both SHA=True.

Every SITU candidate records **168 SITU hits**, at `M3493,K8192`. The combined Flash/Sage rows record **176 Direct D128 hits and zero fallback**. Candidate repetitions have identical PNG pixel bytes and identical recorded latent/image error values. The baseline reference tensor is retained; individual old-control latents are not, so a direct candidate-versus-control latent RMSE cannot be recovered.

## Incremental SITU wall-time result

This compares SITU against the corresponding unchanged Attention/prologue control, not against another process's base image. Candidate means use the two rows where two were run; hip_full_situ has one row.

| Resolution | Candidate | Old control denoise s | Candidate mean denoise s | Reduction | Old request s | Candidate mean request s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512×512 | hip_full_situ | 1.235934197 | 1.076591945 | 12.892454% | 1.408359958 | 1.208977668 |
| 512×512 | hip_full_flash_v3_situ | 1.219232865 | 1.057583239 | 13.258306% | 1.409606089 | 1.309252189 |
| 512×512 | hip_full_sage_v3_situ | 1.217192610 | 1.062928741 | 12.673743% | 1.410994419 | 1.208879089 |
| 768×1152 | hip_full_situ | 5.643694208 | 4.932335290 | 12.604491% | 6.033611180 | 5.487127076 |
| 768×1152 | hip_full_flash_v3_situ | 4.807992468 | 4.023725735 | 16.311730% | 5.228415903 | 4.518154761 |
| 768×1152 | hip_full_sage_v3_situ | 4.611798818 | 3.871362950 | 16.055251% | 5.028918078 | 4.314055345 |

## Numerical differences and visual review

The table below distinguishes each mode's original FP32 tensor RMSE against base from a separately computed direct old-versus-new PNG pixel RMSE. The PNG comparison uses decoded RGB8 pixels normalized to 0..1, so it is not substituted for the original image-tensor RMSE. No direct paired latent metric is invented. Full computed pixel metrics and original row extraction: [v3_moss_situ_pairwise_png_metrics.json](v3_moss_situ_pairwise_png_metrics.json).

| Resolution | Candidate | Old / new latent RMSE to base | Old / new image RMSE to base | Direct old-new PNG RMSE (0..1) |
| --- | --- | ---: | ---: | ---: |
| 512×512 | hip_full_situ | 0.577620387 / 0.582342446 | 0.145509392 / 0.154734090 | 0.074233627786 |
| 512×512 | hip_full_flash_v3_situ | 0.557545900 / 0.589393437 | 0.131644398 / 0.141552091 | 0.090562966832 |
| 512×512 | hip_full_sage_v3_situ | 0.618157923 / 0.553228974 | 0.154375598 / 0.131120473 | 0.114442553381 |
| 768×1152 | hip_full_situ | 0.580667973 / 0.586394012 | 0.098493300 / 0.101577833 | 0.108111534981 |
| 768×1152 | hip_full_flash_v3_situ | 0.573509514 / 0.576160729 | 0.097171314 / 0.096146755 | 0.081200756483 |
| 768×1152 | hip_full_sage_v3_situ | 0.624024212 / 0.643048406 | 0.116262935 / 0.117478378 | 0.099303365631 |

At each resolution, the base, old Flash/Sage, and new SITU full/Flash/Sage PNGs were inspected directly. **OPEN / 7 DAYS remains clearly legible in all twelve reviewed images.** No broken glyphs, gross corruption, or broad new blur was observed. Reflection lights, cars, foliage and interior photo arrangements change. At 768×1152 the old and new Flash/Sage outputs retain an upper and lower white rule while the base has only the lower rule; this is a visible composition difference, not byte equality. At 512×512 these SITU candidates keep the unruled two-line sign.

The observed image quality supports this single prompt/seed acceptance; it is not evidence of universal perceptual equivalence. Numerical deviations remain in the raw files, including cases whose RMSE to base increases. Because MOSS cross-process base pixels changed in earlier runs, comparisons here deliberately use only controls from the same process; [the unresolved reproducibility investigation](V3_MOSS_REPRODUCIBILITY.md) remains applicable.

## Production handoff

After this isolated acceptance, the native harness uses `hip_convrot256_quant(act_mode=3)` for `*_situ` modes. An explicit `--situ-library` selects the isolated override. The old unsuffixed hip_full/Flash/Sage controls and exact GEMM modes retain their previous prologue. Native mode records a separate C++ hit counter and after-request live library/extension metadata; its final E2E confirmation must be cited separately from the isolated results above.

