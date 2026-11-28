# Final MOSS short-shape dispatch trial outcome

The three predeclared GPU jobs completed. The explicit short mode preserves P2 full latent/image bytes in all measured workflows and reduces the 512 denoise mean by **2.9760%** across the two predeclared P2 comparisons. The separately declared HND comparison is noisy and does **not** establish a stable HND tie or complete closure of the short-overhead gap. The 512 denoise-plus-VAE and API request means are slower when every observation is retained. This is evidence for a limited opt-in denoise dispatch choice, not a general kernel or request-latency improvement.

No further GPU tuning or rerun is proposed. All slow observations remain in the analysis.

## Evidence and provenance

- Complete machine-readable analysis: [v4_moss_short_analysis.json](v4_moss_short_analysis.json).
- CPU analyzer: `analyze_v4_moss_short.py`.
- Fixed protocol: `../experiments/v4_moss_short/trial_plan.json`.
- Executed plan: [v4_moss_short_plan.json](v4_moss_short_plan.json).
- New 63-file manifest: [frozen_manifest.json](v4_moss_short_freeze/frozen_manifest.json), SHA256 `f57c4b65d01a8893825ec4d1224b5528286249731c63f34395e385b24d507253`.
- Transition: [transition.json](v4_moss_short_freeze/transition.json).
- Only the MOSS harness changed from the preceding 63-file snapshot: `c484d555... -> 7177da7142d76cd19898590e36f5922bd0989c9b4f3fe62bf32f00e9bb1de355`. All src, native libraries and build.sh remain identical.
- Root ran all jobs serially. Each exited 0, passed both freeze checks and unchanged-library checks, and returned from 16.387695 MiB before the run to the same 16.387695 MiB afterward.

The complete result has 30 rows: 10 predeclared warmups and 20 timed rows. All 13 candidate rows, including warmups, pass the full latent/image shape, dtype, all-channel bytes and max-absolute-zero gate against their same-process P2 reference. All timed arms within each process have identical full tensor metadata, including HND in the 512 process. No cross-process output identity is asserted.

## What the mode does

Only explicit `hip_full_sage_v4_short(_situ)` routes existing P2 Sage attention to HND for H24/D128 with equal Q/K lengths 37 or 1061. Other shapes use original P2 strided attention and BHSD output. Every GEMM uses the original P2 `hip_int8_gemm_dequant(..., separate_fma=True)` entry. Existing P2/v3, Sage2 and BSHD modes remain unchanged.

All candidate rows satisfy:

| Workflow | HND attention | Strided attention | Total attention | Original P2 GEMMs | Native SiTU | Fallback / base_int8 |
|---|---:|---:|---:|---:|---:|---:|
| 512 square | 176 | 0 | 176 | 672 | 168 | 0 |
| 768x1152 | 8 | 168 | 176 | 672 | 168 | 0 |
| Anime 768x1152 | 0 | 176 | 176 | 672 | 168 | 0 |

Thus the anime numerical path is the same as P2 for every attention and GEMM call. A timing difference there cannot establish a benefit from short-shape routing.

## Prespecified denoise comparisons

| Comparison | Indices/order | A mean, s | B mean, s | B change |
|---|---|---:|---:|---:|
| 512 P2 -> short, block 1 | 4–7 / ABBA | 1.0450618125 | 1.0075075770 | 3.5935% lower |
| 512 P2 -> short, block 2 | 8–11 / BAAB | 1.0362983950 | 1.0119107550 | 2.3533% lower |
| 512 P2 -> short, pooled | 4–11 / both blocks | 1.0406801038 | 1.0097091660 | 2.9760% lower |
| 512 HND -> short | 12–15 / ABBA | 1.1641392070 | 1.5070954600 | 29.4601% higher |
| 768 P2 -> short | 3–6 / ABBA | 3.6641241000 | 3.6711648535 | 0.1922% higher |
| Anime P2 -> short | 3–6 / ABBA | 4.2822886710 | 3.9995336080 | 6.6029% lower, not an optimization claim |

Both 512 P2 blocks show a denoise benefit, and the pooled difference is 30.970938 ms. Their original samples are:

- P2: 1.0276626170, 1.0624610080, 1.0402875210, 1.0323092690 s.
- Short: 1.0124244080, 1.0025907460, 1.0182417320, 1.0055797780 s.

The separate HND block is retained exactly:

- Index 12, HND: 1.3029093440 s.
- Index 13, short: 2.0099991530 s.
- Index 14, short: 1.0041917670 s.
- Index 15, HND: 1.0253690700 s.

The two large observations must not be removed, replaced by earlier runs, or used as a reason to retest until a preferred outcome appears. This block does not demonstrate stable parity, even though the exact numerical contract passes.

Anime also has a wide observed range: P2 3.9564473060 and 4.6081300360 s; short 3.9537799510 and 4.0452872650 s. There are no HND-route hits in this workflow. The apparent 6.60% mean difference therefore serves as evidence of run variation, not as an acceleration attributable to the short-mode predicate.

## VAE and request scope

The MOSS VAE implementation is unchanged. In the pooled 512 P2 comparison, candidate index 11 has a 0.3080137010 s VAE observation; this remains included.

| Scope, pooled 512 | P2 mean, s | Short mean, s | B change |
|---|---:|---:|---:|
| Denoise | 1.0406801038 | 1.0097091660 | 2.9760% lower |
| VAE | 0.0629513815 | 0.1135446073 | 80.3687% higher |
| Denoise + VAE | 1.1036314852 | 1.1232537733 | 1.7780% higher |
| Warmed request | 1.2102781265 | 1.3086961613 | 8.1319% higher |

The request timer includes cached conditioning, API polling, output capture and saving. It is not fresh-process startup or complete UI latency. Polling also produces visible request differences in the long workflows while denoise is tied or slightly slower. The request mean cannot be substituted for kernel timing, and the 512 denoise gain cannot be promoted to a request-level gain.

The full analysis reports VAE, stage sum and request results for every block, including the unsuccessful timing comparisons.

## Memory and remaining scope

At 512, recorded denoise peak allocation falls from P2 strided 176.573730 MiB to short/HND 176.260254 MiB. Scratch falls from 18.665 MiB to 6.232 MiB. At 768, both arms use peak 498.434570 MiB and scratch 61.422 MiB; anime uses peak 525.160156 MiB and scratch 64.464 MiB in both arms.

The earlier full-model diagnostic demonstrated faster strided attention alongside slower direct-GEMM inclusive time. It did not establish which cache, allocator, or individual GEMM caused that interaction. The short-mode trial selects an already measured alternative without resolving that root cause. Its numerical acceptance is strong within the measured same-process workflows; its supported performance claim is the two-block 512 denoise result above. It does not establish a new GEMM/attention kernel speedup, a universal short-length rule, complete HND gap closure, or cross-process image reproducibility.
