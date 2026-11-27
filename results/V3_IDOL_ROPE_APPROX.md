# Idol RoPE mode6: final separate approximate-Sage rejection

**Rejected at the internal complete-denoiser numerical gate.** The operator approximation passed; the synthetic complete-model latent/camera NRMSE exceeded the predeclared 1e-3 advance criterion. Full-model timing and the 50-step visual/PLY experiment were not run. This is not a measured 50-step visual failure. Production Flash/Sage defaults and exact GEMM remain unchanged.

Original GPU evidence: [result.json](v3_idol_rope6_approx_gate/result.json), SHA-256 009cd4ae7caf99cafcd3072d8b8f5c79dc34b665b8b0b4fdf7f15c6c6c44015a. Study contract and commands: [APPROX_SAGE_STUDY.md](../experiments/v3_idol_fusions/APPROX_SAGE_STUDY.md). The original nine-mode byte-exact rejection is preserved separately in [strict matrix result](v3_idol_rope_gate_matrix/result.json).

## Operator results

All eleven operator cases passed the separate approximate criterion NRMSE <=1e-4 and matching NaN/positive-infinity/negative-infinity classification. Sixteen repeated launches were byte-identical. All eight unsupported-input guards returned None as specified. Signed zero, subnormal values, cancellation, large half values and nonfinite inputs/phases were included. The deliberately oversized complex phase can overflow the finite FP16 extremes; classifications match the original operation rather than requiring mathematically impossible finite half outputs.

| Case | NRMSE | Max absolute error | Max FP16 ULP | Bitwise equal |
| --- | ---: | ---: | ---: | --- |
| packed_qkv_N1 | 0 | 0 | 0 | true |
| packed_qkv_N127 | 4.28058422673e-06 | 0.0009765625 | 1 | false |
| packed_qkv_N129 | 3.85475899154e-06 | 0.0009765625 | 1 | false |
| packed_qkv_N4101 | 5.95310453904e-06 | 0.001953125 | 1 | false |
| packed_qkv_N8192 | 5.33952683591e-06 | 0.001953125 | 1 | false |
| packed_qkv_N12294 | 5.37676916993e-06 | 0.001953125 | 1 | false |
| broadcast_B2 | 3.89110024843e-06 | 0.0009765625 | 1 | false |
| finite_extremes_zero_subnormal_cancellation | 0 | 0 | 0 | true |
| all_zero | 0 | 0 | 0 | true |
| nonfinite_input | 3.89110521511e-06 | 0.0009765625 | 1 | false |
| nonfinite_phase | 3.98141723677e-06 | 0.0009765625 | 1 | false |

Maximum measured operator NRMSE was 5.95310453904e-06, with at most one FP16 ULP on mismatched finite elements. This local error result did not guarantee small complete-model error.

## Isolated operator timing, not an E2E speedup

| Sequence length | Original median wall ms | Mode6 median wall ms | Operator speed ratio |
| ---: | ---: | ---: | ---: |
| 4101 | 0.105448300 | 0.039729799 | 2.654136× |
| 8192 | 0.177162800 | 0.067967600 | 2.606577× |
| 12294 | 0.402702301 | 0.112316299 | 3.585431× |

Three interleaved rounds with ten launches per path produced these operator medians. The timings include the isolated wrapper but exclude the complete denoiser. They do not override the failed numerical advance gate.

## Complete-denoiser numerical result

The actual checkpoint/configuration was loaded and used production dedicated Idol Sage-v3 Attention plus immutable condition reuse on both paths. The probe used fixed synthetic noise/conditioning at t=500. Outputs were finite and candidate repetition byte-identical; 108 fused-RoPE calls occurred across the two forwards, at N8192, N4101 and N12294.

| Output | Max absolute error | RMSE | Reference RMS | NRMSE | Internal limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| latent | 0.428215265274 | 0.026971757412 | 1.15054988861 | 0.023442492741 | 0.001 |
| camera | 0.0265920162201 | 0.0162493400276 | 1.1744042635 | 0.0138362406649 | 0.001 |

The complete-model discrepancy is much larger than the isolated operator discrepancy. This demonstrates amplification along this model execution; the saved data does not isolate the specific internal layer or rounding/quantization event responsible. The gate is not relaxed, and no second arithmetic mode or extra GPU attempt is scheduled.

## Disposition

- Original exact fusion contract: rejected by preserved nine-mode byte checks.
- Separate approximate Sage study: operator gate passed; complete-model numerical gate failed.
- Complete-model timing: skipped after the numerical failure.
- 50-step Sage visual/PLY test: not executed; no claim about its unknown outcome.
- Adoption: rejected, experimental files retained for reproducibility.

Source SHA-256: 796df269ab643bb11d186e4f109bdb9f2df18e343ca51ae2da1a761232ed1cdc. Library SHA-256: c1406df8a1a205b645298bc7320b2ee60ccde861dc9158ec8fb491b657ad6988. The unchanged nine-kernel build reports zero VGPR/SGPR spills, zero scratch and zero warnings. No production source was changed for this study.

