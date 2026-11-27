# Arithmetic-preserving INT8 GEMM scheduling

The source and full raw observations for all candidates are retained here and in
`results/v3_gemm_schedule_bench.json` / `results/v3_gemm_schedule_swizzle.json`.
These are operator measurements; their speedups are not full-model E2E claims.

## Contract and hypothesis

The kernel accumulates signed INT8 dot products into INT32 and then applies the
existing floating epilogue. No dequantization expression, FMA policy, scale,
bias, residual or output cast changes. The C++ wrapper retains its K <= 131071
bound. The experiments alter only scheduling and the LDS storage permutation.

- `unroll2` / `unroll4`: unroll the inner four-byte K loop by two/four.
- `free_unroll2`: remove the explicit compiler scheduling barriers as well.
- `swizzle*`: replace four columns of LDS padding with an XOR row permutation.
  For BK64, `physical_row = row ^ ((kk >> 2) * 8)`; the inverse is the same XOR.
  The XOR mask is a multiple of eight, so each four-INT32 vector stays aligned
  and preserves its four adjacent values. Shared storage falls from 33,792 to
  32,768 bytes; the change is a bijective storage mapping, not altered math.

All seven candidates compiled 51 kernels with zero VGPR spills, SGPR spills,
scratch and warnings. The owner-run swizzle comparison passed 98 guard entries,
including K32/tails, Split-K, exact/FMA epilogues, bias/scalar scales, FP16/BF16,
and sixteen repeats. Every reported real-shape comparison was bitwise equal.

## Measured candidates

Source: `results/v3_gemm_schedule_swizzle.json`, three randomized-order rounds,
nine measured calls per variant per round. Times are median GPU event milliseconds.

| Shape (M, N, K) | Baseline | Unroll2 | Unroll4 | Free unroll2 | Swizzle | Swizzle + unroll2 | Swizzle + unroll4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen projection (2400, 4096, 4096) | 1.415 | **1.367** | 1.389 | 1.371 | 1.486 | 1.431 | 1.414 |
| Qwen up (4964, 24576, 4096) | 15.328 | 15.131 | 14.998 | 14.941 | 15.928 | 15.176 | **14.824** |
| Qwen down (4964, 4096, 12288) | 8.126 | 8.020 | 8.040 | 8.006 | 8.399 | 8.006 | **7.583** |
| MOSS up (1061, 16384, 3072) | 1.719 | 1.690 | 1.680 | 1.672 | 1.761 | 1.675 | **1.632** |
| MOSS down / Split-K (1061, 3072, 8192) | 0.924 | 0.900 | 0.898 | **0.897** | 0.951 | 0.917 | 0.903 |

Swizzling alone regresses every measured shape. A smaller shared allocation is
not sufficient evidence of a performance win. Removing the scheduler barriers
also fails to beat the best measured choice consistently.

## Initial selected dispatch

The initial selected source limited the new schedule to **FP32, no-residual**
requests at the four exact measured dimensions below. The later profile-led
extension is recorded separately below:

| Shape | Selected schedule | Measured operator speedup |
|---|---|---:|
| Qwen projection (2400, 4096, 4096) | unroll2, existing LDS padding | 1.0351x |
| Qwen up (4964, 24576, 4096) | XOR LDS + unroll4 | 1.0340x |
| Qwen down (4964, 4096, 12288) | XOR LDS + unroll4 | 1.0716x |
| MOSS up (1061, 16384, 3072) | XOR LDS + unroll4 | 1.0533x |

All unmeasured dimensions, K32, Split-K, FP16/BF16 and residual-fusion dispatch
retained their existing schedules. In particular, MOSS down at M=1061 remains
unchanged: its smaller microbenchmark gain did not justify a new specialization.
Both separate-FMA and ordinary FP32 epilogues preserve their respective
arithmetic helpers. Exactness is relative to the reference contraction policy:
Qwen's integration uses separate_fma=False, while MOSS uses True.

The selected source snapshot compiled **67 kernels with all resource/warning
gates zero**, in `adopted_dispatch_build.json`. This isolated build does not
overwrite production shared libraries and does not execute the GPU. Its artifact
is `libdiffusion_adopted_dispatch.so`.

The selected combined dispatch now passed its serial GPU comparison in
`results/v3_gemm_adopted_dispatch.json`: **48 guard entries**, including exact
epilogues with bias and scalar/per-column scales at the real dimensions. All
measured outputs were bitwise equal, with max_abs=0.0.

| Shape | Baseline (ms) | Combined selected dispatch (ms) | Speedup |
|---|---:|---:|---:|
| Qwen projection | 1.291075 | 1.290835 | 1.00019x |
| Qwen up | 15.356858 | 14.893088 | 1.03114x |
| Qwen down | 8.046971 | 7.732652 | 1.04065x |
| MOSS up | 1.727674 | 1.633354 | 1.05775x |
| MOSS down, unchanged Split-K | 0.925756 | 0.923117 | 1.00286x |

This integrated recheck supports modest gains for the three large MLP cases.
The initial isolated unroll2 benefit on Qwen projection did not reproduce as a
meaningful gain in this run. The unchanged MOSS down path is a timing control.
Timing calls use the default no-bias/no-residual FP32 epilogue; exact
separate_fma=True cases are checked separately.

Full-model exact SHA and E2E gates remain separate and are reported with their
model artifacts in the main report. These microbenchmarks do not establish the
model speedup.

## Profile-led actual-shape extension

The Qwen event profile in
`results/v3_qwen_profile/profile_2_hip_full_sage_v3.json` showed 224 calls
each to M=2400 MLP up/down, compared with 32 calls each at M=4964.
Its Direct HIP GEMM span was 5.272 s of the instrumented 10.335 s denoiser
span (51.0%); attention was 2.968 s (28.7%).
`results/v3_moss_profile/profile_2_hip_full_sage_v3.json` identified 168 calls
each to M=3493 up/down, with Direct HIP GEMM at 1.974 s of the instrumented
4.635 s denoiser span (42.6%). That evidence justified exactly four additional
shape probes using already-built baseline, unroll2 and swizzle_unroll4 libraries.

`results/v3_gemm_actual_shapes.json` passed **48 bitwise guard entries**,
including both epilogue policies and bias with scalar/per-column scales.
Timing used three randomized-order rounds with nine event measurements per
variant in each round. Qwen used separate_fma=False; MOSS used True.

| Shape (M,N,K) | Baseline (ms) | Unroll2 (ms) | Swizzle + unroll4 (ms) | Adopted schedule | Selected speedup |
|---|---:|---:|---:|---|---:|
| Qwen up (2400,24576,4096) | 7.685995 | 7.550595 | 7.621315 | unroll2 | 1.01793x |
| Qwen down (2400,4096,12288) | 3.908402 | 3.835632 | 3.749763 | swizzle + unroll4 | 1.04231x |
| MOSS up (3493,16384,3072) | 5.338169 | 5.262830 | 5.015020 | swizzle + unroll4 | 1.06444x |
| MOSS down (3493,3072,8192) | 2.915124 | 2.881065 | 2.798855 | swizzle + unroll4 | 1.04154x |

MOSS up measures 70.11 TOPS using `2*M*N*K / event_seconds`.
This operator rate does not establish a model E2E speedup. All variants were
bitwise equal to the frozen baseline, with max_abs=0.0.

The resulting production source adds only four exact shape conditions to the
existing FP32/no-residual specializations. Qwen M=2400 up uses the existing
unroll2 specialization; the other three use the existing XOR/unroll4
specialization. That extension initially selected eight shapes; the focused production check
below removes the unproven projection specialization, leaving seven. No epilogue,
quantization, kernel body, Split-K path or dtype/residual fallback changed in
this extension.

`results/v3_build/actual_shape_build.json` records the production snapshot:
67 diffusion kernels and 87 across all HIP sources, with zero VGPR/SGPR
spills, scratch and warnings, and zero C++ compile/link stderr bytes.
Its diffusion source SHA is
`ddd8a17d85f894e4d454a7f3ec14b5f93581c3ff0ccbeb914b9e642351455301`;
the diffusion binary SHA is
`8cacc328dd40f732a7afa3b0e1bf4fff47ce9685b70c3141f28a1e1c4607a8f5`.
The production microbenchmark command below checks actual files against a
selected build report, so a later rebuild cannot silently reuse this provenance.

## Final production recheck and projection rejection

`results/v3_gemm_final_production.json` passed 64 guard entries, but its
nine-sample batch timings did not reproduce every isolated candidate benefit.
Qwen projection's whole-run median regressed, and Qwen down M4964 / MOSS down
M3493 were near ties. All three still hit the intended FP32/no-residual
specialization with the correct SF setting; their tile counts exclude Split-K.
Round medians changed direction, as recorded in
`results/v3_gemm_production_recheck_analysis.json`.

Exactly those three shapes were measured once more using 24 balanced
ABBA/BAAB blocks in `results/v3_gemm_focused_recheck.json`. No samples
were removed, and all six pre/post bitwise checks passed.

| Shape | Whole-run baseline median (ms) | Production median (ms) | Paired block median speedup | Faster blocks / 24 | Decision |
|---|---:|---:|---:|---:|---|
| Qwen projection M2400 | 1.338421 | 1.332842 | 0.99842x | 11 | Revert unroll2 |
| Qwen down M4964 | 8.160446 | 7.827256 | 1.02230x | 22 | Retain XOR/unroll4 |
| MOSS down M3493 | 2.904508 | 2.797048 | 1.02012x | 20 | Retain XOR/unroll4 |

The ratio of whole-run medians differs from the paired-block statistic. The
latter reduces slow timing drift by comparing nearby balanced samples.
No clock/temperature telemetry was captured, so these results do not identify
the physical source of the observed fluctuations.

The production source now keeps **seven exact-shape specializations**:
Qwen up M2400 uses unroll2; Qwen down M2400, Qwen up/down M4964,
MOSS up M1061 and MOSS up/down M3493 use XOR LDS + unroll4.
Qwen projection M2400 uses the baseline schedule. Its earlier isolated 3.5%
improvement is retained as a rejected result, not a final performance claim.

The same release adds the separately validated MOSS SiTU prologue; it does
not change the GEMM arithmetic or epilogues. The pre-SiTU
`actual_shape_build.json` remains historical provenance. A fresh
`final_build.json` must match the current production source and binary
before the reproduction command below is run.

## Reproduction

Initial schedule generation is pinned to `89c6a55:src/rdna2_diffusion.hip`
and checks its SHA, so subsequent production edits cannot change the experiment.

CPU only:

```bash
python -B experiments/v3_gemm_schedule/generate_and_build.py
python -B experiments/v3_gemm_schedule/build_swizzle.py
python -B experiments/v3_gemm_schedule/build_adopted.py
```

Only the root GPU owner runs these, one at a time:

```bash
python -B experiments/v3_gemm_schedule/bench_schedule.py --include-swizzle --out results/v3_gemm_schedule_swizzle.json
python -B experiments/v3_gemm_schedule/bench_schedule.py --adopted-only --out results/reproduce_gemm_adopted_dispatch.json
python -B experiments/v3_gemm_schedule/bench_actual_shapes.py --out results/reproduce_gemm_actual_shapes.json
python -B experiments/v3_gemm_schedule/bench_focused_recheck.py --build-report results/v3_build/final_build.json --out results/reproduce_gemm_focused_recheck.json
python -B experiments/v3_gemm_schedule/bench_schedule.py --adopted-only --production --build-report results/v3_build/final_build.json --out results/reproduce_gemm_production.json
```

The adopted-only comparison also checks exact epilogues at every real measured
shape, including scalar/per-column scales and bias. Use a new output filename
when repeating a run to preserve the prior raw observations.

`--production` uses the actual `src/librdna2_diffusion.so` and requires source
and binary SHA to match `--build-report`. The report defaults to
`results/v3_build/final_build.json`; the explicitly named actual-shape report
preserves the extension's snapshot. Its own path and SHA are embedded in the
benchmark result. After another production rebuild, generate a fresh report
and pass that report rather than overwriting a historical measurement.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
