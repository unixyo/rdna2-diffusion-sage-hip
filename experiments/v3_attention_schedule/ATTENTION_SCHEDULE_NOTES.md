# Attention schedule experiments (2026-11-27)

Experiments remain isolated until the root selects a validated candidate. D128 BM128 plus the causal NaN correction has now been integrated into the general production source; Idol candidates still await complete E2E gates. The root agent owns the one-at-a-time GPU queue. CPU compilation used /usr/bin/hipcc (clang 22.1.8) except the explicitly named AMD23 controls.

## Measurement contract

The randomized benchmark warms each shape for one second, then measures nine GPU-event samples per candidate/mode in each of three independently shuffled rounds. The JSON preserves every order, sample, round median, library hash, FP32 error, and direct output comparison. These are contiguous FP16 HND kernel timings including Sage mean/quantization, without application packing, output conversion, model offload, VAE, or rendering. They must not be reported as E2E gains.

The inputs have standard deviation 1.0. On these harder random inputs, Sage NRMSE is approximately 0.012–0.013; the earlier first micro used standard deviation 0.2 and its approximately 0.0006 Sage NRMSE is not directly comparable. All Flash candidates tested here have FP32 NRMSE below 0.0003.

Full measurements:
- results/v3_attention_interleaved_d64.json
- results/v3_attention_interleaved_d128.json
- Earlier sequential results remain in results/v3_attention_schedule_d64.json and results/v3_attention_schedule_d128.json. Their first-candidate clock/order bias motivated the interleaved test.

## D128 selection

BM128 reuses each loaded K/V tile across twice as many query rows, reducing repeated K/V global reads and LDS writes. This wins despite higher register use and, for Flash, a larger shared-memory allocation. In every measured target, both Flash and Sage outputs are bitwise identical to production BM64. The clang22 BM128 candidate is faster than the AMD23 build.

| Shape | Flash BM64 ms | Flash BM128 ms | Sage BM64 ms | Sage BM128 ms |
|---|---:|---:|---:|---:|
| qwen_actual_main | 11.637 | 9.907 | 9.734 | 8.365 |
| qwen_actual_small | 5.680 | 4.820 | 4.895 | 4.272 |
| moss_512 | 0.924 | 0.831 | 0.899 | 0.834 |
| moss_768x1152 | 8.796 | 7.475 | 7.359 | 6.279 |
| qwen_handoff_2656 | 6.874 | 5.701 | 5.906 | 5.036 |
| qwen_2ref | 49.053 | 40.442 | 38.218 | 31.702 |

Actual Qwen attention uses H32 Sq2400/Sk4964 and Sq2400/Sk2408 in the measured workflow. The handoff's square 2656 case remains a useful synthetic test, but cannot substitute for those actual shapes. MOSS tests include H24 square 1061 and 3493.

The P-LDS alternative (v3_flash_plds) lowers D128 Flash time by approximately 8–9% while preserving bitwise outputs. It nevertheless loses to BM128 on every measured target and is not recommended for production. This candidate uses 41,472 bytes LDS (32 KiB Q/KV plus 8,704 bytes P) and 135 VGPRs for noncausal D128 Flash; its additional synchronization/LDS tradeoff was measured rather than assumed.

BM128 has been measured down to the MOSS1061 case. Very short/tiny-head shapes still need general guard coverage; they are not grounds to invent an unmeasured dispatch threshold.

## D64 selection

The original v2 P-LDS schedule remains faster than generic v3 on D64. Doubling the QK/PV tile to BN128 amortizes online-softmax and barrier overhead, but doubles score registers and changes online-softmax blocking. Its Flash version wins modestly; its Sage version loses.

| Square shape | Flash v2 ms | Flash unroll2 ms | Flash BN128 ms | Sage v2 ms | Sage unroll2 ms | Sage BN128 ms |
|---|---:|---:|---:|---:|---:|---:|
| idol_self | 3.401 | 3.322 | 3.221 | 2.691 | 2.636 | 2.699 |
| idol_joint | 29.956 | 29.551 | 29.003 | 23.855 | 23.496 | 24.148 |
| idol_latent | 13.330 | 13.175 | 12.696 | 10.572 | 10.405 | 10.596 |
| idol_condition | 3.639 | 3.575 | 3.529 | 2.890 | 2.838 | 2.950 |

The main Idol joint token count is 12294; latent-only is 8192 and condition-only is 4101. The benchmark now includes all three through --long-idol, as well as the earlier 4096 self/cross controls.

- d64_v2_unroll2 is bitwise identical to v2 in all tested shapes and consistently approximately 1–2% faster. This is the Sage candidate for an E2E check.
- d64_v2_bn128 Flash improves approximately 3–5% with FP32 NRMSE approximately 0.000289. It is not bitwise equal because online softmax now groups 128 keys. It requires the complete 50-step, eight-view visual gate before adoption.
- d64_v2_sage_bn128 keeps per64 INT8 scales: a lane owns eight consecutive keys, so tx<8 uses Kscale[2*tile] and tx>=8 uses Kscale[2*tile+1]. Last-block scale indices are clamped and keys beyond NK are masked. The implementation is numerically valid in the tested cases but slower than v2; preserve it as a rejected experiment.
- d64_v2_lds32 and d64_v2_lds32_u2 removed padding with an XOR layout to cross the 32-KiB occupancy boundary. They regressed in the first micro (approximately 4.2–4.3 ms versus approximately 3.4 ms) and were not advanced.
- AMD23 original-v2 controls preserve bitwise output but are slower than clang22, including the actual 12294 joint shape. They do not explain a visual difference at the attention-kernel level on these tested inputs.

## Build evidence

build_results.json records the initial five candidates; extra_build_results.json records Flash BN128 and compiler controls; next_build_results.json records Sage BN128 and D128 Flash P-LDS. All admitted candidates compiled with zero VGPR spills, zero SGPR spills, zero scratch, and zero warnings. Raw compiler remarks remain beside each source. Sage BN128 uses 171 VGPRs / 42,752 LDS bytes. Shared K/V storage aliases their non-overlapping lifetimes.

The CPU build scripts set HIP_VISIBLE_DEVICES=-1, use nice priority 10, and restrict affinity to cores 12–15 where available. No GPU was run by the kernel subagent.

## Causal nonfinite-key correction (isolated GPU gate passed)

The original v3 K-mean reduction lets a future NaN poison the mean for an entire channel. A NaN K-block scale also poisons finite keys in the same 64-token quant block. Both violate top-left causal masking for query rows preceding the nonfinite key.

v3_nan_guard.hip and v3_bm128_nan_guard.hip correct this by:
1. Disabling centering for a channel whose mean reduction is nonfinite (use zero center).
2. Encoding invalid Q and K blocks with a negative finite quantization scale.
3. Scanning the original four K rows only when Ks is negative, tagging only their nonfinite scores as NaN, then applying the normal causal mask.

The ordinary finite path keeps the existing dot products and arithmetic. Both BM64 and BM128 compile with all zero resource gates; D128 Sage uses 130 VGPRs for BM64 and 210/217 for noncausal/causal BM128. The isolated GPU suite passed for both tile sizes and dimensions. results/v3_attention_nan_candidates.json records the old production Sage failure, corrected Flash prefix NRMSE 0.000232–0.000237, corrected Sage prefix NRMSE 0.009899–0.010081, correct NaN visibility, and normal-input bitwise equality. The correction and BM128 are integrated in src/rdna2_attention_v3.hip; the raw NQ overflow bound is now INT_MAX-127.

The root-only test is test_nan_candidates.py. It compares D64/D128, Q129/K67, two heads, and a NaN at K[0,0,60,7]. Rows 0:60 must be finite and satisfy Flash NRMSE<=0.001 / Sage<=0.02; rows 60: must be NaN; the unaffected head must be finite. It also records deterministic NaN-aware repetition and bitwise equality to production on ordinary finite inputs. Production is an explicit control, so its expected old Sage failure does not fail the candidate suite.

## E2E decision discipline

The kernel timing evidence supports BM128 D128, D64 Flash BN128 conditional on its visual gate, and D64 Sage unroll2 conditional on an honest E2E win. Only the root's completed model runs can establish adoption. A 1–4% attention-only improvement cannot honestly be described as a large full-denoiser acceleration by itself.

## Selected production sources before the later scale correction

src/rdna2_idol_attention_v3.hip is a separate noncausal D64 path with distinct rdna2_idol_* symbols. It combines Flash BN128 with Sage unroll2 without changing legacy v2 symbols or the general causal D64/D128 API. Its quantizer now propagates nonfinite inputs: a NaN K block poisons the noncausal head, while a negative Q scale triggers a rare scan that marks only invalid Q rows.

src/rdna2_idol_cpp.inc supplies a guarded C++ API sharing the existing per-stream scratch registry. It accepts contiguous FP16 HND D64, rejects unsupported layouts/dtypes/shapes, and uses the current HIP stream. The later range correction below additionally bounds finite scale by 2^85. Flash needs no scratch; Sage allocates Qq/Kq and per64 scales. The shim agent owns binding, loader, and build metadata integration.

selected_build_results.json records the pre-scale-correction selected general and Idol libraries: all 14/3 compiled kernels pass zero-spill, zero-scratch, zero-warning gates. General source SHA is 4be60340e738ca40ddded8dc79d5ba752b0f0f7c516eade503d57ca768871307. Idol source SHA is 7ae284863be55578dac22957f90b5714adb4e8c55264ce5bb9cea47f31bf95b5. The new NaN-aware Idol Sage uses 115 VGPRs / 30208 LDS bytes; Flash BN128 uses 178 VGPRs / 51200 LDS bytes.

baseline_snapshot/ and baseline_snapshot_manifest.json preserve the legacy v2 source/binary and preselection BM64 general binary. production_v3_bm64_source_snapshot.hip.txt preserves the matching old general source. Neither the original v2 library nor the experimental libraries used by the running full-50-step queue were overwritten.

test_selected_idol.py passed the root's selected-kernel GPU gate, including --cpp. It checks FP32 error, equality to the selected experimental implementation, seven non-square/boundary shapes, 16 repetitions, zero/negative scale, Q/K/V NaN behavior, aligned-pointer and integer-overflow guards. The --cpp option verifies C++ guards and raw equality. Fresh-checkout production guards are separately provided by bench/test_idol_attention_v3.py.

## Additional BM256 experiment (root requested; rejected by GPU timing)

Four 64-query halves can reuse one P tile instead of making P four times larger. Keeping BN64 preserves the original online-softmax key order while halving K/V traffic again relative to BM128. The extra live state is approximately 64 score accumulators + 64 output accumulators + 32 softmax scalars per thread.

| Isolated candidate | Query/key tile | VGPRs | LDS bytes | Build gate |
|---|---|---:|---:|---|
| d64_v2_bm256 (Flash) | 256 / 64 | 212 | 50688 | Zero spill/scratch/warnings |
| d64_v2_sage_bm256 (Sage) | 256 / 64 | 205 | 34048 | Zero spill/scratch/warnings |

The Flash LDS allocation is close to the current BN128 candidate, so both have one workgroup per LDS capacity. Sage drops from the baseline's two workgroups to one; K/V reuse must compensate for that latency-hiding loss, so a speedup cannot be assumed. Sage keeps four independent per64 Q scales and one per64 K scale per tile.

The manifests are bm256_build_results.json and bm256_sage_build_results.json. The root can add both with --extra-build to bench_interleaved.py. Source and libraries remain separate. The GPU result is now available in results/v3_attention_bm256_interleaved.json: both BM256 candidates preserve baseline v2 outputs bitwise on all five tested shapes, but neither improves on the already selected BN128 Flash / unroll2 Sage.

### BM256 rejection evidence

| Actual Idol shape | Selected Flash BN128 ms | BM256 Flash ms | Selected Sage unroll2 ms | BM256 Sage ms |
|---|---:|---:|---:|---:|
| idol_joint | 28.997 | 29.611 | 23.471 | 25.318 |
| idol_latent | 12.703 | 12.930 | 10.390 | 11.031 |
| idol_condition | 3.516 | 3.577 | 2.836 | 3.081 |

On the dominant 12294 joint shape, BM256 Flash is approximately 2.1% slower than selected BN128, and BM256 Sage approximately 7.9% slower than selected unroll2. The four query halves reduce K/V traffic but add live registers and sequential softmax/PV passes; Sage additionally loses the baseline's second resident workgroup. The data rejects this hypothesis for the tested workload. The source, binaries, compile remarks, raw round orders, outliers, and timing samples are retained.

No BM256 dispatch or INT_MAX-255 bound was introduced in production. Idol remains Flash BM128/BN128 and Sage BM128/BN64 unroll2, with INT_MAX-127 bounds and the existing selected-experiment expectations in test_selected_idol.py. Full model performance remains the final adoption criterion.

## BM192 Sage threshold experiment (rejected)

Three 64-query halves use 29,952 bytes of LDS, below 32 KiB, versus BM256's 34,048 bytes. This tested whether 1.5x K/V reuse could retain a second workgroup without the larger candidate's register cost. The compiler reported 159 VGPRs and zero spills/scratch/warnings. Each query half retained its own per64 Q scale; key tiles and online-softmax order remained BN64.

The raw comparison in results/v3_attention_bm192_interleaved.json preserved output bits but rejected adoption. At N=12294, BM192 took 23.791 ms versus selected Sage unroll2 23.501 ms; at N=8192, 10.797 versus 10.395 ms. The smaller 4101 case was noisy and did not justify another dispatch. Source, build resources, and raw timing samples remain in the experiment directory. No BM192 production dispatch was added.

## Scale-domain correction (applied and verified)

Independent review found two real boundary errors: scale*log2(e) overflow for huge admitted finite scales, and Idol's finite -1e30 initial/mask sentinel. The reproducible scale_guard_patch/ plan preserved the exact old sources and binaries, narrowed host/raw admission to finite |scale|<=2^85, and replaced the Idol sentinel with -INFINITY. The bound follows FLT_MAX/(8*128*65536^2*log2(e)) with a power-of-two margin; ordinary default, zero, and negative scales keep their arithmetic.

The post-correction whole build passed 87 zero-spill/scratch/warning kernels and zero C++ stderr. All 36 boundary cases passed, including accepted ±2^85 constant logits and rejection immediately above the bound. All 16 strict old/new normal-output comparisons were bitwise equal with max_abs=0.0, including D64/D128, causal/non-square, actual Qwen, MOSS1061, and Idol12294 shapes. Evidence: results/v3_build/post_scale_build.json, results/v3_attention_scale_guards.json, results/v3_scale_patch_normal_parity.json, and scale_guard_patch/apply_manifest.json.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
