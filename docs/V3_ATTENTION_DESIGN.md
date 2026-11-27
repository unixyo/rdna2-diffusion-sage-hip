# v3 attention: mathematics, layout, and selection evidence

This note explains the Direct HIP attention implementation for gfx1030. It separates algorithmic equivalence, floating-point error, and measured speed. Source files and raw results are linked throughout.

**Validation status:** the bounded-scale / infinity-sentinel correction is applied. The final HIP/C++ build passed with 89 zero-spill, zero-scratch, warning-free kernels and zero C++ stderr; the complete corrected production guard suite passed, and all 16 prepatch/postpatch normal-input comparisons were bitwise equal. Model E2E results remain separate gates. [Final integrated build](../results/v3_build/final_build.json), [complete guard stdout](../results/v3_queue14/00_corrected_full_guards.stdout.txt), [scale guards](../results/v3_attention_scale_guards.json), [normal-output parity](../results/v3_scale_patch_normal_parity.json).

## 1. Selected paths and the meaning of “exact”

| API | Dimensions / mask | QK arithmetic | Query/key tile |
|---|---|---|---|
| `hip_flash_attention` | D64/D128; noncausal or top-left causal | FP16 `fdot2`, FP32 accumulation | 128 / 64 |
| `hip_sage_attention` | D64/D128; same masks | K mean removal, per64 INT8 `sdot4`, INT32 accumulation | 128 / 64 |
| `hip_idol_flash_attention` | D64, noncausal | FP16 `fdot2`, FP32 accumulation | 128 / 128 |
| `hip_idol_sage_attention` | D64, noncausal | Original Idol per64 INT8 QK, loop unroll2 | 128 / 64 |

All accept contiguous FP16 `[B,H,S,D]`, and independently size Q and KV. General causal masking means **key index j <= query index i**, including non-square inputs. Arbitrary masks, layouts, or dimensions go through the caller's fallback. The dedicated Idol APIs preserve the general API's separate contract; their names do not silently redirect causal calls.

“Exact Flash” means the full softmax-attention algorithm without INT8 QK approximation. Its FP16 inputs and probability operands, FP32 accumulation order, and FP16 output still round. Its contract is **FP32-reference NRMSE <= 0.001 in the validated tests**, plus the model visual gate. It does not mean FP32 bitwise equality. The separate exact GEMM track retains its own `max_abs=0` and E2E digest contract.

Sources: [general HIP](../src/rdna2_attention_v3.hip), [Idol HIP](../src/rdna2_idol_attention_v3.hip), [C++ wrapper](../src/rdna2_hip_cpp.cpp), [Idol C++ wrapper](../src/rdna2_idol_cpp.inc).

## 2. Why removing the K mean is valid

For one head, choose a channel vector

$$
\mu=\frac1{S_k}\sum_j k_j,\qquad \widetilde k_j=k_j-\mu.
$$

For each query i,

$$
\alpha q_i^\top\widetilde k_j
=\alpha q_i^\top k_j-\underbrace{\alpha q_i^\top\mu}_{c_i}.
$$

The subtracted term is constant across keys in that row. Therefore

$$
\operatorname{softmax}_j(\alpha q_i^\top\widetilde k_j)
=\operatorname{softmax}_j(\alpha q_i^\top k_j).
$$

The identity also holds over a causally restricted set of keys: every visible score receives the same row constant. Quantization introduces the approximation; centering itself does not change the mathematical attention. Removing a large common channel offset can reduce the INT8 quantization range.

General Sage computes the mean in FP32 and centers K during quantization, avoiding a separate centered FP16 tensor. With beta = alpha log2(e), each 64-token block uses

$$
s_Q=\max(\max|\beta Q|/127,10^{-7}),\quad
s_K=\max(\max|K-\mu|/127,10^{-7}),
$$

$$
Q_8=\operatorname{clip}_{[-127,127]}(\operatorname{RNE}(\beta Q/s_Q)),\quad
K_8=\operatorname{clip}_{[-127,127]}(\operatorname{RNE}((K-\mu)/s_K)).
$$

Four signed bytes are packed per INT32 operand. `sdot4` accumulates the integer dot product exactly within INT32: even D128 gives at most 128*127^2 = 2,064,512. Multiplying by the two block scales produces base-2 logits.

Quantization remains **per64**, regardless of a larger compute tile. Tail scale indices are clamped only for query/key rows that will not produce a valid output. The selected dedicated Idol Sage keeps its previous uncentered quantization to preserve its proven output behavior; it does not claim to use the general path's K-mean correction.

## 3. Online softmax without an Sq-by-Sk allocation

For a query row, keep a running maximum m, denominator l, and unnormalized output vector a. For the next tile of base-2 logits u:

$$
m'=\max(m,\max_j u_j),\qquad \rho=2^{m-m'},
$$

$$
p_j=2^{u_j-m'},\qquad
l'=\rho l+\sum_jp_j,\qquad
a'=\rho a+\sum_jp_jv_j.
$$

Return a/l after the last key tile. Invalid keys have zero probability. The initial state is m=-infinity, l=0, a=0; the general kernel explicitly handles an all-masked intermediate tile. Optional raw LSE output is **base-2**: m+log2(l).

Only tile logits are live. Flash stores no global score/probability matrix. Sage adds Qq/Kq, per64 scales, and a per-head mean, all linear in sequence length. Increasing Sk increases the loop length rather than a quadratic scratch allocation.

The probabilities used by PV are rounded to FP16 and consumed by `fdot2`, while the denominator and output accumulator stay FP32. This rounding is one reason the numerical gate is necessary even for Flash.

## 4. Wave32 mapping and the LDS/register tradeoff

The workgroup has 256 threads, or eight Wave32 waves. A 16-lane half-wave cooperates on query rows. General attention uses `ty=tid>>4`, `tx=tid&15`: every lane owns four key columns; with BM128 it owns eight query rows. D128 PV uses two groups of four output columns at tx*4 and tx*4+64, distributing the vector reads across the banks.

General Q/K LDS storage transposes packed feature words and XORs the token index by the feature group. This removes padding from those tiles while spreading coalesced global-load groups over LDS banks. Q persists through the key loop; K and V share storage because their lifetimes do not overlap. A workgroup barrier separates the last K read from the first V write, and another makes V visible before PV.

General probabilities remain in registers and move through half-wave shuffles. The dedicated Idol paths instead place P in LDS and reuse that tile across two 64-query halves. Measured D64 performance favored that arrangement despite the generic kernel's smaller LDS allocation.

| Selected path | Persistent Q | K/V storage | P storage | Total LDS |
|---|---:|---:|---:|---:|
| D128 Flash | 32,768 B | 16,384 B, aliased | Registers | 49,152 B |
| D128 Sage | 16,384 B | 16,384 B, aliased | Registers | 32,768 B |
| Idol Flash BN128 | 16,896 B | 17,408 B, aliased | 16,896 B, reused | 51,200 B |
| Idol Sage unroll2 | 8,448 B | 4,352 B K + 8,704 B V | 8,704 B, reused | 30,208 B |

LDS capacity and compiler-reported wave occupancy describe constraints, not achieved throughput. The 32-KiB boundary can permit a second workgroup, but extra instructions, bank behavior, and register liveness can outweigh that benefit. Every admitted kernel still must compile with zero VGPR/SGPR spills, zero scratch, and zero warnings. [Final integrated build evidence](../results/v3_build/final_build.json).

## 5. Why these schedules were selected

The randomized microbenchmark warms each shape, then measures three shuffled rounds of nine GPU-event samples. It retains library hashes, every timing sample, round order, numerical error, and direct output equality. These are FP16 HND attention timings, not complete application latencies.

Selected D128 BM128 versus its earlier BM64 version:

| Shape | Flash BM64 -> BM128 | Sage BM64 -> BM128 |
|---|---:|---:|
| Qwen H32, Sq2400/Sk4964 | 11.637 -> 9.907 ms | 9.734 -> 8.365 ms |
| MOSS H24, S1061 | 0.924 -> 0.831 ms | 0.899 -> 0.834 ms |
| MOSS H24, S3493 | 8.796 -> 7.475 ms | 7.359 -> 6.279 ms |
| H32, S7168 synthetic handoff case | 49.053 -> 40.442 ms | 38.218 -> 31.702 ms |

Outputs are bitwise equal between those two query tile sizes in all measured cases. The larger query tile reuses each K/V load for twice as many rows. [D128 raw results](../results/v3_attention_interleaved_d128.json).

Idol's dominant joint length is 12294, not the initial 4096 micro case. At that length, selected Flash BN128 measured 28.997 ms versus v2's 29.967 ms, while Sage unroll2 measured 23.471 ms versus 23.839 ms. BN128 changes online-softmax grouping, so its Flash output is not bitwise v2; NRMSE remains approximately 0.000289. Sage unroll2 preserves output bits. [D64 selection](../results/v3_attention_interleaved_d64.json), [later interleaved comparison](../results/v3_attention_bm256_interleaved.json).

The full 50-step, identical-input schedule-plus-condition-cache experiments passed the eight-view gates: Flash mean RGB difference **0.385864/255** under 0.40, Sage **0.411744/255** under 0.45. These runs include the cache intervention and must not be presented as pure kernel speedups. [Flash visual evidence](../results/v3_idol_flash_bn128_cache/visual_metrics.json), [Sage visual evidence](../results/v3_idol_sage_unroll2_cache/visual_metrics.json).

Rejected experiments remain available:

- D128 P-LDS improved on BM64 by roughly 8–9%, but was slower than selected BM128.
- D64 padding removal reached the 32-KiB boundary but regressed in measured time.
- Sage BN128 preserved separate per64 K scales but did not beat v2.
- BM256 retained bitwise outputs and zero spills, but at length 12294 its Flash took 29.611 ms and Sage 25.318 ms, both slower than their selected alternatives.
- AMD23 builds preserved measured output bits but were slower than clang22.

[Experiment source/build notes](../experiments/v3_attention_schedule/ATTENTION_SCHEDULE_NOTES.md), [initial failed D64 layouts](../results/v3_attention_schedule_d64.json). BM192 Sage tested the two-workgroup threshold directly with 29,952 bytes of LDS and 159 VGPRs, with zero spills. It preserved output bits but was slower at the two important lengths: 23.791 versus 23.501 ms at 12294, and 10.797 versus 10.395 ms at 8192. It was rejected; the noisy 4101 result did not justify another dispatch branch. [BM192 raw results](../results/v3_attention_bm192_interleaved.json).

## 6. Bounds, NaNs, and scratch ownership

The corrected host and raw launch guards restrict accepted finite scale to

$$
|\alpha|\le 2^{85}=3.8685626227668134\times10^{25}.
$$

This is an exactly representable FP32 power of two below

$$
\frac{\mathrm{FLT\_MAX}}
{8\cdot128\cdot65536^2\cdot\log_2 e}.
$$

Using H=65536 envelopes every finite FP16 Q/K input; the centered K envelope is 2H. The INT8 scale reconstruction gives a worst-case base-2 Sage score below FLT_MAX/4 and a finite score subtraction below FLT_MAX/2, leaving rounding margin. The small quantization-scale floor cannot approach these limits. This protects intermediate range; it does not turn the validated NRMSE figures into a guarantee for every possible FP16 tensor.

The mean implementation's FP32 reduction is also covered by the envelope: monotonic summation is bounded by positive 2^16 increments, followed by a short reduction and division. Its magnitude stays below 65537 for supported Nk; adding the actual FP16 maximum 65504 still stays below 2H after subtraction rounding.

Beyond the scale bound, C++ returns None and raw launchers return -1, allowing fallback. The previous all-finite-FP32 admission was incorrect: for D64 Q=K=2^-10 and scale=FLT_MAX, the reference score is finite but precomputing scale*log2(e) overflows. Idol's old -1e30 finite sentinel also fails for sufficiently negative finite logits; the applied patch uses -infinity consistently. [CPU proof](../results/v3_scale_patch_cpu_proof.json), [reproducible patch plan](../experiments/v3_attention_schedule/scale_guard_patch/README.md).

Other reviewed invariants:

- General Nq <= INT_MAX-127 and Nk <= INT_MAX-63 protect tile rounding; Idol uses -127 for both because its Flash key tile is 128.
- C++ checks positive batch/head/sequence counts, B*H before narrowing to int, matching KV dimensions/device, FP16 dtype, contiguity, and 16-byte base alignment. Global address products use size_t in HIP.
- Invalid general K-mean channels use zero centering. Negative block scales mark nonfinite data; rare scans identify the original bad Q/K rows before causal masking. A future NaN K no longer poisons preceding causal queries.
- Dedicated noncausal Idol Sage marks invalid K blocks as NaN scales and scans flagged Q blocks so normal query rows remain finite.
- Scratch belongs to (device,current HIP stream). A shared ownership lease and per-stream mutex span allocation and the entire multi-kernel launch sequence. Stream ordering protects asynchronous reuse; different streams get different buffers. Output tensors are independent of scratch.

No further indexing, LDS-lifetime, or stream-ownership issue was found in the frozen production review. The scale/sentinel issue is a required correction, not a waived test.

## 7. Reproducible gates

A fresh build followed by [bench/test_guards.py](../bench/test_guards.py) exercises the original guards, the general attention suite, and the standalone dedicated Idol suite without experimental-library dependencies. They cover non-square/tile boundaries, multiple batches/heads, repetition, zero/negative scales, rejected layout/dtype/device/alignment, NaN propagation, and independent streams.

The reviewed production results contain 36 general entries and 22 Idol entries, all passing; their largest tested Flash NRMSE values were 0.000268 and 0.000274 respectively. [General guards](../results/v3_attention_guards.json), [Idol guards](../results/v3_idol_attention_guards.json).

The range correction passed all 36 [scale boundary cases](../results/v3_attention_scale_guards.json), including rejected huge finite scales and accepted ±2^85 constant-logit cases that expose the former sentinel error. All 16 [strict prepatch/postpatch normal-output comparisons](../results/v3_scale_patch_normal_parity.json) were bitwise equal with max_abs=0.0, including actual Qwen, MOSS, and 12294-token Idol shapes. The [reproducible parity test](../experiments/v3_attention_schedule/test_scale_patch_parity.py) records both libraries' SHA-256 values. Final model E2E, PNG/latent comparisons, Idol rendering, and valid PLY checks remain separate acceptance gates.


## 8. Final attention-library stability

The final integrated build's general and dedicated Idol attention libraries are byte-identical to the libraries used by the post-scale validation. Subsequent diffusion SITU/GEMM integration did not change either attention binary. The checked SHA-256 values are:

| Library | Final / post-scale SHA-256 |
|---|---|
| librdna2_attention_v3.so | 7329623860719b8347adae2310736c1f479109ecbbad9e91d2935c9fbbd2a3ba |
| librdna2_idol_attention_v3.so | bb2dffe7f9c7bf4892c01fa1319f504c098e7a06649ef64ec1baf5eef06189d2 |

[Machine-readable comparison](../results/v3_attention_final_library_stability.json), [final build provenance](../results/v3_build/final_build.json). The final 89-kernel resource count comprises 14 general-attention kernels, 69 diffusion kernels including the SITU instantiations, three dedicated Idol kernels, and three retained legacy D64 kernels.
