# RDNA2 Sage2-style INT8-PV v4 design

Status: implemented experimental opt-in core; quality and performance acceptance
are determined by the final frozen-build runs, not by this design note.

## Scope and provenance

The existing P2/v3 attention kernels remain unchanged. The new code is
src/rdna2_attention_v4.hip, exported from a separate library through
rdna2_sage2_v4_strided_launch. Qwen/MOSS use centered K; Idol requests
center_k=0 to retain its prior uncentered QK convention.

This is an RDNA2 adaptation of the low-bit PV and two-level accumulation ideas,
not the official NVIDIA SageAttention2++ kernel. The official implementation uses
FP8 PV with an FP16 MMA accumulator and periodically converts to FP32. Here
gfx1030 sdot4 supplies an exact INT32 tile accumulator and the running output is
FP32. No NVIDIA Tensor Core, FP8 MMA, WMMA, or MFMA operation is implied.

Primary references checked on 2026-11-28:

- SageAttention2++, sections 3.1-3.2:
  https://arxiv.org/html/2505.21136v1
- SageAttention2, appendix A.3, V channel smoothing:
  https://arxiv.org/html/2411.10958v5#A3
- Official implementation:
  https://github.com/thu-ml/SageAttention/blob/main/sageattention/core.py

The local-max UINT8 probability construction and signed-dot correction below are
our hardware-specific derivation. They are not a claim that the above papers
already implement this INT8 algorithm.

## 1. V channel mean and normalization

For each batch/head and output channel c, compute the sequence mean

    mu[c] = sum_j V[j,c] / NK
    R[j,c] = V[j,c] - mu[c].

Let the normalized attention weights be a[j], with sum_j a[j]=1. Then

    sum_j a[j] V[j,c] = mu[c] + sum_j a[j] R[j,c].

The mean is restored exactly once, after normalization of the residual result.
It is never multiplied by the quantized probability mass. This matters when the
probability numerator is quantized but the denominator remains FP32: an
uncompensated mean would amplify the probability mass error.

The implemented mean reducer uses four independent partial sums over sequence
offsets 0, 8, 16, 24, combines them as (a+b)+(c+d), then sequentially sums eight
wave partials. K uses exactly the same arithmetic source order as P2. K and V
means share a launch; V loads do not introduce an arithmetic dependency on K.
Nonfinite means are replaced by zero, while quantization retains nonfinite flags
at the original Q row, K tile, or V tile/channel.

## 2. Two levels of scaling

Scores are already expressed in log2 units by the unchanged Q pre-scaling.

For each query row and key tile b of 64 keys, let

    r_b = max_j score[j]
    p_b[j] = exp2(score[j] - r_b).

Every nonempty finite tile has maximum probability 1. Quantize locally:

    u_b[j] = RNE(255 * p_b[j]), in 0..255.

Maintain the running maximum m, denominator l, and residual output accumulator A.
For the new tile,

    m_new = max(m, r_b)
    alpha = exp2(m - m_new)
    beta = exp2(r_b - m_new)
    l_new = alpha*l + beta*sum_j p_b[j]
    A_new[c] = alpha*A[c] + beta*PV_b[c].

The output is

    O[c] = mu[c] + A[c]/l.

The denominator uses the original FP32 exponential values. The local tile maximum
controls quantization resolution; the running maximum controls numerical range.
A later high-scoring tile rescales the existing FP32 accumulator and never
requantizes previously accumulated data.

Masked or padded keys use p=0. An entirely masked tile uses beta=0 and no new
denominator mass. Integer V padding is zero. The signed shift correction therefore
cancels padded/masked keys exactly even though their signed P byte is -128.

## 3. UINT8 P through signed sdot4

The required identity is

    sum_j u[j] v[j] = sum_j (u[j]-128) v[j] + 128*sum_j v[j].

The left side is the unsigned-by-signed dot product. The plus correction belongs
on the right side. Writing the shifted dot as equal to the corrected sum would
reverse the sign and is incorrect.

For u in 0..255, the signed byte representation of u-128 is obtained by XORing
each unsigned byte with 0x80. The kernel packs four u values and XORs the packed
word with 0x80808080, then uses __builtin_amdgcn_sdot4.

V residuals are quantized per 64-key tile and per channel:

    delta_v[b,c] = max_j abs(R[j,c]) / 127
    vq_b[j,c] = clip(RNE(R[j,c]/delta_v[b,c]), -127, 127).

A tiny scale floor of 1e-12 prevents division by zero. For padded keys, vq=0.

Precompute sum_vq[b,c]. Each tile's INT32 PV accumulator starts at
128*sum_vq[b,c] and accumulates the signed dot products. The dequantized tile is

    PV_b[c] = delta_v[b,c] * corrected_int32_dot / 255.

For 64 keys, the absolute corrected unsigned dot is bounded by

    64 * 255 * 127 = 2,072,640.

This is far inside signed INT32. All shifted dot products, padding cancellation,
and offset correction are exact integer operations. FP32 rounding happens when
the completed tile is converted and merged into the running output.

The positive probability interval has 256 levels instead of 128. The absolute
rounding error is at most 1/510 in local-tile units, versus 1/254 for a
nonnegative subset of signed INT8 quantization.

## 4. Error separation and constant V

For a fixed quantized-QK score matrix, write probability rounding error as
epsilon_p and residual V rounding error as epsilon_v. Ignoring FP32 arithmetic
rounding, the output error is

    [sum_b beta_b sum_j (
         epsilon_p[j] * R[j,c]
       + p[j] * epsilon_v[j,c]
       + epsilon_p[j] * epsilon_v[j,c])] / l.

There is no epsilon_p*mu term. This is the concrete reason mean smoothing helps
when a channel has a large bias and small residual variation.

The per-tile bounds are abs(epsilon_p) <= 1/510 and
abs(epsilon_v) <= delta_v/2. They do not establish a universal image PSNR guarantee:
QK quantization, later network layers, and diffusion trajectory sensitivity remain.

If V is exactly constant along keys and its mean reduction is exact, R=0 and the
output is the channel constant for every valid probability distribution. The
guard suite checks this invariant across FP16/FP32/BF16 inputs. It also checks
large mean/small residual input, rising and falling local maxima, and reversed
tile order. FP32/BF16 wrappers deliberately retain P2's intermediate FP16 rounding
at attention input/output boundaries.

## 5. Memory and execution mapping

The main kernel uses BN=64 and 256 Wave32 threads. D128 uses BM=128 and
D64 uses BM=64 after the focused occupancy trial described below. A half-wave
owns four adjacent keys during QK and four adjacent output channels during PV.
Each thread owns eight query rows for D128 or four for D64.

Persistent Q LDS is D/4 * BM packed INT8 words. K and V share one LDS region:

- K: 64 * D bytes.
- V: 16 token-quads * D INT32 words, also 64 * D bytes.

Total main-kernel LDS is 24,576 bytes for D128 and 8,192 bytes for D64. P stays
in registers and travels across half-waves using shuffles. V preprocessing writes
already-transposed token quads, so each attention tile loads coalesced words
instead of transposing FP16 V repeatedly.

The forward pipeline uses five launches after the existing K/V input pack:

1. Joint K/V channel means.
2. Direct strided Q quantization.
3. K quantization, centered or uncentered.
4. Per-tile/channel residual V quantization, transposed packing and integer sums.
5. INT8 QK plus INT8 PV online attention.

The extra mean and V quantization cost is deliberately measured end to end.
Arithmetic throughput alone does not prove a speedup for short sequences.

## 6. C ABI and scratch contract

The exported signature is:

    int rdna2_sage2_v4_strided_launch(
        const void* Q, size_t q_sb, size_t q_sh, size_t q_ss,
        const __half* K_hnd, const __half* V_hnd,
        int8_t* Qq, int8_t* Kq, float* Qs, float* Ks, float* Kmean,
        int32_t* Vpack, float* Vscale, int32_t* Vsum, float* Vmean,
        void* O, size_t o_sb, size_t o_sh, size_t o_ss,
        int B, int H, int NQ, int NK, int D, int io_dtype,
        int causal, int center_k, float sm_scale, hipStream_t stream);

All strides count elements. io_dtype is 0 FP32, 1 FP16, or 2 BF16. K/V input is
packed FP16 HND, using the existing P2 pack routine. Output has the same dtype as
Q, via P2-compatible FP16 rounding, and may be a zero-copy BSHD-backed view.

Let BH=B*H, nq=ceil(NQ/64), nk=ceil(NK/64).

| Buffer | Element type | Elements/layout |
|---|---|---|
| Qq | INT8 | BH*NQ*D |
| Kq | INT8 | BH*NK*D |
| Qs | FP32 | BH*nq |
| Ks | FP32 | BH*nk |
| Kmean | FP32 | BH*D |
| Vpack | INT32 | BH*nk*16*D, indexed [BH,nk,token_quad,D] |
| Vscale | FP32 | BH*nk*D |
| Vsum | INT32 | BH*nk*D |
| Vmean | FP32 | BH*D |

The HIP library owns no global allocation, performs no device synchronization,
and consumes caller-owned, stream-private scratch. The C++ integration must
release every new buffer in release_cpp_scratch and include them in accounting.
Pointer alignment, dtype, scale, grid and stride checks occur before dispatch.

## 7. Compiler resources and focused D64 trial

The initial trial, before the later canonical-BF16-NaN edit, is recorded in
results/v4_runs/sage_build01/stderr.log. It compiled 26 instantiated kernels
with zero VGPR spills, zero SGPR spills, zero scratch and zero warnings.

| Main kernel | VGPR | LDS bytes | Waves/SIMD |
|---|---:|---:|---:|
| D128 noncausal | 245 | 24576 | 4 |
| D128 causal | 252 | 24576 | 4 |
| D64 noncausal | 167 | 12288 | 6 |
| D64 causal | 174 | 12288 | 5 |

The first six-block exploratory run, results/v4_runs/sage_probe02.json, showed
D128 wins but an Idol D64 regression: P2 24.034 ms, v4 BM128 30.012 ms.
The original source is retained at
experiments/sage_v4_bm128_pre_d64_trial.hip with SHA-256
32640d1077727af43c0cef5b5f79ee4e1e77d0cc5cb133661ed1aabdcccd7328.

Only D64's query tile changed to BM64. This halves simultaneous QK score,
INT32 PV and FP32 output array sizes. It preserves 64-token quantization
boundaries and every row's reduction order, at the cost of lower K/V reuse
across queries. The integrated_build02 compiler log reports all 26 Sage
kernels with zero VGPR/SGPR spill, zero scratch and zero warnings:

| Main kernel after D64 trial | VGPR | LDS bytes | Waves/SIMD |
|---|---:|---:|---:|
| D128 noncausal, BM128 | 245 | 24576 | 4 |
| D128 causal, BM128 | 252 | 24576 | 4 |
| D64 noncausal, BM64 | 105 | 8192 | 8 |
| D64 causal, BM64 | 109 | 8192 | 8 |

results/v4_runs/sage_probe03.json passed all 71 guards and recorded six
symmetric blocks with two repetitions per slot. These are exploration
measurements, not the final 24-block frozen-build result:

| Shape | P2 median ms | v4 median ms | Median paired P2/v4 | v4 block wins |
|---|---:|---:|---:|---:|
| Qwen H32, NQ2400, NK4964, D128 | 8.947413 | 8.323215 | 1.074535 | 6/6 |
| MOSS H24, S1061, D128 | 0.797265 | 0.792100 | 1.008021 | 5/6 |
| MOSS H24, S3493, D128 | 6.666422 | 6.087314 | 1.095023 | 6/6 |
| Idol H16, S12294, D64 | 23.849367 | 27.263501 | 0.874673 | 0/6 |

The focused change improves the candidate's D64 time but does not beat P2.
D64 v4 remains an explicitly selected experiment; it must not be enabled
automatically as an optimization. D128's register budget is close to the
256-register limit. The final report must use the final frozen build's
resource audit and image-quality evidence before claiming adoption.

## 8. Validation entry point

bench/test_sage2_v4.py provides independent sections:

- --guards-only: FP32/P2 numerical comparisons, constant V, channel shift,
  tile-max rescaling, tails/causal, split-prefix, malformed requests, BF16 NaNs,
  Idol interleaved QKV, and three-stream scratch isolation.
- --bench-only: 24 symmetric ABBA/BAAB blocks across actual Qwen, MOSS512,
  MOSS768, and Idol attention geometries.
- Default: both.

Every benchmark slot records cold wall time, warm GPU and wall time, peak
allocation and scratch accounting. No sample row is discarded. Library hashes
are captured before and after execution. The operator NRMSE threshold of 0.03
is not a replacement for Qwen/MOSS image PSNR and visual inspection or Idol's
eight-view mean_rgb_diff_255 <= 0.45 acceptance gate.

## 9. Actual-image comparison sheets

bench/make_v4_visual_sheets.py is CPU-only and accepts an explicit pair
manifest. It emits every pair in order, without selecting seeds, samples or
crop coordinates. For each pair, the full A/B images retain native pixels,
explicit equal-coordinate crops use integer nearest-neighbor zoom, and the
absolute-difference panel uses one fixed gain (default 10) with clipping
percentage shown. It reports PSNR (peak=255), RMSE, mean absolute RGB error
and per-channel signed/absolute error on the stored 8-bit RGB values.
These pixel metrics are distinct from floating-point decoded-tensor PSNR.

Pair dimensions and declared seeds must match. Any PNG prompt seed evidence
must agree with the declaration; incomplete metadata is labeled as such.
Original file and decoded-RGB hashes are included. Nonopaque RGBA requires
explicit --rgba-policy rgb-channels; stored RGB is displayed without alpha
compositing, and alpha error statistics are retained separately. Outputs
are restricted to this dedicated worktree. The tool itself does not assign
a quality pass/fail threshold.

results/v4_visual_tool_check/ contains CPU tool verification on actual P2
cache and VAE images. It is not Sage v4 image-quality evidence. Final Sage
v4 pairs must be supplied from the matching final generation runs.

## 10. Final frozen operator validation

The final operator evidence is results/v4_final_sage.json (SHA-256
cf67b6d3927afdd3da10261fd1f48605947d2039e8c15cc6f01ba29bd64d605f),
run under results/v4_final_build/frozen_manifest.json (SHA-256
a234e9894fb7609711df9418fbea8a449f4bae0f8c3335b754e0c6f3ff731d75).
The runner record results/v4_runs/final_sage/run.json reports both frozen
checks passed, unchanged libraries, exit 0, and 17,182,720 VRAM bytes before
and after execution. All 71 guards passed.

Each shape used 24 alternating ABBA/BAAB blocks, four repetitions per slot,
and retained every slot and paired block. Ratios below are the median of
paired block ratios, not the ratio of independently aggregated medians.

| Shape | P2 median ms | v4 median ms | Paired P2/v4 | Paired ratio min-max | v4 wins |
|---|---:|---:|---:|---:|---:|
| Qwen_cached_2400x4964_D128 | 8.918523 | 8.306205 | 1.073781 | 1.070382-1.074983 | 24/24 |
| MOSS512_S1061_D128 | 0.791628 | 0.783230 | 1.012591 | 1.003692-1.031481 | 24/24 |
| MOSS768_S3493_D128 | 6.673630 | 6.093561 | 1.095128 | 1.092145-1.100306 | 24/24 |
| Idol_S12294_D64 | 23.848273 | 27.206819 | 0.876590 | 0.874774-0.878209 | 0/24 |

The D128 improvements persist across all 24 blocks, including the small
S1061 gain. D64 remains slower in every block, so the opt-in Idol Sage2 path
is an experiment rather than the selected performance default.

| Shape | Output NRMSE versus P2 | Output max absolute error |
|---|---:|---:|
| Qwen_cached_2400x4964_D128 | 0.008121783 | 0.0019073486328125 |
| MOSS512_S1061_D128 | 0.008122403 | 0.00457763671875 |
| MOSS768_S3493_D128 | 0.008144646 | 0.00244140625 |
| Idol_S12294_D64 | 0.008131733 | 0.00164794921875 |

These random-tensor operator comparisons do not establish generated-image
quality. The final image selection and crop coordinates are predeclared in
results/v4_visual_final/predeclared_policy.json and the six sibling
manifest_*.json files before the final image pairs are evaluated. They use
fixed measured row indices, preserve repeated-mode comparisons, and include
all eight Idol angles against P2 and the designated historical Triton
reference. Failed or missing prescribed images are reported rather than
replaced with another sample. The Qwen/MOSS final observations follow below;
Idol and isolated-VAE results are recorded in the final section below.

## 11. Final Qwen and MOSS image evidence

The predeclared measured pairs, all same-mode repeats, source PNG hashes,
and fixed crops were evaluated without sample substitution. Complete
reviews are in results/v4_visual_final/QWEN_VISUAL_REVIEW.md and
results/v4_visual_final/MOSS_VISUAL_REVIEW.md. Native PNG sheets and
separately hashed JPEG viewing copies are retained. JPEGs are not used
for metric calculation.

| Original RGB PNG comparison | PSNR peak255 dB | RMSE 0-255 | Mean absolute RGB difference 0-255 |
|---|---:|---:|---:|
| Qwen P2 vs exact CPU-half + Conv2D VAE | 64.363862 | 0.154293 | 0.023714 |
| Qwen P2 vs Sage2 CPU-half + Conv2D VAE | 32.482139 | 6.059451 | 2.270684 |
| Qwen P2 GPU cache vs Sage2 GPU cache | 32.482139 | 6.059451 | 2.270684 |
| MOSS512 P2 vs exact HND path | infinity | 0 | 0 |
| MOSS512 P2 vs Sage2 | 18.323589 | 30.928633 | 16.279922 |
| MOSS768 storefront P2 vs Sage2 | 18.423436 | 30.575136 | 17.377887 |
| MOSS768 anime P2 vs Sage2 | 17.785873 | 32.903836 | 16.660386 |

Qwen's exact CPU-half path preserves the P2 latent hash. Its small image
difference comes from the independently tested Conv2D VAE. The corresponding
Sage2 CPU-cache and GPU-cache images are RGB-identical to each other but
differ visibly from P2 in book/hand/sleeve geometry; the book crop is
26.088775 dB. Faces, broad lighting, and composition are preserved in the
reviewed scene. This is not a visually identical result.

MOSS512's exact HND path preserves latent, image-tensor, and PNG RGB pixels.
The Sage2 paths preserve legible storefront wording and the anime scene's
overall character/pose but alter visible detail. The 512 7 DAYS crop is
12.472869 dB, with letter proportions and placement changing. The 768
storefront adds a white line above OPEN and changes reflections. The anime
result changes a small gold hair star to turquoise, along with ribbon,
costume trim, folds, finger, and bottle detail. Its face crop is 25.161294 dB,
whereas the ribbon/medal/trim crop is 16.812169 dB.

All seven measured Qwen same-mode repeat pairs and all nine measured MOSS
same-mode repeat pairs are exactly equal in RGB pixels. Per-mode latent and
image tensor hashes are stable, including corresponding optimized warmups.
The cross-mode detail changes therefore cannot be dismissed as repeat noise.

These results establish that numerical operator guards alone do not imply
diffusion image equivalence. The unsigned-shift correction is exact at the
integer dot-product level, while P/V quantization still changes each
attention result and the later trajectory. Keep Sage2 as an explicit
approximation with measured speed/quality tradeoffs; do not silently replace
P2 or describe the MOSS images as quality-equivalent. The review covers the
predeclared scenes and seeds, not a broad quality distribution, and no
additional PSNR acceptance threshold is invented.

## 12. Final Idol rejection and isolated VAE validation

All four predeclared 50-step Idol runs use the same prepared input pixels,
historical 448x448 camera/render settings, seed 42, and 262144 Gaussians.
The renderer source/binary hashes match. A1/A2 (P2) have identical PLY bytes
and all eight RGB views are identical between repeats. B1/B2 (Sage2) likewise
match each other exactly; none of the symmetric runs was discarded.

The original eight-view mean_rgb_diff_255 <= 0.45 gate against the designated
historical Triton reference yields:

| Mode | A1/B1 mean | A2/B2 mean | Historical gate |
|---|---:|---:|---|
| P2 Idol | 0.411743578 | 0.411743578 | PASS |
| Sage2 v4 Idol | 0.924310587 | 0.924310587 | FAIL |

The direct P2-versus-Sage2 eight-view RGB MAE is 0.927762609; that separate
comparison is not substituted for the historical gate. Two central back-panel
rivets visible in P2 and the Triton reference disappear in Sage2 at yaw
000/270/315 degrees. Handle/support contours, side trim, seam positions, and
latch edges also change across the other views. All eight main sheets and
predeclared crops were inspected. These are repeatable output changes.

B1/B2 exit with code 1 because the quality gate fails. Their finite-Gaussian,
frozen-library/source, and VRAM checks pass; those checks do not override
the quality failure. The D64 candidate is rejected for adoption on both
performance and image-quality evidence. P2 remains the selected Idol path.
Complete reference and repeat evidence is in
results/v4_visual_final/IDOL_VISUAL_REVIEW.md and the 40-pair idol/ index.

The separately tested same-latent Conv2D VAE lowering has unit-range RGB
tensor PSNR 75.078286916 dB (RGBA 76.274749432 dB), maximum absolute RGB error
0.022216796875, and no visible structural change in the reviewed face/book/
hand/sleeve crops. Its original 8-bit PNG RGB PSNR is 64.389970313 dB.
It is near-exact, not bitwise identical. All 48 baseline and 48 candidate
outputs retain their respective tensor hashes across 24 symmetric blocks;
median decode time is 2.646290059 versus 0.913471374 seconds, with 24/24
candidate wins. This independently useful improvement does not require
Sage2 attention. See results/v4_visual_final/VAE_VISUAL_REVIEW.md.

The original visual manifest contains 65 pairs in total. Its coverage/hash
audit passed before/after checks under the original 62-file frozen manifest;
all source PNGs, decoded RGB hashes, native sheets, fixed crops, and JPEG
viewing copies match their records. Artifact integrity is not an all-quality-
pass declaration. results/v4_visual_final/index.html links each review and
explicitly separates exact, near-exact, approximate, and rejected outcomes.
Any later exact MOSS BSHD supplement uses a separate predeclared manifest
and does not replace these original 65 pairs.

## 13. Final exact MOSS layout supplements and complete visual index

The later MOSS layout tests reuse the same native build and unchanged src
files. They have separate frozen harness snapshots and separate predeclared
image manifests; they do not replace the original Sage2 comparison pairs.

The BSHD supplement adds 13 pairs under snapshot
0ca041312bdca34a1419ccc75403eb89de946f33b625969d20a99be27914ff57.
All same-process full latent/image shape, dtype, and byte hashes match P2,
and every original RGB PNG pair/crop has zero difference. The short HND
comparison remains faster than BSHD; 768 and anime are essentially tied.
See results/v4_visual_final/MOSS_BSHD_VISUAL_REVIEW.md.

The final short-dispatch supplement adds 17 pairs under snapshot
f57c4b65d01a8893825ec4d1224b5528286249731c63f34395e385b24d507253.
The opt-in hip_full_sage_v4_short_situ selects existing P2 HND only for
H24,D128,Sq=Sk in {37,1061}, and existing P2 strided elsewhere. It does not
use approximate Sage2. Observed HND/strided attention counts are 176/0 for
512, 8/168 for the 768 storefront, and 0/176 for anime. All 27 optimized
rows, including warmups, preserve the in-process P2 full tensor hashes;
all 17 PNG/crop comparisons are exact.

The two 512 P2 timing blocks show 2.976% lower mean denoise time but 8.132%
higher recorded request-wall time. The direct HND interval contains large
outliers. The 768 denoise interval is 0.192% slower; anime's apparent 6.60%
gain comes from a P2 outlier despite using the same P2 strided route for
every call. No whole-request speedup or complete short-sequence fix is
claimed. Every raw row is retained. See
results/v4_visual_final/MOSS_SHORT_VISUAL_REVIEW.md.

P2 latent/image/PNG fingerprints differ across some independent MOSS
process launches, even with the same declared seed. The exact output
claims above are deliberately within-process comparisons to the captured
P2 control. These visual reviews do not establish the cause of the
cross-process baseline variation or attribute it to a source change.

The completed visual set has 95 pairs: original 65 + BSHD 13 + short 17.
The final artifact audit at
results/v4_visual_final/artifact_integrity_all95.json has SHA-256
9f38b2341d3db3da54e3820d1675a98c669902ce920825d08d2a8e21ff307fea.
It verifies every prescribed pair in order, source image and decoded-RGB
hashes, fixed crops, native sheet and JPEG hashes, and 343 local links
across 17 navigation pages. The audit passed the final snapshot check
before and after CPU execution. The original 65- and 78-pair integrity
reports remain unchanged. Exactness, near-exact VAE behavior, approximate
Sage2 detail changes, Idol's failed historical gate, and performance limits
are separately labeled in results/v4_visual_final/index.html.
