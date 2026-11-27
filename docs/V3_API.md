# v3 API, numerical contracts and reproducible measurements

This document describes the v3 implementation for the local RX 6900 XT
(`gfx1030`). The public Python entry point is
[`src/rdna2_hip_ops.py`](../src/rdna2_hip_ops.py); its default launch backend is
the explicitly built PyTorch C++ extension. These are inference operations.

The numerical contracts below are separate from performance claims. Operator
measurements, wrapper submission time and full-model wall time are reported
independently. See the [README](../README.md) and its E2E reports for the model
results and visual artifacts.

## 1. Exact and approximate tracks

| Track / benchmark mode | Computation changed | Required interpretation |
|---|---|---|
| `hip_gemm` | Direct HIP INT8 GEMM; original activation transform and quantization; one-entry QKV quantization cache | Exact FP32 contract: `max_abs=0.0`; latent and image `sha256_eq=True` against the matching base run |
| `hip_gemm_nocache` | Same exact GEMM, with the QKV quantization cache disabled | Same exact contract; isolates cache contribution |
| `hip_gemm_ic` | Exact GEMM plus FP32 head-chunked attention with different reduction tiling | Floating-point comparison required; the full pipeline does not inherit the exact GEMM SHA contract |
| `hip_flash_v3` | Original activation transform/quantization, Direct HIP GEMM and FP16 Flash attention | Flash accuracy and model visual gates apply |
| `hip_sage_v3` | Original activation transform/quantization, Direct HIP GEMM and INT8-QK Sage attention | Approximate attention and model visual gates apply |
| `hip_full` | Fused activation/ConvRot/INT8 quantization plus GEMM and the older head-chunked attention path | Approximate full pipeline; record latent/image error and PNGs |
| `hip_full_flash_v3`, `hip_full_sage_v3` | Fused prologue plus the corresponding new attention | Approximate full pipeline; record latent/image error and PNGs |
| MOSS `hip_full_situ`, `hip_full_flash_v3_situ`, `hip_full_sage_v3_situ` | The corresponding full mode with fused MOSS SiTU/ConvRot/quantization | Approximate pipeline; production C++ mode3 when no isolated `--situ-library` is supplied |
| Idol `hip_flash_v3`, `hip_sage_v3` | Explicit Idol-only D64 APIs described below | 50-step, 8-view and valid-PLY gates apply |

The GEMM accumulator is signed INT32. Its exactness requires the supported K
bound, unchanged quantized inputs/scales, and the epilogue contraction policy
that matches the reference. The public GEMM default is `separate_fma=False`.
The **Qwen exact integration uses `False`**, matching its baseline epilogue;
the **MOSS exact integration uses `True`**, preserving its separate FP32
operations. Both retain the original quantization path and must pass their own
latent/image SHA comparison. Selecting `True` is not a universal replacement
for matching the baseline arithmetic.

A mathematically similar fused ConvRot or activation operation can change
floating-point rounding and subsequent INT8 values, so it belongs to the
approximate track.

“Exact Flash” here means unquantized FP16 dot-product attention with the
**FP32-reference NRMSE contract**, rather than the GEMM track's bit identity.
Flash inputs and outputs are FP16; the score/softmax accumulation path uses
FP32. The contract is:

```text
NRMSE = sqrt(mean((output - reference)^2))
        / (sqrt(mean(reference^2)) + 1e-12)
```

| Validation scope | Gate |
|---|---|
| Exact GEMM operator / exact Qwen and MOSS modes | `max_abs=0.0`; matching output bytes and E2E latent/image SHA |
| Generic and Idol Flash operator | NRMSE <= 0.001 against FP32 attention evaluated from the same FP16 inputs |
| Generic and Idol Sage operator development guard | NRMSE <= 0.02 on the retained guard cases; this is an operator guard, not a replacement for model quality checks |
| Idol Flash, 50 steps | 8-view `mean_rgb_diff_255 <= 0.40` and valid PLY |
| Idol Sage, 50 steps | 8-view `mean_rgb_diff_255 <= 0.45` and valid PLY |
| Qwen/MOSS approximate modes | Preserve generated PNGs and base-relative latent/image RMSE; inspect text readability and image quality |

The diffusion harnesses raise an error when an exact mode fails either its
latent or image contract. Seeds, workflow, references and baseline must match.
Idol comparisons also require the same prepared input, renderer configuration
and reference protocol; `historical_448` and `official_512` are distinct
protocols, not interchangeable reference images.

## 2. Public Python API

Add the repository's `src/` to `sys.path` and import
`rdna2_hip_ops as hops`. PyTorch uses its `cuda` device/stream namespace on
this ROCm installation.

All functions expect Tensor arguments. Unsupported tensor configurations return
`None` so the integration can run its original implementation. The default C++
backend raises `RuntimeError` for an actual nonzero HIP launch result. It does
not silently discard a requested bias, residual or scale.

### INT8 GEMM and dequantization

```python
out = hops.hip_int8_gemm_dequant(
    a_i8, w_i8, a_scale, w_scale,
    bias=None,
    residual=None,
    residual_scale=None,
    out_dtype=torch.float32,
    separate_fma=True,
)
```

The logical operation is `[M,K] @ [N,K].T -> [M,N]`. The example selects
separate FP32 operations explicitly; use the reference's contraction setting
when comparing output bytes.

| Argument / condition | Supported contract |
|---|---|
| `a_i8`, `w_i8` | Contiguous signed INT8, same HIP device, 16-byte aligned data pointers |
| Dimensions | M,N,K > 0; K divisible by 32; K <= 131071; M/N and launch-grid arithmetic fit their guarded INT32 ranges |
| `a_scale` | Same device, exactly M elements |
| `w_scale` | Same device, either 1 element or N elements |
| `bias` | Optional same-device tensor with N elements |
| Scales/bias storage | C++ flattens and converts to contiguous FP32; pre-supply FP32 contiguous tensors to avoid extra conversion work |
| `residual` | Optional contiguous FP32 storage containing M*N elements |
| `residual_scale` | Required with residual, same device, N elements |
| Residual combination | FP32 output only; requires per-column weight scales and no bias |
| FP16/BF16 output | Supported without residual and with `separate_fma=False` |
| Exact output | FP32 with reference-matching `separate_fma`, input quantization and scales; Qwen uses False, MOSS uses True |

The K limit prevents signed INT32 overflow even for `-128 * -128`.
The separate-FMA epilogue retains this operation order:

```text
scale = a_scale[row] * w_scale[column or 0]
value = float(int32_accumulator) * scale
value = value + bias[column]                         # if bias is present
value = residual[row,column] + value * residual_scale[column]  # residual case
```

The `separate_fma=True` helper disables floating-point contraction. The False
helper retains the baseline's ordinary contraction policy; the schedule changes
preserve both helpers. Bias and residual are separate supported configurations.
Split-K sums INT32 partials before the epilogue. It is selected for FP32/no-residual
requests with K divisible by 64,
K >= 8192, at most 260 output tiles and M*N <= 12,000,000; the wrapper requests
two splits.

### Fused activation / ConvRot256 / rowwise INT8 quantization

```python
quantized, scale = hops.hip_convrot256_quant(
    x_2d, act_mode=0, do_convrot=True
)
```

This returns a tuple or `None`; check the return value before unpacking when
the input dimensions are not already known to be supported.

- Input is contiguous, 16-byte aligned FP32 `[M,W]` on a HIP device.
- `act_mode=0`: no activation.
- `act_mode=1`: SwiGLU, with gate/value halves and output width K=W/2.
- `act_mode=2`: tanh-approximation GELU.
- `act_mode=3`: MOSS SiTU, with hidden/gate halves and output width K=W/2.
  The first half is hidden; the second is gate. Both gated modes reject odd W.
- K must be positive and <= 12288. ConvRot requires K divisible by 256;
  plain rowwise quantization requires K divisible by four.
- Output is INT8 `[M,K]` and FP32 scale `[M,1]`.
- Quantization uses round-to-nearest-even and signed INT8 clamping.
  The retained guards cover half-way rounding and NaN scale propagation.

MOSS SiTU preserves its distinct activation formula before ConvRot/quantization:

```text
hidden_term = tanh(hidden * 0.04) * 25
gate_term   = (tanh(gate * 0.25) * 4) * sigmoid(gate)
activated   = hidden_term * gate_term
```

This is not interchangeable with the SwiGLU mode's gate/value ordering.
Modes outside 0..3 return `None`; modes 1 and 3 share the half-width,
alignment, K-limit and divisibility checks.

The fused prologue is opt-in through the approximate `hip_full*` modes.
MOSS uses mode3 only in that approximate integration; its `hip_gemm` and
`hip_gemm_nocache` modes retain the original activation/quantization path.

### Generic D64 / D128 attention

```python
out = hops.hip_flash_attention(q, k, v, scale=None, causal=False)
out = hops.hip_sage_attention(q, k, v, scale=None, causal=False)
```

| Property | Contract |
|---|---|
| Layout | Contiguous HND: `q[B,H,Sq,D]`, `k/v[B,H,Sk,D]` |
| Dtype and device | All FP16, same HIP device |
| Head dimension | D=64 or D=128 |
| Alignment | Every input data pointer is 16-byte aligned |
| Output | Newly allocated contiguous FP16 `[B,H,Sq,D]` |
| Non-square attention | Sq and Sk may differ |
| Scale | Defaults to `D**-0.5`; finite values with `abs(scale) <= 2**85`, including zero/negative, are supported; other values return `None` |
| Causal convention | Top-left: query i can see key j iff j <= i |
| Masks / dropout / GQA | No arbitrary mask, dropout or grouped-query API in this raw wrapper; integrations retain their original path when those features are requested |
| Empty / malformed shapes | Rejected with `None` |
| Integer bounds | B*H <= INT_MAX; Sq <= INT_MAX-127; Sk <= INT_MAX-63 |

The default Flash/Sage tile is BM=128, BN=64. Flash uses FP16 `fdot2`;
Sage uses per-64-token-block INT8 Q/K quantization and `sdot4`, with online
softmax and FP16 V. Generic Sage first subtracts the per-head mean of K. This
is justified by the row-constant softmax identity:

```text
q (K - mean(K))^T = q K^T - (q mean(K)^T) * ones
softmax(q (K - mean(K))^T) = softmax(q K^T)    # in exact arithmetic
```

Centering reduces the range presented to INT8 quantization. Quantization and
finite-precision accumulation still make Sage an approximate operation.

A NaN must not disappear into finite INT8 data. Retained guards check Q-row,
K-head and V-channel propagation and isolation from another head. For causal
attention, a future NaN K row must not contaminate the earlier valid prefix.
Scale NaN/Inf or `abs(scale) > 2**85` is rejected before launch: the C++ API
returns `None`, and the raw C launch returns `-1`. The same bound applies to
the explicit Idol APIs. The exact FP32 value is
`2**85 = 3.8685626227668134e25`.

The conservative bound accounts for D<=128, FP16 magnitudes below 65536,
K-centering and softmax range differences:

```text
FLT_MAX / (8 * 128 * 65536^2 * log2(e)) ≈ 5.36e25
accepted cap = 2^85 < that bound
```

Finite representation alone would not prevent intermediate score overflow.
The numerical accuracy observations below use normal attention scales; the
overflow-domain guard does not establish model quality at extreme accepted
scales.

`contiguous()` alone does not guarantee alignment for an already contiguous
offset view. A small conversion helper can preserve the raw API's contract:

```python
def hnd_fp16(x):
    y = x.to(dtype=torch.float16).contiguous()
    return y.clone() if y.data_ptr() % 16 else y
```

For flat Qwen layout `[B,S,H*D]`, first use
`x.view(B,S,H,D).permute(0,2,1,3)`, then convert with the helper.
Convert the result back with
`out.permute(0,2,1,3).reshape(B,Sq,H*D).to(original_dtype)`.
The model benchmarks include those conversions in their measured paths.
Unsupported requests must fall back using the original tensors and original
attention options.

The scalar/vec4/vec8 fused movement experiments were rejected because they
regressed measured operator latency. Production keeps PyTorch conversions.
See [the I/O experiment record](../experiments/v3_attention_io/README.md).

### Explicit Idol-only D64 attention

```python
out = hops.hip_idol_flash_attention(q, k, v, scale=None)
out = hops.hip_idol_sage_attention(q, k, v, scale=None)
```

These APIs are **noncausal D64 only** and are used by
`bench_idol_50step_ab.py --variant hip_flash_v3|hip_sage_v3`.
They share the FP16 HND, same-device, alignment, non-square and output contracts
above. Sq and Sk are both bounded by INT_MAX-127.

The Idol Flash kernel uses BN=128. Idol Sage retains the selected v2-compatible
INT8 arithmetic with inner-loop unroll2 and per-64-token scales; it does not
apply the generic Sage K-mean transform. The generic API continues to support
D64/D128 and causal operation independently. Passing D128 to an explicit Idol
API returns `None`.

The dedicated source and library are
[`src/rdna2_idol_attention_v3.hip`](../src/rdna2_idol_attention_v3.hip) and
`librdna2_idol_attention_v3.so`; the binding is in
[`src/rdna2_idol_cpp.inc`](../src/rdna2_idol_cpp.inc).

## 3. Streams, scratch and raw launch ABI

The C++ binding uses a device guard and the current PyTorch HIP stream.
Scratch belongs to a `(device, stream)` registry entry. A shared ownership lease
and mutex cover allocation and the complete launch sequence, including the
Split-K partial/reduction pair. Independent streams use independent storage.
The registry intentionally survives until process exit to avoid Tensor
destruction after HIP runtime teardown.

`hops.cpp_scratch_snapshot()` returns
`(device, stream, splitk_numel, q_i8_numel, k_i8_numel)` rows.
`hops.release_cpp_scratch()` clears cached registry ownership; it is a memory
management operation, not a benchmark acceleration knob.

The C ABI is available for controlled integrations that manage device memory
and stream lifetimes themselves:

| Library | Exported launch functions | Caller-owned scratch |
|---|---|---|
| `librdna2_diffusion.so` | `rdna2_int8_gemm_launch`, `rdna2_fused_convrot256_quant_launch` | INT32 Split-K workspace when requested |
| `librdna2_attention_v3.so` | `rdna2_flash_v3_launch`, `rdna2_sage_v3_launch` | Flash optional FP32 LSE; Sage INT8 Qq/Kq, FP32 Qs/Ks/Kmean |
| `librdna2_idol_attention_v3.so` | `rdna2_idol_flash_d64_v3_launch`, `rdna2_idol_sage_d64_v3_launch` | Flash optional LSE; Sage Qq/Kq/Qs/Ks |
| `librdna2_sage_flash_d64_v2.so` | Historical v2 exports | Retained baseline ABI |

With BH=B*H, generic Sage scratch shapes are `[BH,Sq,D]`,
`[BH,Sk,D]`, `[BH,ceil(Sq/64)]`, `[BH,ceil(Sk/64)]`, and
`[BH,D]`, respectively. Idol uses D64 and has no Kmean buffer.
Sage scratch pointers require 16-byte alignment. Flash LSE, when supplied,
has BH*Sq FP32 elements and requires four-byte alignment.
Q/K/V/output pointers require 16-byte alignment.

Raw signatures and argument order are authoritative in the HIP source and
C++ `extern "C"` declarations. Raw callers must retain storage, provide
correct sizes and avoid unsafe input/output/scratch aliasing. The PyTorch
wrapper handles allocation and lifetime on its supported path. No backward or
autograd implementation is supplied.

## 4. Build, ABI, provenance and rebuild rules

Build from the repository root while the local GPU job queue is idle:

```bash
export PYTHONDONTWRITEBYTECODE=1
QWEN_PY=~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python
PYTHON_BIN="$QWEN_PY" ./build.sh
"$QWEN_PY" -B bench/summarize_build.py
```

`build.sh` builds every `src/*.hip` for `gfx1030` and then builds the C++
extension. It rejects nonzero VGPR/SGPR spills, scratch or warnings. C++
compilation and linking require empty stderr. Imports never invoke a JIT build.

The actual-shape dispatch build in
[actual_shape_build.json](../results/v3_build/actual_shape_build.json)
contains **87 kernels**, all passing the resource gates. This named record
preserves that source/binary snapshot independently of a later
`final_build.json` regeneration:

| Source | Kernel entries |
|---|---:|
| `rdna2_diffusion.hip` | 67 |
| `rdna2_attention_v3.hip` | 14 |
| `rdna2_idol_attention_v3.hip` | 3 |
| `rdna2_sage_flash_d64_v2.hip` | 3 |

That record reports HIP compiler driver 7.15.0 and Ubuntu Clang 22.1.8 from
`/usr/bin/hipcc`, and G++ 15.3.0 for the C++ shim. The PyTorch environment
separately reports Python 3.12.14, torch
`2.12.0+rocm10.2.0a20261011`, torch HIP `7.17.26405`, and
`_GLIBCXX_USE_CXX11_ABI=True`. Compiler-driver and torch-runtime versions are
recorded separately.

The extension cache is keyed by Python cache tag, torch version and C++ ABI:

```text
src/_cpp_cache/<python-tag>-torch<version>-abi<0-or-1>/
    rdna2_hip_cpp<EXT_SUFFIX>
    manifest.json
```

Before the first extension load, the loader verifies the main C++ source,
`rdna2_idol_cpp.inc`, extension binary and linked HIP-library SHA values.
A stale or absent artifact raises an actionable rebuild error. Rebuild after
changing any of those inputs or the Python/torch ABI, and start a new Python
process before benchmarking the replacement binaries.

`RDNA2_HIP_BACKEND=cpp` is the default.
`RDNA2_HIP_BACKEND=ctypes`, selected before import, switches GEMM/ConvRot to
their retained diagnostic/compatibility wrappers. Concurrent host-thread calls
on the same stream are unsupported for the legacy Split-K path: its cached
workspace has no mutex covering the partial/reduction launch pair. The
production C++ backend has a per-stream mutex for that complete sequence.
Generic and Idol v3 attention continue to use C++; there is no implicit switch
to an alternate attention implementation.

```python
import json
import rdna2_hip_ops as hops
print(json.dumps(hops.library_metadata(), indent=2))
```

The metadata call does not load the extension or initialize HIP. It records
the legacy diffusion `so_*` keys plus per-library paths/SHA values, backend
selection, C++ manifest/path/actual binary SHA, runtime ABI, loaded-state
information and manifest-match flags. Hashes describe files currently on disk;
rebuilding at a process boundary keeps those files consistent with loaded
code.

`bench/summarize_build.py` additionally requires every source's resource log,
checks every kernel's explicit fields (missing fields fail), checks binary/log
freshness against the source, verifies C++ manifest hashes and actual zero-byte
compile/link stderr, and retains resource logs as tracked `.txt` artifacts in
[`results/v3_build/resource_logs/`](../results/v3_build/resource_logs/).
Its compiler probe is labeled as the current post-build environment, so run it
with the same compiler environment used for `build.sh`.

## 5. What the measured C++ overhead result means

[results/v3_cpp_dispatch.json](../results/v3_cpp_dispatch.json) compares the
actual C++ and ctypes GEMM APIs with identical preallocated INT8 inputs/scales,
FP32 output allocation and `separate_fma=True`. Imports, DSO loading and warmup
precede timing. There are seven randomized-order rounds, 32 calls per batch and
eight warmup calls per API. All three shapes passed byte/SHA equality with
`max_abs=0.0`.

| Shape (M,N,K) | ctypes host enqueue (µs/call) | C++ host enqueue (µs/call) | ctypes/C++ |
|---|---:|---:|---:|
| Small (64,128,64) | 11.267 | 3.684 | 3.059x |
| Deep Split-K (64,130,8192) | 12.978 | 5.802 | 2.237x |
| Qwen projection (2400,4096,4096) | 13.794 | 4.399 | 3.136x |

| Shape | ctypes GPU stream span (ms/call) | C++ GPU stream span | ctypes synchronized wall (ms/call) | C++ synchronized wall |
|---|---:|---:|---:|---:|
| Small | 0.011422 | 0.006096 | 0.011753 | 0.006426 |
| Deep Split-K | 0.107975 | 0.107671 | 0.108311 | 0.108020 |
| Qwen projection | 1.507241 | 1.506414 | 1.507840 | 1.507064 |

Host enqueue time includes output allocation and API guards, and excludes the
final synchronization. GPU event spans include possible gaps while the host
submits work; they are not isolated device-kernel durations. Synchronized wall
time includes the final event wait.

The shim reduces CPU submission time by about 55–68% on these cases. The small
operation benefits in completed latency. Deep Split-K and the Qwen projection
have essentially unchanged completed latency because GPU work dominates.
These numbers establish an API-overhead improvement; they do not establish a
comparable model E2E speedup. No dtype/layout conversion is included in this
GEMM comparison.

## 6. Selected GEMM schedule: measured and limited

The selected dispatch changes the LDS storage permutation and inner K-loop
schedule while preserving INT32 accumulation and both floating epilogues.
Only FP32/no-residual requests at these **seven** measured dimensions opt in:

| Shape (M,N,K) | Selected schedule |
|---|---|
| Qwen up (2400,24576,4096) | Existing LDS padding + unroll2 |
| Qwen down (2400,4096,12288) | XOR LDS + unroll4 |
| Qwen up (4964,24576,4096) | XOR LDS + unroll4 |
| Qwen down (4964,4096,12288) | XOR LDS + unroll4 |
| MOSS up (1061,16384,3072) | XOR LDS + unroll4 |
| MOSS up (3493,16384,3072) | XOR LDS + unroll4 |
| MOSS down (3493,3072,8192) | XOR LDS + unroll4 |

Other shapes, BK32, Split-K, FP16/BF16 and residual-fusion cases keep their
existing schedules. The XOR mapping is a bijective LDS rearrangement; it does
not change the values paired in a dot product.

### Initial combined dispatch

The first combined comparison in
[results/v3_gemm_adopted_dispatch.json](../results/v3_gemm_adopted_dispatch.json)
passed **48 guard entries**, including separate-FMA epilogues at real dimensions
with bias and scalar/per-column scales. Every measured shape was bitwise equal,
`max_abs=0.0`.

| Shape | Baseline (ms) | Selected dispatch (ms) | Speedup |
|---|---:|---:|---:|
| Qwen projection, M=2400 | 1.291075 | 1.290835 | 1.00019x |
| Qwen up, M=4964 | 15.356858 | 14.893088 | 1.03114x |
| Qwen down, M=4964 | 8.046971 | 7.732652 | 1.04065x |
| MOSS up, M=1061 | 1.727674 | 1.633354 | 1.05775x |
| MOSS down, M=1061, unchanged Split-K path | 0.925756 | 0.923117 | 1.00286x |

Those timing calls use FP32/no-bias/no-residual with
`separate_fma=False`; separate `True` checks cover the alternate epilogue.
The earlier isolated unroll2 improvement on the Qwen projection did **not**
reproduce as a meaningful gain in this combined run. The unchanged MOSS down
result is a control, not an optimized dispatch claim.

### Profile-led actual-shape extension

The retained
[Qwen profile](../results/v3_qwen_profile/profile_2_hip_full_sage_v3.json)
attributed 5.272 s of its instrumented 10.335 s denoiser event span to Direct HIP
GEMM (51.0%) and 2.968 s to attention (28.7%). The dominant MLP shapes were
M=2400, with 224 up and 224 down calls, versus 32 of each at M=4964.
M=2400 projection had 896 calls. These counts justified a bounded follow-up
using the already compiled baseline, unroll2 and swizzle+unroll4 variants.
The retained [MOSS profile](../results/v3_moss_profile/profile_2_hip_full_sage_v3.json)
recorded 168 calls each for M=3493 up/down; Direct HIP GEMM accounted for
1.974 s of its instrumented 4.635 s denoiser span (42.6%).
That motivated the two MOSS probes.

[results/v3_gemm_actual_shapes.json](../results/v3_gemm_actual_shapes.json)
records that four-shape probe: three randomized-order rounds and nine event
timings per variant per round. **All 48 guard entries passed** with bitwise
equality. Guards cover both epilogue policies, bias and scalar/per-column scales.

| Actual shape | Baseline (ms) | Selected candidate (ms) | Speedup | Candidate |
|---|---:|---:|---:|---|
| Qwen up (2400,24576,4096) | 7.685995 | 7.550595 | 1.01793x | unroll2 |
| Qwen down (2400,4096,12288) | 3.908402 | 3.749763 | 1.04231x | XOR LDS + unroll4 |
| MOSS up (3493,16384,3072) | 5.338169 | 5.015020 | 1.06444x | XOR LDS + unroll4 |
| MOSS down (3493,3072,8192) | 2.915124 | 2.798855 | 1.04154x | XOR LDS + unroll4 |

The actual-shape timing calls match each integration's epilogue policy:
Qwen `separate_fma=False`, MOSS `True`. MOSS up reaches **70.11 TOPS**
under the convention `2*M*N*K / event_seconds`. This is a measured operator
rate, not the hardware peak or a model E2E speedup. The production edit adds
only these four exact shape conditions to existing specializations; it does
not change arithmetic, epilogues, Split-K or residual/dtype restrictions.
The pre-SiTU 87-kernel build provenance is linked in section 4. A subsequent
production check and focused recheck determine the final schedule below.

### Production check and focused final decision

The nine-shape production comparison in
[results/v3_gemm_final_production.json](../results/v3_gemm_final_production.json)
passed **64 guard entries**. Qwen M2400 up/down measured 1.01164x/1.03320x,
MOSS M3493 up measured 1.07219x, Qwen M4964 up measured 1.03936x, and
MOSS M1061 up measured 1.05932x. Projection regressed by its aggregate median,
while the two longer-K down paths were near ties in that batched run.

The [round analysis](../results/v3_gemm_production_recheck_analysis.json)
found correct shape/SF dispatch and no Split-K bypass. Performance direction
changed between nine-sample rounds. No telemetry established a physical cause,
so a single bounded follow-up compared just the three uncertain shapes.

[results/v3_gemm_focused_recheck.json](../results/v3_gemm_focused_recheck.json)
uses 24 balanced ABBA/BAAB blocks, retaining every sample and pre/post bitwise
checks. The paired statistic compares each block's baseline median to its
production median; it is distinct from the ratio of whole-run medians.

| Shape | Paired median speedup | Blocks faster / 24 | Final decision |
|---|---:|---:|---|
| Qwen projection (2400,4096,4096) | 0.99842x | 11 | Remove unroll2; restore baseline schedule |
| Qwen down (4964,4096,12288) | 1.02230x | 22 | Retain XOR LDS + unroll4 |
| MOSS down (3493,3072,8192) | 1.02012x | 20 | Retain XOR LDS + unroll4 |

All six pre/post equality checks passed. The final dispatch therefore contains
seven shapes, with Qwen projection restored to the baseline. The small isolated
projection win is a rejected optimization, preserved in the experiment history.
These modest schedule gains remain separate from Flash/Sage and SiTU E2E gains.

The candidate history, failed variants and mathematical LDS explanation remain
in [experiments/v3_gemm_schedule/README.md](../experiments/v3_gemm_schedule/README.md).

## 7. Guards and reproduction

Only one local GPU workload may run at a time. The benchmark entry points
apply [the upstream read-only launcher](../bench/upstream_readonly.py), mount
the three labs read-only and route mutable runtime files into repository-owned
output directories. All integration changes are process-local.

Use a new output directory when repeating a measured run. Preserve the raw
JSON, generated images/PLY, baseline and failing attempts.

### Operator and boundary guards

After the build:

```bash
"$QWEN_PY" -B bench/test_guards.py
"$QWEN_PY" -B experiments/v3_attention_schedule/test_selected_idol.py --cpp --out results/reproduce_idol_selected_guards.json
```

The combined guard entry point retains the v2 guards and adds generic v3
D64/D128 shape tails, Sq!=Sk, causal cases, dtype/device/alignment rejection,
NaNs, zero scale, repeated outputs and stream scratch isolation. The selected
Idol guard also checks negative scale and byte equality with the selected
experimental kernels.

The frozen generic guard report
[results/v3_attention_guards.json](../results/v3_attention_guards.json) passed
36 result rows; its maximum recorded Flash NRMSE is 0.000268246 and Sage NRMSE
is 0.012809739. The explicit Idol report
[results/v3_idol_selected_guards.json](../results/v3_idol_selected_guards.json)
passed 23 rows, including C++/raw equality; its maxima are 0.000273883 and
0.012912383. These are the retained operator test cases, not a bound on all
possible model inputs.

### Wrapper and GEMM microbenchmarks

```bash
"$QWEN_PY" -B bench/bench_cpp_dispatch.py --out results/reproduce_cpp_dispatch.json
"$QWEN_PY" -B experiments/v3_gemm_schedule/bench_schedule.py --adopted-only --production --build-report results/v3_build/final_build.json --out results/reproduce_gemm_production.json
"$QWEN_PY" -B experiments/v3_gemm_schedule/bench_actual_shapes.py --out results/reproduce_gemm_actual_shapes.json
```

The production command checks source/library SHA against the selected build
report and records that report's path and SHA. It compares the seven selected
shapes plus the restored Qwen projection and unchanged MOSS Split-K controls
to the frozen baseline.
Use the report matching the current binary; after a rebuild the named historical
report may intentionally fail this check. `--build-report` defaults to
`results/v3_build/final_build.json`. The actual-shape probe uses only the
retained isolated candidate libraries.

For the earlier adopted-source snapshot, omit `--production` and
`--build-report`. Its source/build SHA is embedded in the result. Rebuilding
that snapshot from the current production source is CPU-only:

```bash
"$QWEN_PY" -B experiments/v3_gemm_schedule/build_adopted.py
```

### Qwen and MOSS E2E

```bash
MOSS_PY=~/DevSpace/moss-image-rdna2-lab01/.venv/bin/python

"$QWEN_PY" -B bench/bench_qwen_e2e.py --out results/reproduce_qwen_960x640 --steps 8 --modes warm,base,hip_gemm,hip_gemm_nocache,hip_full,hip_full_flash_v3,hip_full_sage_v3,base
"$MOSS_PY" -B bench/bench_moss_e2e.py --out results/reproduce_moss_512 --workflow sft_fast4_int8_512.json --modes warm,base,hip_gemm,hip_gemm_nocache,hip_full,hip_full_flash_v3_situ,hip_full_sage_v3_situ,base
"$MOSS_PY" -B bench/bench_moss_e2e.py --out results/reproduce_moss_768x1152 --workflow sft_fast4_int8_768x1152.json --modes warm,base,hip_gemm,hip_gemm_nocache,hip_full,hip_full_flash_v3_situ,hip_full_sage_v3_situ,base
```

Qwen also accepts repeated `--reference-image`, `--resolution`,
`--prompt-file` and `--negative-prompt`. Keep references and prompt metadata
identical to the target report. A text-readability prompt should not simultaneously
put “text” in the negative prompt. `--dry-run` validates/stages the graph without
loading the model or executing the GPU.

Use `--profile` for diagnostic event attribution only. Profile wall times
include measurement instrumentation and are not the timing runs used for a
speed claim.

Qwen also offers opt-in `--trace-split` for investigating baseline
reproducibility. Used alone, it records the original `attention_split` memory
query, derived and final query-slice counts, shapes and any OOM retry per run,
without changing the returned memory value. The memory wrapper is scoped to the
original attention call and restored in `finally`. The harness saves
latent/image tensor SHA for every successful run, including warmup.

For an explicitly controlled accuracy comparison, add
`--split-memory-cap-mib 2560`. This option defaults off and automatically
enables tracing. Only the original `attention_split` memory answer is capped
to `min(original_free, cap)`; other callers are unchanged and any remaining
tuple members are preserved. The trace records original/effective free bytes,
the original hypothetical step count, effective initial steps and actual final
steps. Values below the cap remain unchanged, so inspect the recorded slices
and first/end-base SHA rather than assuming the option guarantees stability.

The selected 2560 MiB cap accounts for the upstream splitter's divisibility
rule. At the two-reference shape Sq=3420, the largest dividing power of two
is 4. A 1024 MiB cap would request 16 steps, but upstream
`Sq % steps != 0` then returns to a full Sq=3420 query slice. That cap was
rejected before the final GPU accuracy run. With effective free memory equal
to 2560 MiB, the expected decisions are:

| H=32 FP32 score shape | Expected steps | Expected query slice |
|---|---:|---:|
| Sq=3420, Sk=6890 | 4 | 855 |
| Sq=3456, Sk=10539 | 8 | 432 |
| Sq=3456, Sk=3464 | 2 | 1728 |

These are expected values from the recorded shapes and the original
`3 * score_bytes` memory heuristic. The final trace must confirm stable
actual steps/slices across modes, including any original free-memory value
below the cap or OOM retry. Matching first/end-base and exact-mode latent/image
SHA remain required. The earlier 1024 MiB CPU unit cases validate cap mechanics;
they do not endorse that cap for the non-divisible Sq=3420 model shape.

Case metadata and every run row mark `diagnostic_split_control`, the cap,
and `timing_not_for_speedup=True`. **Capped runs are accuracy diagnostics;
do not use their wall times for a speed claim against the default baseline.**
Pure observation trace timings are also diagnostic. The retained
[CPU validation](../results/v3_qwen_split_memory_cap_cpu_validation.json)
checks default-off behavior, exact original answer identity without a cap,
tuple handling, one original query per query, scope/exception restoration,
OOM-step observation and no retained tensor-like frame cycle.

An earlier large two-reference run had warmup and final-base RGB pixels
identical while its first base differed; the retained
[CPU audit](../results/v3_qwen_final_1152x768_2ref_text/cpu_repro_audit.json)
found identical request graphs apart from output names. Memory-dependent split
selection is a hypothesis to test with the trace, not a proven explanation in
that earlier record. Establish a stable matching base before attributing its
output difference to an attention variant or declaring an exact-mode failure.
Do not silently change the baseline split policy or relax the exact gate.

### Idol 50-step E2E

```bash
IDOL_PY=~/DevSpace/idol-rdna2-lab01/.venv/bin/python

"$IDOL_PY" -B bench/bench_idol_50step_ab.py --variant hip_flash_v3 --steps 50 --render-protocol historical_448 --out results/reproduce_idol_flash_v3
"$IDOL_PY" -B bench/bench_idol_50step_ab.py --variant hip_sage_v3 --steps 50 --render-protocol historical_448 --out results/reproduce_idol_sage_v3
```

For an exact saved condition image, pass the report's `--prepared-input`,
`--reference-input` and `--reference` paths. The prepared-input file must be
the matching saved RGB1024 image; the harness labels this timing scope
`prepared_input_replay`. Do not combine that scope with full preprocessing
wall times. If testing `--condition-cache`, use matched baseline/cache settings
and preserve the recorded cache statistics. Attention acceleration, immutable
condition reuse and preprocessing are separate contributions.
