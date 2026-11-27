# Attention I/O fusion experiments

These candidates are isolated from production `src/` and its shared libraries.
They change dtype/layout movement only. All attention arithmetic uses the existing
`rdna2_flash_v3_launch` and `rdna2_sage_v3_launch` ABI.

## Implementations

- **scalar**: one HIP launch packs Q/K/V into contiguous FP16 HND and one launch
  converts the HND result to the requested FP32/BF16/FP16 HND or flat NHD layout.
- **vec4 / vec8**: 4 or 8 elements per thread, aligned float4 input loads,
  packed half stores, vector output stores, compile-time D64/D128 indexing.
  Q/K/V tile ranges are concatenated so non-square attention launches no empty
  Q tile region. Arbitrary nonnegative input strides, storage offsets and
  broadcast strides retain a scalar-load fallback.
- Already contiguous, aligned FP16 HND inputs and FP16 HND outputs bypass the
  corresponding movement kernels.
- Each extension has per-device/per-stream scratch with launch-scoped locking.
  Vector modules and HIP kernel namespaces are distinct to prevent symbol
  interference during A/B comparisons.
- FP16 and BF16 conversions use the same HIP intrinsics selected by the installed
  PyTorch c10 Half/BFloat16 headers. No alternate rounding or arithmetic is used.

## Build and owner-run GPU validation

CPU-only builds, with stdout/stderr and SHA manifests retained:

```bash
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B experiments/v3_attention_io/build.py
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B experiments/v3_attention_io/build_vectors.py
```

Each HIP candidate compiled 18 kernels with zero VGPR/SGPR spills, scratch and
warnings. Both vector pack variants preserve 16 waves/SIMD compiler occupancy.
C++ builds used `-Wall -Wextra -Werror` and produced zero stderr bytes.

Only the root GPU owner may execute these, sequentially:

```bash
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B experiments/v3_attention_io/test_bench.py --variant scalar
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B experiments/v3_attention_io/test_bench.py --variant vec4
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B experiments/v3_attention_io/test_bench.py --variant vec8
```

The script applies the repository's upstream read-only launcher. It tests actual
byte parity for packing, unpacking and complete Flash/Sage calls, including
FP16/BF16's complete 65,536 input bit patterns, FP32 special values, non-square
attention, causal/zero/negative scales, noncontiguous and offset views, and
independent stream scratch. Microbenchmarks include the observed Qwen H32 shapes
Sq2400/Sk2408 and Sq2400/Sk4964, as well as square reference shapes.

Default result paths are variant-specific:

- `results/v3_attention_io.json`
- `results/v3_attention_io_vec4.json`
- `results/v3_attention_io_vec8.json`

A result `pass: true` means conversion/attention contracts passed. It does **not**
mean a performance win or approval for production. Full model E2E remains required.

## Observed scalar result: reject for performance

Source: `results/v3_attention_io.json`. All 64 guard groups passed with byte parity.

| Shape / mode | Existing conversion (ms) | Scalar fused I/O (ms) | Speedup |
|---|---:|---:|---:|
| Qwen 2400x2408 Flash | 6.705 | 8.016 | 0.836x |
| Qwen 2400x2408 Sage | 5.794 | 7.013 | 0.826x |
| Qwen 2400x4964 Flash | 13.729 | 15.523 | 0.884x |
| Qwen 2400x4964 Sage | 11.701 | 13.539 | 0.864x |
| MOSS 1061 Flash | 1.105 | 1.227 | 0.901x |
| MOSS 1061 Sage | 1.053 | 1.136 | 0.927x |
| Idol 4096 Flash (I/O bypass) | 4.026 | 4.027 | 1.000x |
| Idol 4096 Sage (I/O bypass) | 3.402 | 3.401 | 1.000x |

Scalar I/O fusion must not be adopted. Vector4/vector8 were introduced to test
whether vectorized loads/stores and fewer CTAs can recover the intended bandwidth
saving. Their GPU results below reject both vector variants as well.

## Observed vector results: reject both variants

Sources: `results/v3_attention_io_vec4.json` and
`results/v3_attention_io_vec8.json`. Both completed all 64 guard groups with
byte parity. The timings below compare each candidate with the reference
measured in its own run; the two runs are not pooled.

| Shape / mode | Vec4 reference (ms) | Vec4 fused (ms) | Vec4 speedup | Vec8 reference (ms) | Vec8 fused (ms) | Vec8 speedup |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 2400x2408 Flash | 6.858 | 7.949 | 0.863x | 6.785 | 7.919 | 0.857x |
| Qwen 2400x2408 Sage | 5.991 | 6.912 | 0.867x | 5.748 | 6.903 | 0.833x |
| Qwen 2400x4964 Flash | 13.827 | 15.345 | 0.901x | 13.792 | 15.398 | 0.896x |
| Qwen 2400x4964 Sage | 11.753 | 13.353 | 0.880x | 11.724 | 13.398 | 0.875x |
| Qwen 2656 Flash | 8.335 | 9.583 | 0.870x | 8.291 | 9.431 | 0.879x |
| Qwen 2656 Sage | 7.239 | 8.612 | 0.841x | 7.203 | 8.416 | 0.856x |
| Qwen 7168 Flash | 55.520 | 56.747 | 0.978x | 55.289 | 56.945 | 0.971x |
| Qwen 7168 Sage | 44.570 | 46.176 | 0.965x | 44.348 | 46.143 | 0.961x |
| MOSS 1061 Flash | 1.083 | 1.094 | 0.990x | 1.083 | 1.118 | 0.969x |
| MOSS 1061 Sage | 1.062 | 1.075 | 0.987x | 1.063 | 1.089 | 0.977x |
| MOSS 4500 Flash | 16.169 | 17.844 | 0.906x | 16.173 | 17.823 | 0.907x |
| MOSS 4500 Sage | 13.126 | 14.891 | 0.881x | 13.183 | 14.886 | 0.886x |

The approximately unchanged Idol FP16 HND case bypasses both conversion kernels
and is not evidence for I/O fusion. Vectorization removed scalar indexing costs
without producing a useful operator speedup. These measurements do not isolate
one hardware cause, so no bandwidth or cache explanation is claimed as proven.

**Decision: reject scalar, vec4 and vec8 for production.** All three retain their
source, build logs, manifests and original JSON for reproducibility. Production
keeps the existing PyTorch conversions; no full-model E2E gain is claimed for
these candidates.

## First harness failure, preserved

The first GPU attempt failed in the **reference helper**: an already contiguous
FP16 offset view retained its unaligned storage pointer after
`.to(float16).contiguous()`, so the strict production raw attention API correctly
returned `None`. The reference helper now clones only such misaligned reference
buffers; candidate input support and accuracy checks were not weakened.

Original failure evidence is preserved byte-for-byte:

- `results/v3_attention_io_failure_001.json`
- `results/v3_attention_io_failure_001.stdout.txt` (0 bytes)
- `results/v3_attention_io_failure_001.stderr.txt` (994 bytes)

The subsequent scalar run passed the conversion guards and exposed the real
performance regression shown above.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
