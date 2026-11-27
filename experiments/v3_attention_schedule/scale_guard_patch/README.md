# Attention scale-domain correction

Status: applied after root confirmed the GPU queue had ended. The complete rebuild, expanded production guards, and strict normal-input parity all passed. The source/binary snapshot and before/after hashes are preserved in prepatch/ and apply_manifest.json.

Accepted scale is finite with absolute value at most 2^85 = 3.8685626227668134e25. This exact FP32 power of two is below FLT_MAX/(8*128*65536^2*log2(e)). The factor-eight envelope leaves room for centered K, score subtraction, and rounding. Idol's finite -1e30 sentinel is replaced by -INFINITY; general attention already uses -INFINITY.

## Reproduce the recorded application

```bash
python3 -B experiments/v3_attention_schedule/scale_guard_patch/apply.py --apply-after-queue
```

The script is a one-time replay against the preserved prepatch hashes; the current already-patched tree intentionally fails those preconditions. Without --apply-after-queue it only validates expected hashes and prints the plan. It does not change production files. On apply it first preserves original sources, raw HIP binaries, and C++ ABI manifests/modules in prepatch/, then atomically replaces each planned file and writes apply_manifest.json with before/after SHA-256.

Completed validation:
1. Whole HIP/C++ build: 87 kernels with zero VGPR/SGPR spills, zero scratch, zero warnings; C++ stderr zero bytes. [Build result](../../../results/v3_build/post_scale_build.json).
2. bench/test_guards.py passed, including all 36 production-only scale boundary cases. [Boundary results](../../../results/v3_attention_scale_guards.json).
3. test_scale_patch_parity.py passed all 16 strict bitwise old/new comparisons for D64/D128, causal/non-square, actual Qwen shape, MOSS1061, and Idol12294; max_abs=0.0. [Parity results](../../../results/v3_scale_patch_normal_parity.json).
4. Final model E2E checks use unchanged ordinary default scales and remain separately recorded by the root GPU queue.

The scale test rejects the next FP32 value above 2^85 and both signs of FLT_MAX through C++ and raw launchers. At the accepted boundary it verifies the finite, constant-logit uniform result for Q=65504, K=-65504, both scale signs, general D64/D128, and dedicated Idol D64. Its CPU proof also records why the old small-Q/K plus FLT_MAX input overflowed only the precomputed base-2 scale.

Production/source/compiler schedules are otherwise unchanged. An output difference on normal parity is a failed gate, not an allowed numerical tolerance.

## Shareable text-log archive

Git ignores the original `*.log` build files. The logs referenced by the experiment index are preserved byte-for-byte as adjacent `.txt` files; original `.log` files remain unchanged. [Archive paths and SHA-256 verification](../../../results/v3_shared_text_logs.json) map every archived original to its versionable copy. Build JSON keeps its original local log paths and hashes; use this map when reading a fresh clone.

Shared libraries (`*.so`) and objects (`*.o`) are rebuild-only local artifacts, including binaries in snapshot directories. They are not added to Git. Rebuild using the recorded source/compiler/build script; the committed build JSON, source hashes and archived text logs are the portable evidence.
