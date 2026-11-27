# Idol v3 profiling and baseline reproduction investigation

Date: 2026-11-27. This records intermediate evidence, including failed comparisons. GPU runs are serialized by the main worker; all reproduction and image/PLY comparisons below were CPU-only.

## Full 50-step Sage v2 profile

Source: [v3_idol_sage_v2_profile/denoiser_profile.json](v3_idol_sage_v2_profile/denoiser_profile.json).

The diagnostic run used 50 steps, CFG 3, 262144 Gaussians, seed 42, and the official lunchbox source image. It completed 100 denoiser forwards and PLY validation. Profiling inserted nested CUDA events around denoiser regions and subtracts child inclusive time to report exclusive category totals. Its wall time is **not a speedup benchmark**.

| Exclusive category | GPU milliseconds | Share |
| --- | ---: | ---: |
| Attention | 62878.126 | 62.2768% |
| Linear | 27216.515 | 26.9562% |
| Norm | 4311.295 | 4.2701% |
| RoPE | 3859.174 | 3.8223% |
| MLP activation | 736.215 | 0.7292% |
| Unclassified denoiser work | 1964.252 | 1.9455% |
| Total | 100965.576 | 100% |

The measured denoising wall time with instrumentation was 100.987389 seconds. Attention accounted for 2800 calls; linears 20600, norms 22600, RoPE regions 8400, MLP activation regions 2900. An optimization restricted to a fraction of the remaining work needs an uninstrumented full-run comparison to establish a gain.

## Renderer protocol recovery

The first run used the upstream renderer defaults (448 square, pitch 15 degrees), then attempted to compare against the lab's saved official images (512 square). The comparison correctly rejected different dimensions. Generation and finite 262144-point PLY validation had already completed.

Two distinct historical protocols exist:

- The original v2 report's 0.385/0.412 visual gates used `forgem/rdna2-hip-kernels/results/idol_50step_ref_triton/preview`: 448 square, pitch 15 degrees.
- The lab's `outputs/triton_rdna2_full50_20261103/preview` uses 512 square, pitch 14 degrees.

Both use 8 views at yaw 0,45,...315, radius 2.5, FOV 34, background 27 and X-axis 180-degree flip. No images were resized to pass comparisons.

A CPU rerender of the official Triton PLY at 512/pitch15 differed from its saved views (mean RGB difference 1.12804/255). This failed attempt is retained in [v3_idol_reference_render_reproduction](v3_idol_reference_render_reproduction).

Rerendering at 512/pitch14 reproduced **all eight reference images pixel-for-pixel**, mean RGB difference 0, recorded in [v3_idol_reference_render_reproduction_pitch14/reproduction.json](v3_idol_reference_render_reproduction_pitch14/reproduction.json). The renderer source SHA-256 is `fd0d23a642f35856117f1314af48c6c7f348f974181feb3506b98f622c840592`, and old/new CPU executable SHA-256 is `b2707524a3ee520f566361c9e55eae4351b9c22b198e9c3d1f1ba5ca37dfdb23`.

The benchmark now explicitly selects `--render-protocol historical_448` (default) or `official_512`, writes all parameters to render_config.json, and never resizes reference images.

## Sage v2 did not reproduce its historical visual result

The new profiled PLY is valid and finite but is not identical to the original v2 PLY:

- Historical Sage v2 PLY SHA-256: `231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae`.
- Current profiled Sage v2 PLY SHA-256: `9469b70a196c5c057e0d904eef088b4aa8f049b44924a648659d9b889cb35770`.

[The diagnostic JSON](v3_idol_reproduction_diagnostic.json) contains all PLY field differences. Vertex-order x/y/z RMSE is 0.066783/0.046120/0.064242. These values compare corresponding serialized point slots; they are not a nearest-neighbor geometry metric.

Using the *same historical 448/pitch15 views*:

| Candidate | Mean RGB difference /255 | Sage threshold 0.45 |
| --- | ---: | --- |
| Historical saved Sage v2 | 0.411743578 | Pass |
| Current profiled Sage v2 | 0.651808344 | Fail |
| Current vs historical Sage v2 | 0.643174149 | Diagnostic only |

The new profiled PLY also fails against official 512/pitch14 views with 0.660907585/255. Camera recovery therefore did not explain away the failed current result.

## The prepared conditioning image changed

[Input diagnostic](v3_idol_input_diagnostic.json) found that historical Flash v2, Sage v2, and official Triton use exactly the same RGB1024 prepared image. The current profile's prepared image differs:

| Image | File SHA-256 |
| --- | --- |
| Historical three runs | `53c4d5f6b973aae942e333cd29396da592d8f0e696005c5b8f61686ec275deca` |
| Current profile | `3f032709bbc1093eef3e6a4afa1c79ac56ab84a483bea95a664742d93fb53cc9` |

The difference is small but real: RGB RMSE 0.039752212 in 0..255 units, maximum channel difference 3, and 99.880600% of channels equal. It is a **conditioning-input confounder**, so the current 0.6518 error cannot be attributed solely to attention arithmetic.

The upstream pipeline runs FP16 BiRefNet before setting the diffusion seed. This benchmark redirects MIOpen caches and explicitly disables two known problematic solvers; the old runner used its earlier environment/cache state. A change of convolution selection is a plausible cause of the mask difference, but it has **not** been isolated by a GPU A/B test.

Both old and current D64 v2 HIP source files have SHA-256 `7428f441206d8e2d70406f3738d14ef709a0dbd2806f7f06fdda91c6b6ed164d`. Shared-library file hashes differ. [Device-code diagnostics](v3_idol_sage_v2_device_code.json) show the old library was built with AMD clang/LLD 23.0.0git, whereas the current library uses Ubuntu clang/LLD 22.1.8. Embedded GPU .text grew from 19648 to 19968 bytes and its hash changed. The original AMD clang23 compiler is still available at `~/DevSpace/rocm10-gfx1030/install/bin/hipcc`; a CPU-only `--version` probe matched commit `8f497e0992fb7513f7f78a6f6b6f1056c375e961` without changing the environment. Thus the compiler/device code, in addition to prepared input, is a real reproduction confounder; changed arithmetic still requires GPU measurement. [Full section diagnostics](v3_idol_sage_v2_binary_sections.json) retain the raw hashes.

## Controlled reference and candidate protocol

The benchmark now supports `--variant triton_ref` and `--prepared-input PATH`. The latter returns a copy of an already-prepared RGB1024 PNG at the original pipeline's preprocessing boundary. It does **not** crop, resize, filter or alter the image. The upstream pipeline still executes its original uint8-to-FP32 conversion, division by 255, seed placement, image encoder, diffusion-noise draws, denoising and decoding.

Prepared-input runs explicitly record `timing_scope=prepared_input_replay` and `preprocessing_included=false`; their total wall time excludes BiRefNet/crop/resize processing and must not be represented as full image-to-PLY wall time. The actual 50-step denoiser wall time remains directly measurable.

A fresh Triton reference and candidates can use the same historical prepared PNG, then compare under the historical 448 protocol. The tool records both candidate/reference input pixel hashes and refuses to accept a 50-step candidate if they differ or the reference input is unknown. A newly generated reference is marked reference_generation, not its own accuracy pass. No error threshold is relaxed.

Example (GPU runs must be serialized):

```bash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python -B bench/bench_idol_50step_ab.py \
  --variant triton_ref --steps 50 \
  --prepared-input ~/DevSpace/idol-rdna2-lab01/outputs/triton_rdna2_full50_20261103/obj-lunchbox_input.png \
  --out results/v3_idol_triton_ref_fixed_input
```

Candidates use the same prepared input and `--reference results/v3_idol_triton_ref_fixed_input/preview`. They still require a valid finite 262144-point PLY and Flash/Sage mean RGB thresholds 0.40/0.45.

The fresh fixed-input Triton 50-step run is now complete: [bench_meta.json](v3_idol_triton_ref_fixed_input/bench_meta.json). Denoising took **263.279398 seconds** and the prepared-input pipeline wall time was **287.119976 seconds** (preprocessing excluded). Its PLY SHA-256 is exactly the historical `d20cee347e7abea515762a184ccd80554d3b5c54832b017e9bb3e8fc9df9a9a0`, all 262144 Gaussians are finite, and all eight 448/pitch15 PNGs are pixel-identical to the historical Triton reference (mean difference 0). This validates the replay/normalization/seed/render protocol and establishes a matched current reference. It does not by itself isolate the two Sage-v2 confounders.

## Exact condition-context reuse candidate

`bench/idol_condition_cache.py` memoizes the timestep-independent condition projections, two condition RoPE computations, and two unmodulated context-refiner blocks. It calls the original denoiser body and original module implementations on cold entries. Conditional and zero unconditional inputs occupy separate entries. The 50-step CFG3 path is expected to need 2 misses and 98 hits, subject to the real-run stats.

The cache is opt-in (`--condition-cache`) and process-local. Its key guards model identity, model/input tensor versions, device, dtype, dimensions/strides/storage offset, current stream, autocast/matmul settings and backend identity. It only activates for eval/no_grad with finite input/output and versioned tensors; ordinary in-place mutation invalidates entries. Training, inference-mode tensors lacking versions, or unsupported shapes bypass the cache. Output mutation is checked, and entries are cleared at the sampling lifecycle boundary. Direct `.data` mutation is outside the explicitly immutable contract.

The exact GPU test `bench/test_idol_condition_cache.py` compares cold/hit outputs bit-for-bit with uncached outputs, tests conditional/unconditional separation and input/model version invalidation, and records SHA-256/max_abs. CUDA-event measurements of cold context construction quantify its potential budget. The full-model GPU gate is now **PASS**: [v3_condition_cache_exact.json](v3_condition_cache_exact.json). All seven conditional/unconditional/cold/hit/input-mutation/model-version comparisons have bitwise-equal latent and camera outputs with max_abs=0.0. The test recorded 4 misses, 3 hits, 2 entries, 160.195313 MiB of retained outputs, and a successful lifecycle clear. Four cold builds totalled 67.816319 ms, or 16.954080 ms per cold forward. Reusing 98 such branches suggests a roughly **1.66-second gross budget** for a 100-forward sampler before cache/guard overhead; this is a budget estimate, not measured 50-step speedup. The later uninstrumented combined schedule-plus-cache runs passed the original visual gates: Flash BN128 plus cache 114.350836 seconds (0.385864262/255), and Sage unroll2 plus cache 99.315064 seconds (0.411743578/255). Both recorded 98 hits/2 misses. These measure the combined path, not cache-only savings; complete evidence is in [V3_E2E_EVIDENCE.md](V3_E2E_EVIDENCE.md).

## Fixed-input Sage reproduction completed

[Current Sage v2 with the historical prepared input](v3_idol_sage_v2_fixed/bench_meta.json) denoised in 101.904621 seconds and reproduced the historical Sage PLY SHA-256 231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae exactly. Its mean eight-view RGB difference is 0.411743578/255, passing the unchanged 0.45 gate. [The unroll2 plus condition-cache candidate](v3_idol_sage_unroll2_cache/bench_meta.json) produces the same PLY bytes and all eight PNG hashes. Current compiler output therefore reproduces this historical result under matched input; its different library hash does not establish an arithmetic regression. The original mismatched-input/profile failure remains preserved above.
