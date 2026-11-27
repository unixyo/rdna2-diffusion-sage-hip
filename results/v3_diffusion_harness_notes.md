# Diffusion profiling and Qwen multi-reference harness update

## Profile interpretation

`bench/diffusion_profile.py` instruments one complete KSampler call using nested CUDA events. Child time is subtracted from the enclosing category, so wrapped prologue and Direct HIP GEMM intervals are not added a second time to int8_linear_overhead. The original Triton GEMM remains inside int8_linear_overhead in base mode. Fused norm/RoPE is a combined category. The unclassified remainder includes unwrapped GPU work, host dispatch gaps, layouts and sampler/load work.

These are diagnostic event envelopes, not profiler-trace sums of kernel-active time. CUDA events on one stream may include dispatch gaps; asynchronous operations on other streams may overlap. Instrumented wall times are not speed claims. The harness now stores profile aggregation/JSON time separately as wall.profile_postprocess, outside wall.denoise.

Shape metadata is model-specific:

- Idol attention accepts packed [B,S,3,H,D] or separate [B,S,H,D].
- Qwen optimized_attention receives [B,S,H*D] and an explicit head count.
- MOSS SDPA receives [B,H,S,D].
- GEMM callable records report M/N/K, input width before activation, dtypes and call count. Nested callable counts are not additive; Direct HIP attempts must be interpreted with the separate harness hit/fallback counters.

A CPU-only parser test covers packed Idol, non-square Qwen, non-square MOSS and an INT8 GEMM. Raw result: [v3_profile_metadata_cpu_check.json](v3_profile_metadata_cpu_check.json). Actual model profiling remains a separate GPU run.

## Qwen two-reference and readability case

New optional arguments:

```
--reference-image NAME [NAME ...]       repeatable; 1..16 references
--prompt TEXT                          mutually exclusive with --prompt-file
--prompt-file UTF8_FILE
--negative-prompt TEXT
--dry-run                              only stages inputs and writes the graph
```

An omitted reference list keeps the historical `reference_01.png`. Bare filenames resolve under the existing rehearsal scripts/input directory. Explicit absolute paths can select any existing reference. Images are copied without pixel edits into the run's repo-owned input directory; original files are not changed. `case.json` stores paths, SHA-256, source dimensions, requested prompt/negative prompt, seed/steps and descriptive upstream resize geometry. The API graph uses explicit `images.image_1`, `images.image_2` slots and independent LoadImage nodes.

The inspected rehearsal input folder contains only reference_01.png (960×640, SHA-256 eb1a980e3698c498ed97958e84ec68e45e47527c75782fa27a6528903cd53be8). A second existing source used by the CPU graph check is the lab's inputs/reference_02.png (409×1516, SHA-256 ea0beab7502ff250b1cfb83583e67e3ee23008c2b9183e27afcc4546cec49a47). Its violet/silver/lavender palette supplies the second reference cue; the first image supplies the two-character identities/composition.

The saved `bench/prompts/qwen_two_ref_text.txt` asks for a large front-facing sign reading exactly NIGHT LIBRARY / OPEN 21:00. The readability case explicitly overrides the old negative prompt, which otherwise includes the word text.

```bash
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B bench/bench_qwen_e2e.py \
  --out results/qwen_two_ref_text \
  --resolution 944 \
  --reference-image reference_01.png ~/DevSpace/qwen-image-21-rdna2-lab01/inputs/reference_02.png \
  --prompt-file bench/prompts/qwen_two_ref_text.txt \
  --negative-prompt 'low quality, blurry, deformed hands, extra fingers, watermark' \
  --modes warm,base,hip_flash_v3,hip_sage_v3,base
```

The upstream nodes_qwen.py resize formula gives 1152×768 for the first image at resolution 944, and 480×1824 for the second. This is descriptive geometry only: actual output dimensions and attention Sq/Sk must be taken from the produced PNGs and runtime counters. In particular, no S=7168 assumption is substituted for observed shapes.

The CPU dry-run graph and source copies are retained in [v3_qwen_2ref_dry_run](v3_qwen_2ref_dry_run). No server or GPU was started by that check, and its artifacts are not generation/quality results.
