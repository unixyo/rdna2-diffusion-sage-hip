# RDNA2 gfx1030 Direct HIP Diffusion & Sage/Flash Attention — v3

Direct HIP Wave32 inference kernels for the local AMD Radeon RX 6900 XT, covering **Qwen-Image-2.1**, **MOSS-Image**, and **Idol 3DGS**.

The final integrated build contains **89 kernels with zero VGPR spills, SGPR spills, scratch, and compiler warnings**. The ABI-specific PyTorch C++ extension compiles and links with **zero stderr bytes**. The original guard suite is preserved and extended with D64/D128, non-square, tail, causal, NaN, alignment, scale-boundary, repetition, and stream tests.

**[Full v3 report](results/V3_REPORT.md)** · [API and exact/approximate contracts](docs/V3_API.md) · [Attention mathematics and layout](docs/V3_ATTENTION_DESIGN.md) · [Experiment and failure index](results/V3_EXPERIMENT_INDEX.md) · [Original handoff](HANDOFF_FOR_GPT6PRO.md)

## Changes

- New **D128/D64 Flash**: FP16 fdot2 QK/PV, FP32 online-softmax state and accumulation, BM128/BN64. No global quadratic score matrix.
- New **general Sage**: FP32 K-mean smoothing, per64-block INT8 QK using sdot4, FP16 PV. Centered K is not materialized as FP16.
- **Default C++ PyTorch shim**: current-device/current-stream execution, per-stream owned scratch and mutex, ahead-of-time ABI/source/library verification.
- **Exact GEMM**: seven measured FP32/no-residual shape dispatches using selected unrolling and XOR LDS layout. Existing FP32 epilogue and Split-K arithmetic are preserved.
- **MOSS SITU fusion**: hidden/gate activation, regular H256 rotation, and rowwise INT8 quantization in one prologue, enabled only by explicit approximate *_situ modes.
- **Dedicated Idol D64 v3**: Flash BN128 and Sage unroll2, plus optional exact immutable-condition caching.

The three upstream lab directories are protected by read-only mounts. E2E benches inject changes inside their own processes and write their outputs here. GPU jobs are run one at a time.

## Latest measured model runs

These are synchronized **full denoising** times, not attention microbenchmarks. Diffusion candidate figures are means of both recorded repeats. The same-session hip_full control uses the current common GEMM/shim with its earlier attention/prologue configuration; it is not a separate rebuild of the v2 tag.

| Workload | Same-session control | v3 Flash | v3 Sage |
|---|---:|---:|---:|
| Qwen 960×640, 8 steps | hip_full 12.1722 s | **10.6435 s** (10.5645, 10.7226) | **10.8859 s** (11.3344, 10.4374) |
| MOSS 512², 4 steps | hip_full 1.2715 s | **1.0655 s**, with SITU | **1.0715 s**, with SITU |
| MOSS 768×1152, 4 steps | hip_full 5.6589 s | **4.0361 s**, with SITU | **3.8337 s**, with SITU |
| Idol, fixed input / 50 steps | v2 Flash 118.0088 s / Sage 101.9046 s | **114.5470 s**, with condition cache | **98.8262 s**, with condition cache |

MOSS 768×1152 Sage+SITU reduces denoising time by **32.25%** versus its same-session hip_full control. The latest Qwen Sage samples vary enough that this run does **not** establish Sage as faster than Flash. Earlier measurements are retained separately.

Whole-request means for Qwen Flash/Sage are **13.6138 / 13.9897 s**, MOSS 512 **1.2121 / 1.2120 s**, and MOSS 768×1152 **4.5408 / 4.3166 s**. They include API completion polling. Raw denoise, VAE, request wall, and all repeat values are preserved.

Idol's prepared-input pipeline is **142.5762 s Flash / 119.2445 s Sage**. Flash's pipeline became slower despite its faster denoiser; Sage improved both. The report states these different scopes explicitly.

Native final raw data: [Qwen](results/v3_qwen_native_final_960x640/runs.json), [MOSS 512](results/v3_moss_native_final_512/runs.json), [MOSS 768×1152](results/v3_moss_native_final_768x1152/runs.json), [Idol Flash](results/v3_idol_flash_v3_final/sample_metrics.json), [Idol Sage](results/v3_idol_sage_v3_final/sample_metrics.json).

## Accuracy and modes

| Track | Mode/API | Contract |
|---|---|---|
| Exact GEMM | hip_gemm, hip_gemm_nocache | FP32 max_abs=0.0; final Qwen/MOSS latent and image SHA equality passed |
| Unquantized-QK Flash | hip_flash_attention, hip_idol_flash_attention | NRMSE ≤0.001 against an FP32 reference using the same FP16 inputs; FP16 rounding still applies |
| Approximate diffusion | hip_full_flash_v3, hip_full_sage_v3 | Original PNGs and base-relative latent/image RMSE retained |
| Approximate MOSS SITU | hip_full_flash_v3_situ, hip_full_sage_v3_situ | Separate opt-in prologue; exact GEMM modes unchanged |
| Idol 50-step Flash / Sage | hip_flash_v3, hip_sage_v3 + condition cache | 8-view mean RGB difference **0.385864 / 0.411744** on the 0–255 scale, below **0.40 / 0.45**, valid finite 262144-point PLY |

The generic attention APIs accept contiguous FP16 [B,H,S,D], D64/D128, independently sized Q and KV, and noncausal or top-left causal masks. Dedicated Idol APIs are D64/noncausal. Unsupported inputs fall back through None; forward-only inference is the validated scope. Exact GEMM and approximate attention/prologue paths remain explicit.

MOSS base output varies between separate processes starting at the captured positive/negative conditioning boundary; noise and solver initialization match, and same-process exact/base brackets pass. Controlled split diagnostics recover exact equality for large two-reference Qwen, while its uncapped baseline remains unstable. That two-reference text test also contains overlapping faces/ghost outlines in the base and Flash images, so its text-readability result is not a clean overall image-quality pass. The [full report](results/V3_REPORT.md) retains these limitations, timing drift, failed experiments, and actual observed shapes.

## Build and run

```bash
# Build every src/*.hip kernel and the AOT PyTorch C++ extension.
./build.sh

# Original guards plus all production v3 suites.
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B bench/test_guards.py

# Actual Qwen A/B: use a NEW output directory for each reproduction.
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B bench/bench_qwen_e2e.py \
  --out results/my_qwen_v3 \
  --modes warm,base,hip_gemm_nocache,hip_gemm,hip_full,hip_full_flash_v3,hip_full_sage_v3,base

# Actual MOSS native C++ SITU path; omit --situ-library.
~/DevSpace/moss-image-rdna2-lab01/.venv-moss/bin/python -B bench/bench_moss_e2e.py \
  --out results/my_moss_v3 --workflow sft_fast4_int8_768x1152.json \
  --modes warm,base,hip_gemm_nocache,hip_gemm,hip_full,hip_full_flash_v3_situ,hip_full_sage_v3_situ,base
```

Run these commands sequentially on the GPU. The exact final command lines, ports, and cases are in the [native diffusion serial plan](results/v3_queue15_plan.json) and [Idol 50-step serial plan](results/v3_gpu_queue_09/plan.json). Runtime caches and rebuilt binaries are ignored; original JSON, PNG, PLY, build-resource text, and failure records remain versionable.

[Final build provenance](results/v3_build/final_build.json) · [Final complete guard stdout](results/v3_queue14/00_corrected_full_guards.stdout.txt)

> **Public repository scope:** Generated PNG outputs, 3DGS `.ply` point clouds (~142 MB), and raw local filesystem-inventory `.json.gz` dumps are excluded from this public repository to keep it lightweight (~11 MB) and path-sanitized (`~`). All 89 production HIP kernels, C++ shim sources, guard/benchmark scripts, experiment/failure archives, and numeric JSON/text evidence are preserved verbatim (note: SHA-256 checksums recorded inside historical JSON logs refer to the original unsanitized local files).

---

## Historical v2.0 baselines (RX 6900 XT `gfx1030`)

| Workload | Baseline | Direct HIP `v2.0` | Speedup / Alloc | Accuracy |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen-Image-2.1** (`960×640`, 8-step E2E) | `19.88 s` (`3,736 MiB`) | `hip_gemm`: **`15.85 s`** (`nocache 16.05 s`)<br>`hip_gemm_ic`: **`13.02 s`** (`1,235 MiB`)<br>`hip_full`: **`12.07 s`** (`906 MiB`) | **`1.25×`** (exact)<br>**`1.53×`** (`3.0×↓` alloc)<br>**`1.65×`** (`4.1×↓` alloc) | `hip_gemm`: **0-bit exact (`sha256_eq=True`)**<br>`hip_full`: `RMSE 0.020–0.026` |
| **MOSS-Image** (`512²` / `768×1152`, 4-step E2E) | `2.10 s` / `9.86 s` (`2,663 MiB`) | `hip_gemm`: **`1.51 s` / `7.72 s`**<br>`hip_full`: **`1.25 s` / `5.71 s`** (`615 MiB`) | **`1.40×` / `1.28×`** (exact)<br>**`1.69×` / `1.73×`** (`4.3×↓` alloc) | `hip_gemm`: **0-bit exact (`sha256_eq=True`)**<br>`hip_full`: `RMSE 0.087–0.095` |
| **Idol 3DGS** (50-step / CFG3 / 262k, `obj-lunchbox`) | `triton`: `261 s`<br>`sage_rdna2`: `177 s` | `hip_flash_v2`: **`118 s`**<br>`hip_sage_v2`: **`100 s`** (`112.9 s` E2E) | **`2.21×` vs triton / `1.50×` vs sage**<br>**`2.55×` vs triton / `1.77×` vs sage** | 8-view mean RGB diff vs `triton`:<br>old `sage`: `0.439/255`<br>**`hip_flash_v2`: `0.385/255`**, **`hip_sage_v2`: `0.412/255`** |

### Operator Baselines ([`results/diffusion_ops_v2_baseline.json`](results/diffusion_ops_v2_baseline.json))
- **INT8 `v_dot4c` GEMM (`librdna2_diffusion.so`):** `61.0–66.0 TOPS` (`1.66–2.81×` vs Triton, `bitwise_eq=True`, `max_abs=0.0`).
- **Fused ConvRot256 + Act + RNE Quant:** `3.84–4.95×` vs baseline (`99.999%` INT8 exact match, NaN propagating).
- **Qwen D128 attention before v3 (PyTorch head_chunked):** `S=2656, H=32, D=128` = `13.30 ms` (`1.29×` vs split); `S=7168, H=32, D=128` = `128.25 ms` (`6,272 MiB` full score matrix).

---

## Acknowledgments

- Direction, local model workflows, and visual/3DGS quality inspection: repository owner.
- `D=128`/`D=64` zero-spill Flash/Sage Attention, `70.1 TOPS` INT8 GEMM, C++ shim, and MOSS `SITU` fusion kernel engineering (`v2.0`/`v3.0`): **GPT Pro**.
- Independent cross-audit and earlier diffusion operator notes: **Claude**.
- Queue orchestration, independent verification, path sanitization, and public repository packaging: **Gemini**.

