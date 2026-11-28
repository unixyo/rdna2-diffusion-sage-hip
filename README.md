# RDNA2 Direct HIP Diffusion & Sage/Flash Attention — v4.0

Direct HIP Wave32 inference kernels and memory/VAE optimizations for AMD RDNA2 (`gfx1030`, RX 6900 XT 16 GiB), covering **Qwen-Image-2.1**, **MOSS-Image**, and **Idol 3DGS**.

The integrated `v4.0` build compiles **330 HIP kernels with zero VGPR spills, zero SGPR spills, zero scratch bytes, and zero compiler warnings**, paired with an ABI-verified PyTorch C++ extension shim.

**[Full v4 report](REPORT_DIFFUSION_V4.md)** · **[P2 zero-copy strided report](results/P2_REPORT.md)** · [v3 report](results/V3_REPORT.md) · [API contracts](docs/V3_API.md) · [Attention design](docs/V3_ATTENTION_DESIGN.md)

---

## What's New in `P2` + `v4.0` (2026-11-28)

1. **Qwen Unit-Temporal `Conv3d → Conv2d` VAE Decode Lowering (`bench/v4_vae.py`):**
   - Scoped lowering of all `716` unit-temporal (`T=1, kT=1, sT=1, pT=0, dT=1`) CUDA `Conv3d` ops per Qwen VAE decode (`0` fallbacks), cutting fixed-latent VAE decode from **`2.6463 s → 0.9135 s` (`2.896×` faster, `24/24` ABBA blocks won)** and peak allocation from **`616.6 → 419.7 MiB`**, with floating RGB **PSNR `75.08 dB`** (PNG PSNR `64.39 dB`, MAE `0.024/255`, visually indistinguishable; seed `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` once under `MIOPEN_FIND_MODE=FAST`).
2. **Qwen `0-ULP` Exact Denoiser & Pinned Prefix Cache (`bench/v4_prefix_cache.py`, `src/rdna2_gemm_v4.inc`):**
   - **`CpuHalfPrefixCache`:** Halves pinned CPU immutable text-condition cache from **`2.69 → 1.34 GB`** when paired with FP16-consuming split-prefix attention, producing **`0-ULP` byte-identical latents** (`76cb833a...`).
   - **Exact INT8 `v_dot4c` GEMM `v4` (`0-ULP` vs `P2`):** Adds `256×256` wide tile (`ID 9`) on `(2400, 4096, 4096)` (`1.074–1.089×`) and LDS-only barrier (`ID 10`, `0` `buffer_gl0_inv`) on `(4964, 24576, 4096)` (`~67.7 TOPS`), dropping exact Qwen denoiser time **`9.4461 → 8.8161 s` (`-6.67%`; `8.52 s` with GPU prefix cache)**.
   - **Combined Warmed Qwen Request (`960×640`, 8 steps):** Drops **`12.4164 s → 10.1168 s` (`-2.30 s` / `-18.52%`)**.
3. **Zero-Copy Strided `P2` Attention (`MOSS` & `Idol` `0-ULP` vs `v3.0`):**
   - Eliminates `BSHD ↔ BHSD` transpose/pack copies via strided C++ views: **`MOSS 768×1152`** drops **`3.83 s → 3.67 s`**, and **`Idol` D64** reaches **`0.983 s/pass`** (`0-ULP` identical to `v3.0`).
4. **Experimental Opt-In `Sage2++` `INT8 PV` (`src/rdna2_attention_v4.hip`):**
   - Channel-mean $V = \mu + R$ smoothing + unsigned `[0,255]` probability shift $\sum u_j v_j = \text{sdot4}(u_j - 128, v_j) + 128\sum v_j$ (`1.074×` Qwen, `1.095×` MOSS `768×1152`, `-0.25 s` extra on Qwen denoise).
   - **Kept strictly opt-in (OFF by default):** 95-pair visual inspection confirmed clean sharpness on Qwen/MOSS, but trajectory drift alters minor details on sensitive prompts (e.g. bookmark fold on Qwen `32.5 dB`, storefront top line `18.4 dB`, anime hairpin color `17.8 dB`), and Idol D64 regressed `8.8%` while losing fine rivets. See [`REPORT_DIFFUSION_V4.md`](REPORT_DIFFUSION_V4.md) for full caveats.

---

## Historical v3.0 changes & baselines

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
# Build every src/*.hip kernel (330 kernels total) and the AOT PyTorch C++ extension.
# Point PYTHON_BIN to your ROCm PyTorch virtualenv if not at ~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python:
PYTHON_BIN=/path/to/venv/bin/python ./build.sh

# Original guards plus all production v3/v4 suites.
PYTHON_BIN=/path/to/venv/bin/python "$PYTHON_BIN" -B bench/test_guards.py
PYTHON_BIN=/path/to/venv/bin/python "$PYTHON_BIN" -B bench/test_gemm_v4_cpp.py
PYTHON_BIN=/path/to/venv/bin/python "$PYTHON_BIN" -B bench/test_p2_guards_and_abba.py

# Actual Qwen A/B: use a NEW output directory for each reproduction.
/path/to/qwen-venv/bin/python -B bench/bench_qwen_e2e.py \
  --out results/my_qwen_v4 \
  --modes warm,base,hip_gemm_nocache,hip_gemm,hip_full,hip_full_flash_v3,hip_full_sage_v3,base

# Actual MOSS native C++ SITU path; omit --situ-library.
/path/to/moss-venv/bin/python -B bench/bench_moss_e2e.py \
  --out results/my_moss_v4 --workflow sft_fast4_int8_768x1152.json \
  --modes warm,base,hip_gemm_nocache,hip_gemm,hip_full,hip_full_flash_v3_situ,hip_full_sage_v3_situ,base
```

Run these commands sequentially on an idle GPU. The exact final command lines, ports, and cases are in the [native diffusion serial plan](results/v3_queue15_plan.json), [Idol 50-step serial plan](results/v3_gpu_queue_09/plan.json), and [`results/v4_final_e2e_plan.json`](results/v4_final_e2e_plan.json). Runtime caches and rebuilt `.so` binaries are git-ignored; numeric JSON, build-resource text, and failure records remain tracked.

[Final v3 build provenance](results/v3_build/final_build.json) · [Final v4 build summary](results/v4_final_build/cpp_cpython-312-torch2.12.0_rocm10.2.0a20261011-abi1.json) · [Final complete guard stdout](results/v3_queue14/00_corrected_full_guards.stdout.txt)

> **Public repository scope:** Generated PNG outputs, 3DGS `.ply` point clouds (~142 MB), and raw local filesystem-inventory `.json.gz` dumps are excluded via `.gitignore` to keep this repository lightweight and path-sanitized (`~`). All 330 production HIP kernels (`src/`), C++ shim sources, guard/benchmark scripts, experiment/failure archives, and numeric JSON/text evidence are preserved verbatim (note: SHA-256 checksums recorded inside historical JSON logs refer to the original unsanitized local files).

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
- `D=128`/`D=64` zero-spill Flash/Sage/`Sage2++` Attention, `70.1 TOPS` & `256×256` / LDS-only INT8 GEMM, C++ shim, MOSS `SITU` fusion, `CpuHalfPrefixCache`, and unit-temporal `Conv3d → Conv2d` VAE lowering (`v2.0`–`v4.0`): **GPT Pro**.
- Independent cross-audit and earlier diffusion operator notes: **Claude**.
- Zero-copy strided `P2` integration, queue orchestration, multimodal visual inspection, path sanitization, and public repository packaging: **Gemini**.

