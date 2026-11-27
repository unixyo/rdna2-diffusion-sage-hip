# Handoff for GPT-6 Pro — RDNA2 (`gfx1030`) Diffusion (`Qwen` / `MOSS`) & `Idol 3DGS` Direct HIP + Sage/Flash Attention Frontier

> **Baseline tag:** `v2.0` in `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip`
> **Hardware / Stack:** AMD Radeon RX 6900 XT (`gfx1030`, 80 CUs, Wave32, 64 KiB LDS/WG, 16 GiB GDDR6, 128 MB Infinity Cache, ~512 GB/s, **no WMMA/MFMA** — uses `__builtin_amdgcn_fdot2` FP16 dot2 & `__builtin_amdgcn_sdot4` / `v_dot4c` INT8 dot4, Vulkan wave32 signed dot4 observed ceiling **`91.68 TOPS`**), Linux, `hipcc` (HIP `7.15`, clang `22.1.8`), PyTorch `2.11/2.12 + ROCm 10`.
> **Mission:** Following the breakthrough on Applio RVC (`v6.2 7.11s -> v7 6.285s/ep` via `F(4,5)` Winograd & TunableOp), push our **three real image/3DGS workloads** (`Qwen-Image-2.1`, `MOSS-Image`, `Idol 3DGS`) dramatically faster with rigorous mathematical / Direct HIP / C++ shim engineering while strictly honoring numerical & visual parity gates.

---

## 1. Current Verified `v2.0` Baselines & Headroom Map

### A. End-to-End Real Workloads (Untouched Upstream Labs, Process-Local Injection)
1. **Qwen-Image-2.1 (`960×640`, 8-step E2E)** — [`results/qwen_e2e_960x640_v2_baseline.json`](results/qwen_e2e_960x640_v2_baseline.json)
   - `base`: `19.88 s` denoise (`3,736 MiB`), `2.65 s` VAE
   - `hip_gemm_nocache`: `16.05 s` (`1.24×`, **FP32 0-bit exact, `sha256_eq=True`**)
   - `hip_gemm`: `15.85 s` (`1.25×`, **0-bit exact**)
   - `hip_gemm_ic`: `13.02 s` (`1.53×`, `1,235 MiB` peak alloc)
   - `hip_full`: **`12.07 s`** (`1.65×`, `906 MiB` peak alloc, `RMSE 0.020–0.026`)
2. **MOSS-Image (`512²` & `768×1152`, 4-step E2E)** — [`results/moss_e2e_512_v2_baseline.json`](results/moss_e2e_512_v2_baseline.json), [`results/moss_e2e_768x1152_v2_baseline.json`](results/moss_e2e_768x1152_v2_baseline.json)
   - `512²`: `base 2.10 s` → `hip_gemm 1.51 s` (`1.40×`, **0-bit exact**) → `hip_full` **`1.25 s`** (`1.69×`)
   - `768×1152`: `base 9.86 s` (`2,663 MiB`) → `hip_gemm 7.72 s` (`1.28×`, **0-bit exact**) → `hip_full` **`5.71 s`** (`1.73×`, `615 MiB`)
3. **Idol 3DGS (Official 50-step / CFG3 / 262,144 Gaussians, `obj-lunchbox`, seed 42)** — [`results/idol_50step_visual_metrics_v2_baseline.json`](results/idol_50step_visual_metrics_v2_baseline.json)
   - `triton_rdna2` baseline: `261 s` (`4m 21s`)
   - `sage_rdna2` (previous operating default): `177 s` (`2m 57s`, 8-view RGB diff vs triton: `0.439/255`)
   - **`hip_flash_v2` (exact FP16 Direct HIP):** **`118 s`** (`1m 58s`, `2.21×` vs triton, 8-view RGB diff **`0.385/255`**)
   - **`hip_sage_v2` (INT8 QK Direct HIP):** **`100 s`** (`1m 40s`, `112.9 s` E2E, `2.55×` vs triton / `1.77×` vs old sage, 8-view RGB diff **`0.412/255`**)

### B. Operator Numbers ([`results/diffusion_ops_v2_baseline.json`](results/diffusion_ops_v2_baseline.json))
- **INT8 `v_dot4c` GEMM (`src/rdna2_diffusion.hip`, 51 kernels, 0 spills):**
  - `Qwen_proj_2400` (`2400×4096×4096`): `2.325 → 1.320 ms` (`61.03 TOPS`, `bitwise_eq=True`)
  - `Qwen_up_4964` (`4964×24576×4096`): `27.015 → 15.139 ms` (`66.01 TOPS`, `bitwise_eq=True`)
  - `Qwen_down_4964` (`4964×4096×12288`): `13.324 → 8.037 ms` (`62.17 TOPS`, `bitwise_eq=True`)
  - `MOSS_up_1061` (`1061×16384×3072`): `3.104 → 1.716 ms` (`62.23 TOPS`, `bitwise_eq=True`)
  - `MOSS_down_1061` (`1061×3072×8192`): `2.386 → 0.849 ms` (`62.92 TOPS`, `bitwise_eq=True`)
- **Fused Radix-4 Hadamard ConvRot256 + Act + RNE Quant:**
  - `RotQ_4964x4096`: `0.563 → 0.147 ms` (`3.84×`, `99.999%` INT8 match)
  - `SwiGLU_4964x12288`: `5.802 → 1.172 ms` (`4.95×`, `99.999%` INT8 match)
- **`D=128` Attention (STILL PURE PYTORCH — ZERO DIRECT HIP YET!):**
  - `Qwen_960x640` (`S=2656, H=32, D=128`): `attention_split 17.18 ms` → `head_chunked 13.30 ms` (`352` calls in 8 steps = **`~4.7 s`** of the `12.07 s` total!)
  - `Qwen_1152x768_2ref` (`S=7168, H=32, D=128`): `attention_split 140.96 ms` → `head_chunked 128.25 ms` (`6,272 MiB` full score matrix!)

---

## 2. High-Leverage Mathematical & Kernel Targets (Ranked)

### Target 1 (Biggest Untapped Goldmine): Direct HIP `D=128` FlashAttention & INT8 `sdot4` SageAttention (Qwen-Image-2.1 + MOSS-Image)
- Right now, **neither Qwen (`D=128`, `H=32`) nor MOSS (`D=128`) has a Direct HIP Flash or Sage Attention kernel** — `ic_head_chunked_attention` is just a PyTorch `baddbmm`/`softmax`/`bmm` loop materializing per-head `S×S` FP16/FP32 scores in VRAM!
- **Engineering target:** Build zero-spill `gfx1030` Wave32 **`D=128` Direct HIP FlashAttention (FP16 `fdot2`)** AND **`D=128` Direct HIP SageAttention (K-mean smoothing + per-block INT8 `sdot4` QK + FP16 `fdot2` or INT8/FP16 PV + online softmax)** respecting the 64 KiB LDS budget (`Br×Bc` tiling, double-buffered K/V tiles, `D=128` register/LDS split).
- **Also inspect:** Can `Qwen` (`S=2656` / `S=7168`) and `MOSS` (`S=1061` / `S≈4500`) share the same parameterized `D=128` kernel (supporting `B, H, Sq, Sk, D=128`, optional `attn_mask` / causal / non-square `Sq != Sk`, FP16 & BF16 I/O)?
- **Expected impact:** Cutting Qwen `S=2656` attention from `13.30 ms` down to `~3–5 ms` alone saves **`~3.0–3.5 s`** on Qwen `960×640` (`12.07 s → ~8.5–9.0 s`), and even larger wins on `MOSS 768×1152` and `Qwen 1152×768 2-ref`!

### Target 2: Push INT8 `v_dot4c` GEMM (`61–66 TOPS` → `75–85+ TOPS`) + Epilogue/Prologue Fusion + C++ Shim
- RX 6900 XT Wave32 `sdot4` empirical peak is **`91.68 TOPS`**, while `src/rdna2_diffusion.hip` currently reaches `61–66 TOPS` (`~67–72%`).
- **Opportunities:**
  1. Profile and upgrade `rdna2_diffusion.hip` INT8 GEMM (`128×128` / `128×64` / `64×128` tile scheduling, `K`-loop unrolling, `dwordx4` global→LDS vector loads, LDS padding/swizzle to eliminate bank conflicts, Split-K threshold tuning for `MOSS_down_1061` & `Qwen_down_4964`).
  2. Replace Python `ctypes` wrapper (`src/rdna2_hip_ops.py`) with a **hardened PyTorch C++ extension shim** (just like `applio_hip_cpp.cpp`: `c10::DeviceGuard`, per-`(device, stream)` scratch, zero ctypes/Python launch overhead) — **verify exact `0-bit` (`sha256_eq=True`) mode stays 0-bit exact** (preserve FP32 `fp contract(off)` / separate FMA where required)!
  3. Investigate fusing `ConvRot256 + Act + RNE Quant` / QKV projection / residual epilogue where profiling proves real E2E wall-time savings.

### Target 3: Idol 3DGS `D=64` Flash & Sage Attention `v3` + Full Denoiser Profiling (`118 s / 100 s` → `< 80 s`)
- `src/rdna2_sage_flash_d64_v2.hip` has only 3 initial kernels!
- **First profile** the actual `Idol 3DGS` 50-step denoiser to separate **Attention time vs Non-Attention (Linear/MLP/Norm/RoPE/Modulation) time** so we don't blindly micro-optimize only one piece!
- Optimize `D=64` Flash (`fdot2`) and Sage (`sdot4` QK + smoothing + optional PV quant if accuracy gate passes) with better tile geometry, double-buffered LDS, `v_dot4` scheduling, and a C++ shim — **AND** check whether Idol's FP16 Linear/GEMMs benefit from read-only rocBLAS TunableOp (note: verify repeatability & actual E2E win — old TunableOp on Idol was `1.01×` when attention dominated, re-check *after* attention is 2.5× faster!).

### Target 4 (Profile-Driven): Qwen/MOSS Non-GEMM/Non-Attn Bottlenecks (RoPE / LayerNorm / RMSNorm / Modulation / VAE)
- Measure real per-stage wall breakdown inside `Qwen 960×640` (`12.07 s` denoise + `2.65 s` VAE) and `MOSS 768×1152` (`5.71 s` denoise + `0.16 s` VAE) after Targets 1–2. Only optimize components with proven E2E wall impact.

---

## 3. Hard Constraints & Mandatory Acceptance Gates

1. **ZERO modifications to upstream lab directories:**
   - `~/DevSpace/qwen-image-21-rdna2-lab01/`
   - `~/DevSpace/moss-image-rdna2-lab01/`
   - `~/DevSpace/idol-rdna2-lab01/`
   - Verify tracked/lab file integrity before and after E2E runs!
2. **Build gate (`./build.sh`):**
   - Every `.hip` kernel must compile for `gfx1030` with **`VGPRSpills = 0`, `SGPRSpills = 0`, `ScratchSize = 0`, `warnings = 0`**.
   - Any C++ extension shim must compile cleanly with `0` warnings / stderr `0` bytes (`-D__HIP_PLATFORM_AMD__ -DUSE_ROCM`).
3. **Guard & Contract gate (`bench/test_guards.py` + new tests for every new kernel!):**
   - Preserve all P0/P1 audit guards (residual/scale validation, non-INT8 rejection, Split-K unaligned-N, RNE rounding, NaN propagation, strict `D`/dtype/alignment checks, per-`(device, stream)` scratch isolation).
4. **Accuracy & Visual Gates (Strict Separation of Exact vs Approximate Tracks):**
   - **Exact GEMM track (`hip_gemm` / `hip_gemm_nocache`):** `bitwise_eq = True` (`max_abs = 0.0`, E2E latent & image `sha256_eq = True`).
   - **Exact FlashAttention (`D=64` & `D=128`):** vs FP32 reference `NRMSE <= 0.001`, Idol 50-step 8-view `mean_rgb_diff_255 <= 0.40` (baseline `hip_flash_v2` is `0.385`).
   - **Approximate SageAttention / `hip_full`:**
     - **Qwen `960×640`:** save output PNGs + record latent/image RMSE vs `base` (must not regress quality/text clarity beyond `hip_full` `RMSE ~0.026` without explicit visual inspection evidence).
     - **MOSS `512²` & `768×1152`:** save output PNGs + record latent/image RMSE vs `base` (must preserve fine text e.g. `OPEN 7 DAYS` legibility).
     - **Idol 50-step / CFG3 / 262k:** must produce valid `.ply` and 8-view `mean_rgb_diff_255 <= 0.45` vs `triton_rdna2` (current `hip_sage_v2` is `0.412`).
5. **GPU Execution Policy:**
   - Run **one GPU job at a time** (check `rocm-smi` / no lingering ComfyUI servers on ports `8462`/`8463`!).
   - Run real E2E benchmarks (`bench_qwen_e2e.py`, `bench_moss_e2e.py`, `bench_idol_50step_ab.py`) directly on the local RX 6900 XT to prove every claimed speedup end-to-end (never report microbench gains as E2E wins!).

---

## 4. Known Dead Ends & Lessons from Prior RDNA2 Research

- **MIOpen bad solvers:** Always keep `MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0` and `MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0`.
- **Old Triton Sage INT8 QK on Qwen (`2026-11-08`):** Regressed / slower (`1.05×`) than alpha-folding (`1.08–1.10×`) because Triton 3.8 codegen for RDNA2 `sdot4` + online softmax spilled/stalled. **Direct HIP Wave32 `sdot4` is the right path** (as proven on Idol `D=64`, `2.55×` vs Triton!).
- **TunableOp FP32 GSU4 atomics:** Nondeterministic on `gfx1030` (Anima guide §9.20). If using offline TunableOp anywhere, filter candidates for 16-run bit repeatability and load read-only with SHA validation (as done in `applio-rdna2-direct-hip` v7).
- **Triton 3.8 pinned / no hipBLASLt on `gfx1030`:** Do not attempt hipBLASLt or rocWMMA (unsupported on `gfx1030`).

---

## 5. Exact Local Commands & Environments

```bash
cd ~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip

# 1. Build HIP libraries (0-spill / 0-scratch / 0-warning gate)
./build.sh

# 2. Guard tests (Qwen venv)
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python bench/test_guards.py

# 3. Operator benchmark (INT8 GEMM + ConvRot256 + D=128 Attention)
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python bench/bench_diffusion_ops.py

# 4. Qwen-Image-2.1 960x640 8-step E2E A/B (private ComfyUI port 8462)
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python bench/bench_qwen_e2e.py \
  --out results/dev_qwen_e2e --modes warm,base,hip_gemm,hip_gemm_ic,hip_full,base --steps 8

# 5. MOSS-Image 512^2 & 768x1152 4-step E2E A/B (private ComfyUI port 8463)
~/DevSpace/moss-image-rdna2-lab01/.venv-moss/bin/python bench/bench_moss_e2e.py \
  --out results/dev_moss_512 --workflow sft_fast4_int8_512.json --modes warm,base,hip_gemm,hip_full,base
~/DevSpace/moss-image-rdna2-lab01/.venv-moss/bin/python bench/bench_moss_e2e.py \
  --out results/dev_moss_768 --workflow sft_fast4_int8_768x1152.json --modes warm,base,hip_gemm,hip_full,base

# 6. Idol 3DGS fast attention/denoiser micro+E2E bench (Idol venv)
~/DevSpace/idol-rdna2-lab01/.venv/bin/python bench/bench_idol_e2e.py

# 7. Idol 3DGS official 50-step / CFG3 / 262k E2E + PLY + 8-view render comparison
~/DevSpace/idol-rdna2-lab01/.venv/bin/python bench/bench_idol_50step_ab.py \
  --variant hip_flash_v2 --steps 50 --out results/dev_idol_flash
~/DevSpace/idol-rdna2-lab01/.venv/bin/python bench/bench_idol_50step_ab.py \
  --variant hip_sage_v2 --steps 50 --out results/dev_idol_sage
```

---

## 6. Full Local RDNA2 Research Corpus (Read Freely)

- **This working repo (`tag: v2.0`):** `~/DevSpace/forgem/github-export/rdna2-diffusion-sage-hip/`
- **Just-completed Applio `v7` math reference (great reference for C++ shim, offline TunableOp, verification discipline):**
  - `~/DevSpace/forgem/github-export/applio-rdna2-direct-hip/` (`V7_MATH_REPORT.md`, `src/v7_winograd.hip`, `src/applio_hip_cpp.cpp`, `src/applio_gemm_tuning.py`)
- **RDNA2 Handbook & Operator Catalog:**
  - `~/DevSpace/forgem/github-export/rdna2-gfx1030-ai-handbook/` (`RDNA2_OP_CATALOG_KO.md`, `CAPABILITY_MATRIX.md`, `ATTENTION_PORTING_MAP.md`, `DEEP_RESEARCH_MERGED_20261107_KO.md`, `rdna2-ops/RDNA2_OPTIMIZATION_GUIDE_KO.md`)
- **Full HIP lab & reports:**
  - `~/DevSpace/forgem/rdna2-hip-kernels/` (also includes `rdna2_flash_train.hip` for `D=128` reference FlashAttention-2 Fwd+Bwd!)
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/rdna2_direct_hip_optimization_report.md`
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/visual_ab_check.md`
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/scratch/sol_audit.txt` & `opus_audit.txt`
- **Read-only upstream lab references (DO NOT modify!):**
  - `~/DevSpace/qwen-image-21-rdna2-lab01/`
  - `~/DevSpace/moss-image-rdna2-lab01/`
  - `~/DevSpace/idol-rdna2-lab01/`

힘내자 지피쟝!
