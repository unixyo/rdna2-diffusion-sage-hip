# RDNA2 (`gfx1030`) Diffusion & Idol 3DGS Direct HIP Phase-2 Report (`diffusion-p2`)

- **Hardware Target:** `AMD Radeon RX 6900 XT` (`gfx1030`, Wave32, `64 KiB` max LDS/WG [`128 KiB` LDS/WGP], `96 MiB` Infinity Cache, `16 GiB` GDDR6)
- **HIP Compiler (`hipcc --version`):** `HIP version: 7.15.0-0000000 | Ubuntu clang version 22.1.8 (1ubuntu1) | Target: x86_64-pc-linux-gnu | Thread model: posix | InstalledDir: /usr/lib/llvm-22/bin`
- **PyTorch / ROCm Runtime:** `torch 2.12.0+rocm10.2.0a20261011` (`torch.version.hip = 7.17.26405`)
- **Single Final Build Provenance (`results/p2_build/final_build.json`, `208` HIP kernels, `0` spills / `0` scratch / `0` warnings):**
  - `src/librdna2_diffusion.so` (`133` kernels): `3c494bac3a2b8fc4c05a434d6dd3aa2227e2f4de6d1caf1cf539bfb559511fb9`
  - `src/librdna2_attention_v3.so` (`54` kernels): `abeef7b8913a409c22c5a13067b62d7b8a38d754d749c8115c663601995f8b27`
  - `src/librdna2_idol_attention_v3.so` (`18` kernels): `1aba278201f414381984855dd289460ff77375af89fd680d4abf7229ca8987b6`
  - `src/librdna2_sage_flash_d64_v2.so` (`3` kernels): `111f9e7a62314365458db474017b5a8a044939c1877874043400f618949eb11c`
  - `rdna2_hip_cpp` C++ extension: `e912c4986645ef44ff9fabb0402f3f403c001931b651b2d1ac16bd507b5b4b07` (`compile_stderr_bytes=0`, `link_stderr_bytes=0`)
- **Unmodified Read-Only `v3.0` Control `.so` SHA256s (`RDNA2_V3_REF_DIR`):**
  - `v3.0 librdna2_diffusion.so`: `2cd7b0211ce8db0a46f725e0d35bd99425bfe76df97bd33ca565299659220ef2`
  - `v3.0 librdna2_attention_v3.so`: `7329623860719b8347adae2310736c1f479109ecbbad9e91d2935c9fbbd2a3ba`

---

## 1. Executive Summary (Uncherrypicked Single-Build Results, Including Neutral/Trade-off Cells)

| Workload & Geometry | Baseline (`base`) | `v3.0` `.so` / Contig HND Control | Phase-2 (`p2` Default ON) | Opt-In (`*_gpucache`, Default OFF, `n=1`) | Speedup vs Control (`vs base`) | Per-Mode Peak Alloc VRAM (`Ctrl -> p2`) | Exactness / Parity Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen-Image-2.1 `960×640` Landscape — Flash** (`8 steps`, `latent [1,64,40,60]`, ref `eb1a980e...`) | `19.5417s` (`n=2`) | `v3.0` `.so`: `10.3015s` (`n=2`; saved `v3.0`: `10.6435s`) | **`9.7923s`** (`n=2`) | **`8.9410s`** (`n=1`) | **`1.0520×` (`-0.509s`)**; opt-in **`1.1522×` (`-1.360s`)** (`1.996×` / `2.186×` vs `base`) | `906.25 -> 983.52 MiB` (`+77.27 MiB` persistent `k_f16/v_f16` scratch; opt-in `2267.79 MiB`) | **`0-ULP` bitwise equal** (`latent` SHA `d297264d7d7f...` == saved `v3.0` & decoded RGB `pixels_sha256_eq=True`) |
| **Qwen-Image-2.1 `960×640` Landscape — Sage** (`8 steps`, `latent [1,64,40,60]`, ref `eb1a980e...`) | `19.5417s` (`n=2`) | `v3.0` `.so`: `9.9307s` (`n=2`; saved `v3.0`: `10.8859s`) | **`9.3616s`** (`n=2`) | **`8.5238s`** (`n=1`) | **`1.0608×` (`-0.569s`)**; opt-in **`1.1651×` (`-1.407s`)** (`2.087×` / `2.293×` vs `base`) | `934.75 -> 1012.31 MiB` (`+77.56 MiB` persistent `k_f16/v_f16` scratch; opt-in `2296.59 MiB`) | **`0-ULP` bitwise equal** (`latent` SHA `76cb833a054d...` == saved `v3.0` & decoded RGB `pixels_sha256_eq=True`) |
| **MOSS `768×1152` (`sft_fast4_int8`) — Flash+SITU** (`4 steps`, `S=3493`) | `9.7459s` | `v3.0` `.so`: `3.9985s` | **`3.9047s`** | — | **`1.0240×` (`-93.9 ms`)** (`2.496×` vs `base`) | `478.09 -> 477.79 MiB` (`cpp_scratch=40.93 MiB`) | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`); `hip_gemm` `7.5614s` `0-ULP` vs `base` |
| **MOSS `768×1152` (`sft_fast4_int8`) — Sage+SITU** (`4 steps`, `S=3493`) | `9.7459s` | `v3.0` `.so`: `3.8090s` | **`3.6723s`** | — | **`1.0372×` (`-136.8 ms`)** (`2.654×` vs `base`) | `498.42 -> 498.43 MiB` (`cpp_scratch=61.42 MiB`) | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`); approx track `20.249 dB` vs FP32 `base` |
| **MOSS `768×1152` (`sft_anime_style_stack`) — Sage+SITU** (`4 steps`, `S=3661`) | `10.5281s` | `v3.0` `.so`: `4.0457s` | **`3.9688s`** | — | **`1.0194×` (`-76.9 ms`)** (`2.653×` vs `base`) | `525.31 -> 525.16 MiB` (`cpp_scratch=64.46 MiB`) | **`0-ULP` vs `v3.0` `.so`**; `hip_gemm` `8.2471s` `0-ULP` vs `base` |
| **MOSS `512²` (`sft_fast4_int8_512`) — `hip_gemm` (`0-ULP`) / `hip_full` / Short-`S=1061` SITU** (`4 steps`) | `2.1028s` | `v3.0` `.so` Flash+SITU `1.0452s`; Sage+SITU `1.0281s` | `hip_gemm` `1.4538s`; `hip_full` **`1.2499s`**; Flash+SITU `1.0475s` (`+2.4 ms` tie); Sage+SITU `1.0891s` (`+61.0 ms` slower) | — | `hip_full` `1.682×` vs `base`; Flash+SITU `0.9977×` (tie); Sage+SITU `0.9440×` (`p2_hnd` `1.0171s`) | **`193.98 -> 169.71 MiB`** (`-24.27 MiB` Flash) / **`201.13 -> 176.57 MiB`** (`-24.56 MiB` Sage) | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`); `hip_gemm` `0-ULP` vs `base` (`hip_full` uses FP32 IC-attn + ConvRot); approx `17.346 dB` vs `base` |
| **Idol 3DGS `24-Block` Model (`3-Pass` Median ABBA) & `50-Step` Official E2E** (`L=12294`, `262,144` splats) | `2.5502s/pass` (`triton_rdna2`) | `p2 contig` `1.1426s` Flash / `0.9986s` Sage (`50-step` saved `v3.0` `denoise_s`: `114.55s` / `98.83s`) | **`1.1143s/pass` Flash** / **`0.9829s/pass` Sage** (`50-step` `denoise_s`: **`111.53s`** / **`99.05s`**) | — | 3-pass median ABBA: **`1.0254×` (`-28.3 ms/pass`) Flash**, **`1.0159×` (`-15.7 ms/pass`, `<1.0s` broken) Sage**; 50-step standalone `denoise_s`: **`-3.01s` Flash**, `+0.22s` (`n=1` noise) Sage (`2.595×` vs Triton) | `1134.1 -> 1182.1 MiB` (`+48.0 MiB` Flash / `+24.0 MiB` Sage scratch) | **Both `17.8 MB` `.ply` files `100%` SHA256-identical to `v3.0`** (`a1ebb8ac...`, `231f7232...`) |

---

## 2. Bottleneck Diagnosis & Why Each Kernel Optimization Works on `gfx1030`

1. **Unfused BSHD/Split-Prefix Tensor Gymnastics Before Attention (`src/rdna2_attention_v3.hip`, `src/rdna2_idol_attention_v3.hip`):**
   - In `v3.0`, Qwen's `prefix_cached_attention` executed `torch.cat([prefix_k, k], dim=1)` (`4964 × 32 × 128 × 4B = 81.33 MB = 77.56 MiB` per K and V across the **`32` prefix-cached double-stream blocks per step**, `224` split-prefix calls across Steps 1..7) followed by three `.permute(0,2,1,3).to(torch.float16).contiguous()` launches and an output `.permute().to(dtype)` copy across all **`288` unmasked Direct HIP attention calls** (`32` at `Sq=2400, Sk=2408` + `256` at `Sq=2400, Sk=4964`; the remaining `64` masked text-conditioning calls use `attn_base` identically in all modes).
   - Phase-2 introduces `rdna2_pack_kv_strided_f16_v3` (`1` launch packing both K and V directly from strided `[B, 2, N_pref, H, D]` + `[B, N_cur, H, D]` into dense FP16 HND scratch so the `19–97×` tile-loop reuse stays inside the `96 MiB` Infinity Cache) alongside `rdna2_quant_q_strided_v3` and `rdna2_attention_v3_strided` (reading strided `Q` directly and writing contiguous `[B, NQ, H, D]` output returned as a zero-copy `.permute(0,2,1,3)` view). Every conversion uses exact IEEE RNE (`__floats2half2_rn`, with BF16 input NaNs canonicalized to quiet NaN `0x7FC0`), preserving **`0-ULP` bitwise parity** with `v3.0`.
   - For Qwen `960×640` (`prefix_len = 2564`, `32` cached blocks/step), the default CPU-pinned `PoseBranchCache` still transfers **`2 × 2564 × 32 × 128 × 4B × 32 = 2,688,548,864 B` (`2.504 GiB/step` = `17.53 GiB` across Steps 1..7)** across PCIe (`84.02 MB = 80.13 MiB` per cached block; `325.3 MB = 310.25 MiB` total FP32 Q+K+V+O traffic on a `4964`-token layer). The opt-in `*_gpucache` mode (`default OFF`, auto-guarded by free VRAM `>= 1.35 × 1.25 GiB + 512 MiB` and freed in `KSampler.sample`'s `finally:` block) stores the immutable Step-0 prefix in GPU FP16 (**`1.25 GiB`** = `1,282.0 MiB`, matching the measured `+1284.27 MiB` peak delta during sampling, `0 B` retained afterward), cutting an additional **`-0.851s` (Flash) / `-0.838s` (Sage)** off 8-step denoising with **`0-ULP` bitwise parity**.
2. **Hadamard `ConvRot256` Barrier & LDS Traffic Overhead (`src/rdna2_diffusion.hip`):**
   - `v3.0` performed 4 full shared-memory round-trips and 4 `__syncthreads()` barriers per `256`-element Hadamard group plus a dynamic `smem[K]` FP32 buffer (`16 KiB` at `K=4096`), capping occupancy and doubling LDS bandwidth.
   - Because stages 1–3 of `H4^4` (`H_256`) permute elements strictly within contiguous 64-element (`16`-lane) intra-Wave32 sub-blocks, `transpose4x4_shfl` (`__shfl_xor` with strides `1, 2, 4, 8`) executes stages 1–3 **100% in registers with zero barriers (`0 ULP`)**. For `K <= 4096` (`rdna2_fused_convrot256_quant_k4096`), static LDS drops to **`4,160 B`** (`stage4_lds[4][256]` + `64 B` reductions -> **`16 waves/SIMD`**, `40–62 VGPRs`, `0` float `smem` reload before quantization), delivering **`1.310×–1.654×`** raw kernel speedups across all 4 `K <= 4096` shapes (**`1.526×–1.654×`** for `M >= 2400`, `24/24` blocks). For `K = 8192 / 12288` (`rdna2_fused_convrot256_quant_prod`), dynamic `smem` (`32 KiB / 48 KiB`) yields **`6 waves/SIMD` at `K=8192` (`3` WGs/WGP)** and **`4 waves/SIMD` at `K=12288` (`2` WGs/WGP)** while still saving 3 of 4 barriers per group (**`1.002×–1.099×`**).
3. **INT8 `v_dot4_i32_i8` Schedule Selection & Split-K Threshold (`src/rdna2_diffusion.hip`, `src/rdna2_hip_cpp.cpp`):**
   - Direct 24-block ABBA against `v3.0` `librdna2_diffusion.so` showed two distinct effects across the 14 benchmarked shapes:
     1) **7 shapes changed schedule:** Extending bank-conflict-free `32,768 B` `xor_u4` (`8 waves/SIMD`) to `MOSS768` & `MOSS512` `K=3072` (`N=9216, 3072`), `pad_u2` to `Qwen K=4096, N=4096`, and lowering `auto_split` from `grid <= 260` to `grid <= 160` so `MOSS512 (1061, 3072, 8192)` (`grid = 216`) runs single-pass `pad_u1` instead of `33,792 B` `splitk2` yields **6 unanimous `24/24`-block winners (`1.0140×–1.0716×`, up to `69.32 TOPS`)** plus `Qwen_2400_4096_4096` (`pad_u1 -> pad_u2`, **`1.0092×`, `14/24` blocks**).
     2) **7 shapes kept `v3.0`'s schedule:** Restoring the flat `#pragma unroll KK_UNROLL` loop eliminated our Round-1 nested-loop branch overhead, matching `v3.0` `.so` within run-to-run noise (**`0.9968×–1.0018×`**).

---

## 3. Build Quality & Dynamically Extracted Hardware Resource Audit (`results/p2_build/final_build.json`)

- **Total HIP Kernels Compiled:** **`208`** (`54` in `librdna2_attention_v3.so`, `133` in `librdna2_diffusion.so`, `18` in `librdna2_idol_attention_v3.so`, `3` in `librdna2_sage_flash_d64_v2.so`)
- **Quality Gates:** **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes/lane, `0` compiler warnings, `0` C++ `-Wall -Wextra -Werror` stderr bytes**

| Kernel Family | Library (`n` instantiations) | Threads | VGPRs (`final_build.json`) | Static LDS (`final_build.json`) | Effective Occupancy (`gfx1030`) | Spills / Scratch |
|---|---|---:|---:|---:|---:|---:|
| `rdna2_fused_convrot256_quant_k4096` (`K<=4096`) | `librdna2_diffusion.so` (`8`) | `256` | `40–62` | `64–4,160 B` (`4,160 B` rot / `64 B` non-rot) | **`16 waves/SIMD`** | `0 / 0 B` |
| `rdna2_fused_convrot256_quant_prod` (`K=8192/12288`) | `librdna2_diffusion.so` (`8`) | `256` | `29–45` | `64 B` + `32 / 48 KiB` dyn | **`6 waves/SIMD` (`K=8192`) / `4 waves/SIMD` (`K=12288`)** (static remark `16 waves/SIMD` before dyn LDS) | `0 / 0 B` |
| `rdna2_sdot4_128x128_prod` (`BK=32/64`, `xor`/`pad`) | `librdna2_diffusion.so` (`108`) | `256` | `101–120` | `16,896–33,792 B` (`32,768 B` `xor_u4`) | **`8 waves/SIMD` (`xor_u4`)** (`6–8 waves/SIMD` overall) | `0 / 0 B` |
| `rdna2_sdot4_128x128x64_splitk_prod` (`grid<=160`) | `librdna2_diffusion.so` (`1`) | `256` | `116` | `32,768 B` | **`8 waves/SIMD`** | `0 / 0 B` |
| `rdna2_pack_kv_strided_f16_v3` (`D=64/128`) | `librdna2_attention_v3.so` (`10`) | `256` | `9–11` | `0 B` | **`16 waves/SIMD`** | `0 / 0 B` |
| `rdna2_quant_q_strided_v3` (`D=64/128`) | `librdna2_attention_v3.so` (`6`) | `256` | `28–52` | `64 B` | **`16 waves/SIMD`** | `0 / 0 B` |
| `rdna2_attention_v3_strided` (`D=128` Flash / Sage) | `librdna2_attention_v3.so` (`12`) | `256` | `209–223` | `32,768–49,152 B` (`49,152 B` Flash / `32,768 B` Sage) | **`4 waves/SIMD`** | `0 / 0 B` |
| `rdna2_attention_v3_strided` (`D=64` Flash / Sage) | `librdna2_attention_v3.so` (`12`) | `256` | `146–162` | `16,384–24,576 B` (`24,576 B` Flash / `16,384 B` Sage) | **`5–6 waves/SIMD`** | `0 / 0 B` |
| `rdna2_idol_pack_d64_f16` (`D=64` K/V pack) | `librdna2_idol_attention_v3.so` (`6`) | `256` | `7–11` | `0 B` | **`16 waves/SIMD`** | `0 / 0 B` |
| `rdna2_idol_quant_block64_d64_v3_strided` | `librdna2_idol_attention_v3.so` (`3`) | `256` | `30–39` | `16,448 B` | **`14 waves/SIMD`** | `0 / 0 B` |
| `rdna2_idol_sage_d64_v3_strided_fwd` | `librdna2_idol_attention_v3.so` (`3`) | `256` | `115` | `30,208 B` | **`8 waves/SIMD`** | `0 / 0 B` |
| `rdna2_idol_flash_d64_v3_strided_fwd` | `librdna2_idol_attention_v3.so` (`3`) | `256` | `176–177` | `51,200 B` | **`4 waves/SIMD`** | `0 / 0 B` |

---

## 4. Microbenchmark Verification (Single Final Build vs Read-Only `v3.0` `.so` & `p2` Contiguous HND Control)

<!-- Mechanically generated from results/p2_abba_and_guards.json -->
- **Compiler (`hipcc --version`):** `HIP version: 7.15.0-0000000 | Ubuntu clang version 22.1.8 (1ubuntu1) | Target: x86_64-pc-linux-gnu | Thread model: posix | InstalledDir: /usr/lib/llvm-22/bin`
- **PyTorch / ROCm Runtime:** `2.12.0+rocm10.2.0a20261011` (`hip=7.17.26405`)
- **Read-Only `v3.0` Reference `.so` SHA256s:** `librdna2_diffusion.so=2cd7b0211ce8db0a...`, `librdna2_attention_v3.so=7329623860719b83...`
- **Phase-2 Final `.so` + Extension SHA256s:** `librdna2_diffusion.so=3c494bac3a2b8fc4...`, `librdna2_attention_v3.so=abeef7b8913a409c...`, `librdna2_idol_attention_v3.so=1aba278201f41438...`, `rdna2_hip_cpp=e912c4986645ef44...`

### §4.1 ConvRot256 + Activation + RNE Quant (Raw Pre-Allocated `v3.0` `.so` vs `p2` `.so`, Symmetric ABBA)
| Workload Shape | `(M, K, act)` | `v3.0` `.so` (ms) | `p2` `.so` (ms) | Speedup (`v3/p2`) | Paired Ratio | Block Wins | `0-ULP` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Qwen_QKV_Out_K4096` | `(2400, 4096, 0)` | `0.07297` | `0.04747` | **`1.5371×`** | `1.5377×` | `24/24` | `True` |
| `Qwen_Step0_K4096` | `(4964, 4096, 0)` | `0.16075` | `0.09717` | **`1.6543×`** | `1.6512×` | `24/24` | `True` |
| `Qwen_SwiGLU_K12288` | `(2400, 12288, 1)` | `0.56488` | `0.56334` | **`1.0027×`** | `1.0027×` | `23/24` | `True` |
| `MOSS768_Act0_K3072` | `(3493, 3072, 0)` | `0.08829` | `0.05787` | **`1.5257×`** | `1.5244×` | `24/24` | `True` |
| `MOSS768_SITU_K8192` | `(3493, 8192, 3)` | `0.54830` | `0.54728` | **`1.0019×`** | `1.0020×` | `21/24` | `True` |
| `MOSS512_Act0_K3072` | `(1061, 3072, 0)` | `0.03192` | `0.02436` | **`1.3104×`** | `1.3112×` | `24/24` | `True` |
| `MOSS512_SITU_K8192` | `(1061, 8192, 3)` | `0.12161` | `0.11066` | **`1.0989×`** | `1.0980×` | `24/24` | `True` |

### §4.2 Zero-Copy Strided Attention + Split-Prefix (`p2` Contiguous HND Wrapper Control vs `p2` Zero-Copy Strided, Symmetric ABBA)
| Workload Shape | `p2` Contig HND Wrapper (ms) | `p2` Zero-Copy Strided (ms) | Speedup | Paired Ratio | Block Wins | `0-ULP` |
|---|---:|---:|---:|---:|---:|:---:|
| `Qwen_Flash_Cached_2400x4964` | `12.58631` | `10.61346` | **`1.1859×`** | `1.1859×` | `24/24` | `True` |
| `Qwen_Sage_Cached_2400x4964` | `11.21337` | `9.03566` | **`1.2410×`** | `1.2409×` | `24/24` | `True` |
| `MOSS768_Flash_3493` | `7.94357` | `7.81755` | **`1.0161×`** | `1.0161×` | `24/24` | `True` |
| `MOSS768_Sage_3493` | `6.92511` | `6.54339` | **`1.0583×`** | `1.0586×` | `24/24` | `True` |
| `Idol_Flash_12294_D64` | `30.26736` | `29.39441` | **`1.0297×`** | `1.0297×` | `24/24` | `True` |
| `Idol_Sage_12294_D64` | `24.64324` | `24.06026` | **`1.0242×`** | `1.0240×` | `24/24` | `True` |

### §4.3 INT8 GEMM (`v3.0` `.so` vs `p2` `.so` Direct Raw Pre-Allocated Launch, Symmetric ABBA)
| Workload Shape `(M, N, K)` | `v3.0` Schedule | `p2` Schedule | `v3.0` `.so` (ms) | `p2` `.so` (ms) | Speedup vs `v3.0` `.so` | Wins | `v3.0 -> p2` TOPS | `0-ULP` |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `Qwen_2400_4096_4096` | `pad_u1` | `pad_u2` | `1.50775` | `1.49396` | **`1.0092×`** | `14/24` | `53.41 -> 53.90` | `True` |
| `Qwen_2400_24576_4096` | `pad_u2` | `pad_u2` | `7.53772` | `7.52451` | **`1.0018×`** | `16/24` | `64.10 -> 64.21` | `True` |
| `Qwen_2400_4096_12288` | `xor_u4` | `xor_u4` | `3.76307` | `3.76201` | **`1.0003×`** | `12/24` | `64.20 -> 64.22` | `True` |
| `Qwen_4964_4096_4096` | `pad_u1` | `pad_u2` | `2.69024` | `2.65322` | **`1.0140×`** | `24/24` | `61.91 -> 62.78` | `True` |
| `Qwen_4964_24576_4096` | `xor_u4` | `xor_u4` | `14.88354` | `14.85786` | **`1.0017×`** | `17/24` | `67.15 -> 67.26` | `True` |
| `Qwen_4964_4096_12288` | `xor_u4` | `xor_u4` | `7.78718` | `7.81241` | **`0.9968×`** | `10/24` | `64.17 -> 63.96` | `True` |
| `MOSS768_3493_9216_3072` | `pad_u1` | `xor_u4` | `3.05742` | `2.85308` | **`1.0716×`** | `24/24` | `64.69 -> 69.32` | `True` |
| `MOSS768_3493_3072_3072` | `pad_u1` | `xor_u4` | `1.03415` | `0.97415` | **`1.0616×`** | `24/24` | `63.75 -> 67.68` | `True` |
| `MOSS768_3493_16384_3072` | `xor_u4` | `xor_u4` | `5.07487` | `5.07078` | **`1.0008×`** | `17/24` | `69.29 -> 69.34` | `True` |
| `MOSS768_3493_3072_8192` | `xor_u4` | `xor_u4` | `2.79100` | `2.79107` | **`1.0000×`** | `12/24` | `62.99 -> 62.99` | `True` |
| `MOSS512_1061_9216_3072` | `pad_u1` | `xor_u4` | `1.01422` | `0.95630` | **`1.0606×`** | `24/24` | `59.23 -> 62.82` | `True` |
| `MOSS512_1061_3072_3072` | `pad_u1` | `xor_u4` | `0.37003` | `0.36077` | **`1.0257×`** | `24/24` | `54.12 -> 55.51` | `True` |
| `MOSS512_1061_16384_3072` | `xor_u4` | `xor_u4` | `1.62708` | `1.62795` | **`0.9995×`** | `9/24` | `65.64 -> 65.61` | `True` |
| `MOSS512_1061_3072_8192` | `splitk2 (33,792B)` | `pad_u1` | `1.20059` | `1.12752` | **`1.0648×`** | `24/24` | `44.48 -> 47.36` | `True` |

---

## 5. End-to-End Same-Process ABBA Benchmarks & Per-Mode Peak Allocator Accounting

> **Per-Mode Scratch-Clean VRAM Protocol:** Before every mode in `bench_qwen_e2e.py`, `bench_moss_e2e.py`, `bench_idol_e2e.py`, and `bench_idol_50step_ab.py`, the harness executes `hops.release_cpp_scratch()`, `v3_ref.release_scratch()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats()`, and records `cpp_scratch_mib` from the 9-field `cpp_scratch_snapshot()` before releasing scratch again in `finally:`. Reported `peak_alloc_mib` (`torch.cuda.max_memory_allocated()`) is therefore completely free of prior-mode persistent `Scratch` carry-over (while still reflecting ComfyUI's live resident model weights in the shared process).

### 5.1 Qwen-Image-2.1 `960×640` Landscape (`8 steps`, `seed=20261106`, `latent [1, 64, 40, 60]`, `results/p2_qwen_landscape_960x640_ab/runs.json`)

- **Reference Image:** `ref_sample.png` (`960×640`, SHA256 `eb1a980e3698c498ed97958e84ec68e45e47527c75782fa27a6528903cd53be8` — byte-identical to `results/v3_qwen_native_final_960x640/case.json`)

| Run(s) | Mode | Denoise Wall (s) | Individual Runs (s) | Peak Alloc VRAM (MiB) | `cpp_scratch_mib` | Latent Tensor SHA256 | `0-ULP` Exactness |
|---|---|---:|---|---:|---:|---|---|
| `[1, 16]` | `base` (PatientX Triton INT8 + Split-SDPA) | `19.5417` | `[19.5167, 19.5667]` | `3736.46` | `0.00` | `bc1ac8ac02273bc4...` | Reference (`== v3.0 base`) |
| `[2]` | `hip_gemm` (Direct HIP GEMM + QKV cache) | `15.4492` | `[15.4492]` | `3745.84` | `0.00` | `bc1ac8ac02273bc4...` | **`0-ULP` vs `base` (`max_abs=0.0`)** |
| `[3]` | `hip_full` (+ ConvRot256 + IC FP32 attn) | `11.7331` | `[11.7331]` | `905.96` | `0.00` | `8692ded31a954030...` | **`0-ULP` vs `v3.0 hip_full`** |
| `[4, 8]` | `hip_full_v3_orig_flash` (Read-Only `v3.0` `.so`) | `10.3015` | `[10.3034, 10.2995]` | `906.25` | `0.00` (`v3_scr=0.29`) | `d297264d7d7f1388...` | **`0-ULP` == saved `v3.0` (`10.6435s`)** |
| `[5]` | `hip_full_flash_v3_hnd` (`p2` `.so` HND control) | `10.3137` | `[10.3137]` | `906.25` | `0.29` | `d297264d7d7f1388...` | **`0-ULP` == `v3.0` Flash** |
| `[6, 7]` | **`hip_full_flash_v3` (`p2` Default ON)** | **`9.7923`** | `[9.7969, 9.7877]` | `983.52` | `77.56` | `d297264d7d7f1388...` | **`0-ULP` == `v3.0` Flash (`-0.509s` vs `v3.0` `.so`)** |
| `[14]` | **`hip_full_flash_v3_gpucache` (Opt-In OFF, `n=1`)** | **`8.9410`** | `[8.9410]` | `2267.79` | `77.56` | `d297264d7d7f1388...` | **`0-ULP` == `v3.0` Flash (`-1.360s` vs `v3.0` `.so`)** |
| `[9, 13]` | `hip_full_v3_orig_sage` (Read-Only `v3.0` `.so`) | `9.9307` | `[9.9281, 9.9333]` | `934.75` | `0.00` (`v3_scr=28.80`) | `76cb833a054db841...` | **`0-ULP` == saved `v3.0` (`10.8859s`)** |
| `[10]` | `hip_full_sage_v3_hnd` (`p2` `.so` HND control) | `9.9293` | `[9.9293]` | `934.75` | `28.80` | `76cb833a054db841...` | **`0-ULP` == `v3.0` Sage** |
| `[11, 12]` | **`hip_full_sage_v3` (`p2` Default ON)** | **`9.3616`** | `[9.3631, 9.36]` | `1012.31` | `106.36` | `76cb833a054db841...` | **`0-ULP` == `v3.0` Sage (`-0.569s` vs `v3.0` `.so`)** |
| `[15]` | **`hip_full_sage_v3_gpucache` (Opt-In OFF, `n=1`)** | **`8.5238`** | `[8.5238]` | `2296.59` | `106.36` | `76cb833a054db841...` | **`0-ULP` == `v3.0` Sage (`-1.407s` vs `v3.0` `.so`)** |

- **Honest VRAM Note (`Scratch` Trade-Off):** On Qwen (`H=32, NK=4964, D=128`), `p2` strided attention eliminates temporary per-layer `torch.cat` + `k16/v16` allocations in exchange for stream-private persistent `Scratch::k_f16` + `v_f16` (`2 × 32 × 4964 × 128 × 2B = 77.56 MiB`), raising default `peak_alloc_mib` by `+77.27 MiB` (`906.25 -> 983.52 MiB` Flash) and `+77.56 MiB` (`934.75 -> 1012.31 MiB` Sage); calling `release_cpp_scratch()` frees `100%` (`0 B`) immediately. *(Archived Round-1 `640×960` portrait run is preserved separately at `results/archive_round1/p2_qwen_portrait_640x960_round1` for audit traceability and is never compared against `960×640` `v3.0`.)*

### 5.2 MOSS-Image `768×1152` & `512²` (`4 steps`, `seed=42`, Scratch-Clean Per-Mode VRAM + `v3.0` `.so` Control)

| Workflow | Mode | Denoise Mean (s) | Runs (s) | Peak Alloc VRAM (MiB) | `cpp_scratch_mib` | Speedup vs `v3.0` `.so` | Parity Note |
|---|---|---:|---|---:|---:|---:|---|
| `sft_fast4_int8_768x1152` | `base` / `hip_gemm` / `hip_full` | `9.7459` / `7.5614` / `5.5491` | — | `2662.59` / `2713.77` / `615.09` | `0.00` | — | `hip_gemm` **`0-ULP` vs `base`** |
| `sft_fast4_int8_768x1152` | `v3_orig_flash_situ` -> `p2_flash_hnd_situ` -> **`p2_flash_situ`** | `3.9985` -> `3.9488` -> **`3.9047`** | `v3`: `[3.9948, 4.0023]`, `p2`: `[3.9041, 3.9053]` | `478.09` -> `478.09` -> `477.79` | `40.93` | **`1.0240×` (`-93.9 ms`)** | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`) |
| `sft_fast4_int8_768x1152` | `v3_orig_sage_situ` -> `p2_sage_hnd_situ` -> **`p2_sage_situ`** | `3.8090` -> `3.7474` -> **`3.6723`** | `v3`: `[3.8051, 3.8129]`, `p2`: `[3.6679, 3.6766]` | `498.42` -> `498.42` -> `498.43` | `61.42` | **`1.0372×` (`-136.8 ms`)** | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`) |
| `sft_anime_style_stack_fast4_768x1152` | `base` / `hip_gemm` | `10.5281` / `8.2471` | — | `2908.57` / `2962.99` | `0.00` | — | `hip_gemm` **`0-ULP` vs `base`** |
| `sft_anime_style_stack_fast4_768x1152` | `v3_orig_sage_situ` -> `p2_sage_hnd_situ` -> **`p2_sage_situ`** | `4.0457` -> `4.0927` -> **`3.9688`** | `v3`: `[4.0464, 4.0449]`, `p2`: `[3.9516, 3.986]` | `525.31` -> `525.31` -> `525.16` | `64.46` | **`1.0194×` (`-76.9 ms`)** | **`0-ULP` vs `v3.0` `.so`** |
| `sft_fast4_int8_512` (`S=1061`) | `base` / `hip_gemm` / `hip_full` | `2.1028` / `1.4538` / `1.2499` | — | `362.70` / `378.24` / `211.00` | `0.00` | — | `hip_gemm` **`0-ULP` vs `base`** (`hip_full` uses FP32 IC-attn + ConvRot) |
| `sft_fast4_int8_512` (`S=1061`) | `v3_orig_flash_situ` -> `p2_flash_hnd_situ` -> `p2_flash_situ` | `1.0452` -> `1.0205` -> `1.0475` | `v3`: `[1.0609, 1.0295]`, `p2`: `[1.0469, 1.0482]` | `193.98` -> `170.34` -> **`169.71`** | `12.43` | `0.9977×` (`+2.4 ms` tie vs `v3.0`; `+27.0 ms` vs `p2_hnd`, **`-24.27 MiB` VRAM**) | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`) |
| `sft_fast4_int8_512` (`S=1061`) | `v3_orig_sage_situ` -> `p2_sage_hnd_situ` -> `p2_sage_situ` | `1.0281` -> `1.0171` -> `1.0891` | `v3`: `[1.0176, 1.0386]`, `p2`: `[1.1206, 1.0577]` | `201.13` -> `176.26` -> **`176.57`** | `18.66` | `0.9440×` (`+61.0 ms` slower on `1.0s` run; `p2_hnd` `1.0171s`, **`-24.56 MiB` VRAM**) | **`0-ULP` vs `v3.0` `.so`** (`pixels_sha256_eq=True`) |

- **Short-Sequence `MOSS 512²` (`S=1061`) Trade-Off Note:** Peak allocated VRAM genuinely drops from `193.98 / 201.13 MiB` (`v3_orig`, where `Split-K=2` allocated a `24.87 MiB` `int32` partial workspace at `grid=216 <= 260`) down to `169.71 / 176.57 MiB` (`-24.27 / -24.56 MiB`) because `p2` uses single-pass `pad_u1` at `grid=216 > 160`. On wall-time (`~1.03–1.09s` total 4-step denoise), `p2_flash_situ` ties `v3_orig` (`+2.4 ms`), while `p2_sage_situ` (`[1.1206s, 1.0577s]`, mean `1.0891s`) ran `+61.0 ms` slower than `v3_orig` (`1.0281s`); a plausible hypothesis is per-mode `release_cpp_scratch() + empty_cache()` cold-buffer reallocation combined with run-1 host/allocator jitter (`1.1206s -> 1.0577s`), whereas `p2_sage_hnd_situ` ran at `1.0171s`.

### 5.3 Idol 3DGS `24-Block` Model (`3-Pass` Median ABBA) & `50-Step` Official E2E (`results/p2_idol_denoiser_ab`, `results/p2_idol_{flash,sage}_v3_50step`)

- **Controlled In-Process `3-Pass` Median ABBA on the 24-Block Idol Denoiser (`L=12294`, `H=16`, `D=64`, `results/p2_idol_denoiser_ab/runs.json`; `contig` runs inside `p2` `.so` using contiguous HND inputs identical to `v3.0`'s kernel entry point):**
  - `triton_rdna2`: `2.5502s` (`1134.1 MiB`) | `sage_rdna2` (Triton): `1.7503s` (`[1.7471, 1.7535]s`, `1134.1 MiB`)
  - `hip_flash_v3_contig` (`p2` `.so` contiguous HND control): `1.1426s` (`[1.1425, 1.1427]s`, `1134.1 MiB`) -> **`hip_flash_v3` (`p2` strided): `1.1143s` (`[1.1142, 1.1144]s`, `1182.1 MiB`, `cpp_scratch=48.023 MiB`, `-28.3 ms/pass` = `1.0254×`)**
  - `hip_sage_v3_contig` (`p2` `.so` contiguous HND control): `0.9986s` (`[0.9984, 0.9987]s`, `1158.1 MiB`) -> **`hip_sage_v3` (`p2` strided): `0.9829s` (`[0.9826, 0.9832]s`, `1182.1 MiB`, `cpp_scratch=48.047 MiB`, `-15.7 ms/pass` = `1.0159×`, `<1.0s/pass` broken)**
- **Standalone Official `50-Step` CLI E2E (`100` CFG passes, `2,864` `strided_zero_copy_hit`s, `0` fallbacks, `n=1` per variant):**
  - **Flash (`hip_flash_v3`):** `denoise_s = 111.5330s` (vs saved `v3.0` `114.5470s`: **`-3.01s`**), `wall_total_s = 134.4020s` (`wall_total_s` stops immediately after `idol_sample.main()` — i.e., checkpoint/DINOv2/VAE load + denoising + octree Gaussian decode + `17.8 MB` PLY disk write, **excluding** post-sample PLY validation and CPU orbit preview rendering), `peak_alloc_mib = 6918.01 MiB`, `mean_rgb_diff_255 = 0.385864 <= 0.40`, PLY SHA256 **`a1ebb8ace86ed756fa5112b2578421c1f301725223b954463838ee6e3cf1ebb2`** (**`100%` byte-identical to `v3.0`**).
  - **Sage (`hip_sage_v3`):** `denoise_s = 99.0491s` (`+0.22s` vs saved `v3.0` `98.8262s` within single-run standalone CLI variance, whereas the controlled in-process ABBA above isolates `-15.7 ms/pass`), `wall_total_s = 118.9401s` (vs saved `v3.0` `119.2445s`: `-0.30s`, excluding post-sample PLY validation and CPU preview rendering), `peak_alloc_mib = 6918.01 MiB`, `mean_rgb_diff_255 = 0.411744 <= 0.45`, PLY SHA256 **`231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae`** (**`100%` byte-identical to `v3.0`**).

---

## 6. Visual Contact Sheets (`results/p2_visual_ab/summary.json`, 21 PNG Sheets)

> **PNG Container Metadata vs Decoded RGB Pixel SHA256:** ComfyUI embeds the prompt/mode JSON workflow (`filename_prefix`) inside each saved `.png` `tEXt` chunk, so two runs with different mode names always have distinct PNG *container* file SHA256s even when their images are identical. `make_visual_ab_png.py` therefore hashes the **decoded `uint8` RGB pixel array** (`pixels_sha256_eq`) alongside `latent_tensor.sha256` and `image_tensor.sha256`.

| Contact Sheet (`results/p2_visual_ab/`) | Reference (`A`) vs Candidate (`B`) | `pixels_sha256_eq` | `PSNR (dB)` | `mean_abs_255` | `max_abs_255` | Category |
|---|---|:---:|---:|---:|---:|---|
| `qwen960x640_base_vs_hip_gemm.png` | `qwen_ab_1_base_00001_.png` vs `qwen_ab_2_hip_gemm_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Exact vs `base` |
| `qwen960x640_v3_orig_vs_p2_flash.png` | `qwen_ab_4_hip_full_v3_orig_flash_00001_.png` vs `qwen_ab_6_hip_full_flash_v3_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_flash_hnd_vs_p2_flash.png` | `qwen_ab_5_hip_full_flash_v3_hnd_00001_.png` vs `qwen_ab_6_hip_full_flash_v3_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_p2_flash_vs_gpucache.png` | `qwen_ab_6_hip_full_flash_v3_00001_.png` vs `qwen_ab_14_hip_full_flash_v3_gpucache_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_v3_orig_vs_p2_sage.png` | `qwen_ab_9_hip_full_v3_orig_sage_00001_.png` vs `qwen_ab_11_hip_full_sage_v3_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_sage_hnd_vs_p2_sage.png` | `qwen_ab_10_hip_full_sage_v3_hnd_00001_.png` vs `qwen_ab_11_hip_full_sage_v3_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_p2_sage_vs_gpucache.png` | `qwen_ab_11_hip_full_sage_v3_00001_.png` vs `qwen_ab_15_hip_full_sage_v3_gpucache_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `qwen960x640_base_vs_p2_flash.png` | `qwen_ab_1_base_00001_.png` vs `qwen_ab_6_hip_full_flash_v3_00001_.png` | `False` | `34.874` | `1.542249` | `153.0` | FP16 Flash/Sage vs FP32 `base` |
| `qwen960x640_base_vs_p2_sage.png` | `qwen_ab_1_base_00001_.png` vs `qwen_ab_11_hip_full_sage_v3_00001_.png` | `False` | `29.723` | `2.784754` | `172.0` | FP16 Flash/Sage vs FP32 `base` |
| `moss768_base_vs_hip_gemm.png` | `moss_ab_1_base_00001_.png` vs `moss_ab_2_hip_gemm_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Exact vs `base` |
| `moss768_v3_orig_vs_p2_flash_situ.png` | `moss_ab_4_hip_full_v3_orig_flash_situ_00001_.png` vs `moss_ab_6_hip_full_flash_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss768_flash_hnd_vs_p2_flash_situ.png` | `moss_ab_5_hip_full_flash_v3_hnd_situ_00001_.png` vs `moss_ab_6_hip_full_flash_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss768_v3_orig_vs_p2_sage_situ.png` | `moss_ab_9_hip_full_v3_orig_sage_situ_00001_.png` vs `moss_ab_11_hip_full_sage_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss768_sage_hnd_vs_p2_sage_situ.png` | `moss_ab_10_hip_full_sage_v3_hnd_situ_00001_.png` vs `moss_ab_11_hip_full_sage_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss768_base_vs_p2_sage_situ.png` | `moss_ab_1_base_00001_.png` vs `moss_ab_11_hip_full_sage_v3_situ_00001_.png` | `False` | `20.249` | `14.199756` | `203.0` | Approximate SITU+Sage Track vs FP32 `base` |
| `moss512_base_vs_hip_gemm.png` | `moss_ab_1_base_00001_.png` vs `moss_ab_2_hip_gemm_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Exact vs `base` |
| `moss512_v3_orig_vs_p2_flash_situ.png` | `moss_ab_4_hip_full_v3_orig_flash_situ_00001_.png` vs `moss_ab_6_hip_full_flash_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss512_v3_orig_vs_p2_sage_situ.png` | `moss_ab_9_hip_full_v3_orig_sage_situ_00001_.png` vs `moss_ab_11_hip_full_sage_v3_situ_00001_.png` | `True` | `inf` | `0.0` | `0.0` | `0-ULP` Bit-Identical (`v3.0` `.so` / HND / GPUCache vs `p2`) |
| `moss512_base_vs_p2_sage_situ.png` | `moss_ab_1_base_00001_.png` vs `moss_ab_11_hip_full_sage_v3_situ_00001_.png` | `False` | `17.346` | `18.844059` | `242.0` | Approximate SITU+Sage Track vs FP32 `base` |
| `idol50_triton_vs_p2_flash.png` | `orbit_contact_sheet.png` vs `orbit_contact_sheet.png` | `False` | `42.725` | `0.361647` | `166.0` | 8-View Orbit Render vs Triton Ref (`<=0.40/0.45` Gate) |
| `idol50_triton_vs_p2_sage.png` | `orbit_contact_sheet.png` vs `orbit_contact_sheet.png` | `False` | `42.333` | `0.385902` | `152.0` | 8-View Orbit Render vs Triton Ref (`<=0.40/0.45` Gate) |

---

## 7. Guard Hardening, Public Export Hygiene & Reproducibility Checklist

1. **All Round-1 & Round-2 Audit Items Closed & Verified (`bench/test_p2_guards_and_abba.py`, `bench/test_guards.py`, `bench/generate_final_report_p2.py`):**
   - **`[P0-1]`:** Qwen E2E benchmarked at exact `960×640` landscape (`latent [1, 64, 40, 60]`, ref `eb1a980e...`) with both in-process read-only `v3.0` `.so` (`hip_full_v3_orig_{flash,sage}`) and `p2` `.so`, proving `0-ULP` latent & decoded RGB pixel identity against `v3.0`.
   - **`[P1-1 & P1-2 & R2-P1]`:** Direct `v3.0` `librdna2_diffusion.so` (`grid <= 260` Split-K rule) pre-allocated 24-block ABBA across all 14 GEMM shapes & 7 ConvRot shapes (frozen GEMM JSON ran fixed 24-block ABBA); all §1, §3, §4, §5, and §6 tables in this report are dynamically generated from `results/p2_build/final_build.json` (`54 / 133 / 18 / 3 = 208` kernels), with the 3 active Phase-2 `.so` binaries + C++ extension SHA256-asserted across every benchmark JSON and legacy `librdna2_sage_flash_d64_v2.so` SHA256-asserted in `final_build.json` + Idol 50-step JSONs.
   - **`[P1-3]`:** Full 9-field `cpp_scratch_snapshot()` (`k_f16`, `v_f16`, `aux_f32`, `total_bytes`) + pre/post-mode `release_cpp_scratch()` + `empty_cache()` across Qwen, MOSS, and Idol harnesses.
   - **`[P1-4 & P2-3]`:** `prefix_k->dim() != 4` checked before `size(2)` (tested on 1D/2D/3D tensors); HIP grid bounds enforced (`B <= 32767` pack Z-grid, `BH <= 65535` Y-grid, `M/NQ/NK <= 16777215` AQL X-grid); Qwen `strided -> HND -> SDPA` fallback chain + `pk.to(device=k.device, dtype=k.dtype)`; 16B-aligned-base + misaligned-stride, zero-stride `expand`, Idol strided, and 3-stream concurrent scratch isolation tests all passing.
   - **`[P1-5 & P2-1 & P2-2 & P2-4]`:** All neutral/trade-off cells (`MOSS512` short-`S` SITU `+2.4 ms` tie / `+61.0 ms` slower vs `-24.3/-24.6 MiB` lower peak VRAM, Idol 50-step Sage `+0.22s` `n=1` vs `-15.7 ms/pass` controlled ABBA), exact Qwen 32-block PCIe math (`2.504 GiB/step` = `17.53 GiB` across Steps 1..7, `1.25 GiB` FP16 `gpucache`), and accurate `Idol` `wall_total_s` scope reported upfront; BF16 input NaNs (`bf16_bits_to_f32_v3` / `idol_bf16_to_f32`) canonicalized to quiet NaN `0x7FC0`; `stage4_lds[4][256]` (`4,160 B`) cleaned; zero hardcoded user home paths in `build.sh`, `src/`, `bench/`, `REPORT_DIFFUSION_P2.md`, or `results/p2_code_only.patch` (all 5 new `bench/*.py` files included via `git add -N`).
2. **Public Export Note (`DT_RUNPATH` & Raw JSON Logs):**
   - Source files (`build.sh`, `src/*`, `bench/*`), `REPORT_DIFFUSION_P2.md`, and `results/p2_code_only.patch` contain **zero** local username paths. Note that prebuilt local C++ cache artifacts (`src/_cpp_cache/*/rdna2_hip_cpp*.so` and `manifest.json`) embed the local venv's `torch/lib` `-Wl,-rpath` and raw benchmark `runs.json` files record resolved artifact paths; when exporting to a public repository, export `src/*.hip`, `src/*.cpp`, `src/*.inc`, `src/*.py`, `bench/*.py`, `build.sh`, and `REPORT_DIFFUSION_P2.md` (excluding `src/_cpp_cache/` so downstream users build against their own `PYTHON_BIN` via `./build.sh`).
