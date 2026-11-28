"""Isolated same-process E2E A/B harness for Qwen-Image-2.1 on RX 6900 XT (gfx1030).

Compares against the CURRENT production baseline (patientx INT8 + attention_alpha=1):
  - base:        Production baseline (Q21_RDNA2_INT8_PATCH=1, Q21_RDNA2_ATTN_ALPHA=1)
  - hip_gemm:    + Direct HIP sdot4 128x128x64 GEMM + QKV 1-entry quant cache (bit-exact!)
  - hip_gemm_ic: + Infinity-Cache head-chunked FP32 attention (<=105 MiB score buf)
  - hip_full:    + Fused HIP ConvRot256 + SwiGLU + Rowwise Quant

Never modifies lab files, workflows, or Studio runtime. Runs on private port 8462.
"""
import argparse, hashlib, importlib.abc, importlib.machinery, json, os, runpy
import math, shutil, signal, sys, threading, time, traceback, urllib.request
from contextlib import nullcontext
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly, runtime_environment
ensure_upstream_readonly()

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--modes", default="warm,base,hip_gemm,hip_gemm_ic,hip_full,base")
ap.add_argument("--warmup-count", type=int, default=0, help="Prespecified initial rows excluded from steady ABBA; every row is retained")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--seed", type=int, default=20261106)
ap.add_argument("--port", type=int, default=8462)
ap.add_argument("--resolution", type=int, default=0)  # 0=960x640 (workflow default)
ap.add_argument("--profile", action="store_true", help="Diagnostic CUDA-event attribution; timings are not speed claims")
ap.add_argument("--trace-split", action="store_true", help="Observe original attention split memory/steps without changing decisions; diagnostic timing only")
ap.add_argument("--vae-conv2d-v4", action="store_true",
                help="Opt in to guarded unit-time VAE Conv3d-to-Conv2d only for _v4 modes; image quality is measured separately")
ap.add_argument("--split-memory-cap-mib", type=float, default=None,
                help="Diagnostic accuracy control: cap only original attention_split free memory; auto-enables tracing, never use its timings for speed claims")
ap.add_argument("--reference-image", action="append", nargs="+", help="One or more existing image paths; repeat for up to 16 references. Bare names resolve under the rehearsal input directory.")
prompt_group = ap.add_mutually_exclusive_group()
prompt_group.add_argument("--prompt", help="Override the conditioning prompt")
prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 prompt file")
ap.add_argument("--negative-prompt", help="Override the negative prompt; omit 'text' for text-readability tests")
ap.add_argument("--dry-run", action="store_true", help="Validate/copy references and save the API graph without loading models or using the GPU")
cfg = ap.parse_args()
if cfg.warmup_count < 0 or cfg.warmup_count > len(cfg.modes.split(",")):
    ap.error("--warmup-count must be within the requested mode list")
cfg.split_memory_cap_bytes = None
if cfg.split_memory_cap_mib is not None:
    cap_bytes = cfg.split_memory_cap_mib * 1048576
    if not math.isfinite(cap_bytes) or cap_bytes < 1:
        ap.error("--split-memory-cap-mib must be finite and at least one byte")
    cfg.split_memory_cap_bytes = int(cap_bytes)
    cfg.trace_split = True

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
_DEFAULT_DEVSPACE = REPO_DIR.parents[2] if (REPO_DIR.parents[2] / "qwen-image-21-rdna2-lab01").is_dir() else (Path.home() / "DevSpace")
DEVSPACE_DIR = Path(os.environ.get("DEVSPACE_DIR", str(_DEFAULT_DEVSPACE))).expanduser()
LAB = Path(os.environ.get("QWEN_LAB_DIR", str(DEVSPACE_DIR / "qwen-image-21-rdna2-lab01"))).expanduser()
REH = Path(os.environ.get("QWEN_REHEARSAL_DIR", str(DEVSPACE_DIR / "rdna2-pro-research-20261102/rehearsal_qwen_20261106/scripts"))).expanduser()
out = Path(cfg.out).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "images").mkdir(exist_ok=True)
(out / "temp").mkdir(exist_ok=True)
runtime_meta = runtime_environment(out)
(out / "runtime.json").write_text(json.dumps(runtime_meta, indent=2) + "\n")

state = {
    "mode": None, "runs": [], "ref_latent": None, "ref_image": None,
    "ok": True, "wall": {}, "stats": {}, "p2_refs": {},
}

PROMPT = (
    "Two girls from the reference image sitting close together on a cozy sofa in a warm library at night. "
    "The girl on the left has short dark purple hair with a silver key hairpin and wears a black hoodie; "
    "she leans her head on the other girl's shoulder and holds a small cup of caramel pudding with a spoon. "
    "The girl on the right has long wavy ash-beige hair with orange highlights, a braid with a black ribbon, "
    "purple eyes, white blouse, wine-red cravat and black gold-trimmed vest; she reads a book aloud with a soft "
    "smile and a slight blush. Teacups on a small wooden table, warm lamp light, tall bookshelves, "
    "anime illustration, same art style as the reference."
)
NEGATIVE = "low quality, blurry, extra fingers, deformed hands, text, watermark"
if cfg.prompt is not None:
    PROMPT = cfg.prompt
elif cfg.prompt_file is not None:
    PROMPT = cfg.prompt_file.read_text(encoding="utf-8")
if cfg.negative_prompt is not None:
    NEGATIVE = cfg.negative_prompt

# All reference staging is repo-owned. Original files and upstream input folders
# are read only; byte copies retain exact source images and distinct ordered slots.
requested_refs = [name for group in cfg.reference_image for name in group] if cfg.reference_image else ["reference_01.png"]
if not 1 <= len(requested_refs) <= 16:
    raise ValueError("Qwen Image 2.1 supports 1..16 reference images in this harness")
input_dir = out / "input"
input_dir.mkdir(exist_ok=True)
reference_meta = []
from PIL import Image
for i, name in enumerate(requested_refs, 1):
    source = Path(name).expanduser()
    if not source.is_absolute() and not source.is_file():
        cand = REH / "input" / name
        if not cand.is_file() and name == "reference_01.png":
            alt = DEVSPACE_DIR / "rdna2-pro-research-20261102/rdna2-ops/results/claude_repro_20261107/qwen_sparse_model/input/ref_input_A.png"
            if alt.is_file():
                cand = alt
        source = cand
    source = source.resolve(strict=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    suffix = source.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"):
        raise ValueError(f"Unsupported reference image type: {source}")
    staged_name = f"reference_{i:02d}_{digest[:12]}{suffix}"
    staged = input_dir / staged_name
    if staged != source:
        shutil.copyfile(source, staged)
    with Image.open(source) as im:
        width, height = im.size
    if cfg.resolution > 0:
        ratio = width / height
        resized = [max(32, round(math.sqrt(cfg.resolution ** 2 * ratio) / 32) * 32),
                   max(32, round(math.sqrt(cfg.resolution ** 2 / ratio) / 32) * 32)]
    else:
        resized = [max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)]
    reference_meta.append({"slot": i, "source": str(source), "staged": str(staged),
                           "image_name": staged_name, "sha256": digest, "source_size": [width, height],
                           "expected_upstream_resize_size": resized})


def save(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def graph(mode, idx):
    g = json.loads((LAB / "workflows/request-gemini-edit-640x960-api.json").read_text())
    image_inputs = g["3"]["inputs"]
    for key in list(image_inputs):
        if key.startswith("images.image_"):
            del image_inputs[key]
    for i, ref in enumerate(reference_meta, 1):
        node_id = "11" if i == 1 else str(1000 + i)
        g[node_id] = {"class_type": "LoadImage", "inputs": {"image": ref["image_name"]}}
        image_inputs[f"images.image_{i}"] = [node_id, 0]
    g["3"]["inputs"]["resolution"] = cfg.resolution
    g["3"]["inputs"]["prompt"] = PROMPT
    g["3"]["inputs"]["negative_prompt"] = NEGATIVE
    g["8"]["inputs"]["seed"] = cfg.seed
    g["8"]["inputs"]["steps"] = cfg.steps
    g["10"]["inputs"]["filename_prefix"] = f"qwen_ab_{idx}_{mode}"
    return g


save("case.json", {"prompt": PROMPT, "negative_prompt": NEGATIVE, "seed": cfg.seed,
                   "steps": cfg.steps, "resolution": cfg.resolution, "references": reference_meta,
                   "vae_conv2d_v4_requested": bool(cfg.vae_conv2d_v4),
                   "diagnostic_split_trace": cfg.trace_split,
                   "diagnostic_split_control": cfg.split_memory_cap_bytes is not None,
                   "split_memory_cap_mib": cfg.split_memory_cap_mib,
                   "split_memory_cap_bytes": cfg.split_memory_cap_bytes,
                   "timing_not_for_speedup": bool(cfg.profile or cfg.trace_split),
                   "shape_note": "Expected resize geometry is descriptive; actual attention Sq/Sk comes from runtime hit/profile metadata."})
if cfg.dry_run:
    save("request_dry_run.json", graph("base", 0))
    print("QWEN_DRY_RUN", json.dumps({"out": str(out), "references": reference_meta}), flush=True)
    raise SystemExit(0)


# Dynamic candidate toggles (cleanly reverted between modes)
_PATCH_STATE = {
    "mode": "base",
    "orig_int8_linear": None,
    "orig_attn": None,
    "qkv_cache": None,  # (key, x_ref, x_i8, x_s)
    "split_trace": None,
    "hits": {},
}


def _bump(k):
    _PATCH_STATE["hits"][k] = _PATCH_STATE["hits"].get(k, 0) + 1


def _install_hooks():
    import torch
    sys.path.insert(0, str(HIP_DIR))
    import rdna2_hip_ops as hops
    import comfy_kitchen.backends.eager.quantization as ck_quant
    from comfy_kitchen.registry import registry
    import comfy.ldm.qwen_image21.model as qm

    # Capture current production functions (with Q21_RDNA2_INT8_PATCH=1 & Q21_RDNA2_ATTN_ALPHA=1 already loaded!)
    orig_get_impl = registry.get_implementation
    orig_rocm_int8 = orig_get_impl("int8_linear", kwargs={})
    orig_attn = qm.optimized_attention

    # Grab patientx rowwise quantizer directly from int8_fused_kernel
    cn_dir = str(LAB / "custom_nodes/RDNA2-Qwen21-INT8")
    if cn_dir not in sys.path:
        sys.path.insert(0, cn_dir)
    from int8_fused_kernel import triton_quantize_rowwise as px_quant_rowwise

    def _get_v3_ref():
        v3_ref = _PATCH_STATE.get("v3_ref")
        if v3_ref is None:
            from v3_ref_ops import V3RefRuntime
            v3_ref = V3RefRuntime()
            _PATCH_STATE["v3_ref"] = v3_ref
        return v3_ref

    def hip_rocm_int8_linear(
        x, weight, weight_scale, bias=None, out_dtype=torch.bfloat16,
        convrot=False, convrot_groupsize=256, input_act=None,
        input_act_weight=None, input_act_eps=0.0,
        residual=None, residual_scale=None,
    ):
        mode = _PATCH_STATE["mode"]
        if mode in ("base", "warm"):
            return orig_rocm_int8(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
            )

        is_v3_orig = mode in ("hip_full_v3_orig_flash", "hip_full_v3_orig_sage")
        use_qkv_cache = mode not in ("hip_gemm_nocache",)
        use_hip_gemm = mode not in ("base_qkv_cache",)
        use_hip_convrot = is_v3_orig or mode in (
            "hip_full",
            "hip_full_flash_v3", "hip_full_sage_v3",
            "hip_full_flash_v3_hnd", "hip_full_sage_v3_hnd",
            "hip_full_flash_v3_gpucache", "hip_full_sage_v3_gpucache",
            "hip_full_sage2_v4", "hip_full_sage2_v4_gpucache",
            "hip_full_sage_v4", "hip_full_sage_v4_gpucache",
            "hip_full_sage_v4_cpuhalf", "hip_full_sage2_v4_cpuhalf",
        )
        orig_x = x
        orig_shape = x.shape

        # Check 1-entry QKV input cache (same input tensor reused for to_q, to_k, to_v!)
        cache = _PATCH_STATE["qkv_cache"] if use_qkv_cache else None
        ver = 0 if orig_x.is_inference() else orig_x._version
        cache_key = (
            id(orig_x), orig_x.data_ptr(), ver,
            tuple(orig_x.shape), orig_x.dtype, convrot, convrot_groupsize,
            input_act, None if input_act_weight is None else input_act_weight.data_ptr(),
            input_act_eps, use_hip_convrot, is_v3_orig, weight_scale.numel() > 1,
        )
        if cache is not None and cache[1] is orig_x and cache[0] == cache_key:
            x_i8, x_scale = cache[2], cache[3]
            _bump("qkv_cache_hit")
            out_shape_prefix = orig_shape[:-1]
        else:
            x_i8 = x_scale = None
            # Try fused HIP ConvRot256 + (SwiGLU / GELU / None) + Quant in hip_full / v3_orig mode
            if use_hip_convrot and x.dtype == torch.float32 and convrot_groupsize == 256 and input_act in (None, "none", "swiglu", "gelu_tanh"):
                act_m = 0 if input_act in (None, "none") else (1 if input_act == "swiglu" else 2)
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                res_q = (_get_v3_ref().convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot))
                         if is_v3_orig else hops.hip_convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot)))
                if res_q is not None:
                    x_i8, x_scale = res_q
                    _bump(f"v3_orig_convrot_act{act_m}" if is_v3_orig else f"hip_convrot_act{act_m}")
            if x_i8 is None:
                # Exact original input_act + ConvRot + patientx rowwise quant
                xx = ck_quant._apply_input_act(x, input_act, input_act_weight, input_act_eps)
                if convrot:
                    h = ck_quant._build_hadamard(convrot_groupsize, device=xx.device, dtype=xx.dtype)
                    xx = ck_quant._rotate_activation(xx, h, convrot_groupsize)
                xx_2d = xx.reshape(-1, xx.shape[-1])
                x_i8, x_scale = px_quant_rowwise(xx_2d.float() if weight_scale.numel() > 1 else xx_2d)
                _bump("exact_quant")
            out_shape_prefix = orig_shape[:-1]
            # Cache only when input_act is None/none (typical Q/K/V reuse)
            if use_qkv_cache and input_act in (None, "none"):
                _PATCH_STATE["qkv_cache"] = (cache_key, orig_x, x_i8, x_scale)
            else:
                _PATCH_STATE["qkv_cache"] = None

        w = weight.to(device=x_i8.device).contiguous()
        ws = weight_scale.to(device=x_i8.device, dtype=torch.float32).reshape(-1).contiguous()
        if not use_hip_gemm:
            # Triton patientx GEMM with QKV cache ablation (isolates QKV cache vs HIP GEMM)
            import triton
            from int8_fused_kernel import _int8_matmul_dequant_per_row_kernel, _int8_matmul_dequant_kernel
            _bump("triton_gemm_hit")
            M, K = x_i8.shape
            N = w.shape[0]
            out = torch.empty((M, N), device=x_i8.device, dtype=out_dtype)
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
            has_b = bias is not None
            b_ptr = bias.to(device=x_i8.device) if has_b else x_i8
            if ws.numel() == 1:
                _int8_matmul_dequant_kernel[grid](
                    a_ptr=x_i8, b_ptr=w, c_ptr=out,
                    a_scale_ptr=x_scale, b_scale_val=float(ws.item()), bias_ptr=b_ptr,
                    M=M, N=N, K=K,
                    stride_am=x_i8.stride(0), stride_ak=x_i8.stride(1),
                    stride_bk=w.stride(1), stride_bn=w.stride(0),
                    stride_cm=out.stride(0), stride_cn=out.stride(1),
                    HAS_BIAS=has_b,
                )
            else:
                _int8_matmul_dequant_per_row_kernel[grid](
                    a_ptr=x_i8, b_ptr=w, c_ptr=out,
                    a_scale_ptr=x_scale, b_scale_ptr=ws, bias_ptr=b_ptr,
                    M=M, N=N, K=K,
                    stride_am=x_i8.stride(0), stride_ak=x_i8.stride(1),
                    stride_bk=w.stride(1), stride_bn=w.stride(0),
                    stride_cm=out.stride(0), stride_cn=out.stride(1),
                    HAS_BIAS=has_b,
                )
            out = out.reshape(*out_shape_prefix, N)
            if residual is not None:
                out = ck_quant._apply_residual(out, residual, residual_scale)
            return out

        res_2d = None
        can_fuse_res = False
        if residual is not None and residual_scale is not None:
            res_2d = residual.reshape(-1, w.shape[0])
            can_fuse_res = (
                res_2d.is_contiguous()
                and res_2d.dtype == torch.float32
                and out_dtype == torch.float32
                and bias is None
                and ws.numel() == w.shape[0]
                and residual_scale.numel() == w.shape[0]
                and res_2d.device == x_i8.device
                and residual_scale.device == x_i8.device
            )

        if is_v3_orig:
            out = _get_v3_ref().int8_gemm_dequant(
                x_i8, w, x_scale, ws, bias=bias,
                residual=res_2d if can_fuse_res else None,
                residual_scale=residual_scale if can_fuse_res else None,
                out_dtype=out_dtype, separate_fma=False,
            )
            if out is not None:
                _bump("hip_gemm_hit")
                _bump("v3_orig_gemm_hit")
                out = out.reshape(*out_shape_prefix, w.shape[0])
                if residual is not None and not can_fuse_res:
                    out = ck_quant._apply_residual(out, residual, residual_scale)
                return out
        else:
            gemm_fn = hops.hip_int8_gemm_v4 if "_v4" in mode else hops.hip_int8_gemm_dequant
            gemm_options = {}
            if "_v4" in mode:
                gemm_options["candidate_id"] = hops.gemm_v4_candidate_id(
                    x_i8, w, out_dtype, False, res_2d if can_fuse_res else None)
            out = gemm_fn(
                x_i8, w, x_scale, ws, bias=bias,
                residual=res_2d if can_fuse_res else None,
                residual_scale=residual_scale if can_fuse_res else None,
                out_dtype=out_dtype, separate_fma=False, **gemm_options,
            )
            if out is not None:
                _bump("hip_gemm_hit")
                if gemm_options:
                    _bump("hip_gemm_v4_candidate_" + str(gemm_options["candidate_id"]))
                    _bump("hip_gemm_v4_epilogue_" + str(gemm_options["candidate_id"])
                          + "_scalar" + str(int(ws.numel() == 1))
                          + "_bias" + str(int(bias is not None)))
                out = out.reshape(*out_shape_prefix, w.shape[0])
                if residual is not None and not can_fuse_res:
                    out = ck_quant._apply_residual(out, residual, residual_scale)
                return out

        _bump("hip_gemm_fallback")
        return orig_rocm_int8(
            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
            convrot=convrot, convrot_groupsize=convrot_groupsize,
            input_act=input_act, input_act_weight=input_act_weight,
            input_act_eps=input_act_eps, residual=residual, residual_scale=residual_scale,
        )

    def patched_get_impl(name, *a, **kw):
        if name == "int8_linear":
            return hip_rocm_int8_linear
        return orig_get_impl(name, *a, **kw)

    registry.get_implementation = patched_get_impl
    ck_quant.int8_linear = hip_rocm_int8_linear
    try:
        import comfy_kitchen.backends.eager.w4a8_int8 as ck_w4a8_eager
        ck_w4a8_eager.int8_linear = hip_rocm_int8_linear
    except ImportError:
        pass

    orig_prefix_cached_attn = qm.prefix_cached_attention
    orig_select_prefix_cache = qm.QwenImage21Transformer2DModel.select_prefix_cache

    # Bounded opt-in GPU FP16 prefix cache (ONLY active for explicit *_gpucache modes, default OFF;
    # cleared deterministically in KSampler.sample finally block so 0 bytes persist after sampling).
    class _GpuFp16PrefixCache:
        def __init__(self, device):
            self.store_device = device
            self.slots = []
            self.slot = None

        def select(self, k, create=True):
            for s in self.slots:
                if s["key"].shape == k.shape and torch.equal(s["key"], k.to(s["key"].device)):
                    self.slots.remove(s)
                    self.slots.append(s)
                    self.slot = s
                    return True
            self.slot = None
            if not create:
                return False
            self.slot = {"key": k.clone(), "blocks": {}}
            self.slots.append(self.slot)
            if len(self.slots) > 2:
                self.slots.pop(0)
            return False

        def filled(self, num_blocks):
            return self.slot is not None and len(self.slot["blocks"]) == num_blocks

        def put(self, i, t):
            # t is [B, 2, prefix_len, H, 128] FP32 -> store exact RNE FP16 (halves size to 1.31 GiB, 0 PCIe).
            self.slot["blocks"][i] = t.to(dtype=torch.float16).contiguous()

        def prefetch(self, i, device, dtype):
            pass

        def take(self, i, device, dtype, batch_size):
            import comfy.utils
            t = self.slot["blocks"][i]
            return comfy.utils.repeat_to_batch_size(t, batch_size)

        def free(self):
            self.slots.clear()
            self.slot = None

    def wrapped_select_prefix_cache(self, key, cache_bytes, device, options):
        mode = _PATCH_STATE["mode"]
        if mode in ("hip_full_sage_v4_cpuhalf", "hip_full_sage2_v4_cpuhalf") and options.get("device") != "off":
            # Half storage is exact only for the FP16-consuming split-prefix
            # attention modes above. Keep all original v3 cache behavior intact.
            if options.get("dtype", "default") == "default":
                import comfy.model_management as model_management
                from v4_prefix_cache import CpuHalfPrefixCache
                fp16_bytes = cache_bytes // 2
                cache = _PATCH_STATE.get("cpu_half_prefix_cache")
                if cache is not None and cache.select(key, create=False):
                    _bump("cpuhalf_slot_hit")
                    return cache, cache.filled(len(self.transformer_blocks))
                free_cpu = model_management.get_free_memory(torch.device("cpu"))
                if free_cpu >= 2 * fp16_bytes:
                    if cache is None:
                        cache = CpuHalfPrefixCache()
                        _PATCH_STATE["cpu_half_prefix_cache"] = cache
                    cache.select(key, create=True)
                    _bump("cpuhalf_slot_fill")
                    return cache, False
                _bump("cpuhalf_ram_guard_original_fallback")
                if cache is not None:
                    state["cpu_half_prefix_cache"] = {"before_free": cache.report(), "reason": "insufficient_cpu_ram"}
                    cache.free()
                    state["cpu_half_prefix_cache"]["after_free"] = cache.report()
                    _PATCH_STATE.pop("cpu_half_prefix_cache", None)
            else:
                _bump("cpuhalf_dtype_guard_original_fallback")
        if isinstance(mode, str) and mode.endswith("_gpucache") and options.get("device") != "off":
            fp16_bytes = cache_bytes // 2
            cache = _PATCH_STATE.get("gpu_prefix_cache")
            if cache is not None and cache.select(key, create=False):
                _bump("gpucache_slot_hit")
                return cache, cache.filled(len(self.transformer_blocks))
            free_vram, _ = torch.cuda.mem_get_info(device)
            if free_vram >= int(fp16_bytes * 1.35) + (512 * 1048576):
                if cache is None:
                    cache = _GpuFp16PrefixCache(device)
                    _PATCH_STATE["gpu_prefix_cache"] = cache
                cache.select(key, create=True)
                _bump("gpucache_slot_fill")
                return cache, False
            _bump("gpucache_vram_guard_cpu_fallback")
        return orig_select_prefix_cache(self, key, cache_bytes, device, options)

    def wrapped_prefix_cached_attn(prefix_k, prefix_v, transformer_options={}):
        mode = _PATCH_STATE["mode"]
        if mode in (
            "hip_flash_v3", "hip_sage_v3", "hip_sage2_v4",
            "hip_full_flash_v3", "hip_full_sage_v3",
            "hip_full_flash_v3_gpucache", "hip_full_sage_v3_gpucache",
            "hip_full_sage2_v4", "hip_full_sage2_v4_gpucache",
            "hip_full_sage_v4", "hip_full_sage_v4_gpucache",
            "hip_full_sage_v4_cpuhalf", "hip_full_sage2_v4_cpuhalf",
        ):
            def attn(q, k, v, heads):
                return qm.optimized_attention(
                    q.flatten(2), k.flatten(2), v.flatten(2), heads,
                    transformer_options=transformer_options,
                    _prefix_k=prefix_k, _prefix_v=prefix_v,
                )
            return attn
        return orig_prefix_cached_attn(prefix_k, prefix_v, transformer_options)

    def _as_bhsd_view(x_3d, heads):
        B, S, _ = x_3d.shape
        if x_3d.stride(-1) == 1 and (S <= 1 or x_3d.stride(1) == heads * 128):
            x_4d = torch.as_strided(
                x_3d, (B, S, heads, 128),
                (x_3d.stride(0), heads * 128, 128, 1),
            )
            return x_4d.permute(0, 2, 1, 3)
        return x_3d.reshape(B, S, heads, 128).permute(0, 2, 1, 3)

    def ic_wrapped_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kw):
        mode = _PATCH_STATE["mode"]
        pk = kw.pop("_prefix_k", None)
        pv = kw.pop("_prefix_v", None)

        strided_modes = (
            "hip_flash_v3", "hip_sage_v3", "hip_sage2_v4",
            "hip_full_flash_v3", "hip_full_sage_v3",
            "hip_full_flash_v3_gpucache", "hip_full_sage_v3_gpucache",
            "hip_full_sage2_v4", "hip_full_sage2_v4_gpucache",
            "hip_full_sage_v4", "hip_full_sage_v4_gpucache",
            "hip_full_sage_v4_cpuhalf", "hip_full_sage2_v4_cpuhalf",
        )
        if mode in strided_modes:
            if (mask is None and not skip_reshape and not skip_output_reshape
                and not kw.get("enable_gqa") and q.ndim == k.ndim == v.ndim == 3
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and q.shape[0] == k.shape[0] == v.shape[0]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == heads * 128
                and k.shape[1] == v.shape[1]):
                qv = _as_bhsd_view(q, heads)
                kv = _as_bhsd_view(k, heads)
                vv = _as_bhsd_view(v, heads)
                pkv = pk.permute(0, 2, 1, 3) if (pk is not None and pk.device == q.device) else None
                pvv = pv.permute(0, 2, 1, 3) if (pv is not None and pv.device == q.device) else None
                if (pk is None) == (pkv is None) and (pv is None) == (pvv is None):
                    fn = (hops.hip_sage2_attention_strided if "sage2_v4" in mode else
                          (hops.hip_sage_attention_strided if "sage" in mode else hops.hip_flash_attention_strided))
                    scale = kw.get("scale")
                    scale = 128 ** -0.5 if scale is None else scale
                    result = fn(qv, kv, vv, scale=scale, causal=False,
                                prefix_k=pkv, prefix_v=pvv, bshd_output=True)
                    if result is not None:
                        sk_total = k.shape[1] + (pk.shape[1] if pk is not None else 0)
                        _bump("direct_d128_attn_hit")
                        _bump("direct_d128_strided_bshd_hit")
                        if pk is not None:
                            _bump("direct_d128_split_prefix_hit")
                        _bump(f"direct_d128_H{heads}_Sq{q.shape[1]}_Sk{sk_total}")
                        return result.permute(0, 2, 1, 3).reshape(q.shape)
            _bump("direct_d128_strided_fallback")

        if pk is not None and pv is not None:
            B = k.shape[0]
            k = torch.cat([pk.to(device=k.device, dtype=k.dtype), k.reshape(B, k.shape[1], heads, 128)], dim=1).flatten(2)
            v = torch.cat([pv.to(device=v.device, dtype=v.dtype), v.reshape(B, v.shape[1], heads, 128)], dim=1).flatten(2)

        if mode in ("hip_full_v3_orig_flash", "hip_full_v3_orig_sage"):
            if (mask is None and not skip_reshape and not skip_output_reshape
                and not kw.get("enable_gqa") and q.ndim == k.ndim == v.ndim == 3
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and q.shape[0] == k.shape[0] == v.shape[0]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == heads * 128
                and k.shape[1] == v.shape[1]):
                def hnd_v3(x):
                    return x.reshape(x.shape[0], x.shape[1], heads, 128).permute(0, 2, 1, 3).to(torch.float16).contiguous()
                q16, k16, v16 = hnd_v3(q), hnd_v3(k), hnd_v3(v)
                scale = kw.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = _get_v3_ref().attention_hnd(q16, k16, v16, scale=scale, causal=False, sage=("sage" in mode))
                _bump("direct_d128_attn_hit")
                _bump("v3_orig_hnd_attn_hit")
                _bump(f"direct_d128_H{heads}_Sq{q.shape[1]}_Sk{k.shape[1]}")
                return result.permute(0, 2, 1, 3).reshape(q.shape).to(q.dtype)
            _bump("direct_d128_attn_fallback")

        hnd_or_fallback_modes = strided_modes + (
            "hip_flash_v3_hnd", "hip_sage_v3_hnd",
            "hip_full_flash_v3_hnd", "hip_full_sage_v3_hnd",
        )
        if mode in hnd_or_fallback_modes:
            if (mask is None and not skip_reshape and not skip_output_reshape
                and not kw.get("enable_gqa") and q.ndim == k.ndim == v.ndim == 3
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and q.shape[0] == k.shape[0] == v.shape[0]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == heads * 128
                and k.shape[1] == v.shape[1]):
                def hnd(x):
                    return x.reshape(x.shape[0], x.shape[1], heads, 128).permute(0, 2, 1, 3).to(torch.float16).contiguous()
                q16, k16, v16 = hnd(q), hnd(k), hnd(v)
                fn = (hops.hip_sage2_attention_strided if "sage2_v4" in mode else
                      (hops.hip_sage_attention if "sage" in mode else hops.hip_flash_attention))
                scale = kw.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = fn(q16, k16, v16, scale=scale, causal=False)
                if result is not None:
                    _bump("direct_d128_attn_hit")
                    _bump("direct_d128_hnd_ref_hit")
                    _bump(f"direct_d128_H{heads}_Sq{q.shape[1]}_Sk{k.shape[1]}")
                    return result.permute(0, 2, 1, 3).reshape(q.shape).to(q.dtype)
            _bump("direct_d128_attn_fallback")
        if mode in ("hip_gemm_ic", "hip_full") and (
            mask is None and not skip_reshape and not skip_output_reshape
            and not kw.get("enable_gqa") and q.dtype == torch.float32
            and q.ndim == 3 and q.shape[0] == 1 and k.dtype == torch.float32 and v.dtype == torch.float32
        ):
            d = q.shape[-1] // heads
            scale = kw.get("scale", d ** -0.5)
            _bump("ic_attn_hit")
            return hops.ic_head_chunked_attention(q, k, v, heads, scale, target_mib=105.0)
        _bump("attn_base")
        trace = _PATCH_STATE["split_trace"]
        if trace is not None:
            return trace.call(orig_attn, q, k, v, heads, mask=mask, attn_precision=attn_precision,
                              skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kw)
        return orig_attn(q, k, v, heads, mask=mask, attn_precision=attn_precision,
                         skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kw)

    qm.optimized_attention = ic_wrapped_attn
    qm.prefix_cached_attention = wrapped_prefix_cached_attn
    qm.QwenImage21Transformer2DModel.select_prefix_cache = wrapped_select_prefix_cache


def instrument(nodes):
    import torch
    _hooks_installed = {"done": False}
    orig_sample, orig_decode = nodes.KSampler.sample, nodes.VAEDecodeTiled.decode

    def sample(self, *a, **kw):
        if not _hooks_installed["done"]:
            _install_hooks()
            _hooks_installed["done"] = True
        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import rdna2_hip_ops as _hops_clean
        _PATCH_STATE["qkv_cache"] = None
        _PATCH_STATE["hits"] = {}
        _PATCH_STATE["mode"] = state["mode"]
        _hops_clean.release_cpp_scratch()
        if _PATCH_STATE.get("v3_ref") is not None:
            _PATCH_STATE["v3_ref"].release_scratch()
        if cfg.trace_split:
            from qwen_split_trace import SplitAttentionTrace
            import comfy.model_management as model_management
            _PATCH_STATE["split_trace"] = SplitAttentionTrace(
                model_management, len(state["runs"]), state["mode"],
                memory_cap_bytes=cfg.split_memory_cap_bytes)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        profiler = None
        if cfg.profile:
            from diffusion_profile import DiffusionProfiler
            profiler = DiffusionProfiler("qwen").install()
        t = time.perf_counter()
        cpp_scratch_bytes = 0
        v3_scratch_bytes = 0
        try:
            with profiler.measure() if profiler else nullcontext():
                r = orig_sample(self, *a, **kw)
                torch.cuda.synchronize()
            denoise_elapsed = time.perf_counter() - t
            cpp_scratch_bytes = sum(int(row[8]) for row in _hops_clean.cpp_scratch_snapshot())
            if _PATCH_STATE.get("v3_ref") is not None:
                v3_scratch_bytes = _PATCH_STATE["v3_ref"].scratch_bytes()
        finally:
            _PATCH_STATE["qkv_cache"] = None
            gcache = _PATCH_STATE.pop("gpu_prefix_cache", None)
            if gcache is not None:
                gcache.free()
                del gcache
            ccache = _PATCH_STATE.pop("cpu_half_prefix_cache", None)
            if ccache is not None:
                state["cpu_half_prefix_cache"] = {"before_free": ccache.report(), "reason": "sampler_finally"}
                ccache.free()
                state["cpu_half_prefix_cache"]["after_free"] = ccache.report()
                del ccache
            _hops_clean.release_cpp_scratch()
            if _PATCH_STATE.get("v3_ref") is not None:
                _PATCH_STATE["v3_ref"].release_scratch()
            trace = _PATCH_STATE["split_trace"]
            _PATCH_STATE["split_trace"] = None
            if trace is not None:
                save(f"split_trace_{len(state['runs'])}_{state['mode']}.json", trace.finish())
            if profiler:
                save(f"profile_{len(state['runs'])}_{state['mode']}.json", profiler.finish())
        state["wall"]["denoise"] = denoise_elapsed
        if profiler:
            state["wall"]["profile_postprocess"] = time.perf_counter() - t - denoise_elapsed
        state["wall"]["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 1048576.0
        state["wall"]["cpp_scratch_mib"] = round(cpp_scratch_bytes / 1048576.0, 3)
        state["wall"]["v3_ref_scratch_mib"] = round(v3_scratch_bytes / 1048576.0, 3)
        state["stats"] = dict(_PATCH_STATE["hits"])
        state["latent"] = r[0]["samples"].detach().float().cpu()
        return r

    def decode(self, *a, **kw):
        from v4_vae import unit_temporal_conv2d
        enabled = bool(cfg.vae_conv2d_v4 and "_v4" in str(state["mode"]))
        lowering = {"lowered": 0, "fallback": 0}
        torch.cuda.synchronize()
        t = time.perf_counter()
        with unit_temporal_conv2d() if enabled else nullcontext(lowering) as lowering:
            r = orig_decode(self, *a, **kw)
            torch.cuda.synchronize()
        state["wall"]["vae"] = time.perf_counter() - t
        state["vae_conv2d_v4"] = {"requested": bool(cfg.vae_conv2d_v4),
                                 "enabled": enabled, **dict(lowering)}
        state["image"] = r[0].detach().float().cpu()
        if enabled and lowering["lowered"] == 0:
            raise AssertionError("VAE Conv2d v4 enabled but no eligible Conv3d call was lowered")
        return r

    nodes.KSampler.sample = sample
    nodes.VAEDecodeTiled.decode = decode
    nodes.KSampler.IS_CHANGED = classmethod(lambda cls, **k: float("nan"))


def err(a, b):
    import torch
    d = a - b
    mse = d.square().mean().item()
    result = {
        "max_abs": d.abs().max().item(),
        "mean_abs": d.abs().mean().item(),
        "rmse": math.sqrt(mse),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        "psnr_unit_range_db": float("inf") if mse == 0 else -10.0 * math.log10(mse),
        "sha256_eq": hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest() == hashlib.sha256(b.contiguous().numpy().tobytes()).hexdigest(),
    }
    if a.ndim == 4 and a.shape[-1] in (3, 4):
        rgb_mse = d[..., :3].square().mean().item()
        result["psnr_unit_range_rgb_db"] = float("inf") if rgb_mse == 0 else -10.0 * math.log10(rgb_mse)
        result["max_abs_rgb"] = d[..., :3].abs().max().item()
        if a.shape[-1] == 4:
            result["alpha_max_abs"] = d[..., 3].abs().max().item()
    return result


class Loader(importlib.abc.Loader):
    def __init__(self, base): self.base = base
    def create_module(self, spec):
        m = getattr(self.base, "create_module", None); return m(spec) if m else None
    def exec_module(self, module):
        self.base.exec_module(module); instrument(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "nodes": return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec and spec.loader: spec.loader = Loader(spec.loader)
        return spec


def client():
    ep = f"http://127.0.0.1:{cfg.port}"
    def req(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        r = urllib.request.Request(ep + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=15) as resp: return json.load(resp)
    try:
        for _ in range(240):
            try: req("/system_stats"); break
            except (OSError, ValueError): time.sleep(1)
        else: raise RuntimeError("server not ready")
        for idx, mode in enumerate(cfg.modes.split(",")):
            state.update(mode=mode, wall={}, latent=None, image=None, stats={}, cpu_half_prefix_cache=None, vae_conv2d_v4=None)
            started = time.perf_counter()
            request_graph = graph(mode, idx)
            save(f"request_{idx}_{mode}.json", request_graph)
            pid = req("/prompt", {"prompt": request_graph, "client_id": "qwen_ab"})["prompt_id"]
            for _ in range(6000):
                h = req("/history/" + pid)
                if pid in h: break
                time.sleep(0.2)
            else: raise TimeoutError
            item = h[pid]
            okay = item["status"]["status_str"] == "success"
            sys.path.insert(0, str(HIP_DIR))
            import rdna2_hip_ops as _hops_meta
            row = {
                "idx": idx, "mode": mode, "success": okay, "diagnostic_profile": cfg.profile,
                "warmup": mode == "warm" or idx < cfg.warmup_count,
                "diagnostic_split_trace": cfg.trace_split,
                "diagnostic_split_control": cfg.split_memory_cap_bytes is not None,
                "split_memory_cap_mib": cfg.split_memory_cap_mib,
                "split_memory_cap_bytes": cfg.split_memory_cap_bytes,
                "timing_not_for_speedup": bool(cfg.profile or cfg.trace_split),
                "wall": dict(state["wall"]), "request_wall_s": time.perf_counter() - started,
                "stats": dict(state["stats"]),
                "cpu_half_prefix_cache": state.get("cpu_half_prefix_cache"),
                "vae_conv2d_v4": state.get("vae_conv2d_v4"),
                "library": _hops_meta.library_metadata(),
                "v3_reference_library": _PATCH_STATE["v3_ref"].metadata if ("v3_orig" in mode and _PATCH_STATE.get("v3_ref") is not None) else None,
            }
            if not okay:
                row["messages"] = item["status"].get("messages")
            if okay:
                for kind in ("latent", "image"):
                    tensor = state[kind]
                    row[kind + "_tensor"] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "sha256": hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()}
                if mode == "base" and state["ref_latent"] is None:
                    state["ref_latent"], state["ref_image"] = state["latent"], state["image"]
                elif state["ref_latent"] is not None:
                    row["latent_err"] = err(state["latent"], state["ref_latent"])
                    row["image_err"] = err(state["image"], state["ref_image"])
                # P2/v4 ABBA does not need to execute FP32 base merely to record
                # paired errors. Keep this reference separate from exact hip_gemm
                # vs base, whose original acceptance contract is unchanged.
                p2_control_modes = {
                    "hip_full_sage_v3": "sage", "hip_full_sage_v3_gpucache": "sage",
                    "hip_full_sage_v3_hnd": "sage",
                    "hip_full_flash_v3": "flash", "hip_full_flash_v3_gpucache": "flash",
                    "hip_full_flash_v3_hnd": "flash",
                }
                family = "sage" if "sage" in mode else ("flash" if "flash" in mode else None)
                if mode in p2_control_modes and family not in state["p2_refs"]:
                    state["p2_refs"][family] = {"idx": idx, "mode": mode,
                        "latent": state["latent"], "image": state["image"],
                        "latent_tensor": row["latent_tensor"], "image_tensor": row["image_tensor"]}
                paired = state["p2_refs"].get(family)
                if paired is not None:
                    row["p2_reference"] = {k: paired[k] for k in
                        ("idx", "mode", "latent_tensor", "image_tensor")}
                    row["p2_latent_err"] = err(state["latent"], paired["latent"])
                    row["p2_image_err"] = err(state["image"], paired["image"])
                    if mode in ("hip_full_sage_v4", "hip_full_sage_v4_gpucache", "hip_full_sage_v4_cpuhalf"):
                        vae_changed = bool((row["vae_conv2d_v4"] or {}).get("enabled"))
                        row["p2_latent_exact_contract_passed"] = (
                            row["p2_latent_err"]["sha256_eq"] and row["p2_latent_err"]["max_abs"] == 0.0)
                        row["p2_exact_contract_scope"] = "latent" if vae_changed else "latent_and_image"
                        exact_keys = ("p2_latent_err",) if vae_changed else ("p2_latent_err", "p2_image_err")
                        row["p2_exact_contract_passed"] = all(
                            row[k]["sha256_eq"] and row[k]["max_abs"] == 0.0 for k in exact_keys)
                        row["p2_image_contract"] = "measured_vae_quality" if vae_changed else "bit_equal"
                elif mode in ("hip_full_sage_v4", "hip_full_sage_v4_gpucache", "hip_full_sage_v4_cpuhalf"):
                    row["p2_exact_contract_passed"] = None
                    row["p2_reference_missing"] = "Run a P2 Sage control before the exact v4 candidate"
            row["artifacts"] = []
            for node_output in item.get("outputs", {}).values():
                for image_info in node_output.get("images", []):
                    p = out / "images" / image_info.get("subfolder", "") / image_info["filename"]
                    if p.is_file():
                        row["artifacts"].append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            if mode in ("hip_gemm", "hip_gemm_nocache", "hip_gemm_v4") and okay:
                vae_changed = bool((row["vae_conv2d_v4"] or {}).get("enabled"))
                exact_keys = ("latent_err",) if vae_changed else ("latent_err", "image_err")
                row["exact_contract_scope"] = "latent" if vae_changed else "latent_and_image"
                row["exact_contract_passed"] = all(
                    row.get(kind, {}).get("sha256_eq") is True and row[kind]["max_abs"] == 0.0
                    for kind in exact_keys)
            state["runs"].append(row); save("runs.json", state["runs"])
            if row.get("p2_exact_contract_passed") is False:
                raise AssertionError(f"P2 exact E2E contract failed in {mode}")
            if row.get("exact_contract_passed") is False:
                raise AssertionError(f"Exact E2E contract failed in {mode}")
            if ("v3" in mode or "sage2_v4" in mode or "sage_v4" in mode) and okay and not row["stats"].get("direct_d128_attn_hit"):
                raise AssertionError(f"No direct D128 kernel hit in {mode}")
            print("QWEN_AB " + json.dumps(row), flush=True)
            if not okay: state["ok"] = False; break
    except Exception:
        save("harness_error.json", {"tb": traceback.format_exc()}); traceback.print_exc(); state["ok"] = False
    finally:
        os.kill(os.getpid(), signal.SIGINT)


os.environ.update({
    "HF_HUB_OFFLINE": "1",
    "HIP_VISIBLE_DEVICES": "0",
    "Q21_RDNA2_INT8_PATCH": "1",
    "Q21_RDNA2_ATTN_ALPHA": "1",
    "Q21_RDNA2_ENCODER_CPU": "0",
    "Q21_RDNA2_CONV3D_PATCH": "0",
    "Q21_CFG1_PROBE": "0",
    "TMPDIR": str(out / "temp"),
})
runtime = LAB / "runtime/ComfyUI"
sys.path.insert(0, str(runtime))
sys.meta_path.insert(0, Finder())
sys.argv = [
    str(runtime / "main.py"), "--listen", "127.0.0.1", "--port", str(cfg.port),
    "--extra-model-paths-config", str(LAB / "extra_model_paths.yaml"),
    "--disable-auto-launch", "--disable-triton-backend",
    "--use-split-cross-attention", "--reserve-vram", "1", "--vram-headroom", "3",
    "--input-directory", str(input_dir),
    "--output-directory", str(out / "images"),
    "--temp-directory", str(out / "temp"),
    "--user-directory", str(out / "user"),
    "--database-url", "sqlite:///" + str(out / "user/comfyui.db"),
]
os.chdir(out)
threading.Thread(target=client, daemon=True).start()
try:
    runpy.run_path(str(runtime / "main.py"), run_name="__main__")
except KeyboardInterrupt:
    pass
sys.exit(0 if state["ok"] else 1)
