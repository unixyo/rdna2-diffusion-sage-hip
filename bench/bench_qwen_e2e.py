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
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--seed", type=int, default=20261106)
ap.add_argument("--port", type=int, default=8462)
ap.add_argument("--resolution", type=int, default=0)  # 0=960x640 (workflow default)
ap.add_argument("--profile", action="store_true", help="Diagnostic CUDA-event attribution; timings are not speed claims")
ap.add_argument("--trace-split", action="store_true", help="Observe original attention split memory/steps without changing decisions; diagnostic timing only")
ap.add_argument("--split-memory-cap-mib", type=float, default=None,
                help="Diagnostic accuracy control: cap only original attention_split free memory; auto-enables tracing, never use its timings for speed claims")
ap.add_argument("--reference-image", action="append", nargs="+", help="One or more existing image paths; repeat for up to 16 references. Bare names resolve under the rehearsal input directory.")
prompt_group = ap.add_mutually_exclusive_group()
prompt_group.add_argument("--prompt", help="Override the conditioning prompt")
prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 prompt file")
ap.add_argument("--negative-prompt", help="Override the negative prompt; omit 'text' for text-readability tests")
ap.add_argument("--dry-run", action="store_true", help="Validate/copy references and save the API graph without loading models or using the GPU")
cfg = ap.parse_args()
cfg.split_memory_cap_bytes = None
if cfg.split_memory_cap_mib is not None:
    cap_bytes = cfg.split_memory_cap_mib * 1048576
    if not math.isfinite(cap_bytes) or cap_bytes < 1:
        ap.error("--split-memory-cap-mib must be finite and at least one byte")
    cfg.split_memory_cap_bytes = int(cap_bytes)
    cfg.trace_split = True

LAB = Path.home() / "DevSpace/qwen-image-21-rdna2-lab01"
REH = Path.home() / "DevSpace/rdna2-pro-research-20261102/rehearsal_qwen_20261106/scripts"
REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
out = Path(cfg.out).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "images").mkdir(exist_ok=True)
(out / "temp").mkdir(exist_ok=True)
runtime_meta = runtime_environment(out)
(out / "runtime.json").write_text(json.dumps(runtime_meta, indent=2) + "\n")

state = {
    "mode": None, "runs": [], "ref_latent": None, "ref_image": None,
    "ok": True, "wall": {}, "stats": {},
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
        source = REH / "input" / name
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

        use_qkv_cache = mode not in ("hip_gemm_nocache",)
        use_hip_gemm = mode not in ("base_qkv_cache",)
        use_hip_convrot = mode in ("hip_full", "hip_full_flash_v3", "hip_full_sage_v3")
        orig_x = x
        orig_shape = x.shape

        # Check 1-entry QKV input cache (same input tensor reused for to_q, to_k, to_v!)
        cache = _PATCH_STATE["qkv_cache"] if use_qkv_cache else None
        ver = 0 if orig_x.is_inference() else orig_x._version
        cache_key = (
            id(orig_x), orig_x.data_ptr(), ver,
            tuple(orig_x.shape), orig_x.dtype, convrot, convrot_groupsize,
            input_act, None if input_act_weight is None else input_act_weight.data_ptr(),
            input_act_eps, use_hip_convrot, weight_scale.numel() > 1,
        )
        if cache is not None and cache[1] is orig_x and cache[0] == cache_key:
            x_i8, x_scale = cache[2], cache[3]
            _bump("qkv_cache_hit")
            out_shape_prefix = orig_shape[:-1]
        else:
            x_i8 = x_scale = None
            # Try fused HIP ConvRot256 + (SwiGLU / GELU / None) + Quant in hip_full mode
            if use_hip_convrot and x.dtype == torch.float32 and convrot_groupsize == 256 and input_act in (None, "none", "swiglu", "gelu_tanh"):
                act_m = 0 if input_act in (None, "none") else (1 if input_act == "swiglu" else 2)
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                res_q = hops.hip_convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot))
                if res_q is not None:
                    x_i8, x_scale = res_q
                    _bump(f"hip_convrot_act{act_m}")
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

        out = hops.hip_int8_gemm_dequant(
            x_i8, w, x_scale, ws, bias=bias,
            residual=res_2d if can_fuse_res else None,
            residual_scale=residual_scale if can_fuse_res else None,
            out_dtype=out_dtype, separate_fma=False,
        )
        if out is not None:
            _bump("hip_gemm_hit")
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

    def ic_wrapped_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kw):
        mode = _PATCH_STATE["mode"]
        if mode in ("hip_flash_v3", "hip_sage_v3", "hip_full_flash_v3", "hip_full_sage_v3"):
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
                fn = hops.hip_sage_attention if "sage" in mode else hops.hip_flash_attention
                scale = kw.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = fn(q16, k16, v16, scale=scale, causal=False)
                if result is not None:
                    _bump("direct_d128_attn_hit")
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


def instrument(nodes):
    import torch
    _hooks_installed = {"done": False}
    orig_sample, orig_decode = nodes.KSampler.sample, nodes.VAEDecodeTiled.decode

    def sample(self, *a, **kw):
        if not _hooks_installed["done"]:
            _install_hooks()
            _hooks_installed["done"] = True
        _PATCH_STATE["qkv_cache"] = None
        _PATCH_STATE["hits"] = {}
        _PATCH_STATE["mode"] = state["mode"]
        if cfg.trace_split:
            from qwen_split_trace import SplitAttentionTrace
            import comfy.model_management as model_management
            _PATCH_STATE["split_trace"] = SplitAttentionTrace(
                model_management, len(state["runs"]), state["mode"],
                memory_cap_bytes=cfg.split_memory_cap_bytes)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        profiler = None
        if cfg.profile:
            from diffusion_profile import DiffusionProfiler
            profiler = DiffusionProfiler("qwen").install()
        t = time.perf_counter()
        try:
            with profiler.measure() if profiler else nullcontext():
                r = orig_sample(self, *a, **kw)
                torch.cuda.synchronize()
            denoise_elapsed = time.perf_counter() - t
        finally:
            _PATCH_STATE["qkv_cache"] = None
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
        state["stats"] = dict(_PATCH_STATE["hits"])
        state["latent"] = r[0]["samples"].detach().float().cpu()
        return r

    def decode(self, *a, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = orig_decode(self, *a, **kw)
        torch.cuda.synchronize()
        state["wall"]["vae"] = time.perf_counter() - t
        state["image"] = r[0].detach().float().cpu()
        return r

    nodes.KSampler.sample = sample
    nodes.VAEDecodeTiled.decode = decode
    nodes.KSampler.IS_CHANGED = classmethod(lambda cls, **k: float("nan"))


def err(a, b):
    d = a - b
    return {
        "max_abs": d.abs().max().item(),
        "rmse": d.square().mean().sqrt().item(),
        "sha256_eq": hashlib.sha256(a.numpy().tobytes()).hexdigest() == hashlib.sha256(b.numpy().tobytes()).hexdigest(),
    }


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
            state.update(mode=mode, wall={}, latent=None, image=None, stats={})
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
                "diagnostic_split_trace": cfg.trace_split,
                "diagnostic_split_control": cfg.split_memory_cap_bytes is not None,
                "split_memory_cap_mib": cfg.split_memory_cap_mib,
                "split_memory_cap_bytes": cfg.split_memory_cap_bytes,
                "timing_not_for_speedup": bool(cfg.profile or cfg.trace_split),
                "wall": dict(state["wall"]), "request_wall_s": time.perf_counter() - started,
                "stats": dict(state["stats"]),
                "library": _hops_meta.library_metadata(),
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
            row["artifacts"] = []
            for node_output in item.get("outputs", {}).values():
                for image_info in node_output.get("images", []):
                    p = out / "images" / image_info.get("subfolder", "") / image_info["filename"]
                    if p.is_file():
                        row["artifacts"].append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            if mode in ("hip_gemm", "hip_gemm_nocache") and okay:
                row["exact_contract_passed"] = all(
                    row.get(kind, {}).get("sha256_eq") is True and row[kind]["max_abs"] == 0.0
                    for kind in ("latent_err", "image_err"))
            state["runs"].append(row); save("runs.json", state["runs"])
            if row.get("exact_contract_passed") is False:
                raise AssertionError(f"Exact E2E contract failed in {mode}")
            if "v3" in mode and okay and not row["stats"].get("direct_d128_attn_hit"):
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
