"""Isolated same-process E2E A/B harness for MOSS-Image on RX 6900 XT (gfx1030).

Compares against the CURRENT production baseline (MOSS_RDNA2_INT8_LAYOUT=fused,
MOSS_RDNA2_ATTENTION=auto):
  - base:        Production baseline (Triton fused_gemm + exact FP32 math_attention)
  - hip_gemm:    + Direct HIP sdot4 128x128x64 GEMM (separate_fma=True, 0-bit identical!)
  - hip_gemm_ic: + Infinity-Cache head-chunked FP32 attention (<=105 MiB)
  - hip_full:    + Fused HIP Radix-4 ConvRot256 + SwiGLU/GELU + Rowwise Quant

Never modifies moss-image-rdna2-lab01 files. Runs on private port 8463.
"""
import argparse, hashlib, importlib.abc, importlib.machinery, json, os, runpy
import signal, sys, threading, time, traceback, urllib.request
from contextlib import nullcontext
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly, runtime_environment
ensure_upstream_readonly()

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--workflow", default="sft_fast4_int8_512.json")
ap.add_argument("--modes", default="warm,base,hip_gemm,hip_gemm_ic,hip_full,base")
ap.add_argument("--warmup-count", type=int, default=0, help="Prespecified initial rows excluded from steady ABBA; every row is retained")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--port", type=int, default=8463)
ap.add_argument("--profile", action="store_true", help="Diagnostic CUDA-event attribution; timings are not speed claims")
ap.add_argument("--fingerprint", action="store_true", help="Diagnostic CPU hashes at conditioning/noise/latent/VAE boundaries; timings are not speed claims")
ap.add_argument("--situ-library", type=Path, help="Explicit isolated act_mode=3 override; *_situ modes otherwise use the native C++ prologue")
cfg = ap.parse_args()
if cfg.warmup_count < 0 or cfg.warmup_count > len(cfg.modes.split(",")):
    ap.error("--warmup-count must be within the requested mode list")
_situ_modes = [m for m in cfg.modes.split(",") if m.endswith("_situ")]
if any(m[:-5] not in (
    "hip_full",
    "hip_full_v3_orig_flash", "hip_full_v3_orig_sage",
    "hip_full_flash_v3", "hip_full_sage_v3",
    "hip_full_flash_v3_hnd", "hip_full_sage_v3_hnd",
    "hip_full_sage2_v4", "hip_full_sage_v4", "hip_full_sage_v4_bshd", "hip_full_sage_v4_short",
) for m in _situ_modes):
    ap.error("*_situ is restricted to approximate hip_full modes")
if cfg.situ_library is not None:
    cfg.situ_library = cfg.situ_library.expanduser().resolve()
    if not cfg.situ_library.is_file():
        ap.error("--situ-library must point to an existing isolated shared library")

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
_DEFAULT_DEVSPACE = REPO_DIR.parents[2] if (REPO_DIR.parents[2] / "moss-image-rdna2-lab01").is_dir() else (Path.home() / "DevSpace")
DEVSPACE_DIR = Path(os.environ.get("DEVSPACE_DIR", str(_DEFAULT_DEVSPACE))).expanduser()
LAB = Path(os.environ.get("MOSS_LAB_DIR", str(DEVSPACE_DIR / "moss-image-rdna2-lab01"))).expanduser()
out = Path(cfg.out).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "images").mkdir(exist_ok=True)
(out / "temp").mkdir(exist_ok=True)
runtime_meta = runtime_environment(out)
(out / "runtime.json").write_text(json.dumps(runtime_meta, indent=2) + "\n")

state = {
    "mode": None, "runs": [], "ref_latent": None, "ref_image": None,
    "ok": True, "wall": {}, "stats": {},
    "p2_latent": None, "p2_image": None, "p2_mode": None,
}

_PATCH = {"mode": "base", "hits": {}, "qkv_cache": None}


def _bump(k):
    _PATCH["hits"][k] = _PATCH["hits"].get(k, 0) + 1


def save(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def graph(mode, idx):
    g = json.loads((LAB / "workflows" / cfg.workflow).read_text())
    g["8"]["inputs"]["seed"] = cfg.seed
    g["11"]["inputs"]["filename_prefix"] = f"moss_ab_{idx}_{mode}"
    return g


def _install_hooks():
    import math, torch
    sys.path.insert(0, str(HIP_DIR))
    import rdna2_hip_ops as hops
    from comfy_kitchen.backends import eager as eager_backend
    from comfy_kitchen.backends.eager import quantization as eager
    import comfy.ops

    orig_int8_linear = eager_backend.int8_linear
    orig_sdpa = comfy.ops.scaled_dot_product_attention
    situ_prologue = None
    if cfg.situ_library is not None:
        from situ_experiment import SituPrologue
        situ_prologue = SituPrologue(cfg.situ_library)
        state["situ_prologue_metadata"] = situ_prologue.metadata
    elif _situ_modes and hops.library_metadata()["backends"]["convrot"] != "cpp":
        raise RuntimeError("Native *_situ modes require the C++ backend; use --situ-library for an explicit isolated override")

    def _get_v3_ref():
        v3_ref = _PATCH.get("v3_ref")
        if v3_ref is None:
            from v3_ref_ops import V3RefRuntime
            v3_ref = V3RefRuntime()
            _PATCH["v3_ref"] = v3_ref
        return v3_ref

    def hip_moss_int8_linear(
        x, weight, weight_scale, bias=None, out_dtype=torch.bfloat16,
        convrot=False, convrot_groupsize=256, input_act=None,
        input_act_weight=None, input_act_eps=0.0,
        residual=None, residual_scale=None,
    ):
        requested_mode = _PATCH["mode"]
        use_situ = requested_mode.endswith("_situ")
        mode = requested_mode[:-5] if use_situ else requested_mode
        if mode in ("base", "warm") or x.dtype != torch.float32 or out_dtype != torch.float32:
            _bump("base_int8")
            return orig_int8_linear(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual,
                residual_scale=residual_scale,
            )

        is_v3_orig = mode in ("hip_full_v3_orig_flash", "hip_full_v3_orig_sage")
        is_layout_v4 = mode == "hip_full_sage_v4_bshd"
        is_short_v4 = mode == "hip_full_sage_v4_short"
        use_hip_convrot = is_v3_orig or mode in (
            "hip_full",
            "hip_full_flash_v3", "hip_full_sage_v3",
            "hip_full_flash_v3_hnd", "hip_full_sage_v3_hnd",
    "hip_full_sage2_v4", "hip_full_sage_v4", "hip_full_sage_v4_bshd", "hip_full_sage_v4_short",
        )
        use_qkv_cache = mode != "hip_gemm_nocache"
        orig_x = x
        orig_shape = x.shape

        cache = _PATCH["qkv_cache"] if use_qkv_cache else None
        ver = 0 if orig_x.is_inference() else orig_x._version
        cache_key = (
            id(orig_x), orig_x.data_ptr(), ver,
            tuple(orig_x.shape), orig_x.dtype, convrot, convrot_groupsize,
            input_act, None if input_act_weight is None else input_act_weight.data_ptr(),
            input_act_eps, use_hip_convrot, is_v3_orig, weight_scale.numel() > 1,
        )
        if cache is not None and cache[1] is orig_x and cache[0] == cache_key:
            a, sa = cache[2], cache[3]
            _bump("qkv_cache_hit")
            shape = orig_shape
        else:
            a = sa = None
            if use_situ and use_hip_convrot and convrot_groupsize == 256 and input_act == "situ":
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                if is_v3_orig:
                    result = _get_v3_ref().convrot256_quant(x_2d, act_mode=3, do_convrot=bool(convrot))
                else:
                    result = (situ_prologue(x_2d, do_convrot=bool(convrot)) if situ_prologue is not None
                              else hops.hip_convrot256_quant(x_2d, act_mode=3, do_convrot=bool(convrot)))
                if result is not None:
                    a, sa = result
                    shape = (*orig_shape[:-1], orig_shape[-1] // 2)
                    _bump("hip_convrot_situ_hit")
                    _bump("v3_orig_convrot_situ_hit" if is_v3_orig else
                          ("hip_convrot_situ_isolated_hit" if situ_prologue is not None else "hip_convrot_situ_cpp_hit"))
                    _bump(f"situ_M{x_2d.shape[0]}_K{x_2d.shape[1] // 2}")
                else:
                    _bump("hip_convrot_situ_fallback")
            if a is None and use_hip_convrot and convrot_groupsize == 256 and input_act in (None, "none", "swiglu", "gelu_tanh"):
                act_m = 0 if input_act in (None, "none") else (1 if input_act == "swiglu" else 2)
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                res_q = (_get_v3_ref().convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot))
                         if is_v3_orig else hops.hip_convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot)))
                if res_q is not None:
                    a, sa = res_q
                    _bump(f"v3_orig_convrot_act{act_m}" if is_v3_orig else f"hip_convrot_act{act_m}")
                    shape = orig_shape
            if a is None:
                xx = eager._apply_input_act(x, input_act, input_act_weight, input_act_eps)
                if convrot:
                    h = eager._build_hadamard(convrot_groupsize, device=xx.device, dtype=xx.dtype)
                    xx = eager._rotate_activation(xx, h, convrot_groupsize)
                shape = xx.shape
                a, sa = eager.quantize_int8_rowwise(xx.reshape(-1, shape[-1]))
                _bump("exact_quant")
            sa = sa.to(device=x.device, dtype=torch.float32).reshape(-1).contiguous()
            if use_qkv_cache and input_act in (None, "none"):
                _PATCH["qkv_cache"] = (cache_key, orig_x, a, sa)
            else:
                _PATCH["qkv_cache"] = None

        w = weight.to(device=x.device).contiguous()
        ws = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1).contiguous()
        bias32 = None if bias is None else bias.to(device=x.device, dtype=torch.float32).reshape(-1).contiguous()
        if is_v3_orig:
            y = _get_v3_ref().int8_gemm_dequant(
                a, w, sa, ws, bias=bias32, out_dtype=torch.float32, separate_fma=True
            )
            if y is not None:
                _bump("hip_gemm_hit")
                _bump("v3_orig_gemm_hit")
                return eager._apply_residual(y.reshape(*shape[:-1], w.shape[0]), residual, residual_scale)
        else:
            # Layout/short-dispatch opt-ins keep the original P2 GEMM entry and arithmetic.
            gemm_fn = hops.hip_int8_gemm_v4 if "_v4" in mode and not (is_layout_v4 or is_short_v4) else hops.hip_int8_gemm_dequant
            y = gemm_fn(
                a, w, sa, ws, bias=bias32, out_dtype=torch.float32, separate_fma=True
            )
            if y is not None:
                _bump("hip_gemm_hit")
                if is_short_v4:
                    _bump("short_dispatch_p2_gemm_hit")
                return eager._apply_residual(y.reshape(*shape[:-1], w.shape[0]), residual, residual_scale)
        _bump("hip_gemm_fallback")
        return orig_int8_linear(
            x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
            convrot=convrot, convrot_groupsize=convrot_groupsize,
            input_act=input_act, input_act_weight=input_act_weight,
            input_act_eps=input_act_eps, residual=residual,
            residual_scale=residual_scale,
        )

    def hip_moss_sdpa(q, k, v, *args, **kwargs):
        mode = _PATCH["mode"]
        if mode.endswith("_situ"):
            mode = mode[:-5]
        if mode in ("hip_full_v3_orig_flash", "hip_full_v3_orig_sage"):
            mask = kwargs.get("attn_mask", args[0] if args else None)
            dropout = kwargs.get("dropout_p", args[1] if len(args) > 1 else 0.0)
            causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
            if (mask is None and dropout == 0.0 and not kwargs.get("enable_gqa", False)
                and q.ndim == k.ndim == v.ndim == 4
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and k.shape[:2] == q.shape[:2] and v.shape[:2] == q.shape[:2]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
                and k.shape[-2] == v.shape[-2]):
                q16, k16, v16 = (x.to(torch.float16).contiguous() for x in (q, k, v))
                scale = kwargs.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = _get_v3_ref().attention_hnd(q16, k16, v16, scale=scale, causal=causal, sage=("sage" in mode))
                _bump("direct_d128_attn_hit")
                _bump("v3_orig_hnd_attn_hit")
                _bump(f"direct_d128_H{q.shape[1]}_Sq{q.shape[2]}_Sk{k.shape[2]}")
                return result.to(q.dtype)
            _bump("direct_d128_attn_fallback")
        if mode in ("hip_flash_v3", "hip_sage_v3", "hip_full_flash_v3", "hip_full_sage_v3",
                    "hip_sage2_v4", "hip_full_sage2_v4", "hip_full_sage_v4", "hip_full_sage_v4_bshd",
                    "hip_full_sage_v4_short"):
            mask = kwargs.get("attn_mask", args[0] if args else None)
            dropout = kwargs.get("dropout_p", args[1] if len(args) > 1 else 0.0)
            causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
            if (mask is None and dropout == 0.0 and not kwargs.get("enable_gqa", False)
                and q.ndim == k.ndim == v.ndim == 4
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and k.shape[:2] == q.shape[:2] and v.shape[:2] == q.shape[:2]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
                and k.shape[-2] == v.shape[-2]):
                scale = kwargs.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                # Explicit measured-shape routing; all other P2/v3/v4 modes are unchanged.
                if (mode == "hip_full_sage_v4_short" and q.shape[1] == 24
                        and q.shape[2] == k.shape[2] and q.shape[2] in (37, 1061)):
                    q16, k16, v16 = (x.to(torch.float16).contiguous() for x in (q, k, v))
                    result = hops.hip_sage_attention(q16, k16, v16, scale=scale, causal=causal)
                    if result is not None:
                        _bump("direct_d128_attn_hit")
                        _bump("direct_d128_hnd_ref_hit")
                        _bump("direct_d128_short_hnd_hit")
                        _bump(f"direct_d128_H{q.shape[1]}_Sq{q.shape[2]}_Sk{k.shape[2]}")
                        return result.to(q.dtype)
                    _bump("direct_d128_short_hnd_fallback")
                fn_s = (hops.hip_sage2_attention_strided if "sage2_v4" in mode else
                        (hops.hip_sage_attention_strided if "sage" in mode else hops.hip_flash_attention_strided))
                bshd_output = mode == "hip_full_sage_v4_bshd"
                result = fn_s(q, k, v, scale=scale, causal=causal, bshd_output=bshd_output)
                if result is not None:
                    _bump("direct_d128_attn_hit")
                    if bshd_output:
                        if (tuple(result.shape) != tuple(q.shape) or result.dtype != q.dtype
                                or result.stride(1) != q.shape[-1]
                                or result.stride(2) != q.shape[1] * q.shape[-1]
                                or result.stride(3) != 1):
                            raise AssertionError("MOSS v4 BSHD-backed output view contract failed")
                        _bump("direct_d128_strided_bshd_output_hit")
                    else:
                        _bump("direct_d128_strided_bhsd_hit")
                        if mode == "hip_full_sage_v4_short":
                            _bump("direct_d128_short_strided_hit")
                    _bump(f"direct_d128_H{q.shape[1]}_Sq{q.shape[2]}_Sk{k.shape[2]}")
                    return result
                q16, k16, v16 = (x.to(torch.float16).contiguous() for x in (q, k, v))
                fn = (hops.hip_sage2_attention_strided if "sage2_v4" in mode else
                      (hops.hip_sage_attention if "sage" in mode else hops.hip_flash_attention))
                result = fn(q16, k16, v16, scale=scale, causal=causal)
                if result is not None:
                    _bump("direct_d128_attn_hit")
                    _bump(f"direct_d128_H{q.shape[1]}_Sq{q.shape[2]}_Sk{k.shape[2]}")
                    return result.to(q.dtype)
            _bump("direct_d128_attn_fallback")
        if mode in ("hip_flash_v3_hnd", "hip_sage_v3_hnd", "hip_full_flash_v3_hnd", "hip_full_sage_v3_hnd"):
            mask = kwargs.get("attn_mask", args[0] if args else None)
            dropout = kwargs.get("dropout_p", args[1] if len(args) > 1 else 0.0)
            causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
            if (mask is None and dropout == 0.0 and not kwargs.get("enable_gqa", False)
                and q.ndim == k.ndim == v.ndim == 4
                and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and k.dtype == q.dtype and v.dtype == q.dtype
                and k.shape[:2] == q.shape[:2] and v.shape[:2] == q.shape[:2]
                and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
                and k.shape[-2] == v.shape[-2]):
                q16, k16, v16 = (x.to(torch.float16).contiguous() for x in (q, k, v))
                fn = (hops.hip_sage2_attention_strided if "sage2_v4" in mode else
                      (hops.hip_sage_attention if "sage" in mode else hops.hip_flash_attention))
                scale = kwargs.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = fn(q16, k16, v16, scale=scale, causal=causal)
                if result is not None:
                    _bump("direct_d128_attn_hit")
                    _bump("direct_d128_hnd_ref_hit")
                    _bump(f"direct_d128_H{q.shape[1]}_Sq{q.shape[2]}_Sk{k.shape[2]}")
                    return result.to(q.dtype)
            _bump("direct_d128_attn_fallback")
        if mode in ("hip_gemm_ic", "hip_full"):
            mask = kwargs.get("attn_mask", args[0] if args else None)
            dropout = kwargs.get("dropout_p", args[1] if len(args) > 1 else 0.0)
            causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
            if (
                mask is None and dropout == 0.0 and not causal and not kwargs.get("enable_gqa", False)
                and q.ndim == 4 and q.shape[0] == 1 and q.dtype == torch.float32
                and k.dtype == torch.float32 and v.dtype == torch.float32
                and k.shape[:2] == q.shape[:2] and v.shape[:2] == q.shape[:2]
                and q.shape[-1] == k.shape[-1] and k.shape[-2] == v.shape[-2]
            ):
                H, Sq, D = q.shape[1], q.shape[2], q.shape[3]
                Sk = k.shape[2]
                # Only chunk when full score matrix exceeds Infinity Cache (~96 MiB)
                if H * Sq * Sk * 4 > 96 * 1024 * 1024:
                    scale = kwargs.get("scale", None)
                    actual_scale = (D ** -0.5) if scale is None else scale
                    per_head = Sq * Sk * 4
                    max_hc = max(1, int((105 * 1024 * 1024) // max(per_head, 1)))
                    hc = 1
                    while (hc * 2) <= max_hc and (hc * 2) <= H and (H % (hc * 2) == 0):
                        hc *= 2
                    r = torch.empty((H, Sq, v.shape[-1]), device=q.device, dtype=torch.float32)
                    s_buf = torch.empty((hc, Sq, Sk), device=q.device, dtype=torch.float32)
                    with torch.autocast(enabled=False, device_type="cuda"):
                        for h0 in range(0, H, hc):
                            h1 = h0 + hc
                            qh = q[0, h0:h1].contiguous()
                            kh = k[0, h0:h1].contiguous()
                            vh = v[0, h0:h1].contiguous()
                            torch.baddbmm(s_buf, qh, kh.transpose(1, 2), beta=0, alpha=actual_scale, out=s_buf)
                            torch.softmax(s_buf, dim=-1, out=s_buf)
                            torch.bmm(s_buf, vh, out=r[h0:h1])
                    _bump("ic_attn_hit")
                    return r.unsqueeze(0)
        _bump("attn_base")
        return orig_sdpa(q, k, v, *args, **kwargs)

    eager_backend.int8_linear = hip_moss_int8_linear
    comfy.ops.scaled_dot_product_attention = hip_moss_sdpa


def instrument(nodes):
    import torch
    done = {"hooks": False}
    orig_sample, orig_decode = nodes.KSampler.sample, nodes.VAEDecode.decode
    if cfg.fingerprint:
        import inspect
        import comfy.sample as comfy_sample
        from tensor_fingerprint import TensorFingerprintRecorder
        sample_signature = inspect.signature(orig_sample)
        decode_signature = inspect.signature(orig_decode)
        original_prepare_noise = comfy_sample.prepare_noise

        def prepare_noise(*args, **kwargs):
            recorder = state.get("fingerprint_recorder")
            if recorder is not None:
                recorder.capture("prepare_noise.latent_input", args[0] if args else kwargs.get("latent_image"))
                recorder.capture("prepare_noise.seed", args[1] if len(args) > 1 else kwargs.get("seed"))
            noise = original_prepare_noise(*args, **kwargs)
            if recorder is not None:
                recorder.capture("prepare_noise.output", noise)
            return noise

        comfy_sample.prepare_noise = prepare_noise
        # Capture the actual first numerical solver input after noise_scaling,
        # rather than calling the all-zero KSampler latent input the initial x.
        import functools
        import comfy.samplers as comfy_samplers
        original_ksampler_sample = comfy_samplers.KSAMPLER.sample

        def ksampler_sample(self, *args, **kwargs):
            recorder = state.get("fingerprint_recorder")
            if recorder is None:
                return original_ksampler_sample(self, *args, **kwargs)
            original_function = self.sampler_function

            @functools.wraps(original_function)
            def solver(model, initial_x, sigmas, *solver_args, **solver_kwargs):
                recorder.capture("sampler.initial_x_after_noise_scaling", initial_x)
                recorder.capture("sampler.sigmas", sigmas)
                result = original_function(model, initial_x, sigmas, *solver_args, **solver_kwargs)
                recorder.capture("sampler.output_before_inverse_noise_scaling", result)
                return result

            self.sampler_function = solver
            try:
                return original_ksampler_sample(self, *args, **kwargs)
            finally:
                self.sampler_function = original_function

        comfy_samplers.KSAMPLER.sample = ksampler_sample

    def sample(self, *a, **kw):
        if not done["hooks"]:
            _install_hooks()
            done["hooks"] = True
        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import rdna2_hip_ops as _hops_clean
        _PATCH["qkv_cache"] = None
        _PATCH["hits"] = {}
        _PATCH["mode"] = state["mode"]
        _hops_clean.release_cpp_scratch()
        if _PATCH.get("v3_ref") is not None:
            _PATCH["v3_ref"].release_scratch()
        if cfg.fingerprint:
            recorder = TensorFingerprintRecorder()
            state["fingerprint_recorder"] = recorder
            bound = sample_signature.bind(self, *a, **kw).arguments
            for name in ("positive", "negative", "latent_image"):
                recorder.capture("ksampler." + name, bound.get(name))
            recorder.capture("ksampler.settings", {name: bound.get(name) for name in
                ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")})
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        profiler = None
        if cfg.profile:
            from diffusion_profile import DiffusionProfiler
            profiler = DiffusionProfiler("moss").install()
        t = time.perf_counter()
        cpp_scratch_bytes = 0
        v3_scratch_bytes = 0
        try:
            with profiler.measure() if profiler else nullcontext():
                r = orig_sample(self, *a, **kw)
                torch.cuda.synchronize()
            denoise_elapsed = time.perf_counter() - t
            cpp_scratch_bytes = sum(int(row[8]) for row in _hops_clean.cpp_scratch_snapshot())
            if _PATCH.get("v3_ref") is not None:
                v3_scratch_bytes = _PATCH["v3_ref"].scratch_bytes()
        finally:
            _PATCH["qkv_cache"] = None
            _hops_clean.release_cpp_scratch()
            if _PATCH.get("v3_ref") is not None:
                _PATCH["v3_ref"].release_scratch()
            if profiler:
                save(f"profile_{len(state['runs'])}_{state['mode']}.json", profiler.finish())
        state["wall"]["denoise"] = denoise_elapsed
        if profiler:
            state["wall"]["profile_postprocess"] = time.perf_counter() - t - denoise_elapsed
        state["wall"]["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 1048576.0
        state["wall"]["cpp_scratch_mib"] = round(cpp_scratch_bytes / 1048576.0, 3)
        state["wall"]["v3_ref_scratch_mib"] = round(v3_scratch_bytes / 1048576.0, 3)
        state["stats"] = dict(_PATCH["hits"])
        if cfg.fingerprint:
            state["fingerprint_recorder"].capture("ksampler.output", r[0]["samples"])
        state["latent"] = r[0]["samples"].detach().float().cpu()
        return r

    def decode(self, *a, **kw):
        if cfg.fingerprint:
            bound = decode_signature.bind(self, *a, **kw).arguments
            state["fingerprint_recorder"].capture("vae.input", bound.get("samples"))
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = orig_decode(self, *a, **kw)
        torch.cuda.synchronize()
        state["wall"]["vae"] = time.perf_counter() - t
        if cfg.fingerprint:
            state["fingerprint_recorder"].capture("vae.output", r[0])
        state["image"] = r[0].detach().float().cpu()
        return r

    nodes.KSampler.sample = sample
    nodes.VAEDecode.decode = decode
    nodes.KSampler.IS_CHANGED = classmethod(lambda cls, **k: float("nan"))


def err(a, b):
    d = a - b
    return {
        "max_abs": d.abs().max().item(),
        "rmse": d.square().mean().sqrt().item(),
        "sha256_eq": hashlib.sha256(a.numpy().tobytes()).hexdigest() == hashlib.sha256(b.numpy().tobytes()).hexdigest(),
    }

def tensor_metadata(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest()}


def image_error(a, b):
    import math
    rgb_a, rgb_b = a[..., :3], b[..., :3]
    metrics = err(rgb_a, rgb_b)
    metrics["mean_rgb_diff_255"] = (rgb_a - rgb_b).abs().mean().item() * 255.0
    metrics["psnr_db"] = -20.0 * math.log10(metrics["rmse"]) if metrics["rmse"] else None
    metrics["psnr_infinite"] = metrics["rmse"] == 0.0
    metrics["data_range"] = 1.0
    return metrics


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
            state.update(mode=mode, wall={}, latent=None, image=None, stats={}, fingerprint_recorder=None)
            started = time.perf_counter()
            request_graph = graph(mode, idx)
            save(f"request_{idx}_{mode}.json", request_graph)
            pid = req("/prompt", {"prompt": request_graph, "client_id": "moss_ab"})["prompt_id"]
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
                "diagnostic_fingerprint": cfg.fingerprint,
                "timing_not_for_speedup": cfg.profile or cfg.fingerprint,
                "wall": dict(state["wall"]), "request_wall_s": time.perf_counter() - started,
                "stats": dict(state["stats"]),
                "library": _hops_meta.library_metadata(),
                "v3_reference_library": _PATCH["v3_ref"].metadata if ("v3_orig" in mode and _PATCH.get("v3_ref") is not None) else None,
                "library_snapshot_phase": "after_request_completed",
                "experimental_situ_prologue": state.get("situ_prologue_metadata") if mode.endswith("_situ") else None,
            }
            is_layout_v4 = mode in ("hip_full_sage_v4_bshd", "hip_full_sage_v4_bshd_situ")
            is_short_v4 = mode in ("hip_full_sage_v4_short", "hip_full_sage_v4_short_situ")
            if is_layout_v4:
                row["moss_v4_layout"] = {
                    "attention": "P2 Sage v3", "gemm": "P2 separate_fma",
                    "logical_output": "BHSD", "output_storage": "BSHD",
                    "bshd_output": True, "arithmetic_change": False,
                    "successful_calls": row["stats"].get("direct_d128_strided_bshd_output_hit", 0),
                    "required_reference_mode": "hip_full_sage_v3_situ" if mode.endswith("_situ") else "hip_full_sage_v3",
                }
            if is_short_v4:
                row["moss_v4_short_dispatch"] = {
                    "attention": "P2 Sage v3", "gemm": "P2 separate_fma",
                    "gemm_api": "hip_int8_gemm_dequant", "separate_fma": True,
                    "logical_output": "BHSD", "bshd_output": False,
                    "arithmetic_change": False, "policy": "explicit measured-shape dispatch",
                    "hnd_predicate": {"heads": 24, "head_dim": 128, "equal_qk_lengths": True,
                                      "lengths": [37, 1061]},
                    "hnd_calls": row["stats"].get("direct_d128_short_hnd_hit", 0),
                    "strided_calls": row["stats"].get("direct_d128_short_strided_hit", 0),
                    "p2_gemm_calls": row["stats"].get("short_dispatch_p2_gemm_hit", 0),
                    "required_reference_mode": "hip_full_sage_v3_situ" if mode.endswith("_situ") else "hip_full_sage_v3",
                }
            if mode.endswith("_situ"):
                cpp_meta = row["library"]["cpp_extension"]
                isolated = cfg.situ_library is not None
                row["situ_prologue"] = {
                    "kind": "isolated_override" if isolated else "native_cpp",
                    "api": "rdna2_fused_convrot256_quant_launch" if isolated else "hip_convrot256_quant",
                    "act_mode": 3, "backend": "ctypes" if isolated else row["library"]["backends"]["convrot"],
                    "successful_calls": row["stats"].get("hip_convrot_situ_hit", 0),
                    "metadata_snapshot_phase": "after_request_completed",
                    "library": state["situ_prologue_metadata"] if isolated else row["library"]["libraries"]["diffusion"],
                    "cpp_extension_loaded": None if isolated else cpp_meta["loaded"],
                    "cpp_extension_sha256": None if isolated else cpp_meta["actual_extension_sha256"],
                }
            if cfg.fingerprint and state.get("fingerprint_recorder") is not None:
                fp_name = f"fingerprint_{idx}_{mode}.json"
                save(fp_name, {"idx": idx, "mode": mode, **state["fingerprint_recorder"].result()})
                row["tensor_fingerprint"] = {"path": str(out / fp_name),
                    "sha256": hashlib.sha256((out / fp_name).read_bytes()).hexdigest()}
            if not okay:
                row["messages"] = item["status"].get("messages")
            if okay:
                row["latent_tensor"] = tensor_metadata(state["latent"])
                row["image_tensor"] = tensor_metadata(state["image"])
                if mode in ("hip_full_sage_v3_situ", "hip_full_sage_v3", "hip_sage_v3") and state["p2_latent"] is None:
                    state["p2_latent"], state["p2_image"], state["p2_mode"] = state["latent"], state["image"], mode
                if state["p2_latent"] is not None:
                    row["p2_reference_mode"] = state["p2_mode"]
                    row["latent_err_vs_p2"] = err(state["latent"], state["p2_latent"])
                    row["image_err_vs_p2"] = image_error(state["image"], state["p2_image"])
                if mode == "base" and state["ref_latent"] is None:
                    state["ref_latent"], state["ref_image"] = state["latent"], state["image"]
                elif state["ref_latent"] is not None:
                    row["latent_err"] = err(state["latent"], state["ref_latent"])
                    row["image_err"] = image_error(state["image"], state["ref_image"])
            row["artifacts"] = []
            for node_output in item.get("outputs", {}).values():
                for image_info in node_output.get("images", []):
                    p = out / "images" / image_info.get("subfolder", "") / image_info["filename"]
                    if p.is_file():
                        row["artifacts"].append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
            if mode in ("hip_gemm", "hip_gemm_nocache", "hip_gemm_v4") and okay:
                row["exact_contract_passed"] = all(
                    row.get(kind, {}).get("sha256_eq") is True and row[kind]["max_abs"] == 0.0
                    for kind in ("latent_err", "image_err"))
            if is_layout_v4 and okay:
                # image_err_vs_p2 is an RGB quality metric. Exact acceptance covers
                # every channel (including alpha) and the full latent tensor.
                row["p2_exact_contract_scope"] = "full_latent_and_image_all_channels"
                row["p2_full_tensor_contract"] = {}
                for kind in ("latent", "image"):
                    reference = state["p2_" + kind]
                    if reference is None:
                        row["p2_full_tensor_contract"][kind] = {"reference_available": False}
                        continue
                    actual_meta = row[kind + "_tensor"]
                    reference_meta = tensor_metadata(reference)
                    shape_equal = actual_meta["shape"] == reference_meta["shape"]
                    dtype_equal = actual_meta["dtype"] == reference_meta["dtype"]
                    full_error = err(state[kind], reference) if shape_equal and dtype_equal else {}
                    row["p2_full_tensor_contract"][kind] = {
                        "reference_available": True, "reference": reference_meta,
                        "shape_equal": shape_equal, "dtype_equal": dtype_equal,
                        "bytes_equal": actual_meta["sha256"] == reference_meta["sha256"],
                        "max_abs": full_error.get("max_abs"), "rmse": full_error.get("rmse"),
                    }
                row["p2_exact_contract_passed"] = (
                    row.get("p2_reference_mode") == row["moss_v4_layout"]["required_reference_mode"]
                    and all(check.get("reference_available") is True
                            and check.get("shape_equal") is True and check.get("dtype_equal") is True
                            and check.get("bytes_equal") is True and check.get("max_abs") == 0.0
                            for check in row["p2_full_tensor_contract"].values()))
                layout_hits = row["moss_v4_layout"]["successful_calls"]
                row["layout_contract_passed"] = (
                    layout_hits > 0 and layout_hits == row["stats"].get("direct_d128_attn_hit", 0)
                    and row["stats"].get("direct_d128_attn_fallback", 0) == 0)
            if is_short_v4 and okay:
                # image_err_vs_p2 is an RGB quality metric. Exact acceptance covers
                # every channel (including alpha) and the full latent tensor.
                row["p2_exact_contract_scope"] = "full_latent_and_image_all_channels"
                row["p2_full_tensor_contract"] = {}
                for kind in ("latent", "image"):
                    reference = state["p2_" + kind]
                    if reference is None:
                        row["p2_full_tensor_contract"][kind] = {"reference_available": False}
                        continue
                    actual_meta = row[kind + "_tensor"]
                    reference_meta = tensor_metadata(reference)
                    shape_equal = actual_meta["shape"] == reference_meta["shape"]
                    dtype_equal = actual_meta["dtype"] == reference_meta["dtype"]
                    full_error = err(state[kind], reference) if shape_equal and dtype_equal else {}
                    row["p2_full_tensor_contract"][kind] = {
                        "reference_available": True, "reference": reference_meta,
                        "shape_equal": shape_equal, "dtype_equal": dtype_equal,
                        "bytes_equal": actual_meta["sha256"] == reference_meta["sha256"],
                        "max_abs": full_error.get("max_abs"), "rmse": full_error.get("rmse"),
                    }
                row["p2_exact_contract_passed"] = (
                    row.get("p2_reference_mode") == row["moss_v4_short_dispatch"]["required_reference_mode"]
                    and all(check.get("reference_available") is True
                            and check.get("shape_equal") is True and check.get("dtype_equal") is True
                            and check.get("bytes_equal") is True and check.get("max_abs") == 0.0
                            for check in row["p2_full_tensor_contract"].values()))
                short_meta = row["moss_v4_short_dispatch"]
                stats = row["stats"]
                expected_hnd_calls = sum(stats.get(f"direct_d128_H24_Sq{s}_Sk{s}", 0)
                                         for s in (37, 1061))
                short_meta["expected_hnd_calls_from_observed_shapes"] = expected_hnd_calls
                row["short_dispatch_contract_passed"] = (
                    stats.get("direct_d128_attn_hit", 0) > 0
                    and short_meta["hnd_calls"] == expected_hnd_calls
                    and short_meta["hnd_calls"] + short_meta["strided_calls"] == stats["direct_d128_attn_hit"]
                    and stats.get("direct_d128_attn_fallback", 0) == 0
                    and stats.get("direct_d128_short_hnd_fallback", 0) == 0
                    and stats.get("hip_gemm_hit", 0) > 0
                    and short_meta["p2_gemm_calls"] == stats["hip_gemm_hit"]
                    and stats.get("hip_gemm_fallback", 0) == 0)
            state["runs"].append(row); save("runs.json", state["runs"])
            if is_layout_v4 and okay and (not row["p2_exact_contract_passed"] or not row["layout_contract_passed"]):
                raise AssertionError(f"MOSS v4 layout must preserve P2 latent/image bytes and use BSHD output: {mode}")
            if is_short_v4 and okay and (not row["p2_exact_contract_passed"] or not row["short_dispatch_contract_passed"]):
                raise AssertionError(f"MOSS v4 short dispatch must preserve P2 full tensor bytes and routing coverage: {mode}")
            if row.get("exact_contract_passed") is False:
                raise AssertionError(f"Exact E2E contract failed in {mode}")
            if ("v3" in mode or "sage2_v4" in mode or "sage_v4" in mode) and okay and not row["stats"].get("direct_d128_attn_hit"):
                raise AssertionError(f"No direct D128 kernel hit in {mode}")
            if mode.endswith("_situ") and okay and not row["stats"].get("hip_convrot_situ_hit"):
                raise AssertionError(f"No isolated SITU prologue hit in {mode}")
            print("MOSS_AB " + json.dumps(row), flush=True)
            if not okay: state["ok"] = False; break
    except Exception:
        save("harness_error.json", {"tb": traceback.format_exc()}); traceback.print_exc(); state["ok"] = False
    finally:
        os.kill(os.getpid(), signal.SIGINT)


os.environ.update({
    "HF_HUB_OFFLINE": "1",
    "HIP_VISIBLE_DEVICES": "0",
    "MOSS_RDNA2_INT8_PATCH": "1",
    "MOSS_RDNA2_INT8_LAYOUT": "fused",
    "MOSS_RDNA2_ATTENTION": "auto",
    "TRITON_CACHE_DIR": str(out / "triton-cache"),
    "TMPDIR": str(out / "temp"),
})
runtime = LAB / "runtime/ComfyUI"
sys.path.insert(0, str(runtime))
sys.meta_path.insert(0, Finder())
sys.argv = [
    str(runtime / "main.py"), "--listen", "127.0.0.1", "--port", str(cfg.port),
    "--base-directory", str(LAB),
    "--models-directory", str(LAB / "models"),
    "--output-directory", str(out / "images"),
    "--input-directory", str(LAB / "input"),
    "--temp-directory", str(out / "temp"),
    "--user-directory", str(out / "user"),
    "--database-url", "sqlite:///" + str(out / "user/comfyui.db"),
    "--use-pytorch-cross-attention",
    "--disable-comfy-compiler",
]
os.chdir(out)
threading.Thread(target=client, daemon=True).start()
try:
    runpy.run_path(str(runtime / "main.py"), run_name="__main__")
except KeyboardInterrupt:
    pass
sys.exit(0 if state["ok"] else 1)
