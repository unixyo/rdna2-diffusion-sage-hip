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
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--port", type=int, default=8463)
ap.add_argument("--profile", action="store_true", help="Diagnostic CUDA-event attribution; timings are not speed claims")
ap.add_argument("--fingerprint", action="store_true", help="Diagnostic CPU hashes at conditioning/noise/latent/VAE boundaries; timings are not speed claims")
ap.add_argument("--situ-library", type=Path, help="Explicit isolated act_mode=3 override; *_situ modes otherwise use the native C++ prologue")
cfg = ap.parse_args()
_situ_modes = [m for m in cfg.modes.split(",") if m.endswith("_situ")]
if any(m[:-5] not in ("hip_full", "hip_full_flash_v3", "hip_full_sage_v3") for m in _situ_modes):
    ap.error("*_situ is restricted to approximate hip_full modes")
if cfg.situ_library is not None:
    cfg.situ_library = cfg.situ_library.expanduser().resolve()
    if not cfg.situ_library.is_file():
        ap.error("--situ-library must point to an existing isolated shared library")

LAB = Path.home() / "DevSpace/moss-image-rdna2-lab01"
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

        use_hip_convrot = mode in ("hip_full", "hip_full_flash_v3", "hip_full_sage_v3")
        use_qkv_cache = mode != "hip_gemm_nocache"
        orig_x = x
        orig_shape = x.shape

        cache = _PATCH["qkv_cache"] if use_qkv_cache else None
        ver = 0 if orig_x.is_inference() else orig_x._version
        cache_key = (
            id(orig_x), orig_x.data_ptr(), ver,
            tuple(orig_x.shape), orig_x.dtype, convrot, convrot_groupsize,
            input_act, None if input_act_weight is None else input_act_weight.data_ptr(),
            input_act_eps, use_hip_convrot, weight_scale.numel() > 1,
        )
        if cache is not None and cache[1] is orig_x and cache[0] == cache_key:
            a, sa = cache[2], cache[3]
            _bump("qkv_cache_hit")
            shape = orig_shape
        else:
            a = sa = None
            if use_situ and use_hip_convrot and convrot_groupsize == 256 and input_act == "situ":
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                result = (situ_prologue(x_2d, do_convrot=bool(convrot)) if situ_prologue is not None
                          else hops.hip_convrot256_quant(x_2d, act_mode=3, do_convrot=bool(convrot)))
                if result is not None:
                    a, sa = result
                    shape = (*orig_shape[:-1], orig_shape[-1] // 2)
                    _bump("hip_convrot_situ_hit")
                    _bump("hip_convrot_situ_isolated_hit" if situ_prologue is not None else "hip_convrot_situ_cpp_hit")
                    _bump(f"situ_M{x_2d.shape[0]}_K{x_2d.shape[1] // 2}")
                else:
                    _bump("hip_convrot_situ_fallback")
            if a is None and use_hip_convrot and convrot_groupsize == 256 and input_act in (None, "none", "swiglu", "gelu_tanh"):
                act_m = 0 if input_act in (None, "none") else (1 if input_act == "swiglu" else 2)
                x_2d = x.reshape(-1, x.shape[-1]).contiguous()
                res_q = hops.hip_convrot256_quant(x_2d, act_mode=act_m, do_convrot=bool(convrot))
                if res_q is not None:
                    a, sa = res_q
                    _bump(f"hip_convrot_act{act_m}")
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
        y = hops.hip_int8_gemm_dequant(
            a, w, sa, ws, bias=bias32, out_dtype=torch.float32, separate_fma=True
        )
        if y is not None:
            _bump("hip_gemm_hit")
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
        if mode in ("hip_flash_v3", "hip_sage_v3", "hip_full_flash_v3", "hip_full_sage_v3"):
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
                fn = hops.hip_sage_attention if "sage" in mode else hops.hip_flash_attention
                scale = kwargs.get("scale")
                scale = 128 ** -0.5 if scale is None else scale
                result = fn(q16, k16, v16, scale=scale, causal=causal)
                if result is not None:
                    _bump("direct_d128_attn_hit")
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
        _PATCH["qkv_cache"] = None
        _PATCH["hits"] = {}
        _PATCH["mode"] = state["mode"]
        if cfg.fingerprint:
            recorder = TensorFingerprintRecorder()
            state["fingerprint_recorder"] = recorder
            bound = sample_signature.bind(self, *a, **kw).arguments
            for name in ("positive", "negative", "latent_image"):
                recorder.capture("ksampler." + name, bound.get(name))
            recorder.capture("ksampler.settings", {name: bound.get(name) for name in
                ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        profiler = None
        if cfg.profile:
            from diffusion_profile import DiffusionProfiler
            profiler = DiffusionProfiler("moss").install()
        t = time.perf_counter()
        try:
            with profiler.measure() if profiler else nullcontext():
                r = orig_sample(self, *a, **kw)
                torch.cuda.synchronize()
            denoise_elapsed = time.perf_counter() - t
        finally:
            _PATCH["qkv_cache"] = None
            if profiler:
                save(f"profile_{len(state['runs'])}_{state['mode']}.json", profiler.finish())
        state["wall"]["denoise"] = denoise_elapsed
        if profiler:
            state["wall"]["profile_postprocess"] = time.perf_counter() - t - denoise_elapsed
        state["wall"]["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 1048576.0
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
                "diagnostic_fingerprint": cfg.fingerprint,
                "timing_not_for_speedup": cfg.profile or cfg.fingerprint,
                "wall": dict(state["wall"]), "request_wall_s": time.perf_counter() - started,
                "stats": dict(state["stats"]),
                "library": _hops_meta.library_metadata(),
                "library_snapshot_phase": "after_request_completed",
                "experimental_situ_prologue": state.get("situ_prologue_metadata") if mode.endswith("_situ") else None,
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
