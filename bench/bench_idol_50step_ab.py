"""Reproducible 50-step Idol 3DGS E2E sample + PLY validation + 8-view visual A/B.

Runs official `idol.sample` with identical official 50-step/CFG3/262144/seed42 lunchbox settings
using process-local attention monkeypatch (never touches idol-rdna2-lab01 files!).
Outputs PLYs, validation JSONs, 8-view orbit contact sheets, and pixel-diff comparison against
saved `triton_rdna2_full50_20261103` and `sage_rdna2_full50_20261107` references.
"""
import argparse, ctypes, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from upstream_readonly import ensure_upstream_readonly, runtime_environment
if __name__ == "__main__":
    ensure_upstream_readonly()
from pathlib import Path
import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
_DEFAULT_DEVSPACE = REPO_DIR.parents[2] if (REPO_DIR.parents[2] / "idol-rdna2-lab01").is_dir() else (Path.home() / "DevSpace")
DEVSPACE_DIR = Path(os.environ.get("DEVSPACE_DIR", str(_DEFAULT_DEVSPACE))).expanduser()
LAB = Path(os.environ.get("IDOL_LAB_DIR", str(DEVSPACE_DIR / "idol-rdna2-lab01"))).expanduser()

# Process-local experimental v2-compatible library; never replaces production files.
SO_PATH = Path(os.environ.get("RDNA2_IDOL_ATTENTION_LIBRARY", str(HIP_DIR / "librdna2_sage_flash_d64_v2.so"))).expanduser().resolve()
SELECTED_SO = {"path": str(SO_PATH), "sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest()}
_lib = ctypes.CDLL(str(SO_PATH))
_lib.rdna2_sage_d64_128x64_launch.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
]
_lib.rdna2_sage_d64_128x64_launch.restype = ctypes.c_int
_lib.rdna2_flash_d64_128x64_launch.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
]
_lib.rdna2_flash_d64_128x64_launch.restype = ctypes.c_int

_WS = {}
_HITS = {"n": 0, "fallback": 0}


def _sage_ws(q, k, stream_id: int):
    B, H, NQ, D = q.shape
    NK = k.shape[2]
    BH = B * H
    key = (q.device, stream_id, BH, NQ, NK, D)
    ws = _WS.get(key)
    if ws is None:
        ws = (
            torch.empty((B, H, NQ, D), device=q.device, dtype=torch.int8),
            torch.empty((B, H, NK, D), device=q.device, dtype=torch.int8),
            torch.empty((BH, (NQ + 63) // 64), device=q.device, dtype=torch.float32),
            torch.empty((BH, (NK + 63) // 64), device=q.device, dtype=torch.float32),
        )
        _WS[key] = ws
    return ws


def attention_metadata(variant):
    if variant.endswith("_v2"):
        return {"api": "legacy_v2_ctypes", "backend": "ctypes", "selected_attention_library": dict(SELECTED_SO)}
    if variant in ("hip_flash_v3", "hip_sage_v3", "hip_flash_v3_contig", "hip_sage_v3_contig", "hip_sage2_v4"):
        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import rdna2_hip_ops as hops
        metadata = hops.library_metadata()
        is_flash = "flash" in variant
        is_contig = variant.endswith("_contig")
        api = ("hip_idol_sage2_attention_strided" if variant == "hip_sage2_v4" else
               ("hip_idol_flash_attention" if is_flash else "hip_idol_sage_attention") + ("" if is_contig else "_strided"))
        return {"api": api,
                "backend": metadata["backends"]["idol_attention_v3"],
                "selected_attention_library": metadata["libraries"]["attention_v4" if variant == "hip_sage2_v4" else "idol_attention_v3"],
                "library_metadata": metadata}
    return {"api": variant, "backend": "triton", "selected_attention_library": None}


def make_sdpa(variant: str):
    idol_fn = None
    idol_strided_fn = None
    if variant in ("hip_flash_v3", "hip_sage_v3", "hip_flash_v3_contig", "hip_sage_v3_contig", "hip_sage2_v4"):
        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import rdna2_hip_ops as hops
        is_flash = "flash" in variant
        idol_fn = (hops.hip_idol_sage2_attention_strided if variant == "hip_sage2_v4" else
                   (hops.hip_idol_flash_attention if is_flash else hops.hip_idol_sage_attention))
        if not variant.endswith("_contig"):
            idol_strided_fn = (hops.hip_idol_sage2_attention_strided if variant == "hip_sage2_v4" else
                               (hops.hip_idol_flash_attention_strided if is_flash else hops.hip_idol_sage_attention_strided))
    def _sdpa(q, k, v):
        if (
            q.ndim != 4 or k.ndim != 4 or v.ndim != 4
            or q.device.type != "cuda" or k.device != q.device or v.device != q.device
            or q.shape[-1] != 64 or k.shape[-1] != 64 or v.shape[-1] != 64
            or q.shape[:2] != k.shape[:2] or k.shape != v.shape
        ):
            raise ValueError(f"{variant} requires CUDA 4D [B,H,N,64], got {tuple(q.shape)}")
        if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError(f"{variant} requires matching FP16/BF16/FP32 dtypes")
        if q.shape[2] <= 0 or k.shape[2] <= 0:
            raise ValueError("nonempty query/key sequences required")
        _HITS["n"] += 1
        orig_dt = q.dtype
        B, H, NQ, D = q.shape
        NK = k.shape[2]
        sc = float(D ** -0.5)
        if idol_strided_fn is not None:
            out_s = idol_strided_fn(q, k, v, scale=sc, bshd_output=True)
            if out_s is not None:
                _HITS[variant] = _HITS.get(variant, 0) + 1
                _HITS["strided_zero_copy_hit"] = _HITS.get("strided_zero_copy_hit", 0) + 1
                shape_key = f"idol_d64_H{H}_Sq{NQ}_Sk{NK}"
                _HITS[shape_key] = _HITS.get(shape_key, 0) + 1
                return out_s
            _HITS["fallback"] = _HITS.get("fallback", 0) + 1
            _HITS["strided_fallback"] = _HITS.get("strided_fallback", 0) + 1
        q16 = q.contiguous() if orig_dt == torch.float16 else q.to(torch.float16).contiguous()
        k16 = k.contiguous() if k.dtype == torch.float16 else k.to(torch.float16).contiguous()
        v16 = v.contiguous() if v.dtype == torch.float16 else v.to(torch.float16).contiguous()
        BH = B * H
        if idol_fn is not None:
            out = idol_fn(q16, k16, v16, scale=sc)
            if out is None:
                raise RuntimeError(f"{variant} unexpectedly rejected shape {tuple(q.shape)}")
            _HITS[variant] = _HITS.get(variant, 0) + 1
            shape_key = f"idol_d64_H{H}_Sq{NQ}_Sk{NK}"
            _HITS[shape_key] = _HITS.get(shape_key, 0) + 1
            return out if orig_dt == torch.float16 else out.to(orig_dt)
        o = torch.empty_like(q16)
        stream_id = int(torch.cuda.current_stream(q16.device).cuda_stream)
        st = ctypes.c_void_p(stream_id)
        if variant == "hip_flash_v2":
            rc = _lib.rdna2_flash_d64_128x64_launch(q16.data_ptr(), k16.data_ptr(), v16.data_ptr(), o.data_ptr(), 0, BH, NQ, NK, sc, st)
        elif variant == "hip_sage_v2":
            qq, kq, qs, ks = _sage_ws(q16, k16, stream_id)
            rc = _lib.rdna2_sage_d64_128x64_launch(q16.data_ptr(), k16.data_ptr(), v16.data_ptr(), qq.data_ptr(), kq.data_ptr(), qs.data_ptr(), ks.data_ptr(), o.data_ptr(), BH, NQ, NK, sc, st)
        else:
            raise ValueError(variant)
        assert rc == 0, f"{variant} rc={rc}"
        return o if orig_dt == torch.float16 else o.to(orig_dt)
    return _sdpa


RENDER_PROTOCOLS = {
    "historical_448": {"size": 448, "frames": 8, "yaw_base": 0.0, "pitch": 15.0,
                       "radius": 2.5, "fov": 34.0, "bg": 27, "flip_x180": True},
    "official_512": {"size": 512, "frames": 8, "yaw_base": 0.0, "pitch": 14.0,
                     "radius": 2.5, "fov": 34.0, "bg": 27, "flip_x180": True},
}
HISTORICAL_REFERENCE = Path(
    os.environ.get(
        "IDOL_HISTORICAL_REF",
        str(DEVSPACE_DIR / "forgem/rdna2-hip-kernels/results/idol_50step_ref_triton/preview"),
    )
).expanduser()


def _image_signature(path):
    from PIL import Image
    path = Path(path)
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return {"path": str(path), "shape": list(a.shape),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pixels_sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def _render_preview(ply, preview_dir, out, protocol="official_512"):
    # The upstream renderer compiles LAB/cache/gsplat_cpu_preview. Give this
    # process-local module a repo-owned root, leaving the lab immutable.
    sandbox = out / "renderer"
    (sandbox / "scripts").mkdir(parents=True, exist_ok=True)
    (sandbox / "cache").mkdir(parents=True, exist_ok=True)
    src = LAB / "scripts/gsplat_cpu_preview.cpp"
    dst = sandbox / "scripts/gsplat_cpu_preview.cpp"
    shutil.copy2(src, dst)
    spec = importlib.util.spec_from_file_location("readonly_idol_renderer", LAB / "scripts/render_orbit_previews.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LAB = sandbox
    # The historical 0.385/0.412 gates used 448/pitch15. The official lab's
    # saved 512/pitch14 views are a separate, exactly reproduced protocol.
    render_config = dict(RENDER_PROTOCOLS[protocol])
    sys.argv = ["render_orbit_previews", "--ply", str(ply), "--out", str(preview_dir)]
    for name in ("size", "frames", "yaw_base", "pitch", "radius", "fov", "bg"):
        sys.argv += ["--" + name.replace("_", "-"), str(render_config[name])]
    sys.argv += ["--flip-x180"]
    module.main()
    (preview_dir / "render_config.json").write_text(json.dumps(render_config, indent=2) + "\n")
    return {"config": render_config, "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "binary_sha256": hashlib.sha256((sandbox / "cache/gsplat_cpu_preview").read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["triton_ref", "hip_flash_v2", "hip_sage_v2", "hip_flash_v3", "hip_sage_v3", "hip_flash_v3_contig", "hip_sage_v3_contig", "hip_sage2_v4"], required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", action="store_true", help="Diagnostic full-denoiser event profile; do not use its wall time as a speed claim")
    ap.add_argument("--condition-cache", action="store_true", help="Memoize the immutable timestep-independent condition branch during sample_flow")
    ap.add_argument("--reference", type=Path, help="Reference preview directory; defaults to the selected historical/official protocol")
    ap.add_argument("--reference-input", type=Path, help="Prepared input associated with reference views, if it is not next to them")
    ap.add_argument("--render-protocol", choices=list(RENDER_PROTOCOLS), default="historical_448")
    ap.add_argument("--prepared-input", type=Path, help="Replay an exact saved RGB1024 condition image; timing is labelled prepared_input_replay")
    args = ap.parse_args()
    if args.reference is None:
        args.reference = HISTORICAL_REFERENCE if args.render_protocol == "historical_448" else LAB / "outputs/triton_rdna2_full50_20261103/preview"
    args.out = args.out.resolve()
    runtime = runtime_environment(args.out)
    os.environ.update({
        "TOKENIZERS_PARALLELISM": "false", "ATTN_BACKEND": "sage_rdna2",
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "IDOL_RDNA2_FLASH_M": "32", "IDOL_RDNA2_FLASH_N": "64",
        "IDOL_RDNA2_BATCH_CFG": "0", "IDOL_RDNA2_COMPILE": "0",
    })
    torch.set_num_threads(2)
    (args.out / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")

    sys.path.insert(0, str(LAB))
    sys.path.insert(0, str(LAB / "upstream"))
    sys.path.insert(0, str(LAB / "scripts"))
    import idol.models.layers as idol_layers
    import scripts.rdna2_sage_attention as idol_sage
    import idol.sample as idol_sample
    import idol.pipeline as idol_pipeline

    if args.variant == "triton_ref":
        import scripts.rdna2_flash_attention as idol_triton
        triton_sdpa = idol_triton.sdpa
        def counted_triton_sdpa(*a, **kw):
            _HITS["triton_ref"] = _HITS.get("triton_ref", 0) + 1
            return triton_sdpa(*a, **kw)
        idol_triton.sdpa = counted_triton_sdpa
        idol_layers.ATTN_BACKEND = "triton_rdna2"
    else:
        idol_layers.ATTN_BACKEND = "sage_rdna2"
        idol_sage.sdpa = make_sdpa(args.variant)
    if args.prepared_input:
        from PIL import Image
        with Image.open(args.prepared_input) as source_image:
            if source_image.mode != "RGB" or source_image.size != (1024, 1024):
                raise ValueError("--prepared-input requires the model's saved RGB1024 image")
            prepared = source_image.copy()
        def replay_preprocess(self, image, mode="synthetic", crop_margin=None):
            return prepared.copy()
        idol_pipeline.IdolPipeline.preprocess = replay_preprocess
    measured_preprocess = idol_pipeline.IdolPipeline.preprocess
    def timed_preprocess(self, *a, **kw):
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        result = measured_preprocess(self, *a, **kw)
        torch.cuda.synchronize()
        stage["preprocess_s"] = time.perf_counter() - t_start
        return result
    idol_pipeline.IdolPipeline.preprocess = timed_preprocess
    timing_scope = "prepared_input_replay" if args.prepared_input else "full_pipeline"
    libraries = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HIP_DIR.glob("*.so")}
    attention_runtime = attention_metadata(args.variant)
    attention_runtime["snapshot_phase"] = "before_idol_sample_main"
    stage = {}
    orig_sample_flow = idol_pipeline.sample_flow
    def timed_sample_flow(*a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if args.condition_cache:
            from idol_condition_cache import ConditionContextCache
            condition_cache = ConditionContextCache(backend_token=lambda: (args.variant, idol_layers.ATTN_BACKEND, id(idol_sage.sdpa)))
            with condition_cache.install(a[0]):
                result = orig_sample_flow(*a, **kw)
        else:
            condition_cache = None
            result = orig_sample_flow(*a, **kw)
        torch.cuda.synchronize()
        stage["denoise_s"] = time.perf_counter() - t0
        if condition_cache:
            stage["condition_cache"] = condition_cache.report()
            (args.out / "condition_cache.json").write_text(json.dumps(stage["condition_cache"], indent=2) + "\n")
        return result
    idol_pipeline.sample_flow = timed_sample_flow
    profiler = None
    if args.profile:
        from idol_profile import DenoiserProfiler
        profiler = DenoiserProfiler().install()

    sys.argv = [
        "idol.sample", "--no_optimize",
        "--weights", str(LAB / "weights/authorized-local"),
        "--image", str(LAB / "upstream/demo/examples/obj-lunchbox.webp"),
        "--mode", "synthetic", "--steps", str(args.steps),
        "--cfg_strength", "3.0", "--num_gaussians", "262144",
        "--seed", "42", "--out", str(args.out),
    ]
    if str(HIP_DIR) not in sys.path:
        sys.path.insert(0, str(HIP_DIR))
    import rdna2_hip_ops as _hops_clean
    _hops_clean.release_cpp_scratch()
    _WS.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    idol_sample.main()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
    cpp_scratch_bytes = sum(int(r[8]) for r in _hops_clean.cpp_scratch_snapshot())
    _hops_clean.release_cpp_scratch()
    _WS.clear()
    torch.cuda.empty_cache()
    attention_runtime_after_sample = attention_metadata(args.variant)
    attention_runtime_after_sample["snapshot_phase"] = "after_idol_sample_main_outside_timed_scope"
    # Persist completed GPU evidence before CPU render/visual checks, which can fail independently.
    (args.out / "sample_metrics.json").write_text(json.dumps({
        "variant": args.variant, "steps": args.steps, "wall_total_s": wall_s,
        "denoise_s": stage["denoise_s"], "preprocess_s": stage.get("preprocess_s"),
        "preprocessing_included": not bool(args.prepared_input), "timing_not_for_speedup": args.profile,
        "peak_alloc_mib": peak_mib, "cpp_scratch_mib": round(cpp_scratch_bytes / 1048576.0, 3),
        "hip_attn_hits": dict(_HITS),
        "condition_cache": stage.get("condition_cache"), "timing_scope": timing_scope,
        "libraries_sha256_before_sample": libraries,
        "selected_attention_library": attention_runtime["selected_attention_library"],
        "attention_runtime": attention_runtime,
        "attention_runtime_after_sample": attention_runtime_after_sample,
        "input": _image_signature(args.out / "obj-lunchbox_input.png")}, indent=2) + "\n")
    if profiler:
        profile = profiler.finish()
        profile["denoise_wall_s"] = stage["denoise_s"]
        (args.out / "denoiser_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
        print("IDOL_PROFILE", json.dumps(profile), flush=True)

    ply = args.out / "obj-lunchbox.ply"
    val_out = args.out / "validation.json"
    subprocess.run([sys.executable, "-B", str(LAB / "scripts/validate_official_ply.py"), "--ply", str(ply), "--json", str(val_out)], check=True)
    preview_dir = args.out / "preview"
    render_meta = _render_preview(ply, preview_dir, args.out, args.render_protocol)
    from compare_idol_views import compare_views
    limit = 0.40 if "flash" in args.variant else 0.45
    visual = compare_views(preview_dir, args.reference, threshold=limit)
    input_signature = _image_signature(args.out / "obj-lunchbox_input.png")
    reference_input = args.reference_input or (args.reference.parent / "obj-lunchbox_input.png")
    if not reference_input.exists() and args.reference.resolve() == HISTORICAL_REFERENCE.resolve():
        reference_input = LAB / "outputs/triton_rdna2_full50_20261103/obj-lunchbox_input.png"
    reference_input_signature = _image_signature(reference_input) if reference_input.exists() else None
    same_input = bool(reference_input_signature and input_signature["pixels_sha256"] == reference_input_signature["pixels_sha256"])
    visual["input"] = input_signature
    visual["reference_input"] = reference_input_signature
    visual["input_pixels_equal"] = same_input
    # A fresh reference is generation evidence, not its own accuracy claim.
    visual["reference_generation"] = args.variant == "triton_ref"
    visual["acceptance_applicable"] = args.steps == 50 and args.variant != "triton_ref" and same_input
    (args.out / "visual_metrics.json").write_text(json.dumps(visual, indent=2) + "\n")
    meta = {
        "variant": args.variant, "steps": args.steps, "cfg_strength": 3.0,
        "num_gaussians": 262144, "seed": 42,
        "wall_total_s": wall_s, "denoise_s": stage["denoise_s"],
        "preprocess_s": stage.get("preprocess_s"), "preprocessing_included": not bool(args.prepared_input),
        "timing_not_for_speedup": args.profile, "timing_scope": timing_scope,
        "prepared_input_replay": str(args.prepared_input) if args.prepared_input else None,
        "condition_cache": stage.get("condition_cache"),
        "peak_alloc_mib": peak_mib, "cpp_scratch_mib": round(cpp_scratch_bytes / 1048576.0, 3),
        "hip_attn_hits": dict(_HITS),
        "libraries_sha256": libraries,
        "selected_attention_library": attention_runtime["selected_attention_library"],
        "attention_runtime": attention_runtime,
        "attention_runtime_after_sample": attention_runtime_after_sample,
        "ply_sha256": hashlib.sha256(ply.read_bytes()).hexdigest(),
        "validation": json.loads(val_out.read_text()),
        "visual": visual, "renderer": render_meta,
        "readonly_upstreams": runtime["readonly_upstreams"],
    }
    (args.out / "bench_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("IDOL_50STEP_DONE", json.dumps({k: meta[k] for k in
          ("variant", "steps", "wall_total_s", "denoise_s", "timing_not_for_speedup",
           "peak_alloc_mib", "hip_attn_hits", "ply_sha256")}), flush=True)
    if args.steps == 50 and args.variant != "triton_ref":
        if not same_input:
            raise SystemExit("Idol visual gate is not comparable: prepared RGB input differs or reference input is unknown")
        if not visual["passed"]:
            raise SystemExit(f"Idol visual gate failed: {visual['mean_rgb_diff_255']:.6f} > {limit}")


if __name__ == "__main__":
    main()
