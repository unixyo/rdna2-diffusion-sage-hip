#!/usr/bin/env python3
"""Isolated v4 remainder diagnostics and decode-only Conv3d -> Conv2d probe.

All profiled intervals are diagnostics. VAE ABBA uses separate uninstrumented
calls with identical latent inputs, per-arm scratch/cache release and alternating
ABBA/BAAB blocks. The parent harness still returns the original P2 decoded image.
This script changes no upstream file and does not change production dispatch.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from upstream_readonly import ensure_upstream_readonly, runtime_environment

def sha_tensor(x):
    x = x.detach().contiguous().cpu()
    return hashlib.sha256(x.view(dtype=__import__("torch").uint8).numpy().tobytes()).hexdigest()

def metrics(a, b):
    import torch
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    d = a - b
    mse = float(d.square().mean())
    result = {"shape": list(a.shape), "finite": bool(torch.isfinite(b).all()),
            "bitwise_equal": sha_tensor(a) == sha_tensor(b),
            "max_abs": float(d.abs().max()), "rmse": math.sqrt(mse),
            "psnr_unit_range_db": float("inf") if mse == 0 else -10 * math.log10(mse),
            "baseline_sha256": sha_tensor(a), "candidate_sha256": sha_tensor(b)}
    if a.ndim == 4 and a.shape[-1] in (3, 4):
        rgb_mse = float(d[..., :3].square().mean())
        result["psnr_unit_range_rgb_db"] = float("inf") if rgb_mse == 0 else -10 * math.log10(rgb_mse)
        result["max_abs_rgb"] = float(d[..., :3].abs().max())
        if a.shape[-1] == 4:
            result["alpha_max_abs"] = float(d[..., 3].abs().max())
    return result

def descriptor(x):
    if hasattr(x, "shape"):
        return {"shape": list(x.shape), "stride": list(x.stride()),
                "dtype": str(x.dtype), "device": str(x.device)}
    if isinstance(x, (tuple, list)):
        return [descriptor(y) for y in x[:4]]
    return str(x)[:120]

def add_shape_wrapper(prof, owner, name, category):
    if not hasattr(owner, name):
        return
    original = getattr(owner, name)
    @functools.wraps(original)
    def wrapped(*a, **kw):
        if not prof.active:
            return original(*a, **kw)
        desc = {"operation": name, "args": [descriptor(x) for x in a[:3]],
                "kwargs": {k: descriptor(v) for k,v in kw.items()}}
        with prof.region(category):
            prof.regions[-1]["shape_metadata"] = desc
            return original(*a, **kw)
    setattr(owner, name, wrapped)
    prof.restore.append((owner, name, original))

def detailed_finish(prof):
    import torch
    torch.cuda.synchronize()
    rows = {}
    for r in prof.regions:
        desc = r.get("shape_metadata")
        if desc is None:
            continue
        key = json.dumps(desc, sort_keys=True)
        if key not in rows:
            rows[key] = {"category":r["category"], **desc, "calls":0, "inclusive_ms":0.0}
        rows[key]["calls"] += 1
        rows[key]["inclusive_ms"] += r["start"].elapsed_time(r["end"])
    return sorted(rows.values(), key=lambda r:r["inclusive_ms"], reverse=True)

from v4_vae import unit_temporal_conv2d

def install_vae_probe(cfg):
    import torch
    import torch.nn.functional as F
    import nodes
    from idol_profile import DenoiserProfiler
    cls = nodes.VAEDecodeTiled if cfg.target == "qwen" else nodes.VAEDecode
    original = cls.decode
    if getattr(original, "_v4_remainder_probe", False):
        return
    harness_globals = original.__globals__
    state = harness_globals["state"]
    done = set()
    @functools.wraps(original)
    def decode(self, *a, **kw):
        mode = state["mode"]
        if mode != cfg.vae_probe_mode or mode in done:
            return original(self,*a,**kw)
        done.add(mode)
        result = original(self,*a,**kw)
        saved_wall = dict(state["wall"])
        saved_image = state["image"]
        reference = result[0].detach().float().cpu()
        report = {"mode":mode, "candidate":"unit_temporal_conv2d", "scope":"VAEDecode on one identical latent",
                  "no_upstream_edits":True, "baseline_profile":None, "candidate_profile":None,
                  "library":None, "abba":None}
        import rdna2_hip_ops as hops
        report["library"] = hops.library_metadata()
        def profile_once(use_candidate):
            prof = DenoiserProfiler()
            for name,cat in (("conv2d","conv2d"),("conv3d","conv3d"),("group_norm","group_norm"),
                             ("normalize","rms_normalize"),("silu","swish"),("interpolate","upsample"),
                             ("pad","padding"),("scaled_dot_product_attention","attention")):
                add_shape_wrapper(prof,F,name,cat)
            for name,cat in (("cat","concat"),("addcmul","residual"),("stack","stack")):
                add_shape_wrapper(prof,torch,name,cat)
            prof.active = 1
            prof.host_started = time.perf_counter()
            lowering_stats = {}
            try:
                context = unit_temporal_conv2d() if use_candidate else __import__("contextlib").nullcontext({})
                with context as lowering_stats:
                    with prof.region("denoiser_unclassified"):
                        output = original(self,*a,**kw)
                    torch.cuda.synchronize()
            finally:
                prof.active = 0
                prof.host_finished = time.perf_counter()
                shapes = detailed_finish(prof)
                info = prof.finish()
            info.update(scope="VAE decode only", operation_shapes=shapes,
                        lowering_hits=dict(lowering_stats), timing_not_for_speedup=True)
            info["categories"]["vae_other"] = info["categories"].pop("denoiser_unclassified")
            info["pixel_error_vs_same_latent_p2"] = metrics(reference,output[0])
            return info, output
        # Compile/tune both convolution ranks before diagnostic attribution.
        # These warmups are excluded from every reported steady timing.
        for candidate in (False, True):
            with unit_temporal_conv2d() if candidate else __import__("contextlib").nullcontext():
                warm = original(self, *a, **kw)
                torch.cuda.synchronize()
            del warm
        report["profile_algorithms_warmed"] = True
        report["baseline_profile"], baseline_probe = profile_once(False)
        report["candidate_profile"], candidate_probe = profile_once(True)
        for label,pixels in (("baseline",baseline_probe[0]),("conv2d",candidate_probe[0])):
            from PIL import Image
            arr = pixels[0].detach().float().cpu().clamp(0,1).mul(255).round().byte().numpy()
            Image.fromarray(arr).save(cfg.out / ("vae_"+label+".png"))
        del baseline_probe, candidate_probe
        rows = []
        if cfg.vae_abba_blocks:
            # Warm both algorithms before measuring. Timed calls have no profiler hooks.
            for candidate in (False,True):
                with unit_temporal_conv2d() if candidate else __import__("contextlib").nullcontext():
                    warm = original(self,*a,**kw)
                    torch.cuda.synchronize()
                del warm
            for block in range(cfg.vae_abba_blocks):
                order = (False,True,True,False) if block % 2 == 0 else (True,False,False,True)
                slots = []
                for candidate in order:
                    hops.release_cpp_scratch()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    with unit_temporal_conv2d() if candidate else __import__("contextlib").nullcontext({}) as hits:
                        started = time.perf_counter()
                        value = original(self,*a,**kw)
                        torch.cuda.synchronize()
                        wrapper_elapsed = time.perf_counter()-started
                        elapsed = float(state["wall"]["vae"])
                    error = metrics(reference,value[0])
                    slots.append({"candidate":candidate, "wall_s":elapsed, "wrapper_wall_s":wrapper_elapsed,
                                  "peak_alloc_mib":torch.cuda.max_memory_allocated()/1048576,
                                  "lowering_hits":dict(hits), "error":error})
                    del value
                a_mean = statistics.mean(x["wall_s"] for x in slots if not x["candidate"])
                b_mean = statistics.mean(x["wall_s"] for x in slots if x["candidate"])
                rows.append({"block":block, "a_s":a_mean, "b_s":b_mean,"ratio":a_mean/b_mean,"slots":slots})
                (cfg.out/"vae_abba_progress.json").write_text(json.dumps(rows,indent=2)+"\n")
            report["abba"]={"timing_not_for_speedup":False,"blocks":cfg.vae_abba_blocks,
                "a_median_s":statistics.median(r["a_s"] for r in rows),
                "b_median_s":statistics.median(r["b_s"] for r in rows),
                "paired_ratio_median":statistics.median(r["ratio"] for r in rows),
                "candidate_wins":sum(r["b_s"]<r["a_s"] for r in rows), "rows":rows}
        state["wall"] = saved_wall
        state["image"] = saved_image
        (cfg.out/"vae_remainder_profile.json").write_text(json.dumps(report,indent=2)+"\n")
        print("V4_VAE_REMAINDER",json.dumps({"mode":mode,"candidate_error":report["candidate_profile"]["pixel_error_vs_same_latent_p2"],
              "abba_summary":None if report["abba"] is None else {k:v for k,v in report["abba"].items() if k!="rows"}}),flush=True)
        return result
    decode._v4_remainder_probe = True
    cls.decode = decode

def install_diffusion_profiler(cfg):
    import torch
    import diffusion_profile
    base = diffusion_profile.DiffusionProfiler
    class RichDiffusionProfiler(base):
        def install(self):
            super().install()
            if self.model == "qwen":
                import comfy.ldm.qwen_image21.model as qm
                for name in ("put","prefetch","take"):
                    self.maybe_wrap(qm.PoseBranchCache,name,"prefix_cache_"+name)
            for owner,name,category in ((torch,"cat","layout_cat"),(torch,"stack","layout_stack"),
                                         (torch.Tensor,"to","cast_or_device_copy"),
                                         (torch.Tensor,"contiguous","layout_contiguous")):
                add_shape_wrapper(self,owner,name,category)
            install_vae_probe(cfg)
            return self
        def finish(self):
            shapes = detailed_finish(self)
            value = super().finish()
            value["remainder_operation_shapes"] = shapes
            value["remainder_note"] = "Copy/event intervals can include stream waits; they are not hardware-only transfer durations."
            return value
    diffusion_profile.DiffusionProfiler = RichDiffusionProfiler

def idol_profile(cfg, extra):
    import torch
    from safetensors.torch import load_file
    from tensordict import TensorDict
    from idol_profile import DenoiserProfiler
    devspace = Path(os.environ.get("DEVSPACE_DIR",str(Path.home()/"DevSpace")))
    lab = Path(os.environ.get("IDOL_LAB_DIR",str(devspace/"idol-rdna2-lab01")))
    for p in (lab,lab/"upstream",lab/"scripts",REPO/"src"): sys.path.insert(0,str(p))
    from idol.models import LatentSeqMMFlowModel, layers
    import scripts.rdna2_sage_attention as sage
    from bench_idol_50step_ab import make_sdpa, attention_metadata
    conf=json.loads((lab/"weights/authorized-local/config.json").read_text())
    torch.set_num_threads(2);torch.manual_seed(20261103)
    model=LatentSeqMMFlowModel(**conf["denoiser"]["args"])
    model.load_state_dict(load_file(str(lab/"weights/authorized-local/denoiser.safetensors")),strict=True)
    model.eval().requires_grad_(False).to("cuda")
    noise=TensorDict({"latent":torch.randn(1,model.q_token_length,model.in_channels,device="cuda"),
                      "camera":torch.randn(1,1,model.cam_channels,device="cuda")},batch_size=1,device="cuda")
    cond=TensorDict({"feature1":torch.randn(1,4101,conf["denoiser"]["args"]["cond_channels"],device="cuda"),
                     "feature2":torch.randn(1,4101,conf["denoiser"]["args"]["cond2_channels"],device="cuda")},batch_size=1,device="cuda")
    layers.ATTN_BACKEND="sage_rdna2";sage.sdpa=make_sdpa(cfg.idol_mode)
    timestep=torch.tensor([500.0],device="cuda")
    with torch.inference_mode(): model(noise,timestep,cond)
    torch.cuda.synchronize()
    prof=DenoiserProfiler().install()
    # DenoiserProfiler already wraps Linear.forward; add inner F.linear shape attribution.
    add_shape_wrapper(prof,torch.nn.functional,"linear","linear_matmul")
    add_shape_wrapper(prof,torch.nn.functional,"gelu","gelu")
    add_shape_wrapper(prof,torch.nn.functional,"normalize","rms_normalize")
    import rdna2_hip_ops as hops
    hops.release_cpp_scratch();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(): value=model(noise,timestep,cond)
    torch.cuda.synchronize()
    shape_rows=detailed_finish(prof);result=prof.finish()
    result.update(operation_shapes=shape_rows,library=hops.library_metadata(),
                  attention_runtime=attention_metadata(cfg.idol_mode),
                  output_sha256={k:sha_tensor(value[k]) for k in ("latent","camera")},
                  peak_alloc_mib=torch.cuda.max_memory_allocated()/1048576)
    (cfg.out/"idol_remainder_profile.json").write_text(json.dumps(result,indent=2)+"\n")
    hops.release_cpp_scratch();torch.cuda.empty_cache()
    print("V4_IDOL_PROFILE",json.dumps(result["categories"]),flush=True)

def moss_attention_probe(cfg):
    """Compare HND conversion vs P2 strided path, cold and steady separately."""
    import torch
    sys.path.insert(0,str(REPO/"src"))
    import rdna2_hip_ops as hops
    torch.set_num_threads(2);torch.manual_seed(20261128)
    results=[]
    for length in cfg.moss_lengths:
        for layout in ("bhsd","bshd_view"):
            if layout == "bhsd":
                q,k,v=(torch.randn(1,24,length,128,device="cuda",dtype=torch.float32) for _ in range(3))
            else:
                q,k,v=(torch.randn(1,length,24,128,device="cuda",dtype=torch.float32).permute(0,2,1,3) for _ in range(3))
            def hnd():
                q16,k16,v16=(x.to(torch.float16).contiguous() for x in (q,k,v))
                return hops.hip_sage_attention(q16,k16,v16,scale=128**-0.5).float()
            def strided():
                return hops.hip_sage_attention_strided(q,k,v,scale=128**-0.5,bshd_output=False)
            a,b=hnd(),strided()
            exact=torch.equal(a,b)
            if not exact: raise AssertionError(("MOSS attention parity",length,layout))
            del a,b
            blocks=[]
            for block in range(cfg.attn_abba_blocks):
                order=(("hnd",hnd),("strided",strided),("strided",strided),("hnd",hnd))
                if block%2: order=(("strided",strided),("hnd",hnd),("hnd",hnd),("strided",strided))
                slots=[]
                for name,fn in order:
                    hops.release_cpp_scratch();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter();cold=fn();torch.cuda.synchronize()
                    cold_ms=1000*(time.perf_counter()-start)
                    del cold
                    ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(cfg.attn_reps):
                        value=fn()
                    ev1.record();torch.cuda.synchronize()
                    ms=ev0.elapsed_time(ev1)/cfg.attn_reps
                    slots.append({"mode":name,"cold_wall_ms":cold_ms,"steady_gpu_ms":ms,
                                  "peak_alloc_mib":torch.cuda.max_memory_allocated()/1048576,
                                  "scratch_mib":sum(row[8] for row in hops.cpp_scratch_snapshot())/1048576})
                    del value
                am=statistics.mean(s["steady_gpu_ms"] for s in slots if s["mode"]=="hnd")
                bm=statistics.mean(s["steady_gpu_ms"] for s in slots if s["mode"]=="strided")
                blocks.append({"block":block,"a_ms":am,"b_ms":bm,"ratio":am/bm,"slots":slots})
            results.append({"length":length,"layout":layout,"input":descriptor(q),"bitwise_equal":exact,
                            "a_hnd_median_ms":statistics.median(r["a_ms"] for r in blocks),
                            "b_strided_median_ms":statistics.median(r["b_ms"] for r in blocks),
                            "paired_ratio_median":statistics.median(r["ratio"] for r in blocks),
                            "strided_wins":sum(r["b_ms"]<r["a_ms"] for r in blocks),"blocks":blocks})
            (cfg.out/"moss_attention.json").write_text(json.dumps({"library":hops.library_metadata(),"rows":results},indent=2)+"\n")
            print("V4_MOSS_SHORT",json.dumps({k:v for k,v in results[-1].items() if k!="blocks"}),flush=True)
            del q,k,v
            hops.release_cpp_scratch();torch.cuda.empty_cache()

def main():
    ensure_upstream_readonly()
    ap=argparse.ArgumentParser()
    ap.add_argument("--target",choices=("qwen","moss","idol","moss_attention"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--vae-abba-blocks",type=int,default=0)
    ap.add_argument("--vae-probe-mode")
    ap.add_argument("--idol-mode",default="hip_sage_v3")
    ap.add_argument("--moss-lengths",type=int,nargs="+",default=[37,1061,3493])
    ap.add_argument("--attn-abba-blocks",type=int,default=24)
    ap.add_argument("--attn-reps",type=int,default=8)
    cfg,extra=ap.parse_known_args()
    cfg.out=cfg.out.resolve()
    if not cfg.out.is_relative_to(REPO):
        ap.error("--out must be inside the dedicated repository")
    runtime_environment(cfg.out)
    if cfg.vae_abba_blocks<0: ap.error("--vae-abba-blocks must be nonnegative")
    if "--vae-conv2d-v4" in extra:
        ap.error("This same-latent profiler controls VAE lowering itself; use --vae-conv2d-v4 only with bench_qwen_e2e.py")
    if cfg.target=="moss_attention":
        moss_attention_probe(cfg);return
    if cfg.target=="idol":
        idol_profile(cfg,extra);return
    if cfg.vae_probe_mode is None:
        modes=extra[extra.index("--modes")+1] if "--modes" in extra else "warm,hip_full_sage_v3"
        cfg.vae_probe_mode=modes.split(",")[-1]
    install_diffusion_profiler(cfg)
    script=REPO/"bench"/("bench_"+cfg.target+"_e2e.py")
    if "--modes" not in extra: extra += ["--modes","warm,hip_full_sage_v3"]
    sys.argv=[str(script),"--out",str(cfg.out),"--profile",*extra]
    runpy.run_path(str(script),run_name="__main__")

if __name__=="__main__":
    main()
