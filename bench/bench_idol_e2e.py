"""Isolated same-process E2E A/B for Idol 3DGS pretrained 24-block denoiser + 4-step sample.

Compares current Idol production backends (`triton_rdna2`, `sage_rdna2`) against
Direct HIP Wave32 `hip_flash` (exact FP16) and `hip_sage` (INT8 QK + FP16 PV, FP32 acc).
Never modifies idol-rdna2-lab01 files.
"""
import argparse, hashlib, json, os, sys, time
from upstream_readonly import ensure_upstream_readonly, runtime_environment
if __name__ == "__main__":
    ensure_upstream_readonly()
from pathlib import Path
import torch
from safetensors.torch import load_file
from tensordict import TensorDict

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
_DEFAULT_DEVSPACE = REPO_DIR.parents[2] if (REPO_DIR.parents[2] / "idol-rdna2-lab01").is_dir() else (Path.home() / "DevSpace")
DEVSPACE_DIR = Path(os.environ.get("DEVSPACE_DIR", str(_DEFAULT_DEVSPACE))).expanduser()
LAB = Path(os.environ.get("IDOL_LAB_DIR", str(DEVSPACE_DIR / "idol-rdna2-lab01"))).expanduser()
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "upstream"))
sys.path.insert(0, str(LAB / "scripts"))

from idol.models import LatentSeqMMFlowModel, layers
import scripts.rdna2_sage_attention as idol_sage
import scripts.rdna2_flash_attention as idol_flash

from bench_idol_50step_ab import make_sdpa as make_hip_sdpa, attention_metadata, _HITS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="triton_rdna2,sage_rdna2,hip_flash_v2,hip_sage_v2,sage_rdna2")
    ap.add_argument("--out", type=Path, default=REPO_DIR / "results/idol_denoiser_ab")
    args = ap.parse_args()
    out_dir = args.out.resolve()
    runtime = runtime_environment(out_dir)
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    config = json.loads((LAB / "weights/authorized-local/config.json").read_text())
    model = LatentSeqMMFlowModel(**config["denoiser"]["args"])
    weights = load_file(str(LAB / "weights/authorized-local/denoiser.safetensors"))
    model.load_state_dict(weights, strict=True)
    del weights
    model.eval().requires_grad_(False).to("cuda")

    b, n = 1, 4101
    noise = TensorDict({
        "latent": torch.randn(b, model.q_token_length, model.in_channels, device="cuda"),
        "camera": torch.randn(b, 1, model.cam_channels, device="cuda"),
    }, batch_size=b, device="cuda")
    cond = TensorDict({
        "feature1": torch.randn(b, n, config["denoiser"]["args"]["cond_channels"], device="cuda"),
        "feature2": torch.randn(b, n, config["denoiser"]["args"]["cond2_channels"], device="cuda"),
    }, batch_size=b, device="cuda")

    # Monkeypatch idol_sage.sdpa / idol_flash.sdpa dynamically via layers.ATTN_BACKEND="sage_rdna2"
    orig_sage_sdpa = idol_sage.sdpa
    modes = args.modes.split(",")

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_out = None
    results = []

    for idx, mode in enumerate(modes):
        if mode == "triton_rdna2":
            layers.ATTN_BACKEND = "triton_rdna2"
            idol_sage.sdpa = orig_sage_sdpa
        elif mode == "sage_rdna2":
            layers.ATTN_BACKEND = "sage_rdna2"
            idol_sage.sdpa = orig_sage_sdpa
        else:
            layers.ATTN_BACKEND = "sage_rdna2"
            idol_sage.sdpa = make_hip_sdpa(mode)

        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import rdna2_hip_ops as _hops_clean
        _hops_clean.release_cpp_scratch()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Warmup 1 pass + measure 3 passes median
        with torch.inference_mode():
            _ = model(noise, torch.tensor([500.0], device="cuda"), cond)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        out_t = None
        _HITS.clear()
        _HITS.update(n=0, fallback=0)
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_t = model(noise, torch.tensor([500.0], device="cuda"), cond)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times_raw = list(times)
        times.sort()
        med_s = times[1]
        peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
        cpp_scratch_bytes = sum(int(r[8]) for r in _hops_clean.cpp_scratch_snapshot())
        _hops_clean.release_cpp_scratch()
        torch.cuda.empty_cache()
        cur = {k: out_t[k].float().cpu() for k in ("latent", "camera")}
        if ref_out is None:
            ref_out = cur
        diff_lat = (cur["latent"] - ref_out["latent"]).abs()
        diff_cam = (cur["camera"] - ref_out["camera"]).abs()
        row = {
            "idx": idx, "mode": mode, "median_s": round(med_s, 4),
            "hip_hits_3passes": _HITS["n"],
            "hit_counts_3passes": dict(_HITS),
            "attention_runtime": attention_metadata(mode),
            "all_s": times_raw,
            "reference_mode": modes[0],
            "output_sha256": {k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k, v in cur.items()},
            "peak_alloc_mib": round(peak_mib, 1),
            "cpp_scratch_mib": round(cpp_scratch_bytes / 1048576.0, 3),
            "est_50step_cfg3_s": round(med_s * 100.0, 1),
            "estimate_only_not_measured_50step": True,
            "vs_reference": {
                "lat_mean_abs": round(diff_lat.mean().item(), 6),
                "lat_max_abs": round(diff_lat.max().item(), 6),
                "lat_rmse": round(diff_lat.square().mean().sqrt().item(), 6),
                "cam_mean_abs": round(diff_cam.mean().item(), 6),
            },
        }
        results.append(row)
        print("IDOL_AB", json.dumps(row), flush=True)

    (out_dir / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
    idol_sage.sdpa = orig_sage_sdpa


if __name__ == "__main__":
    main()
