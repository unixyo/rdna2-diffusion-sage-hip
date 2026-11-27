"""Full-model, bitwise cache contract test; GPU execution is explicit and serial."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from upstream_readonly import ensure_upstream_readonly, runtime_environment

ensure_upstream_readonly()
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--variant", default="hip_sage_v2",
                choices=["hip_sage_v2", "hip_flash_v2", "hip_sage_v3", "hip_flash_v3"])
args = ap.parse_args()
args.out = args.out.resolve()
runtime_environment(args.out.parent)

import torch
from safetensors.torch import load_file
from tensordict import TensorDict
from idol_condition_cache import ConditionContextCache
from bench_idol_50step_ab import make_sdpa, LAB

sys.path[:0] = [str(LAB), str(LAB / "upstream"), str(LAB / "scripts")]
from idol.models import LatentSeqMMFlowModel, layers
import scripts.rdna2_sage_attention as sage

torch.set_num_threads(2)
torch.manual_seed(20261103)
config = json.loads((LAB / "weights/authorized-local/config.json").read_text())["denoiser"]["args"]
model = LatentSeqMMFlowModel(**config)
weights = load_file(str(LAB / "weights/authorized-local/denoiser.safetensors"))
model.load_state_dict(weights, strict=True)
del weights
model.eval().requires_grad_(False).to("cuda")
layers.ATTN_BACKEND = "sage_rdna2"
sage.sdpa = make_sdpa(args.variant)
noise = TensorDict({
    "latent": torch.randn(1, model.q_token_length, model.in_channels, device="cuda"),
    "camera": torch.randn(1, 1, model.cam_channels, device="cuda"),
}, batch_size=1, device="cuda")
cond = TensorDict({
    "feature1": torch.randn(1, 4101, config["cond_channels"], device="cuda"),
    "feature2": torch.randn(1, 4101, config["cond2_channels"], device="cuda"),
}, batch_size=1, device="cuda")
neg = cond.apply(torch.zeros_like)
t = torch.tensor([500.0], device="cuda")
rows = []
def compare(label, actual, reference):
    row = {"name": label, "outputs": {}}
    for key in ("latent", "camera"):
        a, b = actual[key].float(), reference[key].float()
        entry = {"bitwise_eq": bool(torch.equal(a, b)),
                 "max_abs": float((a - b).abs().max().item()),
                 "sha256": hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest()}
        row["outputs"][key] = entry
        assert entry["bitwise_eq"] and entry["max_abs"] == 0.0, (label, key, entry)
    rows.append(row)
    print("CACHE_EXACT", json.dumps(row), flush=True)

original_forward = model.forward
cache = ConditionContextCache(backend_token=lambda: (args.variant, layers.ATTN_BACKEND, id(sage.sdpa)))
with torch.no_grad():
    ref = original_forward(noise, t, cond)
    neg_ref = original_forward(noise, t, neg)
    with cache.install(model):
        compare("conditional_cold", model(noise, t, cond), ref)
        compare("conditional_hit", model(noise, t, cond), ref)
        compare("unconditional_cold", model(noise, t, neg), neg_ref)
        compare("unconditional_hit", model(noise, t, neg), neg_ref)
        compare("conditional_return_hit", model(noise, t, cond), ref)
        cond["feature1"].add_(0.0001)
        changed_ref = original_forward(noise, t, cond)
        compare("input_version_invalidation", model(noise, t, cond), changed_ref)
        # Version changes even though values stay the same: cache must miss.
        model.cond_embedder.bias.add_(0.0)
        compare("parameter_version_invalidation", model(noise, t, cond), changed_ref)
    torch.cuda.synchronize()
report = cache.report()
assert report["counts"]["hits"] == 3, report
assert report["counts"]["misses"] == 4, report
assert report["peak_entries"] == 2 and report["cleared_at_lifecycle_exit"], report
assert model.forward.__func__ is original_forward.__func__
result = {"variant": args.variant, "passed": True, "full_model_results": rows,
          "cache": report, "note": "Synthetic full-shape conditions; real 50-step E2E visual acceptance is a separate gate."}
args.out.write_text(json.dumps(result, indent=2) + "\n")
print("CONDITION_CACHE_BITWISE_PASS", json.dumps(report), flush=True)
