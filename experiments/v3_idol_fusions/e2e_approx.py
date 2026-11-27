"""One explicitly approximate Sage-v3 + cache + RoPE6 full-50-step experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from upstream_readonly import ensure_upstream_readonly
ensure_upstream_readonly()
ap = argparse.ArgumentParser()
ap.add_argument("--gate", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--prepared-input", type=Path,
                default=Path.home() / "DevSpace/idol-rdna2-lab01/outputs/triton_rdna2_full50_20261103/obj-lunchbox_input.png")
ap.add_argument("--reference", type=Path,
                default=ROOT / "results/v3_idol_triton_ref_fixed_input/preview")
args = ap.parse_args()
gate_path = args.gate.resolve()
gate = json.loads(gate_path.read_text())
if not (gate.get("track") == "approximate_sage_only" and gate.get("arithmetic") == 6
        and gate.get("variant") == "hip_sage_v3" and gate.get("eligible_for_50step") is True):
    raise SystemExit("A passing approximate-Sage mode6 operator/full-model/performance gate is required.")
here = Path(__file__).resolve().parent
source_sha = hashlib.sha256((here / "rope.hip").read_bytes()).hexdigest()
library_sha = hashlib.sha256((here / "libidol_rope.so").read_bytes()).hexdigest()
if source_sha != gate["source_sha256"] or library_sha != gate["library_sha256"]:
    raise SystemExit("RoPE source/library changed since the approximate gate.")
expected_attention = gate["attention_runtime_after_model"]["selected_attention_library"]
if hashlib.sha256(Path(expected_attention["path"]).read_bytes()).hexdigest() != expected_attention["sha256"]:
    raise SystemExit("The dedicated Idol Attention library changed since the approximate gate.")
args.out = args.out.resolve()
args.out.mkdir(parents=True, exist_ok=True)
LAB = Path.home() / "DevSpace/idol-rdna2-lab01"
sys.path[:0] = [str(LAB), str(LAB / "upstream"), str(LAB / "scripts")]
os.environ.setdefault("ATTN_BACKEND", "sage_rdna2")
from fused_rope import install
meta = {
    "track": "approximate_sage_only", "arithmetic": 6, "variant": "hip_sage_v3",
    "condition_cache": True, "steps": 50, "production_modified": False,
    "source_sha256": source_sha, "library_sha256": library_sha,
    "gate": str(gate_path), "gate_sha256": hashlib.sha256(gate_path.read_bytes()).hexdigest(),
    "strict_gate_status_unchanged": "rejected_bitwise",
    "acceptance": "Matched prepared-input 50-step Sage mean 8-view RGB difference <=0.45 and valid finite 262144-point PLY; actual wall time is reported separately.",
}
with install(6) as hits:
    try:
        sys.argv = [str(ROOT / "bench/bench_idol_50step_ab.py"),
                    "--variant", "hip_sage_v3", "--steps", "50", "--condition-cache",
                    "--prepared-input", str(args.prepared_input.resolve()),
                    "--reference", str(args.reference.resolve()), "--out", str(args.out)]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        meta["hits"] = dict(hits)
        (args.out / "rope_fusion_approx.json").write_text(json.dumps(meta, indent=2) + "\n")
