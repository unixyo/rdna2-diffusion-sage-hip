"""Compare eight matching RGB orbit renders in native 0..255 units."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

def compare_views(candidate, reference, threshold=None):
    candidate, reference = Path(candidate), Path(reference)
    rows = []
    for i in range(8):
        name = f"orbit_{i:02d}_{i * 45:03d}.png"
        cp, rp = candidate / name, reference / name
        a = np.asarray(Image.open(cp).convert("RGB"), dtype=np.float32)
        b = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float32)
        if a.shape != b.shape:
            raise ValueError(f"view dimensions differ: {name}: {a.shape} != {b.shape}")
        d = np.abs(a - b)
        rows.append({
            "name": name, "shape": list(a.shape),
            "mean_rgb_diff_255": float(d.mean()),
            "rmse_rgb_255": float(np.sqrt(np.mean(d * d))),
            "max_rgb_diff_255": float(d.max()),
            "pct_channels_gt10": float(np.mean(d > 10) * 100),
            "candidate_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
        })
    mean = float(np.mean([r["mean_rgb_diff_255"] for r in rows]))
    return {"candidate": str(candidate), "reference": str(reference), "views": rows,
            "mean_rgb_diff_255": mean,
            "pct_channels_gt10": float(np.mean([r["pct_channels_gt10"] for r in rows])),
            "threshold": threshold, "passed": None if threshold is None else mean <= threshold}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float)
    a = p.parse_args()
    result = compare_views(a.candidate, a.reference, a.threshold)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["passed"] is False:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
