#!/usr/bin/env python3
"""CPU-only visual A/B comparison sheet & pixel-diff analyzer (0 GPU used).

Generates side-by-side + 10x amplified absolute difference PNG contact sheets
and exact pixel error metrics (max_abs_255, mean_abs_255, rmse_255, psnr_db, sha256_eq)
for Qwen-Image-2.1, MOSS-Image, and Idol 8-view renders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def compare_pair(ref_path: Path, cand_path: Path, out_png: Path, label_ref: str = "ref", label_cand: str = "cand") -> dict:
    with Image.open(ref_path) as im_a:
        a = np.asarray(im_a.convert("RGB"), dtype=np.float32)
    with Image.open(cand_path) as im_b:
        b = np.asarray(im_b.convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {ref_path} {a.shape} vs {cand_path} {b.shape}")

    diff = np.abs(a - b)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    mse = float(np.mean((a - b) ** 2))
    rmse = math.sqrt(mse)
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    sha_a = hashlib.sha256(a.astype(np.uint8).tobytes()).hexdigest()
    sha_b = hashlib.sha256(b.astype(np.uint8).tobytes()).hexdigest()

    h, w, _ = a.shape
    header = 28
    canvas = Image.new("RGB", (w * 3, h + header), (20, 20, 24))
    canvas.paste(Image.fromarray(a.astype(np.uint8)), (0, header))
    canvas.paste(Image.fromarray(b.astype(np.uint8)), (w, header))
    amp = np.clip(diff * 10.0, 0.0, 255.0).astype(np.uint8)
    canvas.paste(Image.fromarray(amp), (w * 2, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"A: {label_ref}", fill=(235, 235, 240))
    draw.text((w + 8, 6), f"B: {label_cand}", fill=(235, 235, 240))
    draw.text((w * 2 + 8, 6), f"|A-B|x10 (mean={mean_abs:.3f}, max={max_abs:.1f}, eq={sha_a == sha_b})", fill=(255, 210, 140))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return {
        "ref": str(ref_path),
        "cand": str(cand_path),
        "sheet_png": str(out_png),
        "pixels_sha256_eq": sha_a == sha_b,
        "mean_abs_255": round(mean_abs, 6),
        "max_abs_255": round(max_abs, 6),
        "rmse_255": round(rmse, 6),
        "psnr_db": round(psnr, 3) if math.isfinite(psnr) else "inf",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--label-ref", default="ref")
    ap.add_argument("--label-cand", default="cand")
    args = ap.parse_args()
    res = compare_pair(args.ref.resolve(), args.cand.resolve(), args.out_png.resolve(), args.label_ref, args.label_cand)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
