#!/usr/bin/env python3
"""CPU-only native-pixel evidence sheets for explicit diffusion image pairs.

Usage:
  python bench/make_v4_visual_sheets.py --pairs-json results/pairs.json \
      --out-dir results/v4_visual_ab

Manifest: {"pairs": [{"id": "qwen_seed20261106", "ref": "results/...png",
  "cand": "results/...png", "label_ref": "P2 Sage v3", "label_cand": "v4 INT8 PV",
  "seed_ref": 20261106, "seed_cand": 20261106,
  "crops": [{"label": "text", "box": [x0, y0, x1, y1]},
            {"label": "face", "box": [x0, y0, x1, y1]}]}]}

Input paths are absolute or relative to this repository. Every pair is emitted in
manifest order. Crops use the same explicit, half-open pixel box for A and B; this
tool never selects samples or regions. Full images retain native pixels. Crops
use integer nearest-neighbor enlargement. Differences use a single fixed gain,
no per-image normalization, and report clipped-channel percentage.

Metrics use decoded 8-bit RGB code values, without gamma/ICC transformation.
They are separate from metrics on the pre-PNG floating-point decoded tensor.
Seed equality is checked against the declarations and any PNG prompt metadata;
missing metadata is explicitly marked as declared-only, never inferred.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]


def source_path(value):
    path = Path(value)
    return (path if path.is_absolute() else REPO / path).resolve(strict=True)


def output_path(value):
    path = Path(value)
    path = (path if path.is_absolute() else REPO / path).resolve()
    if not path.is_relative_to(REPO):
        raise ValueError(f"Output must stay inside the dedicated worktree: {path}")
    return path


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def discover_seeds(value):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("seed", "noise_seed") and type(child) is int:
                found.append(child)
            else:
                found.extend(discover_seeds(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(discover_seeds(child))
    return found


def load_rgb(path, rgba_policy):
    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError(f"Animated/multiframe input is unsupported: {path}")
        if source.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected 8-bit RGB or opaque RGBA, got {source.mode}: {path}")
        if source.mode == "RGBA" and source.getextrema()[3] != (255, 255) and rgba_policy == "require-opaque":
            raise ValueError(f"Nonopaque RGBA: choose --rgba-policy rgb-channels explicitly to compare stored RGB: {path}")
        seeds = []
        for key in ("prompt", "workflow"):
            text = source.info.get(key)
            if isinstance(text, str):
                try:
                    seeds.extend(discover_seeds(json.loads(text)))
                except (TypeError, ValueError):
                    pass
        pixels = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
        alpha = np.asarray(source.getchannel("A"), dtype=np.uint8).copy() if source.mode == "RGBA" else None
        metadata = {
            "path": str(path), "format": source.format, "source_mode": source.mode,
            "width": source.width, "height": source.height,
            "file_sha256": sha256_bytes(path.read_bytes()),
            "rgb_pixels_sha256": sha256_bytes(pixels.tobytes()),
            "icc_profile_sha256": (
                sha256_bytes(source.info["icc_profile"])
                if source.info.get("icc_profile") else None),
            "png_metadata_seeds": sorted(set(seeds)),
            "rgba_policy": rgba_policy,
            "alpha_extrema": list(source.getextrema()[3]) if source.mode == "RGBA" else None,
            "alpha_sha256": sha256_bytes(alpha.tobytes()) if alpha is not None else None,
        }
    return pixels, metadata, alpha


def image_metrics(a, b, diff_gain):
    # float64 accumulation avoids image-size-dependent float32 reduction error.
    signed = b.astype(np.int16) - a.astype(np.int16)
    diff = np.abs(signed)
    mse = float(np.mean(signed.astype(np.float64) ** 2))
    rmse = math.sqrt(mse)
    return {
        "width": int(a.shape[1]), "height": int(a.shape[0]),
        "pixels_equal": bool(np.array_equal(a, b)),
        "mean_rgb_diff_255": float(np.mean(diff, dtype=np.float64)),
        "mean_rgb_diff_unit_range": float(np.mean(diff, dtype=np.float64) / 255),
        "mean_abs_per_rgb_channel_255": np.mean(diff, axis=(0, 1), dtype=np.float64).tolist(),
        "mean_signed_B_minus_A_per_rgb_channel_255": np.mean(
            signed, axis=(0, 1), dtype=np.float64).tolist(),
        "rmse_rgb_255": rmse, "rmse_rgb_unit_range": rmse / 255,
        "mse_rgb_255_squared": mse,
        "psnr_rgb_peak255_db": "inf" if mse == 0 else 10 * math.log10(255 ** 2 / mse),
        "max_rgb_diff_255": int(diff.max()),
        "changed_channels_percent": 100 * float(np.mean(diff != 0)),
        "changed_pixels_percent": 100 * float(np.mean(np.any(diff != 0, axis=-1))),
        "diff_gain": diff_gain,
        "diff_clipped_channels_percent": 100 * float(np.mean(diff * diff_gain > 255)),
    }


def get_font(size, selected=None):
    if selected:
        return ImageFont.truetype(str(source_path(selected)), size=size)
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(text, font, max_width):
    # Character-level fallback also handles long paths without truncating them.
    lines, line = [], ""
    for character in str(text):
        if character == "\n":
            lines.append(line)
            line = ""
            continue
        if line and font.getlength(line + character) > max_width:
            lines.append(line)
            line = character
        else:
            line += character
    lines.append(line)
    return lines


def text_lines(canvas, lines, xy, font, color=(230, 232, 238)):
    draw = ImageDraw.Draw(canvas)
    x, y = xy
    line_height = int(font.getbbox("Ag")[3] - font.getbbox("Ag")[1]) + 7
    for line in lines:
        draw.text((x, y), line, font=font, fill=color)
        y += line_height
    return y


def psnr_text(value):
    return value if isinstance(value, str) else f"{value:.3f}"


def render_sheet(pair, a, b, metrics, crop_rows, path, gain, zoom, font_path):
    font, title_font = get_font(17, font_path), get_font(23, font_path)
    pad, gap = 16, 16
    height, width = a.shape[:2]
    column_width = max(480, width, *(row["pixels_a"].shape[1] * zoom for row in crop_rows))
    total_width = 2 * pad + 3 * column_width + 2 * gap
    title_lines = wrap_text(
        f"{pair['id']} | seed {pair['seed_ref']} | {width} x {height} pixels"
        f" | seed evidence: {pair['seed_evidence']}", title_font, total_width - 2 * pad)
    descriptions = [
        f"Full image: native pixels, identical spatial alignment. A = {pair['label_ref']}; B = {pair['label_cand']}.",
        f"RGB code values 0..255; PSNR peak=255: {psnr_text(metrics['psnr_rgb_peak255_db'])} dB; "
        f"RMSE: {metrics['rmse_rgb_255']:.6f}; mean |B-A|: {metrics['mean_rgb_diff_255']:.6f}; "
        f"max |B-A|: {metrics['max_rgb_diff_255']}; exact RGB: {metrics['pixels_equal']}.",
        f"Diff = clip({gain:g} * |B-A|, 0, 255); no contrast normalization; "
        f"clipped RGB channels: {metrics['diff_clipped_channels_percent']:.4f}%. "
        f"Cropping/zoom affects presentation only; metrics use the original pixels.",
        f"RGBA policy: {pair['rgba_policy']}; stored RGB is displayed without compositing. Alpha statistics are recorded separately in JSON.",
    ]
    description_lines = sum((wrap_text(s, font, total_width - 2 * pad) for s in descriptions), [])
    title_h = (title_font.getbbox("Ag")[3] - title_font.getbbox("Ag")[1]) + 7
    line_h = (font.getbbox("Ag")[3] - font.getbbox("Ag")[1]) + 7
    top_h = pad + title_h * len(title_lines) + 8 + line_h * len(description_lines) + pad
    labels = [f"A: {pair['label_ref']}", f"B: {pair['label_cand']}", f"|B-A| x {gain:g} (clipped)"]
    label_lines = [wrap_text(label, font, column_width - 2 * pad) for label in labels]
    label_h = max(map(len, label_lines)) * line_h + 2 * pad
    crop_specs = []
    for row in crop_rows:
        crop = row["crop"]
        metric = row["metrics"]
        description = (
            f"Crop: {crop['label']} | box [x0,y0,x1,y1)={crop['box']} | nearest-neighbor x{zoom} | "
            f"PSNR={psnr_text(metric['psnr_rgb_peak255_db'])} dB; "
            f"RMSE={metric['rmse_rgb_255']:.6f}; mean |B-A|={metric['mean_rgb_diff_255']:.6f} "
            f"(0..255 RGB); diff clipping={metric['diff_clipped_channels_percent']:.4f}%"
        )
        lines = wrap_text(description, font, total_width - 2 * pad)
        image_h = row["pixels_a"].shape[0] * zoom
        crop_specs.append((row, lines, image_h, len(lines) * line_h + 2 * pad + image_h + pad))
    total_h = top_h + label_h + height + pad + sum(s[3] for s in crop_specs)
    canvas = Image.new("RGB", (total_width, total_h), (24, 26, 31))
    y = text_lines(canvas, title_lines, (pad, pad), title_font)
    text_lines(canvas, description_lines, (pad, y + 8), font, (194, 202, 214))
    for i, lines in enumerate(label_lines):
        text_lines(canvas, lines, (pad + i * (column_width + gap) + pad, top_h + pad), font)

    def paste_triplet(aa, bb, top, enlargement=1):
        absolute = np.abs(bb.astype(np.int16) - aa.astype(np.int16))
        amplified = np.clip(absolute * gain, 0, 255).astype(np.uint8)
        for i, pixels in enumerate((aa, bb, amplified)):
            im = Image.fromarray(pixels, "RGB")
            if enlargement != 1:
                im = im.resize((im.width * enlargement, im.height * enlargement), Image.Resampling.NEAREST)
            x = pad + i * (column_width + gap) + (column_width - im.width) // 2
            canvas.paste(im, (x, top))

    y = top_h + label_h
    paste_triplet(a, b, y)
    y += height + pad
    for row, lines, image_h, _ in crop_specs:
        text_lines(canvas, lines, (pad, y + pad), font, (243, 207, 151))
        y += len(lines) * line_h + 2 * pad
        paste_triplet(row["pixels_a"], row["pixels_b"], y, zoom)
        y += image_h + pad
    canvas.save(path)
    return {"width": total_width, "height": total_h, "sha256": sha256_bytes(path.read_bytes())}


def validate_pair(pair, seen):
    for name in ("id", "ref", "cand", "label_ref", "label_cand"):
        if not isinstance(pair.get(name), str) or not pair[name].strip():
            raise ValueError(f"Missing or empty pair field: {name}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pair["id"]) or pair["id"] in seen:
        raise ValueError(f"Invalid or duplicate pair id: {pair['id']}")
    seen.add(pair["id"])
    if type(pair.get("seed_ref")) is not int or type(pair.get("seed_cand")) is not int:
        raise ValueError(f"Both seeds must be explicit integers: {pair['id']}")
    if pair["seed_ref"] != pair["seed_cand"]:
        raise ValueError(f"Seed mismatch: {pair['id']}")
    crops = pair.get("crops", [])
    if not isinstance(crops, list):
        raise ValueError(f"crops must be a list: {pair['id']}")
    for crop in crops:
        box = crop.get("box")
        if not isinstance(crop.get("label"), str) or not crop["label"].strip():
            raise ValueError(f"Each crop requires a label: {pair['id']}")
        if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError(f"Crop box must contain four integer coordinates: {pair['id']}")
    return pair


def compare(pair, outdir, gain, zoom, font_path, require_metadata, rgba_policy):
    a, meta_a, alpha_a = load_rgb(source_path(pair["ref"]), rgba_policy)
    b, meta_b, alpha_b = load_rgb(source_path(pair["cand"]), rgba_policy)
    if a.shape != b.shape:
        raise ValueError(f"Image dimensions differ for {pair['id']}: {a.shape} != {b.shape}")
    if meta_a["icc_profile_sha256"] != meta_b["icc_profile_sha256"]:
        raise ValueError(f"ICC profiles differ for {pair['id']}; no implicit color transform is allowed")
    verified = []
    for label, meta in (("A", meta_a), ("B", meta_b)):
        seeds = meta["png_metadata_seeds"]
        if seeds and seeds != [pair["seed_ref"]]:
            raise ValueError(f"{label} PNG seed evidence {seeds} disagrees with manifest: {pair['id']}")
        verified.append(bool(seeds))
    pair = dict(pair, seed_evidence="PNG metadata verified" if all(verified) else "caller declared; PNG metadata incomplete")
    if require_metadata and not all(verified):
        raise ValueError(f"Missing PNG seed metadata: {pair['id']}")
    pair["rgba_policy"] = rgba_policy
    metrics = image_metrics(a, b, gain)
    alpha_metrics = None
    if alpha_a is not None or alpha_b is not None:
        if alpha_a is None:
            alpha_a = np.full(a.shape[:2], 255, dtype=np.uint8)
        if alpha_b is None:
            alpha_b = np.full(b.shape[:2], 255, dtype=np.uint8)
        alpha_diff = np.abs(alpha_b.astype(np.int16) - alpha_a.astype(np.int16))
        alpha_metrics = {"mean_abs_255": float(np.mean(alpha_diff, dtype=np.float64)),
                         "rmse_255": float(np.sqrt(np.mean(alpha_diff.astype(np.float64) ** 2))),
                         "max_abs_255": int(alpha_diff.max()),
                         "pixels_equal": bool(np.array_equal(alpha_a, alpha_b))}
    crop_rows = []
    for crop in pair.get("crops", []):
        x0, y0, x1, y1 = crop["box"]
        if not (0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]):
            raise ValueError(f"Crop outside image for {pair['id']}: {crop['box']}")
        ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        crop_rows.append({"crop": crop, "metrics": image_metrics(ca, cb, gain),
                          "pixels_a": ca, "pixels_b": cb})
    sheet = outdir / (pair["id"] + ".png")
    sheet_meta = render_sheet(pair, a, b, metrics, crop_rows, sheet, gain, zoom, font_path)
    return {
        "id": pair["id"], "label_ref": pair["label_ref"], "label_cand": pair["label_cand"],
        "seed_ref": pair["seed_ref"], "seed_cand": pair["seed_cand"],
        "seed_evidence": pair["seed_evidence"], "ref": meta_a, "cand": meta_b,
        "metrics": metrics, "alpha_metrics": alpha_metrics,
        "crops": [{key: value for key, value in row.items() if not key.startswith("pixels_")}
                  for row in crop_rows],
        "sheet_png": str(sheet), "sheet": sheet_meta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--diff-gain", type=float, default=10.0)
    parser.add_argument("--crop-zoom", type=int, default=2)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--require-png-seed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rgba-policy", choices=("require-opaque", "rgb-channels"), default="require-opaque")
    args = parser.parse_args()
    if not math.isfinite(args.diff_gain) or args.diff_gain <= 0:
        parser.error("--diff-gain must be positive and finite")
    if not 1 <= args.crop_zoom <= 8:
        parser.error("--crop-zoom must be an integer in 1..8")
    manifest_path = source_path(args.pairs_json)
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("pairs"), list) or not manifest["pairs"]:
        parser.error("manifest must contain a nonempty pairs list")
    outdir = output_path(args.out_dir)
    seen = set()
    pairs = [validate_pair(pair, seen) for pair in manifest["pairs"]]
    outputs = [outdir / "summary.json", outdir / "index.html"]
    outputs.extend(outdir / (pair["id"] + ".png") for pair in pairs)
    input_paths = {source_path(p[name]) for p in pairs for name in ("ref", "cand")}
    input_paths.add(manifest_path)
    for path in outputs:
        output_path(path)
        if path.resolve() in input_paths:
            raise ValueError(f"Output aliases an input: {path}")
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite evidence: {path}; use a fresh output directory")
    outdir.mkdir(parents=True, exist_ok=True)
    results = [compare(pair, outdir, args.diff_gain, args.crop_zoom, args.font,
                       args.require_png_seed, args.rgba_policy) for pair in pairs]
    summary = {
        "manifest_path": str(manifest_path), "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "tool_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "metric_space": "Decoded 8-bit RGB code values; no gamma or ICC transformation; PSNR peak=255",
        "diff_gain": args.diff_gain, "crop_zoom_nearest_neighbor": args.crop_zoom,
        "rgba_policy": args.rgba_policy,
        "image_quality_accepted": None,
        "note": "Metrics and sheets support manual review; no quality acceptance threshold was supplied.",
        "pairs": results,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    sections = []
    for row in results:
        name = Path(row["sheet_png"]).name
        sections.append(
            f"<section><h2>{html.escape(row['id'])}</h2>"
            f"<p>{html.escape(row['label_ref'])} / {html.escape(row['label_cand'])}; "
            f"{html.escape(row['seed_evidence'])}. "
            f"<a href='{html.escape(name)}'>Open native-size sheet</a></p>"
            f"<a href='{html.escape(name)}'><img src='{html.escape(name)}' alt='{html.escape(row['id'])}'></a>"
            f"</section>")
    index = (
        "<!doctype html><meta charset='utf-8'><title>Diffusion v4 visual evidence</title>"
        "<style>body{background:#181a1f;color:#e6e8ee;font:16px system-ui;margin:24px}"
        "a{color:#b5d9ff}img{display:block;max-width:100%;height:auto}section{margin-bottom:40px}</style>"
        "<h1>Diffusion v4 visual evidence</h1>"
        "<p>Every explicit manifest pair, in supplied order. Images below fit the browser width; "
        "open a sheet to inspect native pixels. Crops use the same coordinates in A and B. "
        f"Difference gain is fixed at {args.diff_gain:g}x, clipped at 255; no contrast normalization.</p>"
        "<p><a href='summary.json'>Exact metrics, hashes, and seed evidence</a></p>" + "".join(sections))
    (outdir / "index.html").write_text(index)
    print(json.dumps({"summary": str(outdir / "summary.json"),
                      "index": str(outdir / "index.html"),
                      "pairs": [{ "id": r["id"], "metrics": r["metrics"] } for r in results]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
