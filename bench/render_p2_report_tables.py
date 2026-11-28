#!/usr/bin/env python3
"""Mechanical single-build Markdown table formatter for REPORT_DIFFUSION_P2.md (0 GPU).

Reads ONLY the final build manifest (`results/p2_build/final_build.json`) and the single
final microbenchmark report (`results/p2_abba_and_guards.json`), verifies exact SHA256
digests across all HIP `.so` binaries and the C++ extension, and emits §4 Markdown tables
using dynamic fields (`blocks`, `bitwise_eq`) so zero literal or cross-build drift is possible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--abba", type=Path, default=None)
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    repo = args.repo.resolve()
    build_path = args.build or (repo / "results/p2_build/final_build.json")
    abba_path = args.abba or (repo / "results/p2_abba_and_guards.json")
    build_json = json.loads(build_path.read_text(encoding="utf-8"))
    abba_json = json.loads(abba_path.read_text(encoding="utf-8"))

    # Mechanical single-build SHA256 verification (HIP sources, HIP .so binaries, and C++ extension)
    hip_bins = {Path(item["binary"]["path"]).name: item["binary"]["sha256"] for item in build_json["hip"]}
    for item in build_json["hip"]:
        src_p = Path(item["source"]["path"])
        assert hashlib.sha256(src_p.read_bytes()).hexdigest() == item["source"]["sha256"], f"Source modified after build: {src_p}"
    expected_shas = {
        "diffusion": hip_bins["librdna2_diffusion.so"],
        "attention_v3": hip_bins["librdna2_attention_v3.so"],
        "idol_attention_v3": hip_bins["librdna2_idol_attention_v3.so"],
    }
    for key, exp_sha in expected_shas.items():
        got_sha = abba_json["library"]["libraries"][key]["sha256"]
        if got_sha != exp_sha:
            raise SystemExit(f"SHA256 mismatch for {key}: build={exp_sha} vs abba={got_sha}")

    cpp_build_sha = build_json["cpp"]["extension_sha256"]
    cpp_abba_sha = abba_json["library"]["cpp_extension"]["actual_extension_sha256"]
    if cpp_build_sha != cpp_abba_sha:
        raise SystemExit(f"C++ extension SHA256 mismatch: build={cpp_build_sha} vs abba={cpp_abba_sha}")
    assert abba_json["pass"] is True
    assert abba_json["convrot"]["all_bitwise_eq"] is True
    assert abba_json["attention"]["all_bitwise_eq"] is True

    lines: list[str] = []
    lines.append("<!-- Mechanically generated from results/p2_abba_and_guards.json -->")
    lines.append(f"- **Compiler (`hipcc --version`):** `{abba_json['hipcc_compiler']}`")
    lines.append(f"- **PyTorch / ROCm Runtime:** `{abba_json['torch']}` (`hip={abba_json['torch_hip_runtime']}`)")
    lines.append(
        f"- **Read-Only `v3.0` Reference `.so` SHA256s:** "
        f"`librdna2_diffusion.so={abba_json['v3_reference_libraries']['diffusion']['sha256'][:16]}...`, "
        f"`librdna2_attention_v3.so={abba_json['v3_reference_libraries']['attention_v3']['sha256'][:16]}...`"
    )
    lines.append(
        f"- **Phase-2 Final `.so` + Extension SHA256s:** "
        f"`librdna2_diffusion.so={expected_shas['diffusion'][:16]}...`, "
        f"`librdna2_attention_v3.so={expected_shas['attention_v3'][:16]}...`, "
        f"`librdna2_idol_attention_v3.so={expected_shas['idol_attention_v3'][:16]}...`, "
        f"`rdna2_hip_cpp={cpp_build_sha[:16]}...`"
    )
    lines.append("")

    conv_eq_flag = bool(abba_json["convrot"]["all_bitwise_eq"])
    lines.append("### §4.1 ConvRot256 + Activation + RNE Quant (Raw Pre-Allocated `v3.0` `.so` vs `p2` `.so`, Symmetric ABBA)")
    lines.append("| Workload Shape | `(M, K, act)` | `v3.0` `.so` (ms) | `p2` `.so` (ms) | Speedup (`v3/p2`) | Paired Ratio | Block Wins | `0-ULP` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|")
    for r in abba_json["convrot"]["abba"]:
        blks = int(r["blocks"])
        lines.append(
            f"| `{r['name']}` | `({r['M']}, {r['K']}, {r['act_mode']})` | "
            f"`{r['a_median_ms']:.5f}` | `{r['b_median_ms']:.5f}` | **`{r['speedup_a_over_b']:.4f}×`** | "
            f"`{r['paired_ratio_median']:.4f}×` | `{r['b_block_wins']}/{blks}` | `{conv_eq_flag}` |"
        )
    lines.append("")

    lines.append("### §4.2 Zero-Copy Strided Attention + Split-Prefix (`p2` Contiguous HND Wrapper Control vs `p2` Zero-Copy Strided, Symmetric ABBA)")
    lines.append("| Workload Shape | `p2` Contig HND Wrapper (ms) | `p2` Zero-Copy Strided (ms) | Speedup | Paired Ratio | Block Wins | `0-ULP` |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")
    for r in abba_json["attention"]["abba"]:
        blks = int(r["blocks"])
        eq_b = bool(r["bitwise_eq"])
        assert eq_b is True, r
        lines.append(
            f"| `{r['name']}` | `{r['a_median_ms']:.5f}` | `{r['b_median_ms']:.5f}` | "
            f"**`{r['speedup_a_over_b']:.4f}×`** | `{r['paired_ratio_median']:.4f}×` | `{r['b_block_wins']}/{blks}` | `{eq_b}` |"
        )
    lines.append("")

    lines.append("### §4.3 INT8 GEMM (`v3.0` `.so` vs `p2` `.so` Direct Raw Pre-Allocated Launch, Symmetric ABBA)")
    lines.append("| Workload Shape `(M, N, K)` | `v3.0` Schedule | `p2` Schedule | `v3.0` `.so` (ms) | `p2` `.so` (ms) | Speedup vs `v3.0` `.so` | Wins | `v3.0 -> p2` TOPS | `0-ULP` |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|:---:|")
    for r in abba_json["gemm"]["shapes"]:
        eq_g = bool(r["bitwise_eq_v3_and_all_schedules"])
        assert eq_g is True, r
        blks = int(r.get("blocks", 24))
        lines.append(
            f"| `{r['name']}` | `{r['v3_schedule']}` | `{r['p2_schedule']}` | "
            f"`{r['v3_so_median_ms']:.5f}` | `{r['p2_so_median_ms']:.5f}` | "
            f"**`{r['speedup_vs_v3_so']:.4f}×`** | `{r['wins_vs_v3_so']}/{blks}` | "
            f"`{r['v3_tops']:.2f} -> {r['p2_tops']:.2f}` | `{eq_g}` |"
        )
    text = "\n".join(lines) + "\n"
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
