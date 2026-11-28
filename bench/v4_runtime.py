#!/usr/bin/env python3
"""Isolated serial runner: only this repository is writable, with GPU idle gates."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from freeze_v4 import check_manifest

ROOT = Path(__file__).resolve().parents[1]
VRAM = Path("/sys/class/drm/card1/device/mem_info_vram_used")
MIB = 1048576

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def artifacts():
    paths = sorted((ROOT / "src").rglob("*.so"))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}

def used_vram():
    return int(VRAM.read_text().strip())

def environment(out):
    out = Path(out).resolve()
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",
               MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1="0",
               MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53="0")
    for key, leaf in {
        "TMPDIR": "tmp", "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton",
        "TORCH_HOME": "torch", "HF_HOME": "hf",
        "HF_HUB_CACHE": "hf/hub", "HF_XET_CACHE": "hf/xet",
        "MIOPEN_USER_DB_PATH": "miopen-db", "MIOPEN_CUSTOM_CACHE_DIR": "miopen-cache",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "TORCH_EXTENSIONS_DIR": "extensions",
    }.items():
        path = out / "runtime" / leaf
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env

def command_readonly(command):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is required")
    return [bwrap, "--die-with-parent", "--ro-bind", "/", "/",
            "--bind", str(ROOT), str(ROOT), "--dev-bind", "/dev", "/dev",
            "--proc", "/proc", "--chdir", str(ROOT), "--", *command]

def preserve_p2():
    out = ROOT / "results/v4_p2_reference"
    expected = {
        "librdna2_diffusion.so": "3c494bac3a2b8fc4c05a434d6dd3aa2227e2f4de6d1caf1cf539bfb559511fb9",
        "librdna2_attention_v3.so": "abeef7b8913a409c22c5a13067b62d7b8a38d754d749c8115c663601995f8b27",
        "librdna2_idol_attention_v3.so": "1aba278201f414381984855dd289460ff77375af89fd680d4abf7229ca8987b6",
        "librdna2_sage_flash_d64_v2.so": "111f9e7a62314365458db474017b5a8a044939c1877874043400f618949eb11c",
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in expected.items():
        target = out / name
        source = target if target.is_file() else ROOT / "src" / name
        if sha(source) != digest:
            raise RuntimeError(f"P2 frozen reference mismatch: {source}")
        if source != target:
            shutil.copy2(source, target)
    record = {"base_commit": "c767a6b", "libraries": expected, "vram_used_bytes": used_vram()}
    (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)

def run_exit_status(record):
    """Enforce immutable GPU binaries even when no source freeze was requested."""
    if record.get("exit_code", 1):
        return record.get("exit_code") or 1
    if not record.get("vram_after_pass", True):
        return 2
    if record.get("kind") == "gpu" and not record.get("libraries_unchanged", False):
        return 2
    frozen = record.get("frozen_manifest")
    if frozen is not None and not frozen.get("check_after", {}).get("passed", False):
        return 2
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preserve-p2", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--kind", choices=["cpu", "gpu"], default="gpu")
    ap.add_argument("--frozen-manifest", type=Path,
                    help="Require source/binary/git freeze to match before and after the run")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    cfg = ap.parse_args()
    if cfg.preserve_p2:
        preserve_p2()
        return
    if not cfg.name or Path(cfg.name).name != cfg.name:
        ap.error("--name must be one filename component")
    command = cfg.command[1:] if cfg.command[:1] == ["--"] else cfg.command
    if not command:
        ap.error("missing command")
    out = ROOT / "results/v4_runs" / cfg.name
    out.mkdir(parents=True, exist_ok=False)
    record = {"name": cfg.name, "kind": cfg.kind, "argv": command,
              "started_unix": time.time(), "libraries_before": artifacts(),
              "readonly_root": True, "writable_project": str(ROOT)}
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    with (ROOT / "results/v4_gpu.lock").open("a") as lock:
        if cfg.kind == "gpu":
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            record["vram_before_bytes"] = used_vram()
            if record["vram_before_bytes"] >= 100 * MIB:
                record["blocked"] = "VRAM start gate >= 100 MiB; no workload started"
                (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
                raise SystemExit(record["blocked"])
        if cfg.frozen_manifest:
            before = check_manifest(cfg.frozen_manifest)
            record["frozen_manifest"] = {
                "path": before["path"], "sha256": before["sha256"], "check_before": before}
            if not before["passed"]:
                record["blocked"] = "Frozen manifest start check failed; no workload started"
                (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
                print(json.dumps(record), flush=True)
                raise SystemExit(2)
        record["workload_started"] = True
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        started = time.perf_counter()
        try:
            with (out / "stdout.log").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
                proc = subprocess.run(command_readonly(command), cwd=ROOT,
                                      env=environment(out), stdout=stdout, stderr=stderr)
            record["exit_code"] = proc.returncode
        except BaseException as exc:
            record["runner_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["wall_s"] = time.perf_counter() - started
            try:
                record["libraries_after"] = artifacts()
                record["libraries_unchanged"] = record["libraries_after"] == record["libraries_before"]
            except Exception as exc:
                record["libraries_after_error"] = f"{type(exc).__name__}: {exc}"
                record["libraries_unchanged"] = False
            if cfg.frozen_manifest:
                record["frozen_manifest"]["check_after"] = check_manifest(
                    cfg.frozen_manifest, expected_sha256=record["frozen_manifest"]["sha256"])
            if cfg.kind == "gpu":
                deadline = time.monotonic() + 20
                while used_vram() >= 50 * MIB and time.monotonic() < deadline:
                    time.sleep(0.5)
                record["vram_after_bytes"] = used_vram()
                record["vram_after_pass"] = record["vram_after_bytes"] < 50 * MIB
            (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        status = run_exit_status(record)
        if status:
            raise SystemExit(status)
if __name__ == "__main__":
    main()
