#!/usr/bin/env python3
"""CPU-only provenance and complete resource-log gate after ./build.sh."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BUILD = Path(os.environ.get("RDNA2_BUILD_LOG_DIR", str(ROOT / "results" / "v4_build"))).resolve()


def artifact(path):
    path = Path(path).resolve()
    result = {"path": str(path), "exists": path.is_file()}
    if result["exists"]:
        stat = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest.hexdigest())
    return result


def local_includes(source):
    """Track every project-local quoted include used by a HIP translation unit."""
    found = set()
    pending = [Path(source).resolve()]
    while pending:
        path = pending.pop()
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', path.read_text(), re.M):
            included = (path.parent / name).resolve()
            if included.is_relative_to(SRC) and included.is_file() and included not in found:
                found.add(included)
                pending.append(included)
    return sorted(found)


def parse_resources(text):
    """Reject missing fields as well as nonzero fields; never infer absent zeroes."""
    starts = list(re.finditer(r"Function Name:\s*(\S+)", text))
    entries, errors = [], []
    patterns = {
        "vgpr_spill": r"\bVGPRs Spill:\s*(-?\d+)",
        "sgpr_spill": r"\bSGPRs Spill:\s*(-?\d+)",
        "scratch_bytes_per_lane": r"ScratchSize \[bytes/lane\]:\s*(-?\d+)",
    }
    optional = {
        "vgprs": r"\bVGPRs:\s*(\d+)",
        "sgprs": r"\bTotalSGPRs:\s*(\d+)",
        "lds_bytes_per_block": r"LDS Size \[bytes/block\]:\s*(\d+)",
        "occupancy_waves_per_simd": r"Occupancy \[waves/SIMD\]:\s*(\d+)",
    }
    if not starts:
        errors.append("No kernel resource entries found")
    for i, match in enumerate(starts):
        end = starts[i+1].start() if i+1 < len(starts) else len(text)
        block = text[match.end():end]
        row = {"name": match.group(1)}
        for key, pattern in patterns.items():
            values = re.findall(pattern, block)
            row[key] = int(values[0]) if len(values) == 1 else None
            if len(values) != 1:
                errors.append(f"{row['name']}: expected one {key} field, found {len(values)}")
            elif row[key] != 0:
                errors.append(f"{row['name']}: {key}={row[key]}")
        for key, pattern in optional.items():
            values = re.findall(pattern, block)
            if len(values) == 1:
                row[key] = int(values[0])
        entries.append(row)
    warning_count = len(re.findall(r"\bwarning\s*:", text, re.I))
    error_count = len(re.findall(r"\b(?:fatal\s+)?error\s*:", text, re.I))
    if warning_count:
        errors.append(f"{warning_count} compiler warnings")
    if error_count:
        errors.append(f"{error_count} compiler errors")
    return {"entries": entries, "kernel_count": len(entries),
            "warning_count": warning_count, "error_count": error_count,
            "errors": errors, "pass": not errors}


def compiler_probe(command):
    resolved = shutil.which(command)
    row = {"requested": command, "resolved": resolved}
    if resolved is None:
        row.update(pass_=False, error="Compiler executable not found")
        return row
    row["executable"] = artifact(resolved)
    try:
        proc = subprocess.run([resolved, "--version"], capture_output=True, timeout=30, check=False)
        row.update(exit_code=proc.returncode, stdout=proc.stdout.decode(errors="replace"),
                   stderr=proc.stderr.decode(errors="replace"), pass_=proc.returncode == 0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        row.update(pass_=False, error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BUILD / "final_build.json")
    parser.add_argument("--hipcc", default=os.environ.get("HIPCC", "hipcc"))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    errors = []
    copies = BUILD / "resource_logs"
    copies.mkdir(parents=True, exist_ok=True)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "post_build_provenance_and_resource_gate",
        "gpu_execution": False, "build_script": artifact(ROOT / "build.sh"),
        "compiler_probe_scope": "current post-build environment; run in the same environment as build.sh",
        "environment": {name: os.environ.get(name) for name in
                        ("GPU_ARCH", "HIPCC", "HIP_CLANG_PATH", "ROCM_PATH", "HIP_PATH", "CXX", "PYTHON_BIN")},
        "hip": [],
    }
    sources = sorted(SRC.glob("*.hip"))
    if not sources:
        errors.append("No src/*.hip sources found")
    for source in sources:
        log = SRC / (source.stem + "_build.log")
        binary = SRC / ("lib" + source.stem + ".so")
        dependencies = [source, *local_includes(source)]
        newest_source_ns = max(p.stat().st_mtime_ns for p in dependencies)
        row = {"source": artifact(source), "included_sources": [artifact(p) for p in dependencies[1:]],
               "binary": artifact(binary), "resource_log": artifact(log)}
        if not log.is_file():
            errors.append(f"{source.name}: missing build resource log")
        else:
            copied = copies / (source.stem + "_resources.txt")
            copied.write_bytes(log.read_bytes())
            row["tracked_resource_log"] = artifact(copied)
            row["resources"] = parse_resources(log.read_text(errors="replace"))
            errors.extend(f"{source.name}: {error}" for error in row["resources"]["errors"])
            if log.stat().st_mtime_ns < newest_source_ns:
                errors.append(f"{source.name}: resource log predates the source or an included file")
        if not binary.is_file():
            errors.append(f"{source.name}: missing compiled library")
        elif binary.stat().st_mtime_ns < newest_source_ns:
            errors.append(f"{source.name}: compiled library predates the source or an included file")
        result["hip"].append(row)

    result["compilers"] = {"hipcc": compiler_probe(args.hipcc)}
    if not result["compilers"]["hipcc"]["pass_"]:
        errors.append("HIP compiler version probe failed")
    try:
        sys.path.insert(0, str(SRC))
        from rdna2_cpp_loader import extension_metadata
        cpp = extension_metadata(require_built=False)
        result["cpp"] = cpp
        if not cpp.get("extension_exists") or not cpp.get("manifest_exists"):
            errors.append("C++ extension or manifest is missing")
        if not cpp.get("source_files_match_manifest"):
            errors.append("C++ source hashes do not match the manifest")
        if not cpp.get("extension_matches_manifest"):
            errors.append("C++ binary hash does not match the manifest")
        if cpp.get("abi_key") != cpp["runtime_abi"]["abi_key"]:
            errors.append("C++ manifest ABI does not match the summarizer runtime")
        expected_libraries = cpp.get("hip_library_sha256", {})
        cpp["actual_hip_libraries"] = {name: artifact(SRC / name) for name in expected_libraries}
        if not expected_libraries:
            errors.append("C++ manifest contains no HIP library hashes")
        for name, expected in expected_libraries.items():
            if cpp["actual_hip_libraries"][name].get("sha256") != expected:
                errors.append(f"C++ linked library hash changed: {name}")
        cpp["stderr_logs"] = {}
        for stage, suffix in (("compile", ".stderr.log"), ("link", ".link.stderr.log")):
            log = BUILD / ("cpp_" + cpp.get("abi_key", "") + suffix)
            info = artifact(log)
            cpp["stderr_logs"][stage] = info
            if cpp.get(stage + "_stderr_bytes") != 0 or not info["exists"] or info.get("bytes") != 0:
                errors.append(f"C++ {stage} stderr is missing or nonzero")
            if info["exists"]:
                copied = copies / ("cpp_" + stage + "_stderr.txt")
                copied.write_bytes(log.read_bytes())
                info["tracked_copy"] = artifact(copied)
        if cpp.get("manifest_exists"):
            copied = copies / "cpp_manifest.json"
            copied.write_bytes(Path(cpp["manifest_path"]).read_bytes())
            cpp["manifest_copy"] = artifact(copied)
        cxx = cpp.get("compile_command", [os.environ.get("CXX", "g++")])[0]
        result["compilers"]["cxx"] = compiler_probe(cxx)
        if not result["compilers"]["cxx"]["pass_"]:
            errors.append("C++ compiler version probe failed")
    except Exception as exc:
        errors.append(f"C++ provenance: {type(exc).__name__}: {exc}")

    result["total_kernels"] = sum(row.get("resources", {}).get("kernel_count", 0) for row in result["hip"])
    result["errors"] = errors
    result["pass"] = not errors
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "pass": result["pass"],
                      "hip_sources": len(sources), "kernels": result["total_kernels"], "errors": errors}))
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
