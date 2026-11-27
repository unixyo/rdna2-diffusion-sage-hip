#!/usr/bin/env python3
"""CPU-only build gate for the selected shape-limited GEMM dispatch."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.nice(10)
    cores = os.sched_getaffinity(0).intersection({12, 13, 14, 15})
    if cores:
        os.sched_setaffinity(0, cores)
    source = ROOT / "src/rdna2_diffusion.hip"
    snapshot = HERE / "adopted_dispatch.hip"
    snapshot.write_bytes(source.read_bytes())
    library = HERE / "libdiffusion_adopted_dispatch.so"
    command = ["hipcc", "-O3", "--offload-arch=gfx1030", "-shared", "-fPIC",
               "-Rpass-analysis=kernel-resource-usage", str(snapshot), "-o", str(library)]
    started = time.perf_counter()
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    (HERE / "adopted_dispatch.stdout.log").write_bytes(proc.stdout)
    (HERE / "adopted_dispatch.stderr.log").write_bytes(proc.stderr)
    diagnostics = (proc.stdout + proc.stderr).decode(errors="replace")
    row = {
        "name": "adopted_dispatch", "command": command, "exit_code": proc.returncode,
        "wall_s": time.perf_counter() - started,
        "source": str(snapshot), "source_sha256": sha(snapshot),
        "production_source_sha256": sha(source), "library": str(library),
        "gpu_execution": False,
        "kernel_count": diagnostics.count("Function Name:"),
        "vgpr_spill_count": len(re.findall(r"VGPRs Spill: [1-9]", diagnostics)),
        "sgpr_spill_count": len(re.findall(r"SGPRs Spill: [1-9]", diagnostics)),
        "scratch_nonzero_count": len(re.findall(re.escape("ScratchSize [bytes/lane]: ") + "[1-9]", diagnostics)),
        "warning_count": len(re.findall(r"warning:", diagnostics, flags=re.I)),
    }
    row["pass"] = row["exit_code"] == 0 and row["kernel_count"] > 0 and not any(
        row[key] for key in ("vgpr_spill_count", "sgpr_spill_count", "scratch_nonzero_count", "warning_count"))
    if library.is_file():
        row["library_sha256"] = sha(library)
    (HERE / "adopted_dispatch_build.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)
    if not row["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
