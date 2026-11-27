#!/usr/bin/env python3
"""CPU-only, reproducible scheduler experiments; never changes production sources."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = ("baseline", "unroll2", "unroll4", "free_unroll2")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()
    # CPU builds coexist with the owner's GPU queue without claiming a GPU.
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.nice(10)
    available = os.sched_getaffinity(0)
    worker_cores = available.intersection({12,13,14,15})
    if worker_cores:
        os.sched_setaffinity(0, worker_cores)
    # Pin the experiment input: production now includes selected schedules.
    source_ref = "89c6a55:src/rdna2_diffusion.hip"
    original = subprocess.run(["git", "show", source_ref], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    source = original.decode()
    source_sha256 = hashlib.sha256(original).hexdigest()
    if source_sha256 != "4bb9db09c2d55d685c15629b9af8da313893d0b296ffd96d63b952e60668754d":
        raise RuntimeError("Pinned v2.0 baseline SHA differs from the measured experiment")
    if source.count("#pragma nounroll") != 2:
        raise RuntimeError("Expected exactly the two baseline GEMM kk loops")
    result = {"source": source_ref, "source_sha256": source_sha256,
              "hypothesis": "Reduce kk loop/scheduler constraints without changing int32 arithmetic or epilogue",
              "gpu_execution": False, "variants": []}
    for name in args.variants.split(","):
        if name not in VARIANTS:
            raise ValueError(name)
        text = source
        if name in ("unroll2", "free_unroll2"):
            text = text.replace("#pragma nounroll", "#pragma unroll 2")
        elif name == "unroll4":
            text = text.replace("#pragma nounroll", "#pragma unroll 4")
        if name == "free_unroll2":
            text = "\n".join(line for line in text.split("\n") if "__builtin_amdgcn_sched_barrier(0);" not in line)
        text = "// Experimental scheduling variant: " + name + "; arithmetic contract unchanged.\n" + text
        variant_source = HERE / (name + ".hip")
        variant_source.write_text(text)
        library = HERE / ("libdiffusion_" + name + ".so")
        command = ["hipcc", "-O3", "--offload-arch=gfx1030", "-shared", "-fPIC",
                   "-Rpass-analysis=kernel-resource-usage", str(variant_source), "-o", str(library)]
        started = time.perf_counter()
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        (HERE / (name + ".stdout.log")).write_bytes(proc.stdout)
        (HERE / (name + ".stderr.log")).write_bytes(proc.stderr)
        diagnostics = (proc.stdout+proc.stderr).decode(errors="replace")
        row = {"name": name, "command": command, "exit_code": proc.returncode,
               "wall_s": time.perf_counter()-started, "source_sha256": sha(variant_source),
               "kernel_count": diagnostics.count("Function Name:"),
               "vgpr_spill_count": len(re.findall(r"VGPRs Spill: [1-9]", diagnostics)),
               "sgpr_spill_count": len(re.findall(r"SGPRs Spill: [1-9]", diagnostics)),
               "scratch_nonzero_count": len(re.findall(re.escape("ScratchSize [bytes/lane]: ") + "[1-9]", diagnostics)),
               "warning_count": len(re.findall(r"warning:", diagnostics, flags=re.I)),
               "library": str(library), "source": str(variant_source)}
        row["pass"] = row["exit_code"] == 0 and row["kernel_count"] > 0 and not any(
            row[key] for key in ("vgpr_spill_count","sgpr_spill_count","scratch_nonzero_count","warning_count"))
        if library.is_file():
            row["library_sha256"] = sha(library)
        result["variants"].append(row)
        (HERE / "build_results.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(row), flush=True)

if __name__ == "__main__":
    main()
