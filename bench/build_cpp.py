#!/usr/bin/env python3
"""Build the C++ shim without JIT compilation or GPU initialization."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import time

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import torch
from rdna2_cpp_loader import abi_key, extension_paths, sha256_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--object-only", action="store_true")
    args = ap.parse_args()
    so, manifest_path = extension_paths()
    so.parent.mkdir(parents=True, exist_ok=True)
    logs = Path(os.environ.get("RDNA2_BUILD_LOG_DIR", str(ROOT / "results" / "v4_build")))
    logs.mkdir(parents=True, exist_ok=True)
    prefix = logs / ("cpp_" + abi_key())
    source = SRC / "rdna2_hip_cpp.cpp"
    cxx = os.environ.get("CXX", "g++")
    torch_root = Path(torch.__file__).resolve().parent
    includes = [str(torch_root / "include"), str(torch_root / "include" / "torch" / "csrc" / "api" / "include")]
    rocm_include = os.environ.get("ROCM_INCLUDE_DIR", "/opt/rocm/include")
    if Path(rocm_include).is_dir():
        includes.append(rocm_include)
    torch_libs = [str(torch_root / "lib")]
    obj = so.parent / "rdna2_hip_cpp.o"
    cmd = [cxx, "-O3", "-fPIC", "-std=c++17",
        "-D__HIP_PLATFORM_AMD__", "-DUSE_ROCM",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-DTORCH_EXTENSION_NAME=rdna2_hip_cpp",
        "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter"]
    for directory in [sysconfig.get_path("include"), *includes]:
        cmd.extend(["-isystem", directory])
    cmd.extend(["-c", str(source), "-o", str(obj)])
    source_files = [source, SRC / "rdna2_idol_cpp.inc", SRC / "rdna2_sage2_cpp.inc"]
    inputs = {"source_sha256": sha256_file(source),
              "source_files_sha256": {path.name: sha256_file(path) for path in source_files},
              "compile_command": cmd,
              "torch_version": str(torch.__version__), "torch_hip": torch.version.hip,
              "python": sys.version, "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI)}
    old = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
    needs_compile = args.force or not obj.is_file() or any(old.get(k) != v for k,v in inputs.items())
    compile_stdout = b""
    compile_stderr = b""
    started = time.perf_counter()
    if needs_compile:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        compile_stdout, compile_stderr = proc.stdout, proc.stderr
        Path(str(prefix) + ".stdout.log").write_bytes(compile_stdout)
        Path(str(prefix) + ".stderr.log").write_bytes(compile_stderr)
        if proc.returncode or compile_stderr:
            failure = {**inputs, "exit_code": proc.returncode,
                       "stderr_bytes": len(compile_stderr), "stage": "compile"}
            Path(str(prefix) + ".failed.json").write_text(json.dumps(failure, indent=2) + "\n")
            sys.stderr.write(compile_stderr.decode(errors="replace"))
            raise SystemExit("C++ compile failed: nonzero return code or nonempty stderr")
    if args.object_only:
        print(json.dumps({"stage": "object-only", "object": str(obj),
                          "stderr_bytes": len(compile_stderr), "wall_s": time.perf_counter()-started}))
        return
    libraries = ["librdna2_diffusion.so", "librdna2_attention_v3.so", "librdna2_idol_attention_v3.so", "librdna2_attention_v4.so"]
    hashes = {name: sha256_file(SRC / name) for name in libraries}
    tmp_so = so.parent / ("link-" + so.name)
    link = [cxx, "-shared", str(obj), "-L"+str(SRC), "-lrdna2_diffusion",
            "-lrdna2_attention_v3", "-lrdna2_idol_attention_v3", "-lrdna2_attention_v4"]
    link.extend("-L"+str(directory) for directory in torch_libs)
    link.extend(["-ltorch", "-ltorch_python", "-lc10", "-lc10_hip", "-Wl,-rpath,$ORIGIN/../.."])
    link.extend("-Wl,-rpath,"+str(directory) for directory in torch_libs)
    link.extend(["-o", str(tmp_so)])
    proc = subprocess.run(link, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    Path(str(prefix)+".link.stdout.log").write_bytes(proc.stdout)
    Path(str(prefix)+".link.stderr.log").write_bytes(proc.stderr)
    if proc.returncode or proc.stderr:
        sys.stderr.write(proc.stderr.decode(errors="replace"))
        raise SystemExit("C++ link failed: nonzero return code or nonempty stderr")
    os.replace(tmp_so, so)
    manifest = {**inputs, "abi_key": abi_key(), "extension_sha256": sha256_file(so),
        "hip_library_sha256": hashes, "link_command": link,
        "compile_reused": not needs_compile, "compile_stderr_bytes": len(compile_stderr),
        "link_stderr_bytes": len(proc.stderr), "build_wall_s": time.perf_counter()-started}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    Path(str(prefix) + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"extension": str(so), "compile_reused": not needs_compile,
        "compile_stderr_bytes": len(compile_stderr), "link_stderr_bytes": len(proc.stderr),
        "build_wall_s": manifest["build_wall_s"]}))

if __name__ == "__main__":
    main()
