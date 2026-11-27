"""Run benchmarks with the three upstream labs mounted read-only.

A private mount namespace protects Python, native libraries, and child processes.
No privilege, host permissions, or lab contents are changed. Use as a launcher:
    python -B bench/upstream_readonly.py -- python -B bench/bench_idol_50step_ab.py ...
"""
from pathlib import Path
import os
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
LABS = tuple(Path.home() / "DevSpace" / name for name in (
    "qwen-image-21-rdna2-lab01", "moss-image-rdna2-lab01", "idol-rdna2-lab01",
))


def protected_paths():
    paths = []
    for lab in LABS:
        for path in (lab, lab.resolve()):
            if path.exists() and path not in paths:
                paths.append(path)
    return paths


def readonly_status():
    return {str(p): bool(os.statvfs(p).f_flag & os.ST_RDONLY) for p in protected_paths()}


def readonly_command(command, cwd=None):
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("bubblewrap is required for the upstream read-only contract")
    result = [bwrap, "--die-with-parent", "--bind", "/", "/",
              "--dev-bind", "/dev", "/dev", "--proc", "/proc"]
    for lab in protected_paths():
        result += ["--ro-bind", str(lab), str(lab)]
    result += ["--chdir", str(Path(cwd or os.getcwd()).resolve()),
               "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--"]
    return result + list(command)


def ensure_upstream_readonly():
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    status = readonly_status()
    if len(status) >= 3 and all(status.values()):
        return status
    if os.environ.get("RDNA2_READONLY_REEXEC") == "1":
        raise RuntimeError(f"read-only upstream mount verification failed: {status}")
    os.environ["RDNA2_READONLY_REEXEC"] = "1"
    args = readonly_command([sys.executable, "-B", *sys.argv])
    os.execv(args[0], args)


def runtime_environment(out):
    """Route mutable runtime/cache files into this benchmark's output tree."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / name for name in
             ("temp", "user", "triton-cache", "torch-cache", "hf-cache",
              "xdg-cache", "miopen-cache", "miopen-db", "inductor-cache", "torch-extensions")}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    values = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(paths["temp"]),
        "TRITON_CACHE_DIR": str(paths["triton-cache"]),
        "TORCH_HOME": str(paths["torch-cache"]),
        "HF_HOME": str(paths["hf-cache"]),
        "HF_HUB_CACHE": str(paths["hf-cache"] / "hub"),
        "HF_XET_CACHE": str(paths["hf-cache"] / "xet"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "XDG_CACHE_HOME": str(paths["xdg-cache"]),
        "MIOPEN_USER_DB_PATH": str(paths["miopen-db"]),
        "MIOPEN_CUSTOM_CACHE_DIR": str(paths["miopen-cache"]),
        "TORCHINDUCTOR_CACHE_DIR": str(paths["inductor-cache"]),
        "TORCH_EXTENSIONS_DIR": str(paths["torch-extensions"]),
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
    }
    os.environ.update(values)
    sys.dont_write_bytecode = True
    return {"readonly_upstreams": readonly_status(), "mutable_environment": values}


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        raise SystemExit("usage: upstream_readonly.py -- COMMAND [ARG ...]")
    cmd = readonly_command(args)
    os.execv(cmd[0], cmd)
