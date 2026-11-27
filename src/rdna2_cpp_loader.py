"""Load an explicitly built ABI-specific PyTorch shim; never JIT-build or initialize HIP here."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import sysconfig
import threading
import torch

SRC_DIR = Path(__file__).resolve().parent
MODULE_NAME = "rdna2_hip_cpp"
_EXT = None
_LOCK = threading.Lock()

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def abi_key():
    raw = f"{sys.implementation.cache_tag}-torch{torch.__version__}-abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)

def extension_paths():
    directory = SRC_DIR / "_cpp_cache" / abi_key()
    return directory / (MODULE_NAME + sysconfig.get_config_var("EXT_SUFFIX")), directory / "manifest.json"

def extension_metadata(require_built=True):
    """Describe on-disk provenance without loading the extension or initializing HIP."""
    so, manifest = extension_paths()
    present = manifest.is_file() and so.is_file()
    if require_built and not present:
        raise RuntimeError(f"C++ shim is not built for this torch/Python ABI; run ./build.sh with PYTHON_BIN={sys.executable}")
    result = json.loads(manifest.read_text()) if manifest.is_file() else {}
    result.update({
        "extension_path": str(so),
        "extension_exists": so.is_file(),
        "actual_extension_sha256": sha256_file(so) if so.is_file() else None,
        "manifest_path": str(manifest),
        "manifest_exists": manifest.is_file(),
        "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
        "loaded": _EXT is not None,
        "loaded_extension_path": getattr(_EXT, "__file__", None),
        "runtime_abi": {
            "abi_key": abi_key(),
            "python_executable": sys.executable,
            "python_version": sys.version,
            "python_cache_tag": sys.implementation.cache_tag,
            "extension_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
            "torch_version": str(torch.__version__),
            "torch_hip": torch.version.hip,
            "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        },
    })
    sources = result.get("source_files_sha256", {"rdna2_hip_cpp.cpp": result.get("source_sha256")})
    actual_sources = {
        name: sha256_file(SRC_DIR / name) if (SRC_DIR / name).is_file() else None
        for name in sources
    }
    result["actual_source_files_sha256"] = actual_sources
    result["source_files_match_manifest"] = bool(sources) and all(
        expected is not None and actual_sources[name] == expected for name, expected in sources.items())
    result["extension_matches_manifest"] = (
        result.get("extension_sha256") is not None
        and result["actual_extension_sha256"] == result["extension_sha256"])
    return result

def get_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _LOCK:
        if _EXT is not None:
            return _EXT
        so, _ = extension_paths()
        meta = extension_metadata()
        sources = meta.get("source_files_sha256", {"rdna2_hip_cpp.cpp": meta["source_sha256"]})
        for name, expected in sources.items():
            if sha256_file(SRC_DIR / name) != expected:
                raise RuntimeError(f"C++ shim source {name} changed since the build; rerun ./build.sh")
        if meta["extension_sha256"] != sha256_file(so):
            raise RuntimeError("C++ shim binary SHA-256 differs from its build manifest")
        for name, expected in meta["hip_library_sha256"].items():
            if sha256_file(SRC_DIR / name) != expected:
                raise RuntimeError(f"{name} changed since the C++ build manifest; rerun ./build.sh")
        spec = importlib.util.spec_from_file_location(MODULE_NAME, so)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _EXT = module
        return module
