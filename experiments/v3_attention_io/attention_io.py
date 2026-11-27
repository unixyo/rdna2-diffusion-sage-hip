"""Experimental scalar/vector fused attention I/O; no production monkeypatch on import."""
from __future__ import annotations
import hashlib,importlib.util,json,os,threading
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
_MODULES={}
_LOCK=threading.Lock()
DEFAULT_VARIANT=os.environ.get("RDNA2_ATTENTION_IO_VARIANT","scalar")
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def build_metadata(variant=None):
    variant=DEFAULT_VARIANT if variant is None else variant
    if variant not in ("scalar","vec4","vec8"): raise ValueError(variant)
    suffix="" if variant=="scalar" else "_"+variant
    return json.loads((HERE/f"build_results{suffix}.json").read_text())
def get_module(variant=None):
    variant=DEFAULT_VARIANT if variant is None else variant
    if variant in _MODULES:return _MODULES[variant]
    with _LOCK:
        if variant in _MODULES:return _MODULES[variant]
        meta=build_metadata(variant)
        if not meta.get("pass"):raise RuntimeError("Build the experimental attention I/O variant first")
        if meta["torch"]!=str(torch.__version__):raise RuntimeError("Experimental extension torch ABI differs")
        for filename,digest in meta["source_sha256"].items():
            if sha(HERE/filename)!=digest:raise RuntimeError("I/O source changed; rebuild experimental extension")
        if sha(ROOT/"src/librdna2_attention_v3.so")!=meta["production_attention_sha256"]:
            raise RuntimeError("Raw attention library changed; rebuild experimental I/O extension")
        path=HERE/meta["extension"]
        library=HERE/meta.get("io_library","libattention_io.so")
        if sha(path)!=meta["extension_sha256"] or sha(library)!=meta["io_library_sha256"]:
            raise RuntimeError("I/O binary hashes differ from build manifest")
        name="attention_io_cpp" if variant=="scalar" else f"attention_io_{variant}_cpp"
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[variant]=module
        return module
def layout_code(layout):
    if layout=="hnd":return 0
    if layout=="nhd":return 1
    raise ValueError("layout must be hnd or nhd")
def pack(q,k,v,heads=0,layout="hnd",variant=None):
    return get_module(variant).pack(q,k,v,int(heads),layout_code(layout))
def unpack(x,dtype=torch.float32,layout="hnd",variant=None):
    code={torch.float32:0,torch.float16:1,torch.bfloat16:2}.get(dtype,-1)
    return get_module(variant).unpack(x,code,layout_code(layout))
def attention(q,k,v,heads=0,layout="hnd",scale=None,causal=False,sage=False,variant=None):
    nhd=layout_code(layout)
    if q.ndim!=(3 if nhd else 4):return None
    d=q.shape[-1]
    if nhd:
        if heads<=0 or d%heads:return None
        d//=heads
    if d not in (64,128):return None
    if scale is None:scale=d**-.5
    return get_module(variant).attention(q,k,v,int(heads),nhd,float(scale),bool(causal),bool(sage))
