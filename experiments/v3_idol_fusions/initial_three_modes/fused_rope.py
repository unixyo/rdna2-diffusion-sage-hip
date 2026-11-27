"""Experimental process-local fused complex RoPE; no production integration."""
from collections import Counter
from contextlib import contextmanager
import ctypes
from pathlib import Path
import torch

_lib = None
def _library():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(Path(__file__).with_name("libidol_rope.so")))
        fn = _lib.idol_rope_launch
        fn.argtypes = ([ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 +
                       [ctypes.c_int64] * 3 + [ctypes.c_int, ctypes.c_void_p])
        fn.restype = ctypes.c_int
    return _lib

def rope(x, freqs, arithmetic=0):
    if (not isinstance(x, torch.Tensor) or not isinstance(freqs, torch.Tensor)
            or x.device.type != "cuda" or freqs.device != x.device
            or x.dtype != torch.float16 or freqs.dtype != torch.complex64
            or x.ndim != 4 or freqs.ndim != 4 or x.shape[-1] != 64
            or freqs.shape[-1] != 32 or x.stride(-1) != 1
            or not freqs.is_contiguous() or any(s < 0 or s % 2 for s in x.stride()[:3])
            or x.data_ptr() % 4 or freqs.data_ptr() % 8
            or torch.is_grad_enabled() and (x.requires_grad or freqs.requires_grad)):
        return None
    b, n, h, _ = x.shape
    fb, fn, fh, _ = freqs.shape
    if not (b > 0 and n > 0 and h > 0 and fb in (1, b) and fn in (1, n) and fh in (1, h)):
        return None
    if b * n * h * 32 > 2147483647 or arithmetic not in (0, 1, 2):
        return None
    y = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = _library().idol_rope_launch(x.data_ptr(), freqs.data_ptr(), y.data_ptr(),
        b, n, h, fb, fn, fh, *x.stride()[:3], arithmetic, stream)
    if rc:
        raise RuntimeError(f"experimental Idol RoPE launch failed: {rc}")
    return y

@contextmanager
def install(arithmetic=0):
    import idol.models.layers as layers
    original = layers.apply_rotary_emb
    counts = Counter()
    def candidate(x, freqs):
        result = rope(x, freqs, arithmetic=arithmetic)
        if result is None:
            counts["fallback"] += 1
            return original(x, freqs)
        counts["hit"] += 1
        counts[f"B{x.shape[0]}_N{x.shape[1]}_H{x.shape[2]}_D64"] += 1
        return result
    layers.apply_rotary_emb = candidate
    try:
        yield counts
    finally:
        layers.apply_rotary_emb = original
