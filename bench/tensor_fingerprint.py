"""Opt-in diagnostic tensor hashes at diffusion pipeline boundaries.

Hash the original dtype's logical contiguous bytes on CPU. No tensors or RNG
states are mutated. CUDA inputs imply a device-to-host synchronization; callers
must label the whole run diagnostic and must not use its wall time for speed
claims. Importing this helper performs no Torch import or device access.
"""
import hashlib
import time


def fingerprint(value):
    import torch
    if isinstance(value, torch.Tensor):
        meta = {"kind": "tensor", "shape": list(value.shape),
                "dtype": str(value.dtype), "device": str(value.device),
                "layout": str(value.layout)}
        if value.layout != torch.strided or value.is_quantized:
            return {**meta, "supported": False,
                    "reason": "Only dense non-quantized tensors have a raw-byte contract."}
        meta["stride"] = list(value.stride())
        # A raw uint8 view preserves BF16, NaN payloads and signed zero. It does
        # not silently convert FP16/BF16 to float32 before establishing identity.
        host = value.detach().contiguous().cpu()
        raw = host.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {**meta, "supported": True, "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, dict):
        return {"kind": "dict",
                "items": {str(k): fingerprint(v)
                          for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}}
    if isinstance(value, (list, tuple)):
        return {"kind": type(value).__name__, "items": [fingerprint(v) for v in value]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "value": value}
    return {"kind": "object_metadata_only",
            "type": type(value).__module__ + "." + type(value).__qualname__}


class TensorFingerprintRecorder:
    def __init__(self):
        self.records = []
        self.wall_s = 0.0

    def capture(self, label, value):
        started = time.perf_counter()
        result = fingerprint(value)
        elapsed = time.perf_counter() - started
        self.wall_s += elapsed
        self.records.append({"label": label, "fingerprint": result,
                             "capture_wall_s": elapsed})
        return result

    def result(self):
        return {"kind": "diagnostic raw tensor CPU fingerprints",
                "timing_not_for_speedup": True,
                "fingerprint_wall_s": self.wall_s,
                "note": "Device copies/synchronizations and CPU hashing are included in this diagnostic run.",
                "records": list(self.records)}
