"""Isolated approximate SITU prologue adapter; never used by exact GEMM modes."""
import ctypes
import hashlib
from pathlib import Path


class SituPrologue:
    def __init__(self, library):
        self.path = Path(library).expanduser().resolve()
        self.library = ctypes.CDLL(str(self.path))
        self.fn = self.library.rdna2_fused_convrot256_quant_launch
        self.fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        self.metadata = {
            "path": str(self.path), "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "api": "rdna2_fused_convrot256_quant_launch", "act_mode": 3,
            "input_layout": "FP32 row-major [hidden | gate]; output K=input_width/2",
            "track": "approximate hip_full*_situ experiment only",
            "source_files_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(self.path.parent.glob("*.hip"))},
        }

    def __call__(self, x, do_convrot=True):
        import torch
        if (not isinstance(x, torch.Tensor) or x.device.type != "cuda"
                or x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous()
                or x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[1] % 2
                or x.data_ptr() % 16
                or torch.is_grad_enabled() and x.requires_grad):
            return None
        m, input_width = x.shape
        k = input_width // 2
        if m > 2147483647 or k > 12288 or k % (256 if do_convrot else 4):
            return None
        with torch.cuda.device(x.device):
            q = torch.empty((m, k), device=x.device, dtype=torch.int8)
            scale = torch.empty((m,), device=x.device, dtype=torch.float32)
            rc = self.fn(x.data_ptr(), q.data_ptr(), scale.data_ptr(), m, k, 3,
                         int(bool(do_convrot)), int(torch.cuda.current_stream(x.device).cuda_stream))
            if rc:
                raise RuntimeError(f"experimental SITU prologue launch failed: {rc}")
        return q, scale
