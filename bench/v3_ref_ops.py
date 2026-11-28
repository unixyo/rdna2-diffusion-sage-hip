"""Read-only v3.0 shared-library loader for direct in-process v3.0 vs Phase-2 ABBA controls.

Loads unmodified v3.0 `librdna2_diffusion.so` and `librdna2_attention_v3.so` via ctypes
from `RDNA2_V3_REF_DIR` (or the sibling read-only `rdna2-diffusion-sage-hip/src` directory),
records exact SHA256 digests, and reproduces v3.0's exact Split-K (`grid <= 260`) and HND
attention contracts without modifying any upstream file.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path


def resolve_devspace_dir(repo_dir: Path) -> Path:
    default_root = repo_dir.parents[2]
    if not (default_root / "qwen-image-21-rdna2-lab01").is_dir():
        home_dev = Path.home() / "DevSpace"
        if home_dev.is_dir():
            default_root = home_dev
    return Path(os.environ.get("DEVSPACE_DIR", str(default_root))).expanduser()


def resolve_v3_ref_dir(repo_dir: Path) -> Path:
    env_dir = os.environ.get("RDNA2_V3_REF_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    devspace = resolve_devspace_dir(repo_dir)
    candidates = [
        repo_dir.parent / "rdna2-diffusion-sage-hip/src",
        devspace / "forgem/github-export/rdna2-diffusion-sage-hip/src",
    ]
    for cand in candidates:
        if (cand / "librdna2_diffusion.so").is_file():
            return cand.resolve()
    return candidates[-1]


def _describe_file(path: Path) -> dict[str, object]:
    p = path.resolve()
    st = p.stat()
    return {
        "path": str(p),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "bytes": st.st_size,
        "mtime": st.st_mtime,
    }


class V3RefRuntime:
    """In-process ctypes wrapper over unmodified v3.0 shared libraries."""

    def __init__(self, ref_dir: Path | None = None):
        repo_dir = Path(__file__).resolve().parents[1]
        self.ref_dir = (ref_dir or resolve_v3_ref_dir(repo_dir)).resolve()
        self.diff_so = self.ref_dir / "librdna2_diffusion.so"
        self.attn_so = self.ref_dir / "librdna2_attention_v3.so"
        if not self.diff_so.is_file():
            raise FileNotFoundError(f"Missing v3.0 reference library: {self.diff_so}")
        if not self.attn_so.is_file():
            raise FileNotFoundError(f"Missing v3.0 reference library: {self.attn_so}")

        self.metadata = {
            "ref_dir": str(self.ref_dir),
            "diffusion": _describe_file(self.diff_so),
            "attention_v3": _describe_file(self.attn_so),
        }

        self.diff_lib = ctypes.CDLL(str(self.diff_so))
        self.diff_lib.rdna2_int8_gemm_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.diff_lib.rdna2_int8_gemm_launch.restype = ctypes.c_int

        self.diff_lib.rdna2_fused_convrot256_quant_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.diff_lib.rdna2_fused_convrot256_quant_launch.restype = ctypes.c_int

        self.attn_lib = ctypes.CDLL(str(self.attn_so))
        self.attn_lib.rdna2_flash_v3_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        self.attn_lib.rdna2_flash_v3_launch.restype = ctypes.c_int

        self.attn_lib.rdna2_sage_v3_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        self.attn_lib.rdna2_sage_v3_launch.restype = ctypes.c_int

        self._splitk_ws: dict[tuple[object, int], object] = {}
        self._attn_ws: dict[tuple[object, int], dict[str, object]] = {}

    def release_scratch(self) -> None:
        self._splitk_ws.clear()
        self._attn_ws.clear()

    def scratch_bytes(self) -> int:
        total = sum(int(t.nbytes) for t in self._splitk_ws.values())
        for slot in self._attn_ws.values():
            total += sum(int(t.nbytes) for t in slot.values())
        return total

    def convrot256_quant(self, x_2d, act_mode: int = 0, do_convrot: bool = True, out_pair=None):
        import torch
        M, W = x_2d.shape
        K = (W // 2) if act_mode in (1, 3) else W
        if out_pair is None:
            y = torch.empty((M, K), device=x_2d.device, dtype=torch.int8)
            s = torch.empty((M, 1), device=x_2d.device, dtype=torch.float32)
        else:
            y, s = out_pair
        st = ctypes.c_void_p(int(torch.cuda.current_stream(x_2d.device).cuda_stream))
        rc = self.diff_lib.rdna2_fused_convrot256_quant_launch(
            x_2d.data_ptr(), y.data_ptr(), s.data_ptr(),
            int(M), int(K), int(act_mode), 1 if do_convrot else 0, st,
        )
        if rc != 0:
            raise RuntimeError(f"v3.0 convrot256_quant failed rc={rc}")
        return y, s

    def int8_gemm_dequant(
        self, a_i8, w_i8, a_scale, w_scale,
        bias=None, residual=None, residual_scale=None,
        out_dtype=None, separate_fma: bool = False, out=None,
    ):
        import torch
        if out_dtype is None:
            out_dtype = torch.float32
        dt_code = 0 if out_dtype == torch.float32 else (1 if out_dtype == torch.float16 else 2)
        M, K = a_i8.shape
        N, _ = w_i8.shape
        sa = a_scale if (a_scale.dtype == torch.float32 and a_scale.is_contiguous() and a_scale.ndim == 1) else a_scale.reshape(-1).to(torch.float32).contiguous()
        sb = w_scale if (w_scale.dtype == torch.float32 and w_scale.is_contiguous() and w_scale.ndim == 1) else w_scale.reshape(-1).to(torch.float32).contiguous()
        scalar_b = 1 if sb.numel() == 1 else 0
        has_bias = 1 if bias is not None else 0
        b_t = bias.reshape(-1).to(torch.float32).contiguous() if has_bias else None
        has_res = 1 if (residual is not None and residual_scale is not None) else 0
        rs_t = residual_scale.reshape(-1).to(torch.float32).contiguous() if has_res else None

        if out is None:
            out = torch.empty((M, N), device=a_i8.device, dtype=out_dtype)

        stream_id = int(torch.cuda.current_stream(a_i8.device).cuda_stream)
        stream = ctypes.c_void_p(stream_id)
        grid = ((M + 127) // 128) * ((N + 127) // 128)
        # Exact v3.0 Split-K heuristic: grid <= 260 (rdna2_hip_cpp.cpp:120 in v3.0)
        split_k = 1
        ws_ptr = 0
        if dt_code == 0 and has_res == 0 and (K % 64 == 0) and K >= 8192 and grid <= 260 and M * N <= 12_000_000:
            split_k = 2
            need = 2 * M * N
            ws_key = (a_i8.device, stream_id)
            ws = self._splitk_ws.get(ws_key)
            if ws is None or ws.numel() < need:
                ws = torch.empty((need,), device=a_i8.device, dtype=torch.int32)
                self._splitk_ws[ws_key] = ws
            ws_ptr = ws.data_ptr()

        rc = self.diff_lib.rdna2_int8_gemm_launch(
            a_i8.data_ptr(), w_i8.data_ptr(), out.data_ptr(),
            sa.data_ptr(), sb.data_ptr(),
            b_t.data_ptr() if b_t is not None else 0,
            residual.data_ptr() if has_res else 0,
            rs_t.data_ptr() if rs_t is not None else 0,
            ws_ptr,
            int(M), int(N), int(K),
            scalar_b, has_bias, has_res, 1 if separate_fma else 0,
            dt_code, split_k, stream,
        )
        if rc != 0:
            raise RuntimeError(f"v3.0 rdna2_int8_gemm_launch failed rc={rc}")
        return out

    def attention_hnd(self, q16, k16, v16, scale: float, causal: bool = False, sage: bool = False):
        import torch
        B, H, NQ, D = q16.shape
        NK = k16.shape[2]
        BH = B * H
        out = torch.empty_like(q16)
        stream_id = int(torch.cuda.current_stream(q16.device).cuda_stream)
        st = ctypes.c_void_p(stream_id)
        slot = self._attn_ws.setdefault((q16.device, stream_id), {})

        def _buf(name: str, count: int, dtype):
            t = slot.get(name)
            if t is None or t.numel() < count:
                t = torch.empty((count,), device=q16.device, dtype=dtype)
                slot[name] = t
            return t

        if sage:
            qq = _buf("q_i8", BH * NQ * D, torch.int8)
            kq = _buf("k_i8", BH * NK * D, torch.int8)
            qs = _buf("q_scale", BH * ((NQ + 63) // 64), torch.float32)
            ks = _buf("k_scale", BH * ((NK + 63) // 64), torch.float32)
            km = _buf("k_mean", BH * D, torch.float32)
            rc = self.attn_lib.rdna2_sage_v3_launch(
                q16.data_ptr(), k16.data_ptr(), v16.data_ptr(),
                qq.data_ptr(), kq.data_ptr(), qs.data_ptr(), ks.data_ptr(), km.data_ptr(),
                out.data_ptr(), int(BH), int(NQ), int(NK), int(D), 1 if causal else 0,
                float(scale), st,
            )
        else:
            lse = _buf("lse", BH * NQ, torch.float32)
            rc = self.attn_lib.rdna2_flash_v3_launch(
                q16.data_ptr(), k16.data_ptr(), v16.data_ptr(), out.data_ptr(), lse.data_ptr(),
                int(BH), int(NQ), int(NK), int(D), 1 if causal else 0,
                float(scale), st,
            )
        if rc != 0:
            raise RuntimeError(f"v3.0 attention_hnd (sage={sage}) failed rc={rc}")
        return out
