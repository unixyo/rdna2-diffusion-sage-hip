"""Production Python wrapper for librdna2_diffusion.so (gfx1030 direct HIP).

Provides:
- hip_int8_gemm_dequant(): Direct HIP Wave32 v_dot4c_i32_i8 GEMM + dequant/bias/residual
- hip_convrot256_quant(): Fused Radix-4 Regular Hadamard (H4^4) + optional SwiGLU/GELU/SITU + RNE rowwise INT8 quant
- hip_flash_attention() / hip_sage_attention(): Contiguous FP16 HND D64/D128 Flash/Sage v3
- hip_flash_attention_strided() / hip_sage_attention_strided(): Zero-copy BSHD/BHSD + split-prefix D64/D128 Flash/Sage v3
- hip_idol_flash_attention() / hip_idol_sage_attention(): Contiguous FP16 HND D64 Idol Flash/Sage v3
- hip_idol_flash_attention_strided() / hip_idol_sage_attention_strided(): Zero-copy strided D64 Idol Flash/Sage v3
- ic_head_chunked_attention(): PyTorch head-chunked FP32 attention (<=105 MiB score buffer, NOT a HIP kernel)

Hardened after Sol 6.2 + Opus 5.5 external audits:
- Strict dtype/device/shape/alignment/stride guards (never silently drops residual or reads OOB scale_a)
- Per-(device, stream) Split-K and attention scratch isolation
- Explicit separate_fma rejection on unsupported fp16/bf16 outputs
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import torch

_SO_PATH = Path(__file__).resolve().parent / "librdna2_diffusion.so"
_LIB = None
_SPLITK_WS: dict[tuple[torch.device, int], torch.Tensor] = {}


def library_metadata() -> dict[str, object]:
    """Record the actual HIP/C++ artifacts and ABI without loading a GPU module."""
    def describe(path):
        path = Path(path).resolve()
        item = {"path": str(path), "exists": path.is_file()}
        if item["exists"]:
            st = path.stat()
            item.update({"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "mtime": st.st_mtime, "bytes": st.st_size})
        return item

    source_dir = Path(__file__).resolve().parent
    libraries = {
        "diffusion": describe(_SO_PATH),
        "attention_v3": describe(source_dir / "librdna2_attention_v3.so"),
        "idol_attention_v3": describe(source_dir / "librdna2_idol_attention_v3.so"),
        "attention_v4": describe(source_dir / "librdna2_attention_v4.so"),
    }
    diffusion = libraries["diffusion"]
    cpp = extension_metadata(require_built=False)
    expected = cpp.get("hip_library_sha256", {})
    cpp["actual_hip_library_sha256"] = {
        name: describe(source_dir / name).get("sha256") for name in expected
    }
    cpp["hip_libraries_match_manifest"] = bool(expected) and all(
        cpp["actual_hip_library_sha256"][name] == digest for name, digest in expected.items())
    return {
        # Preserve the original keys for v2/v3 report readers.
        "so_path": diffusion["path"], "so_sha256": diffusion.get("sha256"),
        "so_mtime": diffusion.get("mtime"), "so_bytes": diffusion.get("bytes"),
        "backend": _BACKEND,
        "backends": {"gemm": _BACKEND, "convrot": _BACKEND,
                     "attention_v3": "cpp", "idol_attention_v3": "cpp"},
        "libraries": libraries,
        "cpp_extension": cpp,
    }


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_SO_PATH))
    lib.rdna2_int8_gemm_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_int8_gemm_launch.restype = ctypes.c_int
    lib.rdna2_fused_convrot256_quant_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_fused_convrot256_quant_launch.restype = ctypes.c_int
    _LIB = lib
    return lib


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    return -1


def _ctypes_int8_gemm_dequant(
    a_i8: torch.Tensor,
    w_i8: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
    separate_fma: bool = False,
) -> torch.Tensor | None:
    """Compute [M,K] int8 @ [N,K]^T int8 * (a_scale * w_scale) + bias (+ residual)."""
    dt_code = _dtype_code(out_dtype)
    if dt_code < 0 or a_i8.ndim != 2 or w_i8.ndim != 2:
        return None
    if a_i8.dtype != torch.int8 or w_i8.dtype != torch.int8:
        return None
    if a_i8.device.type != "cuda" or w_i8.device != a_i8.device:
        return None
    if not (a_i8.is_contiguous() and w_i8.is_contiguous()):
        return None
    if ((a_i8.data_ptr() & 15) != 0) or ((w_i8.data_ptr() & 15) != 0):
        return None
    if separate_fma and dt_code != 0:
        return None

    M, K = a_i8.shape
    N, Kw = w_i8.shape
    grid = ((M + 127) // 128) * ((N + 127) // 128)
    if K != Kw or (K % 32 != 0) or K > 131071 or M <= 0 or N <= 0 or grid > 16777215:
        return None

    if a_scale.device != a_i8.device or w_scale.device != a_i8.device:
        return None
    sa = a_scale.reshape(-1)
    sb = w_scale.reshape(-1)
    if sa.numel() != M:
        return None
    sa = sa.to(dtype=torch.float32).contiguous()
    sb = sb.to(dtype=torch.float32).contiguous()
    scalar_b = 1 if sb.numel() == 1 else 0
    if not scalar_b and sb.numel() != N:
        return None

    has_bias = 1 if bias is not None else 0
    b_t = None
    if has_bias:
        if bias.device != a_i8.device or bias.numel() != N:
            return None
        b_t = bias.to(dtype=torch.float32).reshape(-1).contiguous()

    has_res = 0
    r_t = rs_t = None
    if residual is not None or residual_scale is not None:
        if residual is None or residual_scale is None:
            return None
        if dt_code != 0 or has_bias or scalar_b:
            return None
        if residual.device != a_i8.device or residual_scale.device != a_i8.device:
            return None
        if residual.dtype != torch.float32 or not residual.is_contiguous() or residual.numel() != M * N:
            return None
        rs_flat = residual_scale.to(dtype=torch.float32).reshape(-1).contiguous()
        if rs_flat.numel() != N:
            return None
        has_res = 1
        r_t = residual
        rs_t = rs_flat

    out = torch.empty((M, N), device=a_i8.device, dtype=out_dtype)

    stream_id = int(torch.cuda.current_stream(a_i8.device).cuda_stream)
    stream = ctypes.c_void_p(stream_id)

    grid = ((M + 127) // 128) * ((N + 127) // 128)
    split_k = 1
    ws_ptr = 0
    if dt_code == 0 and has_res == 0 and (K % 64 == 0) and K >= 8192 and grid <= 160 and M * N <= 12_000_000:
        split_k = 2
        need = split_k * M * N
        ws_key = (a_i8.device, stream_id)
        ws = _SPLITK_WS.get(ws_key)
        if ws is None or ws.numel() < need:
            ws = torch.empty((need,), device=a_i8.device, dtype=torch.int32)
            _SPLITK_WS[ws_key] = ws
        ws_ptr = ws.data_ptr()

    rc = _get_lib().rdna2_int8_gemm_launch(
        a_i8.data_ptr(), w_i8.data_ptr(), out.data_ptr(),
        sa.data_ptr(), sb.data_ptr(),
        b_t.data_ptr() if b_t is not None else 0,
        r_t.data_ptr() if r_t is not None else 0,
        rs_t.data_ptr() if rs_t is not None else 0,
        ws_ptr,
        M, N, K,
        scalar_b, has_bias, has_res, 1 if separate_fma else 0,
        dt_code, split_k, stream,
    )
    if rc != 0:
        return None
    return out


def _ctypes_convrot256_quant(
    x_2d: torch.Tensor,
    act_mode: int = 0,     # 0=none, 1=swiglu (width 2*K), 2=gelu_tanh, 3=situ (width 2*K)
    do_convrot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        x_2d.ndim != 2
        or x_2d.device.type != "cuda"
        or x_2d.dtype != torch.float32
        or not x_2d.is_contiguous()
        or ((x_2d.data_ptr() & 15) != 0)
        or act_mode not in (0, 1, 2, 3)
    ):
        return None
    M, W = x_2d.shape
    gated = act_mode in (1, 3)
    K = (W // 2) if gated else W
    if gated and (W % 2 != 0):
        return None
    if K <= 0 or K > 12288 or M <= 0 or M > 16777215:
        return None
    if do_convrot and (K % 256 != 0):
        return None
    if (not do_convrot) and (K % 4 != 0):
        return None
    y = torch.empty((M, K), device=x_2d.device, dtype=torch.int8)
    s = torch.empty((M, 1), device=x_2d.device, dtype=torch.float32)
    stream = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    rc = _get_lib().rdna2_fused_convrot256_quant_launch(
        x_2d.data_ptr(), y.data_ptr(), s.data_ptr(),
        M, K, act_mode, 1 if do_convrot else 0, stream,
    )
    if rc != 0:
        return None
    return y, s


def ic_head_chunked_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    heads: int, scale: float, target_mib: float = 105.0,
) -> torch.Tensor:
    """PyTorch head-chunked FP32 attention (targets <=105 MiB score buffer per chunk)."""
    assert q.ndim == 3 and k.ndim == 3 and v.ndim == 3 and q.shape[0] == 1, "expected [1, S, H*D]"
    assert q.dtype == torch.float32 and k.dtype == torch.float32 and v.dtype == torch.float32
    Sq = q.shape[1]
    Sk = k.shape[1]
    inner = q.shape[-1]
    assert inner % heads == 0
    d = inner // heads
    per_head_bytes = Sq * Sk * 4
    max_hc = max(1, int((target_mib * 1024 * 1024) // max(per_head_bytes, 1)))
    hc = 1
    while (hc * 2) <= max_hc and (hc * 2) <= heads and (heads % (hc * 2) == 0):
        hc *= 2

    q4 = q.view(1, Sq, heads, d)
    k4 = k.view(1, Sk, heads, d)
    v4 = v.view(1, Sk, heads, d)
    r = torch.empty((heads, Sq, d), device=q.device, dtype=torch.float32)
    s_buf = torch.empty((hc, Sq, Sk), device=q.device, dtype=torch.float32)
    with torch.autocast(enabled=False, device_type="cuda"):
        for h0 in range(0, heads, hc):
            h1 = h0 + hc
            qh = q4[0, :, h0:h1, :].permute(1, 0, 2).contiguous()
            kh = k4[0, :, h0:h1, :].permute(1, 0, 2).contiguous()
            vh = v4[0, :, h0:h1, :].permute(1, 0, 2).contiguous()
            torch.baddbmm(s_buf, qh, kh.transpose(1, 2), beta=0, alpha=scale, out=s_buf)
            torch.softmax(s_buf, dim=-1, out=s_buf)
            torch.bmm(s_buf, vh, out=r[h0:h1])
    return r.unsqueeze(0).permute(0, 2, 1, 3).reshape(1, Sq, inner)


# The legacy functions remain explicit benchmark controls; production dispatch defaults to C++.
from rdna2_cpp_loader import get_extension, extension_metadata
_BACKEND = os.environ.get("RDNA2_HIP_BACKEND", "cpp")
if _BACKEND not in ("cpp", "ctypes"):
    raise ValueError("RDNA2_HIP_BACKEND must be 'cpp' or 'ctypes'")


def hip_int8_gemm_dequant(
    a_i8, w_i8, a_scale, w_scale, bias=None, residual=None, residual_scale=None,
    out_dtype=torch.float32, separate_fma=False,
):
    if _BACKEND == "ctypes":
        return _ctypes_int8_gemm_dequant(a_i8, w_i8, a_scale, w_scale, bias,
            residual, residual_scale, out_dtype, separate_fma)
    return get_extension().int8_gemm(a_i8, w_i8, a_scale, w_scale, bias,
        residual, residual_scale, _dtype_code(out_dtype), separate_fma)


def hip_int8_gemm_schedule(
    a_i8, w_i8, a_scale, w_scale, schedule_id: int,
    bias=None, residual=None, residual_scale=None,
    out_dtype=torch.float32, separate_fma=False,
):
    """Explicit schedule probe (-1=auto, 0=pad_u1, 1=pad_u2, 2=pad_u4, 3=xor_u4, 4=xor_u2, 5=splitk2)."""
    return get_extension().int8_gemm_schedule(a_i8, w_i8, a_scale, w_scale, bias,
        residual, residual_scale, _dtype_code(out_dtype), separate_fma, int(schedule_id))


def hip_convrot256_quant(x_2d, act_mode=0, do_convrot=True):
    """Fused FP32 prologue: 0 none, 1 SwiGLU, 2 GELU-tanh, 3 MOSS SiTU."""
    if _BACKEND == "ctypes":
        return _ctypes_convrot256_quant(x_2d, act_mode, do_convrot)
    return get_extension().convrot_quant(x_2d, act_mode, do_convrot)


def hip_flash_attention(q, k, v, scale=None, causal=False):
    """Raw FP16 HND D64/D128 Flash v3; unsupported requests return None."""
    if q.ndim != 4 or q.shape[-1] not in (64, 128):
        return None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return get_extension().attention(q, k, v, float(scale), causal, False)


def hip_sage_attention(q, k, v, scale=None, causal=False):
    """Raw FP16 HND D64/D128 INT8-QK Sage v3; unsupported requests return None."""
    if q.ndim != 4 or q.shape[-1] not in (64, 128):
        return None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return get_extension().attention(q, k, v, float(scale), causal, True)


def hip_flash_attention_strided(
    q, k, v, scale=None, causal=False, prefix_k=None, prefix_v=None, bshd_output=False,
):
    """Zero-copy strided [B,H,S,D] view D64/D128 Flash v3 (+ optional split prefix_k/prefix_v)."""
    if q.ndim != 4 or q.shape[-1] not in (64, 128):
        return None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return get_extension().attention_strided(
        q, k, v, prefix_k, prefix_v, float(scale), bool(causal), False, bool(bshd_output))


def hip_sage_attention_strided(
    q, k, v, scale=None, causal=False, prefix_k=None, prefix_v=None, bshd_output=False,
):
    """Zero-copy strided [B,H,S,D] view D64/D128 INT8-QK Sage v3 (+ optional split prefix_k/prefix_v)."""
    if q.ndim != 4 or q.shape[-1] not in (64, 128):
        return None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return get_extension().attention_strided(
        q, k, v, prefix_k, prefix_v, float(scale), bool(causal), True, bool(bshd_output))


def hip_idol_flash_attention(q, k, v, scale=None):
    """Idol-specific noncausal FP16 HND D64 Flash; unsupported requests return None."""
    if q.ndim != 4 or q.shape[-1] != 64:
        return None
    scale = 64 ** -0.5 if scale is None else scale
    return get_extension().idol_attention(q, k, v, float(scale), False)


def hip_idol_sage_attention(q, k, v, scale=None):
    """Idol-specific noncausal FP16 HND D64 Sage; unsupported requests return None."""
    if q.ndim != 4 or q.shape[-1] != 64:
        return None
    scale = 64 ** -0.5 if scale is None else scale
    return get_extension().idol_attention(q, k, v, float(scale), True)


def hip_idol_flash_attention_strided(q, k, v, scale=None, bshd_output=True):
    """Idol-specific noncausal strided [B,H,N,64] D64 Flash (0-copy Q & BSHD O view)."""
    if q.ndim != 4 or q.shape[-1] != 64:
        return None
    scale = 64 ** -0.5 if scale is None else scale
    return get_extension().idol_attention_strided(q, k, v, float(scale), False, bool(bshd_output))


def hip_idol_sage_attention_strided(q, k, v, scale=None, bshd_output=True):
    """Idol-specific noncausal strided [B,H,N,64] D64 Sage (0-copy Q/K quant & BSHD O view)."""
    if q.ndim != 4 or q.shape[-1] != 64:
        return None
    scale = 64 ** -0.5 if scale is None else scale
    return get_extension().idol_attention_strided(q, k, v, float(scale), True, bool(bshd_output))


def cpp_scratch_snapshot():
    """Rows are (device, stream, splitk_numel, q_i8_numel, k_i8_numel, k_f16_numel, v_f16_numel, aux_f32_numel, total_bytes)."""
    return get_extension().scratch_snapshot()


def release_cpp_scratch():
    get_extension().release_scratch()

def gemm_v4_candidate_id(a_i8, w_i8, out_dtype=torch.float32, separate_fma=False, residual=None):
    """Conservative opt-in map selected by 24-block P2-vs-v4 ABBA.

    Only the two unanimous winners are selected; unsupported requests and all
    remaining shapes retain P2. The native entry still validates every tensor.
    """
    if (a_i8.ndim != 2 or w_i8.ndim != 2 or out_dtype != torch.float32
            or separate_fma or residual is not None):
        return 0
    shape = (a_i8.shape[0], w_i8.shape[0], a_i8.shape[1])
    if shape == (2400, 4096, 4096):
        return 9
    if shape == (4964, 24576, 4096):
        return 10
    return 0


def hip_int8_gemm_v4(
    a_i8, w_i8, a_scale, w_scale, bias=None, residual=None, residual_scale=None,
    out_dtype=torch.float32, separate_fma=False, candidate_id=None,
):
    """Explicit exact v4 dispatch; an explicit candidate 0 retains all P2 choices."""
    if candidate_id is None:
        candidate_id = gemm_v4_candidate_id(a_i8, w_i8, out_dtype, separate_fma, residual)
    return get_extension().int8_gemm_v4(a_i8, w_i8, a_scale, w_scale, bias,
        residual, residual_scale, _dtype_code(out_dtype), separate_fma, int(candidate_id))


def hip_sage2_attention_strided(
    q, k, v, scale=None, causal=False, prefix_k=None, prefix_v=None,
    bshd_output=False, center_k=True,
):
    """Opt-in UINT8-probability/INT8-value PV; an approximate D64/D128 path."""
    if q.ndim != 4 or q.shape[-1] not in (64, 128):
        return None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return get_extension().attention_sage2_v4(
        q, k, v, prefix_k, prefix_v, float(scale), bool(causal), bool(center_k), bool(bshd_output))


def hip_idol_sage2_attention_strided(q, k, v, scale=None, bshd_output=True):
    """Opt-in Idol D64 Sage2 path with its existing uncentered K convention."""
    if q.ndim != 4 or q.shape[-1] != 64:
        return None
    return hip_sage2_attention_strided(q, k, v, scale=scale, bshd_output=bshd_output, center_k=False)
