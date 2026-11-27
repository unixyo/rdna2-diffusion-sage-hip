"""Reproducible Diffusion Operator Microbenchmark (Qwen & MOSS shapes + Head-Chunked Attention) -> JSON."""
import json, sys
from pathlib import Path
import torch
import triton

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
QWEN_LAB = Path.home() / "DevSpace/qwen-image-21-rdna2-lab01"
sys.path.insert(0, str(QWEN_LAB / "runtime/ComfyUI"))
sys.path.insert(0, str(QWEN_LAB / "custom_nodes/RDNA2-Qwen21-INT8"))

sys.path.insert(0, str(HIP_DIR))
import rdna2_hip_ops as hops
from int8_fused_kernel import _int8_matmul_dequant_per_row_kernel, triton_quantize_rowwise as px_quant
import comfy_kitchen.backends.eager.quantization as ck_q
from comfy.ldm.modules.attention import attention_split


def px_mm_per_row(a, w, sa, sb, out_dtype=torch.float32):
    M, K = a.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=a.device, dtype=out_dtype)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _int8_matmul_dequant_per_row_kernel[grid](
        a_ptr=a, b_ptr=w, c_ptr=out,
        a_scale_ptr=sa, b_scale_ptr=sb, bias_ptr=a,
        M=M, N=N, K=K,
        stride_am=a.stride(0), stride_ak=a.stride(1),
        stride_bk=w.stride(1), stride_bn=w.stride(0),
        stride_cm=out.stride(0), stride_cn=out.stride(1),
        HAS_BIAS=False,
    )
    return out


def bench_ms(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]


def main():
    gemm_rows = []
    for name, M, N, K in [
        ("Qwen_proj_2400", 2400, 4096, 4096),
        ("Qwen_up_4964",   4964, 24576, 4096),
        ("Qwen_down_4964", 4964, 4096, 12288),
        ("MOSS_up_1061",   1061, 16384, 3072),
        ("MOSS_down_1061", 1061, 3072, 8192),
    ]:
        torch.manual_seed(0)
        a = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
        w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
        sa = torch.rand(M, device="cuda", dtype=torch.float32) * 0.05
        sb = torch.rand(N, device="cuda", dtype=torch.float32) * 0.05
        y_px = px_mm_per_row(a, w, sa, sb, out_dtype=torch.float32)
        y_hip = hops.hip_int8_gemm_dequant(a, w, sa, sb, out_dtype=torch.float32, separate_fma=False)
        assert y_hip is not None
        t_px = bench_ms(lambda: px_mm_per_row(a, w, sa, sb, out_dtype=torch.float32))
        t_hip = bench_ms(lambda: hops.hip_int8_gemm_dequant(a, w, sa, sb, out_dtype=torch.float32, separate_fma=False))
        tops = (2.0 * M * N * K) / (t_hip * 1e-3) / 1e12
        row = {
            "name": name, "M": M, "N": N, "K": K,
            "triton_ms": round(t_px, 4), "hip_ms": round(t_hip, 4),
            "speedup": round(t_px / t_hip, 3), "hip_tops": round(tops, 2),
            "max_abs": (y_hip - y_px).abs().max().item(),
            "bitwise_eq": bool(torch.equal(y_hip, y_px)),
        }
        gemm_rows.append(row)
        print("GEMM", json.dumps(row), flush=True)

    convrot_rows = []
    for name, M, W, act_str, act_m in [
        ("RotQ_4964x4096",    4964, 4096, None, 0),
        ("SwiGLU_4964x12288", 4964, 24576, "swiglu", 1),
    ]:
        torch.manual_seed(1)
        x = torch.randn(M, W, device="cuda", dtype=torch.float32)
        def base_fn():
            xx = ck_q._apply_input_act(x, act_str, None, 0.0)
            h = ck_q._build_hadamard(256, device=xx.device, dtype=xx.dtype)
            xx = ck_q._rotate_activation(xx, h, 256)
            return px_quant(xx)
        t_base = bench_ms(base_fn)
        t_hip = bench_ms(lambda: hops.hip_convrot256_quant(x, act_mode=act_m, do_convrot=True))
        yb, sb = base_fn()
        yh, sh = hops.hip_convrot256_quant(x, act_mode=act_m, do_convrot=True)
        row = {
            "name": name, "M": M, "W": W, "act": act_str or "none",
            "base_ms": round(t_base, 4), "hip_ms": round(t_hip, 4),
            "speedup": round(t_base / t_hip, 3),
            "scale_max_abs": (sh.reshape(-1) - sb.reshape(-1)).abs().max().item(),
            "i8_exact_match_pct": round((yh == yb).float().mean().item() * 100.0, 3),
        }
        convrot_rows.append(row)
        print("CONVROT", json.dumps(row), flush=True)

    attn_rows = []
    for name, S, H, D in [
        ("Qwen_960x640",       2400 + 256, 32, 128),
        ("Qwen_1152x768_2ref", 3456 * 2 + 256, 32, 128),
    ]:
        torch.manual_seed(2)
        q = torch.randn(1, S, H * D, device="cuda", dtype=torch.float32) * 0.2
        k = torch.randn(1, S, H * D, device="cuda", dtype=torch.float32) * 0.2
        v = torch.randn(1, S, H * D, device="cuda", dtype=torch.float32) * 0.2
        scale = D ** -0.5
        y_sp = attention_split(q, k, v, H)
        y_ic = hops.ic_head_chunked_attention(q, k, v, H, scale, target_mib=105.0)
        t_sp = bench_ms(lambda: attention_split(q, k, v, H), warmup=2, iters=6)
        t_ic = bench_ms(lambda: hops.ic_head_chunked_attention(q, k, v, H, scale, target_mib=105.0), warmup=2, iters=6)
        row = {
            "name": name, "S": S, "H": H, "D": D,
            "attention_split_ms": round(t_sp, 3),
            "head_chunked_ms": round(t_ic, 3),
            "speedup": round(t_sp / t_ic, 3),
            "max_abs": (y_ic - y_sp).abs().max().item(),
            "full_score_mib": round(H * S * S * 4 / 1048576.0, 1),
        }
        attn_rows.append(row)
        print("ATTN", json.dumps(row), flush=True)

    out = {
        "library": hops.library_metadata(),
        "gemm": gemm_rows,
        "convrot_quant": convrot_rows,
        "head_chunked_attention": attn_rows,
    }
    p = REPO_DIR / "results/diffusion_ops.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print("SAVED", p)


if __name__ == "__main__":
    main()
