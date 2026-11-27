"""Unit tests verifying all P0/P1 audit guards for Diffusion INT8 GEMM / ConvRot256 & Idol D=64 Attention."""
from upstream_readonly import ensure_upstream_readonly
if __name__ == "__main__":
    ensure_upstream_readonly()
from pathlib import Path
import sys
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_DIR / "src"
BENCH_DIR = REPO_DIR / "bench"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(BENCH_DIR))

import rdna2_hip_ops as hops
import bench_idol_50step_ab as bidol50


def test_diffusion_guards():
    M, N, K = 128, 128, 64
    a = torch.randint(-64, 64, (M, K), device="cuda", dtype=torch.int8)
    w = torch.randint(-64, 64, (N, K), device="cuda", dtype=torch.int8)
    sa = torch.rand(M, device="cuda", dtype=torch.float32) * 0.05
    sb = torch.rand(N, device="cuda", dtype=torch.float32) * 0.05
    res = torch.randn(M, N, device="cuda", dtype=torch.float32)

    assert hops.hip_int8_gemm_dequant(a, w, sa, sb, residual=res, residual_scale=torch.tensor([1.0], device="cuda")) is None
    assert hops.hip_int8_gemm_dequant(a, w, sa, sb, residual=res, residual_scale=None) is None

    rs = torch.rand(N, device="cuda", dtype=torch.float32)
    out = hops.hip_int8_gemm_dequant(a, w, sa, sb, residual=res, residual_scale=rs, separate_fma=True)
    assert out is not None
    ref = res + ((a.float() @ w.float().T) * (sa[:, None] * sb[None, :])) * rs[None, :]
    assert (out - ref).abs().max().item() < 1e-4, "residual mismatch"

    assert hops.hip_int8_gemm_dequant(a, w, torch.tensor([0.1], device="cuda"), sb) is None
    assert hops.hip_int8_gemm_dequant(a.float(), w, sa, sb) is None
    assert hops.hip_int8_gemm_dequant(a, w, sa, sb, out_dtype=torch.float16, separate_fma=True) is None
    assert hops.hip_int8_gemm_dequant(a, w, sa, sb, out_dtype=torch.bfloat16, separate_fma=True) is None

    a2 = torch.randint(-32, 32, (64, 8192), device="cuda", dtype=torch.int8)
    w2 = torch.randint(-32, 32, (130, 8192), device="cuda", dtype=torch.int8)
    sa2 = torch.rand(64, device="cuda", dtype=torch.float32) * 0.01
    sb2 = torch.rand(130, device="cuda", dtype=torch.float32) * 0.01
    out2 = hops.hip_int8_gemm_dequant(a2, w2, sa2, sb2, separate_fma=True)
    ref2 = (a2.float() @ w2.float().T) * (sa2[:, None] * sb2[None, :])
    assert out2 is not None and (out2 - ref2).abs().max().item() < 1e-3

    x_nan = torch.randn(4, 256, device="cuda", dtype=torch.float32)
    x_nan[2, 17] = float("nan")
    yq, sq = hops.hip_convrot256_quant(x_nan, act_mode=0, do_convrot=False)
    assert torch.isnan(sq[2, 0]).item(), f"FAIL: NaN was hidden! sq={sq}"
    assert torch.isfinite(sq[0, 0]).item() and torch.isfinite(sq[1, 0]).item()

    x_rne = torch.zeros(1, 256, device="cuda", dtype=torch.float32)
    x_rne[0, 0] = 127.0
    x_rne[0, 1] = 2.5
    x_rne[0, 2] = 3.5
    x_rne[0, 3] = -2.5
    yq2, sq2 = hops.hip_convrot256_quant(x_rne, act_mode=0, do_convrot=False)
    assert sq2[0, 0].item() == 1.0
    assert yq2[0, 1].item() == 2 and yq2[0, 2].item() == 4 and yq2[0, 3].item() == -2, f"RNE failed: {yq2[0,:4].tolist()}"
    print("PASS: diffusion guards + Split-K unaligned-N + RNE + NaN propagation")


def test_idol_d64_guards():
    sdpa_f = bidol50.make_sdpa("hip_flash_v2")
    sdpa_s = bidol50.make_sdpa("hip_sage_v2")
    q_ok = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)
    k_ok = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)
    v_ok = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)
    ref = torch.nn.functional.scaled_dot_product_attention(q_ok.float(), k_ok.float(), v_ok.float())
    of = sdpa_f(q_ok, k_ok, v_ok)
    os_ = sdpa_s(q_ok, k_ok, v_ok)
    nrmse_f = float(((of.float() - ref).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-12)).item())
    nrmse_s = float(((os_.float() - ref).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-12)).item())
    assert nrmse_f < 0.002, f"hip_flash_v2 NRMSE too high: {nrmse_f}"
    assert nrmse_s < 0.02, f"hip_sage_v2 NRMSE too high: {nrmse_s}"

    q_bad = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.float16)
    try:
        sdpa_f(q_bad, q_bad, q_bad)
        raise AssertionError("Idol D=128 should have failed on D=64-only kernel!")
    except ValueError:
        pass
    print(f"PASS: Idol D=64 flash (nrmse={nrmse_f:.6f}), sage (nrmse={nrmse_s:.6f}), D!=64 guard")


if __name__ == "__main__":
    test_diffusion_guards()
    test_idol_d64_guards()
    import test_attention_v3
    test_attention_v3.main()
    import test_idol_attention_v3
    test_idol_attention_v3.main()
    import test_attention_scale_limits
    test_attention_scale_limits.main()
    import test_situ_prologue_v3
    test_situ_prologue_v3.main()
    print("ALL DIFFUSION & SAGE GUARD TESTS PASSED!")
