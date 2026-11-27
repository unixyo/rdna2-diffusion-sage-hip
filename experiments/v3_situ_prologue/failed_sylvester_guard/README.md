# Failed production SITU reference, retained

The first production-only guard used a normalized Sylvester H2 tensor power. Upstream ConvRot instead uses the regular matrix

```
[ 1  1  1 -1 ]
[ 1  1 -1  1 ]
[ 1 -1  1  1 ]
[-1  1  1  1 ]
```

with four Kronecker factors and normalization 1/16. The existing HIP h4_inplace exactly implements this regular H4. The incorrect reference failed its first rotated input: INT8 agreement 0.00390625, scale relative error 0.01288041845, dequantized NRMSE 1.361313224.

The original test, result JSON, stderr, and SHA manifest are preserved here. No production HIP/C++ change or tolerance relaxation was made. The corrected test uses the actual regular H4 and original 3D matmul grouping. CPU proof compared its H256, SITU stage order, rotated values, row scales, and INT8 output bitwise against upstream eager; the zero-input scale floor is the FP32 representation of 1e-30. See results/v3_situ_reference_cpu_proof.json.

A first CPU proof launch separately failed during PyTorch import because this ROCm build rejects HIP_VISIBLE_DEVICES=-1. cpu_environment.stderr.txt preserves that environment failure. The successful proof used only CPU tensors with an empty CUDA_VISIBLE_DEVICES and performed no GPU kernel execution.
