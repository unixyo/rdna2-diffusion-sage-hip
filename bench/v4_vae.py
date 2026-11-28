"""Opt-in VAE unit-temporal Conv3d lowering for the isolated v4 harness.

The transformation preserves the convolution over real numbers when both actual
input depth and kernel depth are one, with unit temporal stride/dilation and no
temporal padding. Conv2d may select a different library algorithm and therefore
has a separately measured image-quality contract, not a bit-equality claim.
"""
from contextlib import contextmanager


@contextmanager
def unit_temporal_conv2d():
    """Temporarily lower only eligible CUDA F.conv3d calls; yield hit counts.

    Use only around a serialized VAE decode. Unsupported shapes, padding forms,
    devices and dtypes retain the original functional call. Restoration happens
    even if decode raises, and no model weights or upstream files are modified.
    """
    import torch
    import torch.nn.functional as F

    original = F.conv3d
    stats = {"lowered": 0, "fallback": 0}

    def triple(value):
        if isinstance(value, int):
            return (value, value, value)
        if isinstance(value, (tuple, list)) and len(value) == 3:
            return tuple(value)
        return None

    def lowered(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        s, p, d = triple(stride), triple(padding), triple(dilation)
        if (input.ndim == 5 and weight.ndim == 5
                and input.is_cuda and weight.device == input.device
                and input.shape[2] == weight.shape[2] == 1
                and s is not None and p is not None and d is not None
                and s[0] == 1 and p[0] == 0 and d[0] == 1
                and input.dtype == weight.dtype
                and input.dtype in (torch.float16, torch.bfloat16, torch.float32)):
            stats["lowered"] += 1
            return F.conv2d(input.squeeze(2), weight.squeeze(2), bias,
                            s[1:], p[1:], d[1:], groups).unsqueeze(2)
        stats["fallback"] += 1
        return original(input, weight, bias, stride, padding, dilation, groups)

    F.conv3d = lowered
    try:
        yield stats
    finally:
        F.conv3d = original
