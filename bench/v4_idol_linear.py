"""Opt-in exactness-gated pairing of Idol RePo gate/content Linear calls.

Only the two FP32 biasless 1024->128 projections of one RePo module are
concatenated along the output-channel axis. The original norm, SiLU, product,
final projection, frequency arithmetic and attention remain unchanged.
A shape is used only after byte checks on its actual normalized model input.
This is a scoped experiment, not an unconditional claim that BLAS algorithms
with N=128 and N=256 always use identical floating-point reduction schedules.
"""
from collections import Counter
from contextlib import contextmanager
import functools
import torch
import torch.nn.functional as F


def tensor_bytes_equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.contiguous().view(torch.uint8),
                            b.contiguous().view(torch.uint8)))


def _weight_signature(t):
    if t.is_inference():
        return None
    return (id(t), t.data_ptr(), t._version, tuple(t.shape), tuple(t.stride()),
            str(t.device), str(t.dtype), bool(t.requires_grad))


def _math_signature():
    return (torch.get_float32_matmul_precision(),
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
            bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))


class RePoPairLinearFusion:
    """Lifecycle-bound pairing; mode is disabled, validate, or enabled.

    validate computes both original projections and the paired projection on
    every actual input. A failed pair returns the original bytes and remains
    disabled. enabled uses only shape/math/stream keys already validated in this
    same context. Model parameters must remain immutable (versioned operations);
    direct .data mutation bypasses PyTorch's version contract and is unsupported.
    """

    def __init__(self, scope="all", capture_representatives=False):
        if scope not in ("all", "main"):
            raise ValueError(scope)
        self.scope = scope
        self.capture_representatives = capture_representatives
        self.mode = "disabled"
        self.counts = Counter()
        self.records = []
        self.representatives = {}
        self.rejections = []
        self.peak_packed_bytes = 0
        self.cleared_at_exit = False

    def _input_key(self, record, x):
        gate, content = record["gate"], record["content"]
        if (torch.is_grad_enabled() or torch.is_autocast_enabled("cuda")
                or gate.training or content.training
                or x.ndim != 3 or x.dtype != torch.float32 or not x.is_cuda
                or not x.is_contiguous() or x.shape[-1] != 1024
                or x.device != gate.weight.device
                or _weight_signature(gate.weight) != record["gate_signature"]
                or _weight_signature(content.weight) != record["content_signature"]):
            return None
        return (tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device),
                int(torch.cuda.current_stream(x.device).cuda_stream), _math_signature())

    def _make_gate(self, record, original_gate, original_content):
        @functools.wraps(original_gate)
        def gate_forward(x):
            # Pair lifetime is exactly gate_map(h) -> content_map(h) in the
            # original RePo forward; no result is reused across model forwards.
            if record["pending"] is not None:
                self.counts["discarded_pending_pair"] += 1
                record["pending"] = None
            key = self._input_key(record, x) if self.mode != "disabled" else None
            if key is None or (self.mode == "enabled" and key not in record["approved"]):
                self.counts["base_gate_calls"] += 1
                return original_gate(x)
            if self.mode not in ("validate", "enabled"):
                raise ValueError("Unknown pair-fusion mode: " + str(self.mode))
            pair = F.linear(x, record["packed"], None)
            gate, content = pair.split(record["width"], dim=-1)
            if self.mode == "validate":
                ref_gate, ref_content = original_gate(x), original_content(x)
                gate_equal = tensor_bytes_equal(gate, ref_gate)
                content_equal = tensor_bytes_equal(content, ref_content)
                self.counts["validation_calls"] += 1
                record["validation_calls"] += 1
                if not (gate_equal and content_equal):
                    record["approved"].discard(key)
                    record["rejected"].add(key)
                    self.counts["pair_byte_failures"] += 1
                    self.rejections.append({
                        "module": record["name"], "input_shape": list(x.shape),
                        "gate_bit_equal": gate_equal, "content_bit_equal": content_equal,
                        "gate_max_abs": float((gate-ref_gate).abs().max()),
                        "content_max_abs": float((content-ref_content).abs().max()),
                    })
                    record["pending"] = (x, ref_content)
                    return ref_gate
                if key not in record["rejected"]:
                    record["approved"].add(key)
                self.counts["pair_byte_passes"] += 1
                if self.capture_representatives:
                    shape = tuple(x.shape)
                    if shape not in self.representatives:
                        self.representatives[shape] = {"record": record, "input": x.detach()}
            else:
                self.counts["fused_gate_calls"] += 1
            record["pending"] = (x, content)
            return gate
        return gate_forward

    def _make_content(self, record, original):
        @functools.wraps(original)
        def content_forward(x):
            pending = record["pending"]
            record["pending"] = None
            if pending is not None and pending[0] is x:
                self.counts["paired_content_returns"] += 1
                return pending[1]
            if pending is not None:
                self.counts["input_identity_mismatch"] += 1
            self.counts["base_content_calls"] += 1
            return original(x)
        return content_forward

    @contextmanager
    def install(self, model):
        if self.records:
            raise RuntimeError("Use one pair-fusion object per model lifecycle")
        from idol.models.layers import RePo3DRotaryEmbedding
        restore = []
        try:
            for name, module in model.named_modules():
                if not isinstance(module, RePo3DRotaryEmbedding):
                    continue
                if self.scope == "main" and not name.startswith("repo_layers."):
                    continue
                gate, content = module.gate_map, module.content_map
                if (type(gate) is not torch.nn.Linear or type(content) is not torch.nn.Linear
                        or gate.bias is not None or content.bias is not None
                        or gate.weight.shape != (128, 1024) or content.weight.shape != (128, 1024)
                        or gate.weight.dtype != torch.float32 or content.weight.dtype != torch.float32
                        or not gate.weight.is_cuda or content.weight.device != gate.weight.device
                        or gate.weight.requires_grad or content.weight.requires_grad
                        or not gate.weight.is_contiguous() or not content.weight.is_contiguous()
                        or _weight_signature(gate.weight) is None or _weight_signature(content.weight) is None
                        or gate._forward_hooks or gate._forward_pre_hooks
                        or content._forward_hooks or content._forward_pre_hooks):
                    raise ValueError("Unsupported or mutable RePo pair: " + name)
                packed = torch.cat((gate.weight, content.weight), dim=0).contiguous()
                record = {"name": name, "gate": gate, "content": content,
                          "gate_signature": _weight_signature(gate.weight),
                          "content_signature": _weight_signature(content.weight),
                          "packed": packed, "width": 128, "pending": None,
                          "approved": set(), "rejected": set(), "validation_calls": 0}
                self.records.append(record)
                original_gate, original_content = gate.forward, content.forward
                for sub in (gate, content):
                    restore.append((sub, "forward" in sub.__dict__, sub.__dict__.get("forward")))
                gate.forward = self._make_gate(record, original_gate, original_content)
                content.forward = self._make_content(record, original_content)
            if not self.records:
                raise ValueError("No eligible RePo Linear pairs")
            self.peak_packed_bytes = sum(r["packed"].numel()*r["packed"].element_size() for r in self.records)
            yield self
        finally:
            for sub, had_local, local in reversed(restore):
                if had_local:
                    sub.forward = local
                else:
                    del sub.forward
            for record in self.records:
                record["pending"] = None
                record["packed"] = None
            self.representatives.clear()
            self.mode = "disabled"
            self.cleared_at_exit = True

    def report(self):
        return {
            "candidate": "FP32 RePo gate/content output-axis Linear pairing",
            "scope": self.scope, "mode": self.mode, "counts": dict(self.counts),
            "expected_modules": len(self.records),
            "validated_modules": sum(bool(r["approved"]) for r in self.records),
            "rejected_modules": sum(bool(r["rejected"]) for r in self.records),
            "all_actual_pairs_passed": bool(self.records) and all(r["approved"] and not r["rejected"] for r in self.records),
            "per_module": [{"name": r["name"], "validation_calls": r["validation_calls"],
                            "approved_shape_keys": len(r["approved"]),
                            "rejected_shape_keys": len(r["rejected"])} for r in self.records],
            "rejections": list(self.rejections), "peak_packed_bytes": self.peak_packed_bytes,
            "packed_bytes_current": sum(r["packed"].numel()*r["packed"].element_size()
                                        for r in self.records if r["packed"] is not None),
            "pending_pairs": sum(r["pending"] is not None for r in self.records),
            "captured_shapes": [list(shape) for shape in self.representatives],
            "cleared_at_exit": self.cleared_at_exit,
            "contract": "Actual model-input byte gate plus full-forward byte gate; final sample_flow verification is separate",
        }
