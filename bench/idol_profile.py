"""CUDA-event category profile for the complete official Idol denoiser.

This is diagnostic instrumentation, never a speed benchmark. Event insertion
and Python hooks perturb wall time; use a separate run without --profile.
Nested regions are subtracted so category totals do not double count.
"""
from collections import defaultdict
from contextlib import contextmanager
import functools
import time
import torch


class DenoiserProfiler:
    def __init__(self):
        self.regions = []
        self.stack = []
        self.active = 0
        self.forward_calls = 0
        self.restore = []
        self.attention_shapes = defaultdict(int)
        self.host_started = None
        self.host_finished = None

    @contextmanager
    def region(self, category):
        if not self.active:
            yield
            return
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        record = {"category": category, "start": start, "end": end, "children": []}
        index = len(self.regions)
        self.regions.append(record)
        if self.stack:
            self.regions[self.stack[-1]]["children"].append(index)
        self.stack.append(index)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.stack.pop()

    def wrap(self, owner, name, category, root=False):
        original = getattr(owner, name)
        @functools.wraps(original)
        def measured(*args, **kwargs):
            if root:
                self.active += 1
                self.forward_calls += 1
                if self.host_started is None:
                    self.host_started = time.perf_counter()
            try:
                if self.active:
                    self.record_metadata(category, args, kwargs)
                with self.region(category):
                    return original(*args, **kwargs)
            finally:
                if root:
                    self.active -= 1
                    self.host_finished = time.perf_counter()
        setattr(owner, name, measured)
        self.restore.append((owner, name, original))

    def record_metadata(self, category, args, kwargs):
        if category != "attention":
            return
        if len(args) == 1:
            b, sq, _, h, d = args[0].shape
            sk = sq
        else:
            b, sq, h, d = args[0].shape
            sk = args[1].shape[1]
        self.attention_shapes[(b, h, sq, sk, d, str(args[0].dtype))] += 1

    def install(self):
        import idol.models.layers as layers
        from idol.models import LatentSeqMMFlowModel
        self.wrap(LatentSeqMMFlowModel, "forward", "denoiser_unclassified", root=True)
        self.wrap(torch.nn.Linear, "forward", "linear")
        self.wrap(layers.FeedForwardNet, "forward", "mlp_activation")
        self.wrap(layers.MLP, "forward", "mlp_activation")
        self.wrap(layers.LayerNorm32, "forward", "norm")
        self.wrap(layers.MultiHeadRMSNorm, "forward", "norm")
        self.wrap(layers, "apply_rotary_emb", "rope")
        self.wrap(layers.RePo3DRotaryEmbedding, "forward", "rope")
        self.wrap(layers, "scaled_dot_product_attention", "attention")
        self.wrap(torch.nn.functional, "layer_norm", "norm")
        return self

    def finish(self):
        torch.cuda.synchronize()
        for owner, name, original in reversed(self.restore):
            setattr(owner, name, original)
        self.restore.clear()
        durations = [r["start"].elapsed_time(r["end"]) for r in self.regions]
        rows = defaultdict(lambda: {"calls": 0, "inclusive_ms": 0.0, "exclusive_ms": 0.0})
        roots_ms = 0.0
        for i, r in enumerate(self.regions):
            exclusive = durations[i] - sum(durations[j] for j in r["children"])
            row = rows[r["category"]]
            row["calls"] += 1
            row["inclusive_ms"] += durations[i]
            row["exclusive_ms"] += exclusive
            if r["category"] == "denoiser_unclassified":
                roots_ms += durations[i]
        for row in rows.values():
            row["exclusive_fraction"] = row["exclusive_ms"] / max(roots_ms, 1e-12)
        attention = rows.get("attention", {}).get("exclusive_ms", 0.0)
        return {
            "method": "nested CUDA events over every complete denoiser forward",
            "timing_not_for_speedup": True,
            "limitations": "Python hooks and CUDA event insertion add overhead; unclassified includes modulation, residuals, tensor layout, dispatch gaps and other ops.",
            "denoiser_forward_calls": self.forward_calls,
            "recorded_regions": len(self.regions),
            "denoiser_gpu_event_ms": roots_ms,
            "attention_exclusive_ms": attention,
            "non_attention_exclusive_ms": roots_ms - attention,
            "attention_fraction": attention / max(roots_ms, 1e-12),
            "categories": dict(rows),
            "attention_shapes": [
                {"batch": b, "heads": h, "Sq": sq, "Sk": sk, "head_dim": d, "dtype": dtype, "calls": calls}
                for (b, h, sq, sk, d, dtype), calls in sorted(self.attention_shapes.items())],
            "instrumented_forward_host_span_s": (self.host_finished - self.host_started) if self.host_started else None,
        }
