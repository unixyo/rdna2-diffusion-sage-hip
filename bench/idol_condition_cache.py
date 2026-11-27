"""Opt-in exact memoization of Idol's timestep-independent condition branch.

The original denoiser forward and its API remain in place. Only its two
condition projections, two condition RoPE modules and two condition-refiner
blocks are memoized while the same immutable condition is reused. Conditional
and zero-condition entries share a bounded two-entry LRU. No upstream edits.

Use within one no-grad sample_flow lifecycle. Versioned tensors are required:
inference tensors without mutation counters fail closed to the original path.
Direct .data mutation bypassing PyTorch version counters is outside the immutable
input/model contract. Outputs are retained until reset/exit and checked for
ordinary in-place changes before reuse.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
import functools
import threading
import types
import torch


def tensor_signature(t):
    if not isinstance(t, torch.Tensor) or t.is_inference():
        return None
    return (id(t), t.data_ptr(), t._version, tuple(t.shape), tuple(t.stride()),
            t.storage_offset(), str(t.device), str(t.dtype), bool(t.requires_grad))


class ConditionContextCache:
    def __init__(self, backend_token=None, capacity=2):
        if capacity != 2:
            raise ValueError("The official CFG condition cache has exactly two entries")
        self.capacity = capacity
        self.backend_token = backend_token or (lambda: None)
        self.entries = OrderedDict()
        self.counts = Counter()
        self.module_hits = Counter()
        self.module_misses = Counter()
        self.timings = []
        self.active = None
        self.lock = threading.RLock()
        self.peak_entries = 0
        self.peak_cached_bytes = 0

    def reset(self, clear_stats=False):
        self.entries.clear()
        self.active = None
        if clear_stats:
            self.counts.clear()
            self.module_hits.clear()
            self.module_misses.clear()
            self.timings.clear()
            self.peak_entries = self.peak_cached_bytes = 0

    def _key(self, model, cond, modules):
        if torch.is_grad_enabled():
            return None, "grad_enabled"
        if model.training or any(m.training for m in model.modules()):
            return None, "training"
        if torch.is_inference_mode_enabled():
            return None, "inference_mode_without_version_contract"
        try:
            a, b = cond["feature1"], cond["feature2"]
        except (KeyError, TypeError):
            return None, "condition_fields"
        if (a.device.type != "cuda" or a.device != b.device or a.ndim != 3 or b.ndim != 3
                or a.shape[:2] != b.shape[:2] or a.shape[-1] != model.cond_embedder.in_features
                or b.shape[-1] != model.cond_embedder2.in_features
                or a.requires_grad or b.requires_grad):
            return None, "condition_shape_dtype_device"
        inputs = (tensor_signature(a), tensor_signature(b))
        if None in inputs:
            return None, "unversioned_input"
        params = []
        for name, module in modules:
            for pname, t in list(module.named_parameters()) + list(module.named_buffers()):
                signature = tensor_signature(t)
                if signature is None or t.requires_grad:
                    return None, "mutable_or_unversioned_model"
                params.append((name, pname, signature))
        stream = int(torch.cuda.current_stream(a.device).cuda_stream)
        math_mode = (torch.is_autocast_enabled("cuda"), str(torch.get_autocast_dtype("cuda")),
                     torch.get_float32_matmul_precision(),
                     bool(torch.backends.cuda.matmul.allow_tf32),
                     bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                     bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
        return (id(model), str(model.dtype), inputs, tuple(params), stream,
                math_mode, self.backend_token()), None

    @staticmethod
    def _finite(tensors):
        return all(bool(torch.isfinite(t).all().item()) for t in tensors)

    def _current_bytes(self):
        return sum(t.numel() * t.element_size() for e in self.entries.values()
                   for t, _ in e["outputs"].values())

    @contextmanager
    def install(self, model):
        if len(model.context_refiner) != len(model.context_repo_layers):
            raise ValueError("Context refiner/RoPE lengths do not match")
        if any(m.modulation for m in model.context_refiner):
            raise ValueError("Condition cache requires timestep-independent unmodulated blocks")
        modules = [("cond_projection_1", model.cond_embedder),
                   ("cond_projection_2", model.cond_embedder2)]
        for i, (rope, block) in enumerate(zip(model.context_repo_layers, model.context_refiner)):
            modules += [(f"context_rope_{i}", rope), (f"context_refiner_{i}", block)]
        originals = []
        root_original = model.forward
        root_had_local = "forward" in model.__dict__
        root_local = model.__dict__.get("forward")

        for name, module in modules:
            original = module.forward
            had_local = "forward" in module.__dict__
            local = module.__dict__.get("forward")
            originals.append((module, had_local, local))
            def make_wrapper(name, original):
                @functools.wraps(original)
                def cached(*args, **kwargs):
                    entry = self.active
                    if entry is None:
                        return original(*args, **kwargs)
                    if name in entry["outputs"]:
                        self.module_hits[name] += 1
                        return entry["outputs"][name][0]
                    self.module_misses[name] += 1
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    value = original(*args, **kwargs)
                    end.record()
                    self.timings.append((name, start, end))
                    entry["outputs"][name] = (value, tensor_signature(value))
                    return value
                return cached
            module.forward = make_wrapper(name, original)

        @functools.wraps(root_original)
        def forward(_model, x, t, cond):
            with self.lock:
                key, reason = self._key(_model, cond, modules)
                if reason:
                    self.counts["bypass_" + reason] += 1
                    return root_original(x, t, cond)
                entry = self.entries.get(key)
                if entry is not None:
                    if any(tensor_signature(value) != signature
                           for value, signature in entry["outputs"].values()):
                        self.entries.pop(key)
                        self.counts["output_mutation_invalidations"] += 1
                        entry = None
                hit = entry is not None
                if hit:
                    self.counts["hits"] += 1
                    self.entries.move_to_end(key)
                else:
                    if not self._finite((cond["feature1"], cond["feature2"])):
                        self.counts["bypass_nonfinite_input"] += 1
                        return root_original(x, t, cond)
                    self.counts["misses"] += 1
                    entry = {"inputs": (cond["feature1"], cond["feature2"]), "outputs": {}}
                self.active = entry
                try:
                    result = root_original(x, t, cond)
                finally:
                    self.active = None
                if not hit:
                    values = [value for value, signature in entry["outputs"].values()]
                    valid = (len(values) == len(modules) and
                             all(signature is not None for value, signature in entry["outputs"].values()) and
                             self._finite(values))
                    if valid:
                        self.entries[key] = entry
                        while len(self.entries) > self.capacity:
                            self.entries.popitem(last=False)
                            self.counts["evictions"] += 1
                        self.peak_entries = max(self.peak_entries, len(self.entries))
                        self.peak_cached_bytes = max(self.peak_cached_bytes, self._current_bytes())
                    else:
                        self.counts["bypass_nonfinite_or_unversioned_output"] += 1
                return result
        model.forward = types.MethodType(forward, model)
        try:
            yield self
        finally:
            if root_had_local:
                model.forward = root_local
            else:
                del model.forward
            for module, had_local, local in reversed(originals):
                if had_local:
                    module.forward = local
                else:
                    del module.forward
            self.reset()

    def report(self):
        # Caller synchronizes after sample_flow. No extra timed-region sync here.
        times = Counter()
        for name, start, end in self.timings:
            times[name] += start.elapsed_time(end)
        return {
            "kind": "exact immutable condition subgraph memoization",
            "counts": dict(self.counts), "module_hits": dict(self.module_hits),
            "module_misses": dict(self.module_misses),
            "cold_build_gpu_ms_by_module": dict(times),
            "cold_build_gpu_ms_total": sum(times.values()),
            "peak_entries": self.peak_entries,
            "peak_cached_mib": self.peak_cached_bytes / 1048576,
            "capacity": self.capacity, "cleared_at_lifecycle_exit": not self.entries,
            "note": "Cold-build cost is measured; its extrapolation is not an E2E speedup. Input/model in-place changes must use versioned PyTorch operations.",
        }
