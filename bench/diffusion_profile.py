"""Diagnostic nested CUDA-event attribution for actual Qwen/MOSS samplers.

Use --profile in the E2E harness. These event-instrumented wall times are never
used as speed claims. Existing fused norm/RoPE stays one category; unknown work
is shown explicitly rather than guessed.
"""
from collections import defaultdict
from contextlib import contextmanager
import functools
import math
import time
from idol_profile import DenoiserProfiler


class DiffusionProfiler(DenoiserProfiler):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.installed = []
        self.skipped = []
        self.gemm_shapes = defaultdict(int)
        self.metadata_errors = defaultdict(int)

    def record_metadata(self, category, args, kwargs):
        # Qwen calls flattened [B,S,H*D]; MOSS calls SDPA [B,H,S,D].
        # Metadata must never reinterpret either as Idol's [B,S,H,D].
        try:
            if category == "attention":
                q = args[0] if args else kwargs.get("q", kwargs.get("query"))
                k = args[1] if len(args) > 1 else kwargs.get("k", kwargs.get("key"))
                if self.model == "qwen" and q.ndim == 3:
                    heads = args[3] if len(args) > 3 else kwargs["heads"]
                    b, sq, width = q.shape
                    pk = kwargs.get("_prefix_k")
                    pref_s = pk.shape[1] if pk is not None else 0
                    sk, d = k.shape[1] + pref_s, width // heads
                elif q.ndim == 4:
                    b, heads, sq, d = q.shape
                    sk = k.shape[2]
                else:
                    self.metadata_errors["unsupported_attention_rank"] += 1
                    return
                self.attention_shapes[(b, heads, sq, sk, d, str(q.dtype))] += 1
            elif category in ("direct_int8_gemm", "int8_linear_overhead", "float_linear"):
                x = args[0] if args else kwargs.get("x", kwargs.get("input", kwargs.get("a")))
                w = args[1] if len(args) > 1 else kwargs.get("weight", kwargs.get("b"))
                if x is None or w is None or x.ndim < 2 or w.ndim != 2:
                    self.metadata_errors["unsupported_linear_signature"] += 1
                    return
                m, n, k = math.prod(x.shape[:-1]), w.shape[0], w.shape[1]
                self.gemm_shapes[(category, m, n, k, x.shape[-1], str(x.dtype), str(w.dtype))] += 1
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            self.metadata_errors[category + "_metadata_unavailable"] += 1

    def maybe_wrap(self, owner, name, category):
        if hasattr(owner, name):
            self.wrap(owner, name, category)
            self.installed.append(str(getattr(owner, "__name__", type(owner).__name__)) + "." + name)
        else:
            self.skipped.append(name)

    def install(self):
        import torch
        import comfy.ops
        import comfy.quant_ops
        import comfy.rmsnorm
        import comfy_kitchen.backends.eager.quantization as quant
        import rdna2_hip_ops as hops
        self.maybe_wrap(hops, "hip_int8_gemm_dequant", "direct_int8_gemm")
        self.maybe_wrap(hops, "hip_convrot256_quant", "activation_rotation_quant")
        self.maybe_wrap(quant, "_apply_input_act", "activation_rotation_quant")
        self.maybe_wrap(quant, "_rotate_activation", "activation_rotation_quant")
        self.maybe_wrap(quant, "quantize_int8_rowwise", "activation_rotation_quant")
        self.maybe_wrap(torch.nn.functional, "linear", "float_linear")
        self.maybe_wrap(torch.nn.functional, "layer_norm", "norm")
        self.maybe_wrap(comfy.rmsnorm, "rms_norm", "norm")
        for name in ("rms_rope", "rms_rope1", "rms_rope_split_half", "rms_rope_split_half1"):
            self.maybe_wrap(comfy.quant_ops.ck, name, "fused_norm_rope")
        for name in ("adaln", "rms_adaln"):
            self.maybe_wrap(comfy.quant_ops.ck, name, "norm_modulation")
        if self.model == "qwen":
            import comfy.ldm.qwen_image21.model as qm
            from comfy_kitchen.registry import registry
            self.maybe_wrap(qm, "optimized_attention", "attention")
            self.maybe_wrap(qm, "apply_rope1", "rope")
            self.maybe_wrap(qm, "_modulated_norm", "norm_modulation")
            self.maybe_wrap(qm, "_gated_residual", "residual")
            self.maybe_wrap(quant, "int8_linear", "int8_linear_overhead")
            try:
                import comfy_kitchen.backends.eager.w4a8_int8 as w4
                self.maybe_wrap(w4, "int8_linear", "int8_linear_overhead")
            except ImportError:
                pass
            original = registry.get_implementation
            wrappers = {}
            @functools.wraps(original)
            def get_impl(name, *args, **kwargs):
                fn = original(name, *args, **kwargs)
                if name != "int8_linear":
                    return fn
                key = id(fn)
                if key not in wrappers:
                    @functools.wraps(fn)
                    def measured(*a, **kw):
                        if self.active:
                            self.record_metadata("int8_linear_overhead", a, kw)
                        with self.region("int8_linear_overhead"):
                            return fn(*a, **kw)
                    wrappers[key] = measured
                return wrappers[key]
            registry.get_implementation = get_impl
            self.restore.append((registry, "get_implementation", original))
        elif self.model == "moss":
            from comfy_kitchen.backends import eager
            self.maybe_wrap(eager, "int8_linear", "int8_linear_overhead")
            self.maybe_wrap(comfy.ops, "scaled_dot_product_attention", "attention")
            self.maybe_wrap(comfy.ops, "rms_norm", "norm")
        else:
            raise ValueError(self.model)
        return self

    @contextmanager
    def measure(self):
        self.host_started = time.perf_counter()
        self.active = 1
        try:
            with self.region("denoiser_unclassified"):
                yield
        finally:
            self.active = 0
            self.host_finished = time.perf_counter()

    def finish(self):
        result = super().finish()
        result.pop("denoiser_forward_calls", None)
        result.update(
            model=self.model,
            scope="one complete KSampler invocation including all diffusion steps",
            installed_callables=self.installed,
            missing_optional_callables=self.skipped,
            gemm_shapes=[
                {"category": cat, "M": m, "N": n, "K": k, "input_width_before_activation": iw,
                 "input_dtype": adt, "weight_dtype": bdt, "calls": calls}
                for (cat, m, n, k, iw, adt, bdt), calls in sorted(self.gemm_shapes.items())],
            metadata_errors=dict(self.metadata_errors),
            shape_count_note="Observed callable entries. Nested categories are not additive; Direct HIP attempts must be read with harness hit/fallback counters.",
            limitations=(
                "Diagnostic CUDA events and Python wrappers add overhead. Event intervals follow "
                "the current stream; asynchronous transfers may overlap. Fused norm/RoPE cannot "
                "be split exactly. int8_linear_overhead excludes recorded Direct HIP GEMM and "
                "recorded prologues; in base mode it includes the original Triton GEMM. "
                "Unclassified work includes unwrapped ops, layout, loading and host dispatch gaps."
            ),
        )
        return result
