"""Opt-in split-attention tracing, with an explicit diagnostic memory cap."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import sys


class SplitAttentionTrace:
    def __init__(self, model_management, run_index, mode, memory_cap_bytes=None):
        if memory_cap_bytes is not None and (
                not isinstance(memory_cap_bytes, int) or memory_cap_bytes <= 0):
            raise ValueError("memory_cap_bytes must be a positive integer or None")
        self.mm = model_management
        self.run_index = run_index
        self.mode = mode
        self.memory_cap_bytes = memory_cap_bytes
        self.records = []
        self.errors = []
        self.original_calls = 0

    def call(self, original_attention, *args, **kwargs):
        previous = self.mm.get_free_memory
        frames = []
        self.original_calls += 1
        call_index = self.original_calls
        outcome = "returned"

        def observed_memory(*memory_args, **memory_kwargs):
            answer = previous(*memory_args, **memory_kwargs)
            effective_answer = answer
            frame = sys._getframe(1)
            if (frame.f_code.co_name == "attention_split"
                    and frame.f_globals.get("__name__") == "comfy.ldm.modules.attention"):
                original_free = answer[0] if isinstance(answer, tuple) else answer
                effective_free = original_free
                if self.memory_cap_bytes is not None:
                    effective_free = min(original_free, self.memory_cap_bytes)
                    effective_answer = ((effective_free,) + answer[1:]
                                        if isinstance(answer, tuple) else effective_free)
                try:
                    local = frame.f_locals
                    q, k = local["q"], local["k"]
                    free = int(effective_free)
                    itemsize = 4 if str(local.get("attn_precision")) == "torch.float32" else q.element_size()
                    score = q.shape[0] * q.shape[1] * k.shape[1] * itemsize
                    needed = score * 3
                    steps = 2 ** math.ceil(math.log(needed / free, 2)) if needed > free else 1
                    slice_size = q.shape[1] // steps if q.shape[1] % steps == 0 else q.shape[1]
                    original_steps = (2 ** math.ceil(math.log(needed / original_free, 2))
                                      if needed > original_free else 1)
                    original_slice = (q.shape[1] // original_steps
                                      if q.shape[1] % original_steps == 0 else q.shape[1])
                    options = local.get("kwargs", {}).get("transformer_options", {})
                    row = {
                        "run_index": self.run_index, "mode": self.mode, "original_call": call_index,
                        "q_head_shape": list(q.shape), "k_head_shape": list(k.shape),
                        "q_dtype": str(q.dtype), "attn_precision": str(local.get("attn_precision")),
                        "masked": local.get("mask") is not None, "block_index": options.get("block_index"),
                        "free_bytes_original": int(original_free),
                        "free_bytes_effective": free, "free_bytes_returned": free,
                        "memory_cap_bytes": self.memory_cap_bytes, "element_size": itemsize,
                        "score_bytes": score, "required_bytes": needed,
                        "original_hypothetical_steps": original_steps,
                        "original_hypothetical_slice_size": original_slice,
                        "initial_steps": steps, "initial_slice_size": slice_size,
                        "source_file": frame.f_code.co_filename,
                    }
                    self.records.append(row)
                    # Release immediately after this attention returns. No tensors
                    # or frames are retained in the persistent trace/result.
                    frames.append((frame, row))
                except Exception as exc:
                    self.errors.append({"call": call_index, "stage": "memory_observation",
                                        "error": type(exc).__name__ + ": " + str(exc)})
            return effective_answer

        self.mm.get_free_memory = observed_memory
        try:
            return original_attention(*args, **kwargs)
        except BaseException as exc:
            outcome = "raised " + type(exc).__name__
            raise
        finally:
            self.mm.get_free_memory = previous
            for frame, row in frames:
                try:
                    local = frame.f_locals
                    row["final_steps"] = int(local.get("steps", row["initial_steps"]))
                    row["final_slice_size"] = int(local.get("slice_size", row["initial_slice_size"]))
                    row["cleared_cache_after_oom"] = bool(local.get("cleared_cache", False))
                    row["steps_increased_after_oom"] = row["final_steps"] != row["initial_steps"]
                    row["outcome"] = outcome
                except Exception as exc:
                    self.errors.append({"call": call_index, "stage": "return_observation",
                                        "error": type(exc).__name__ + ": " + str(exc)})
            frames.clear()
            # A retained frame points back into this call; clear loop temporaries
            # explicitly so traced tensors cannot survive in a reference cycle.
            frame = local = None

    def finish(self):
        grouped = defaultdict(list)
        for row in self.records:
            key = (tuple(row["q_head_shape"]), tuple(row["k_head_shape"]), row["masked"],
                   row["initial_steps"], row.get("final_steps"), row.get("final_slice_size"))
            grouped[key].append(row)
        summaries = [
            {"q_head_shape": q, "k_head_shape": k, "masked": mask, "initial_steps": initial,
             "final_steps": final, "slice_size": size, "calls": len(rows),
             "free_bytes_min": min(r["free_bytes_effective"] for r in rows),
             "free_bytes_max": max(r["free_bytes_effective"] for r in rows),
             "original_free_bytes_min": min(r["free_bytes_original"] for r in rows),
             "original_free_bytes_max": max(r["free_bytes_original"] for r in rows),
             "original_hypothetical_steps": sorted({r["original_hypothetical_steps"] for r in rows})}
            for (q,k,mask,initial,final,size), rows in grouped.items()
        ]
        sources = {}
        for row in self.records:
            path = row["source_file"]
            if path not in sources:
                sources[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        capped = self.memory_cap_bytes is not None
        behavior = (
            "Original get_free_memory is called once; only an original attention_split "
            "call receives min(original free bytes, explicit cap), preserving remaining tuple "
            "members. Scoped wrapper is restored in finally."
            if capped else
            "Original get_free_memory is called once and its answer is returned unchanged; "
            "scoped wrapper restored in finally."
        )
        return {
            "kind": ("diagnostic_split_control_not_speed_claim" if capped
                     else "diagnostic_observation_not_speed_claim"),
            "behavior": behavior, "timing_not_for_speedup": True,
            "diagnostic_split_control": capped, "memory_cap_bytes": self.memory_cap_bytes,
            "memory_cap_mib": self.memory_cap_bytes / 1048576 if capped else None,
            "run_index": self.run_index, "mode": self.mode, "original_attention_calls": self.original_calls,
            "split_attention_calls": len(self.records), "source_sha256": sources,
            "groups": summaries, "records": self.records, "trace_errors": self.errors,
        }
