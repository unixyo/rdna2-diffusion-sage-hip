"""Explicit opt-in FP16 CPU prefix storage for Qwen P2/v4 split attention.

The production PoseBranchCache owns pinning, staging-buffer reuse, offload
streams, wait_stream ordering, pending-transfer synchronization and batch
repetition. This subclass changes only stored/prefetched element dtype.

Use ONLY with attention implementations that already round prefix K/V to FP16
and accept mixed FP16-prefix / FP32-or-BF16-current inputs. It is not an exact
replacement for FP32 SDPA. Construct once per sampler lifecycle and call free()
in its finally block. No module-global patching or persistent upstream changes.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import inspect
from pathlib import Path
import torch
from comfy.ldm.wan.model_animate2 import PoseBranchCache


class CpuHalfPrefixCache(PoseBranchCache):
    """Pinned CPU FP16 cache, retaining upstream stream and batch semantics."""

    def __init__(self, capacity: int = 2):
        if capacity != 2:
            raise ValueError("The bounded Qwen prefix cache supports exactly two slots")
        super().__init__(store_device=torch.device("cpu"), dtype="default")
        self.capacity = capacity
        self.counts = Counter()
        self.max_stored_bytes = 0
        self.max_staging_bytes = 0

    def select(self, k, create=True):
        hit = super().select(k, create=create)
        # Base select can return None for a created slot; expose its existing
        # boolean semantics while bounding retained immutable condition slots.
        if create and not hit:
            while len(self.slots) > self.capacity:
                self._free_slot(self.slots.pop(0))
        self.counts["select_hit" if hit else "select_miss"] += 1
        return bool(hit)

    def put(self, i, t):
        if (t.ndim != 5 or t.shape[1] != 2 or t.shape[-1] != 128
                or t.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or not t.is_cuda):
            raise ValueError("CPU-half prefix cache requires CUDA [B,2,S,H,128] floating K/V")
        source_bytes = t.numel() * t.element_size()
        half = t.to(dtype=torch.float16)
        # The base copies to CPU, pins the resulting allocation, and owns it in
        # slot['pinned']; retaining the host allocation until free also retains
        # the DMA source. Do not replace this with a detached async host copy.
        super().put(i, half)
        self.counts["puts"] += 1
        self.counts["source_bytes_put"] += source_bytes
        self.counts["stored_bytes_put"] += half.numel() * half.element_size()
        self.max_stored_bytes = max(self.max_stored_bytes, self.memory_bytes())

    def prefetch(self, i, device, dtype):
        active = self.slot is not None and i in self.slot["blocks"] and i not in self._pending
        # Passing requested FP32 here would widen the CPU copy into FP32 staging
        # and erase half of the intended traffic/VRAM saving.
        super().prefetch(i, device, torch.float16)
        if active:
            self.counts["prefetches"] += 1
            self.counts["h2d_payload_bytes"] += self.slot["blocks"][i].numel() * 2
            self.max_staging_bytes = max(self.max_staging_bytes, self.staging_bytes())

    def take(self, i, device, dtype, batch_size):
        # Base take waits for the actual offload stream and uses exactly the
        # production repeat_to_batch_size behavior. No new stream/event exists.
        result = super().take(i, device, torch.float16, batch_size)
        if result.dtype != torch.float16:
            raise RuntimeError("CPU-half prefix staging unexpectedly widened")
        self.counts["takes"] += 1
        return result

    def staging_bytes(self):
        return sum(t.numel() * t.element_size() for buffers in self._staging.values() for t in buffers)

    def report(self):
        source = Path(inspect.getsourcefile(PoseBranchCache)).resolve()
        return {
            "kind": "explicit CPU-pinned FP16 prefix cache",
            "capacity": self.capacity,
            "stored_dtype": "torch.float16",
            "staging_dtype": "torch.float16",
            "store_device": str(self.store_device),
            "counts": dict(self.counts),
            "stored_bytes_current": self.memory_bytes(),
            "staging_bytes_current": self.staging_bytes(),
            "peak_stored_bytes": self.max_stored_bytes,
            "peak_staging_bytes": self.max_staging_bytes,
            "retained_slots": len(self.slots),
            "pending_transfers": len(self._pending),
            "base_source": str(source),
            "base_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "stream_lifetime": "upstream PoseBranchCache pin/prefetch/wait/free protocol inherited",
            "exactness_scope": "requires matching FP16-consuming split-prefix attention; E2E 0-ULP gate required",
        }
