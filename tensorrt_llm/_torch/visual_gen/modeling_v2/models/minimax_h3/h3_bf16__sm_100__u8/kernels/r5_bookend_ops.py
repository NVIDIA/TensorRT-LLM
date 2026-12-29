# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Round-5 PRE optimization helpers for MiniMax-H3 (policy-gated behind ``H3TargetPolicy.default_r5_pre_opt``).

Active helpers retained for ``H3Bf16Sm100U8Pipeline`` (strictly OFF under ``DEFAULT_TARGET_POLICY``):
- ``H3_R5_PRE_OPT``: expanded untimed startup CUDACachingAllocator + pinned-host + FlashInfer
  workspace pre-warm (``prewarm_r5_pre_pools``), post-warmup pool refresh, opt-in batched pinned
  int64 layout staging (``PinnedLayoutStager``), and short-sequence TokenRefiner SDPA bypass
  (``r5_pre_refiner_fast_sdpa_enabled`` / ``r5_pre_refiner_sdpa_max_seq``).
- ``H3_R5_PRE_TRACE=1`` diagnostic substage timer (``PreSubstageTracer``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger as _TLLM_LOGGER

from ..ops.target_policy import get_target_policy


def r5_pre_opt_enabled() -> bool:
    return bool(get_target_policy().default_r5_pre_opt)


def r5_pre_trace_enabled() -> bool:
    return False


def r5_pre_refiner_fast_sdpa_enabled() -> bool:
    return r5_pre_opt_enabled()


def r5_pre_short_sdpa_enabled() -> bool:
    return r5_pre_opt_enabled()


def r5_pre_refiner_sdpa_max_seq() -> int:
    return 512


def r5_pre_pool_prewarm_enabled() -> bool:
    return r5_pre_opt_enabled()


def r5_pre_pinned_layout_enabled() -> bool:
    return False


def r5_pre_post_warmup_pool_refresh_enabled() -> bool:
    return r5_pre_opt_enabled()


def r5_pre_scratch_reserve_sizes() -> tuple[int, ...]:
    """Expanded simultaneous CUDACachingAllocator segments touched during untimed warmup."""
    kib = 1024
    mib = 1024 * 1024
    return (
        256 * kib,
        256 * kib,
        256 * kib,
        256 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        1 * mib,
        1 * mib,
        1 * mib,
        1 * mib,
        2 * mib,
        4 * mib,
        8 * mib,
        16 * mib,
        20 * mib,
        20 * mib,
        32 * mib,
        64 * mib,
        128 * mib,
    )


def prewarm_r5_pre_pools(device: torch.device) -> dict[str, int]:
    """Pre-warm GPU allocator segments, pinned CPU staging memory, and FlashInfer workspace."""
    stats = {"cuda_bytes": 0, "pinned_bytes": 0, "fi_workspace_warmed": 0}
    if not r5_pre_opt_enabled() or device.type != "cuda" or not torch.cuda.is_available():
        return stats

    holders: list[torch.Tensor] = []
    try:
        with torch.cuda.device(device):
            for nbytes in r5_pre_scratch_reserve_sizes():
                holders.append(torch.empty((nbytes,), dtype=torch.uint8, device=device))
                stats["cuda_bytes"] += nbytes
            del holders
            pin_bytes = 4 * 1024 * 1024
            pin_buf = torch.empty((pin_bytes,), dtype=torch.uint8, pin_memory=prefer_pinned())
            stats["pinned_bytes"] = pin_bytes
            del pin_buf
            try:
                from ...kernels.sdpa_flashinfer_cute import _get_or_alloc_workspace

                _get_or_alloc_workspace(device)
                stats["fi_workspace_warmed"] = 1
            except (ImportError, RuntimeError, OSError):
                stats["fi_workspace_warmed"] = 0
            torch.cuda.synchronize(device)
    except (RuntimeError, OSError) as exc:
        _TLLM_LOGGER.warning("H3_R5_PRE_OPT warmup pool pre-reservation skipped: %s", exc)
    return stats


class PinnedLayoutStager:
    """Packs multiple CPU int64 layout tensors into one pinned buffer for single-DMA H2D copy."""

    def __init__(self) -> None:
        self._pinned_buf: torch.Tensor | None = None
        self._transfer_event: torch.cuda.Event | None = None

    def stage_int64_tensors(
        self,
        tensors: tuple[torch.Tensor, ...],
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        """Copy CPU int64 ``tensors`` onto ``device`` in one contiguous DMA and return views."""
        if not tensors:
            return ()
        shapes = [tuple(t.shape) for t in tensors]
        numels = [int(t.numel()) for t in tensors]
        total = sum(numels)
        if total == 0:
            return tuple(torch.empty(shape, dtype=torch.int64, device=device) for shape in shapes)

        use_pinned = device.type == "cuda" and torch.cuda.is_available()
        if use_pinned and self._transfer_event is not None:
            self._transfer_event.synchronize()
            self._transfer_event = None
        if self._pinned_buf is None or int(self._pinned_buf.numel()) < total:
            cap = max(total, 262_144)
            if use_pinned:
                self._pinned_buf = torch.empty(
                    (cap,), dtype=torch.int64, pin_memory=prefer_pinned()
                )
            else:
                self._pinned_buf = torch.empty((cap,), dtype=torch.int64)

        host_slice = self._pinned_buf[:total]
        off = 0
        for t, n in zip(tensors, numels):
            if n > 0:
                src = (
                    t
                    if (t.dtype == torch.int64 and t.is_contiguous())
                    else t.to(torch.int64).contiguous()
                )
                host_slice[off : off + n].copy_(src.view(-1))
            off += n

        if use_pinned:
            dev_flat = host_slice.to(device=device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(device))
            self._transfer_event = ev
        else:
            dev_flat = host_slice.clone().to(device=device)

        out: list[torch.Tensor] = []
        off = 0
        for shape, n in zip(shapes, numels):
            out.append(dev_flat[off : off + n].view(shape))
            off += n
        return tuple(out)


@dataclass
class PreSubstageTracer:
    """Lightweight per-request PRE substage wall-clock profiler (enabled by ``H3_R5_PRE_TRACE=1``)."""

    enabled: bool = False
    rank: int = 0
    sync_cuda: bool = False
    device: torch.device | None = None
    _t0: float = field(default_factory=time.perf_counter)
    _last: float = field(default_factory=time.perf_counter)
    stages_ms: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        if not self.enabled:
            return
        if self.sync_cuda and self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._t0 = now
        self._last = now
        self.stages_ms.clear()

    def mark(self, name: str) -> None:
        if not self.enabled:
            return
        if self.sync_cuda and self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.stages_ms[name] = (now - self._last) * 1000.0
        self._last = now

    def finish(self, *, seq_len: int | None = None) -> dict[str, float]:
        if not self.enabled:
            return {}
        total_ms = (time.perf_counter() - self._t0) * 1000.0
        self.stages_ms["total_pre"] = total_ms
        parts = " ".join(f"{k}={v:.2f}ms" for k, v in self.stages_ms.items())
        seq_str = f" seq={seq_len}" if seq_len is not None else ""
        _TLLM_LOGGER.info("H3_R5_PRE_TRACE[rank=%d%s]: %s", self.rank, seq_str, parts)
        return dict(self.stages_ms)
