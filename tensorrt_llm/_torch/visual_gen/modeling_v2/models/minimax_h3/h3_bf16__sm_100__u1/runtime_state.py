# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-owned runtime state for the SM100 BF16 single-GPU (u1) MiniMax-H3 target."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch


class U1RuntimeState:
    """Mutable GPU caches and scratch workspaces owned by one ``MiniMaxH3Bf16Sm100U1Pipeline``."""

    def __init__(self) -> None:
        self.dit_attn_caches: dict[tuple[int, int], Any] = {}
        self.t2va_unique_ts_dev_cache: dict[
            tuple[tuple[tuple[float, ...], ...], str, int | None],
            tuple[torch.Tensor, tuple[torch.Tensor, ...]],
        ] = {}
        self.adaln_plan_cache: dict[tuple[Any, ...], list[Any]] = {}
        self.gpu_lut_cache: dict[
            tuple[int, tuple[int, ...], tuple[int, ...], str],
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.temporal_clips_lut_cache: dict[
            tuple[Any, ...],
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.t2va_gpu_geometry_cache: dict[
            tuple[int, int, int, int, int, str, int | None],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.down_proj_precompiled_devices: set[int] = set()

    def cleanup(self) -> None:
        """Synchronize active CUDA streams and release all pipeline-owned GPU buffers."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            dev_indices = {dev_idx for dev_idx, _ in self.dit_attn_caches}
            dev_indices.update(
                k[0] for k in self.gpu_lut_cache if isinstance(k[0], int) and k[0] >= 0
            )
            dev_indices.update(
                k[0] for k in self.temporal_clips_lut_cache if isinstance(k[0], int) and k[0] >= 0
            )
            for dev_idx in dev_indices:
                torch.cuda.current_stream(dev_idx).synchronize()
        for cache in list(self.dit_attn_caches.values()):
            cache.cleanup()
        self.dit_attn_caches.clear()
        self.t2va_unique_ts_dev_cache.clear()
        self.adaln_plan_cache.clear()
        self.gpu_lut_cache.clear()
        self.temporal_clips_lut_cache.clear()
        self.t2va_gpu_geometry_cache.clear()
        self.down_proj_precompiled_devices.clear()


_ACTIVE_U1_STATE: ContextVar[U1RuntimeState | None] = ContextVar(
    "_h3_active_u1_runtime_state", default=None
)


def get_u1_runtime_state() -> U1RuntimeState | None:
    """Return the active ``U1RuntimeState`` for the current execution context, or None."""
    return _ACTIVE_U1_STATE.get()


@contextmanager
def u1_runtime_state_context(state: U1RuntimeState) -> Iterator[U1RuntimeState]:
    """Scope ``state`` to the current execution context without global mutation."""
    token = _ACTIVE_U1_STATE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_U1_STATE.reset(token)
