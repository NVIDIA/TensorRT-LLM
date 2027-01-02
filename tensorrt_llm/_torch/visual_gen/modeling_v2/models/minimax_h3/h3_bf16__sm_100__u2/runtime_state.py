# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-owned runtime state for the SM100 BF16 2-GPU (u2) MiniMax-H3 target."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.distributed as dist


class U2RuntimeState:
    """Mutable GPU pools, process-group registries, and caches owned by one u2 pipeline."""

    def __init__(self) -> None:
        self.ulysses_process_groups: dict[str, dist.ProcessGroup] = {}
        self.u2_ce_pools: dict[tuple[str, int], Any] = {}
        self.vae_ce_pools: dict[tuple[str, int], Any] = {}
        self.pixel_norm_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        self.latent_norm_cache: dict[
            tuple[torch.device, tuple[int, ...], tuple[float, ...], tuple[float, ...]],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self.tail_attn_layer_policies: dict[int, dict[str, object]] = {}
        self.dit_attn_mask_cache: Any = None
        self.dit_attn_sfu_mask_cache: Any = None
        self.hybrid_meta_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.dit_attn_tail_prewarmed: set[tuple[int, int]] = set()
        self.dit_attn_sfu_tail_prewarmed: set[tuple[int, int]] = set()

    def cleanup(self, *, preserve_topology: bool = False) -> None:
        """Synchronize streams and barrier SymmMem groups before releasing pooled GPU buffers."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            dev_indices: set[int] = set()
            for _, dev_idx in list(self.u2_ce_pools.keys()):
                dev_indices.add(int(dev_idx))
            for _, dev_idx in list(self.vae_ce_pools.keys()):
                dev_indices.add(int(dev_idx))
            for dev_idx in dev_indices:
                torch.cuda.current_stream(dev_idx).synchronize()
            for pool in list(self.u2_ce_pools.values()):
                ce_stream = getattr(pool, "ce_stream", None)
                if ce_stream is not None:
                    ce_stream.synchronize()
            for pool in list(self.vae_ce_pools.values()):
                ce_stream = getattr(pool, "ce_stream", None)
                if ce_stream is not None:
                    ce_stream.synchronize()

        if dist.is_available() and dist.is_initialized():
            seen_groups: set[int] = set()
            for pool in (*self.u2_ce_pools.values(), *self.vae_ce_pools.values()):
                grp = getattr(pool, "group", None)
                if (
                    grp is not None
                    and getattr(pool, "_handle", None) is not None
                    and id(grp) not in seen_groups
                ):
                    seen_groups.add(id(grp))
                    try:
                        dist.barrier(group=grp)
                    except (RuntimeError, ValueError):
                        pass

        for pool in list(self.u2_ce_pools.values()):
            if hasattr(pool, "cleanup"):
                pool.cleanup()
        for pool in list(self.vae_ce_pools.values()):
            if hasattr(pool, "cleanup"):
                pool.cleanup()

        self.u2_ce_pools.clear()
        self.vae_ce_pools.clear()
        if not preserve_topology:
            self.ulysses_process_groups.clear()
            self.tail_attn_layer_policies.clear()
        self.pixel_norm_cache.clear()
        self.latent_norm_cache.clear()
        self.dit_attn_mask_cache = None
        self.dit_attn_sfu_mask_cache = None
        self.hybrid_meta_cache.clear()
        self.dit_attn_tail_prewarmed.clear()
        self.dit_attn_sfu_tail_prewarmed.clear()


_ACTIVE_U2_STATE: ContextVar[U2RuntimeState | None] = ContextVar(
    "_h3_active_u2_runtime_state", default=None
)


def get_u2_runtime_state() -> U2RuntimeState | None:
    """Return the active ``U2RuntimeState`` for the current execution context, or None."""
    return _ACTIVE_U2_STATE.get()


@contextmanager
def u2_runtime_state_context(state: U2RuntimeState) -> Iterator[U2RuntimeState]:
    """Scope ``state`` to the current execution context without global mutation."""
    token = _ACTIVE_U2_STATE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_U2_STATE.reset(token)
