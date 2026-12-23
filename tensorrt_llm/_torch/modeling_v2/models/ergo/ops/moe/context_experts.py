# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-owned symmetric storage for the fused eight-rank context expert exchange."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.mapping import Mapping

from ...comm_timeout import CommTimeout

if TYPE_CHECKING:
    from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer


class _Workspace:
    """The executor finds this resource as the plan module's comm attribute."""

    def __init__(self, handle: McastGPUBuffer, group_comm: Any, local: torch.Tensor) -> None:
        self.handle = handle
        self._group_comm = group_comm
        self.local = local
        self._reset()

    def _reset(self) -> None:
        self.local.zero_()
        torch.cuda.current_stream(self.local.device).synchronize()

    def checkpoint_resource_key(self) -> int:
        return id(self.handle)

    def checkpoint_prepare(self) -> None:
        self.handle.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # Fabric restore preserves all eight virtual addresses, but loses the protocol words.
        if not self.handle.checkpoint_restore(self._group_comm.py2f()):
            return
        ready = False
        try:
            self._reset()
            ready = True
        finally:
            self.handle.checkpoint_restore_complete(ready)


class ContextExperts(nn.Module):
    """One allocation per device shared by all routed layers and both step targets."""

    num_sms = 152
    ep_size = 8
    max_num_tokens_per_rank = 8192

    @classmethod
    def prepare(
        cls,
        mapping: Mapping,
        probe: Callable[[], tuple[list[int], Callable] | None],
    ) -> ContextExperts | None:
        """Agree on native support and capacity before entering the collective allocation."""
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
        from tensorrt_llm._torch.distributed.ops import _make_mnnvl_mcast_buffer

        comm = MnnvlMemory.get_comm(mapping)
        vote = None
        try:
            candidate = None
            if (
                not mpi_disabled()
                and comm.Get_size() == cls.ep_size
                and comm.Get_rank() == mapping.tp_rank
                and mapping.local_rank == torch.cuda.current_device()
                and not torch.cuda.is_current_stream_capturing()
            ):
                candidate = probe()
            vote = [] if candidate is None else candidate[0]
        finally:
            layouts = comm.allgather(vote)
        if None in layouts:
            raise RuntimeError("A peer failed to probe the context expert exchange")
        if not vote or any(layout != vote for layout in layouts):
            return None
        assert candidate is not None
        layout, launch = candidate
        # The native allocation converges errors at each fabric handle exchange. Publish the
        # plan only after every device has also cleared its counters on the setup stream.
        ready = False
        try:
            handle = _make_mnnvl_mcast_buffer(comm, layout[0], mapping, True)
            plan = cls(handle, comm, mapping.tp_rank, layout, launch)
            ready = True
        finally:
            complete = all(comm.allgather(ready))
        if not complete:
            raise RuntimeError("A peer failed to initialize the context expert exchange")
        return plan

    def __init__(
        self,
        handle: McastGPUBuffer,
        group_comm: Any,
        rank: int,
        layout: list[int],
        launch: Callable,
    ) -> None:
        super().__init__()
        size, x, sf, ids, weights = layout
        rows = self.max_num_tokens_per_rank
        if not (
            0 < x < sf < ids < weights
            and weights + rows * 8 * 4 <= size
            and all(offset % 128 == 0 for offset in (x, sf, ids, weights))
        ):
            raise RuntimeError("Invalid context expert input offsets")
        self.ep_rank = rank
        self.launch = launch
        self.peer_buffers = [
            handle.get_uc_buffer(i, (size,), torch.uint8, 0) for i in range(self.ep_size)
        ]
        addresses = sorted(b.data_ptr() for b in self.peer_buffers)
        if any(p % 128 for p in addresses) or any(
            b - a < size for a, b in zip(addresses, addresses[1:])
        ):
            raise RuntimeError("Context expert workspace needs disjoint aligned peer mappings")
        local = self.peer_buffers[rank]
        self.comm = _Workspace(handle, group_comm, local)
        self.data = local[x:sf].view(torch.float8_e4m3fn).view(rows, 8192)
        self.scales = local[sf:ids].view(rows * 256)
        self.ids = local[ids:weights].view(torch.int64).view(rows, 8)
        self.weights = local[weights : weights + rows * 8 * 4].view(torch.float32).view(rows, 8)
        self.timeout = CommTimeout("ErgoContextExperts", 60)
        self.timeout.register()

    def inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the local token and scale destinations for the residual op."""
        if not self.comm.handle.is_mapped():
            raise RuntimeError("Context expert workspace is detached")
        return self.data[:rows], self.scales[: rows * 256]
