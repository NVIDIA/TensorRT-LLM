# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-owned symmetric storage for native routed expert exchanges."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn
from typing_extensions import Self

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.mapping import Mapping

from ...comm_timeout import CommTimeout
from ..comm.ergo_pair_exchange import COUNTERS

if TYPE_CHECKING:
    from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

    from ...core import LayerWeights
    from ..comm.ergo_collective_join import ExpertShard


class _Workspace:
    """The executor finds this resource as the plan module's comm attribute."""

    def __init__(self, handle: McastGPUBuffer, group_comm: Any, local: torch.Tensor) -> None:
        self.handle = handle
        self._group_comm = group_comm
        self.local = local
        self._reset()

    def _reset(self) -> None:
        # A restore worker can run outside the mode that created the workspace.
        with torch.inference_mode():
            self.local.zero_()
        torch.cuda.current_stream(self.local.device).synchronize()

    def checkpoint_resource_key(self) -> int:
        return id(self.handle)

    def checkpoint_prepare(self) -> None:
        self.handle.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # Fabric restore preserves virtual addresses but loses the protocol words.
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
    fallback_rows = 4096
    _alignment = 128
    _timeout_name = "ErgoContextExperts"
    _mapping_floor = 0
    # Slots per rank after its own experts: copies of experts that other ranks own. Routes name
    # slots, and the launch reads every slot's weights.
    replicas = 0

    @classmethod
    def _valid_layout(cls, layout: list[int]) -> bool:
        if len(layout) != 5:
            return False
        size, data, scales, ids, weights = layout
        rows = cls.max_num_tokens_per_rank
        return (
            data > 0
            and data % 128 == 0
            and scales - data == rows * 8192
            and ids - scales == rows * 256
            and weights - ids == rows * 8 * 8
            and weights + rows * 8 * 4 <= size
        )

    @classmethod
    def _workspace_bytes(cls, size: int) -> int:
        return size

    @classmethod
    def eligible(
        cls,
        mapping: Mapping,
        device: torch.device,
        layers: list[LayerWeights],
        eps: float,
        layout: list[int],
    ) -> bool:
        """Check the rank, expert matrices and free memory before the collective allocation."""
        ranks = cls.ep_size
        if (
            not cls._valid_layout(layout)
            or (mapping.world_size, mapping.tp_size, mapping.moe_ep_size, mapping.moe_tp_size)
            != (ranks, ranks, ranks, 1)
            or mapping.gpus_per_node != 4
            or mapping.moe_ep_rank != mapping.tp_rank
            or mapping.rank != mapping.tp_rank
            or device.type != "cuda"
            or device.index != torch.cuda.current_device()
            or not 0 < eps < float("inf")
        ):
            return False
        local = 256 // ranks + cls.replicas
        shapes = (
            (local, 4096, 4096),
            (local, 4096, 256),
            (local, 8192, 2048),
            (local, 8192, 128),
            (local, 8192),
        )
        for layer in layers:
            if layer.router is None:
                continue
            experts = layer.slots if cls.replicas else layer.owner
            if experts is None:
                return False
            for i, (tensor, shape) in enumerate(zip(experts, shapes, strict=True)):
                if (
                    tensor.device != device
                    or tensor.shape != shape
                    or tensor.dtype != (torch.float32 if i == 4 else torch.uint8)
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 128
                ):
                    return False
        # Keep one full BF16 fallback tile in addition to the multicast allocation.
        scratch = cls.fallback_rows * ranks * 8 * 8192 * 2
        return (
            torch.cuda.mem_get_info(device)[0]
            >= max(cls._workspace_bytes(layout[0]), cls._mapping_floor) + scratch
        )

    @classmethod
    def prepare(
        cls,
        mapping: Mapping,
        probe: Callable[[], tuple[list[int], Callable] | None],
    ) -> Self | None:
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
            raise RuntimeError("A peer failed to probe the native expert exchange")
        if not vote or any(layout != vote for layout in layouts):
            return None
        assert candidate is not None
        layout, launch = candidate
        # The native allocation converges errors at each fabric handle exchange. Publish the
        # plan only after every device has also cleared its counters on the setup stream.
        ready = False
        try:
            size = cls._workspace_bytes(layout[0])
            handle = _make_mnnvl_mcast_buffer(comm, size, mapping, True)
            plan = cls(handle, comm, mapping.tp_rank, layout, launch)
            ready = True
        finally:
            complete = all(comm.allgather(ready))
        if not complete:
            raise RuntimeError("A peer failed to initialize the native expert exchange")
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
        if not self._valid_layout(layout):
            raise RuntimeError("Invalid native expert input offsets")
        size, x, sf, ids, weights = layout
        size = self._workspace_bytes(size)
        rows = self.max_num_tokens_per_rank
        self.ep_rank = rank
        self.launch = launch
        self.peer_buffers = [
            handle.get_uc_buffer(i, (size,), torch.uint8, 0) for i in range(self.ep_size)
        ]
        addresses = sorted(b.data_ptr() for b in self.peer_buffers)
        if any(p % self._alignment for p in addresses) or any(
            b - a < size for a, b in zip(addresses, addresses[1:])
        ):
            raise RuntimeError("Native expert workspace needs disjoint aligned peer mappings")
        local = self.peer_buffers[rank]
        self.group_comm = group_comm
        self.comm = _Workspace(handle, group_comm, local)
        self.data = local[x:sf].view(torch.float8_e4m3fn).view(rows, 8192)
        self.scales = local[sf:ids].view(rows * 256)
        self.ids = local[ids:weights].view(torch.int64).view(rows, 8)
        self.weights = local[weights : weights + rows * 8 * 4].view(torch.float32).view(rows, 8)
        self.timeout = CommTimeout(self._timeout_name, 60)
        self.timeout.register()

    def inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the local token and scale destinations for the residual op."""
        if not self.comm.handle.is_mapped():
            raise RuntimeError("Native expert workspace is detached")
        return self.data[:rows], self.scales[: rows * 256]

    @classmethod
    def rounds(cls, counts: list[int]) -> list[list[int]]:
        """Every rank's rows in each launch: near-equal contiguous parts over the fewest launches
        that hold the busiest rank. A rank with no rows left in a launch sends one dummy row."""
        n = -(-max(counts) // cls.max_num_tokens_per_rank)
        return [[max(1, c // n + (k < c % n)) for c in counts] for k in range(n)]

    def spans(self, rows: int, rounds: list[list[int]]) -> list[tuple[slice, int]]:
        """This rank's input rows in each launch of `rounds`, and how many of its outputs to keep:
        all, or none for a dummy row, which resends the previous row."""
        spans, start = [], 0
        for k, counts in enumerate(rounds):
            own = rows // len(rounds) + (k < rows % len(rounds))
            assert counts[self.ep_rank] == max(1, own)
            first = start if own else start - 1
            spans.append((slice(first, first + max(1, own)), own))
            start += own
        return spans


class PairBuffers(NamedTuple):
    """Both ranks' rows of the paired shared expert's inputs and partial outputs, this rank's
    exchange counters, and the partner's views of the same three regions."""

    rows: torch.Tensor
    partials: torch.Tensor
    counters: torch.Tensor
    peer_rows: torch.Tensor
    peer_partials: torch.Tensor
    peer_counters: torch.Tensor


class DecodeExperts(ContextExperts):
    """Share the DEP16 expert workspace and the paired shared expert's rows. DEP32 subclasses it."""

    ep_size = 16
    max_num_tokens_per_rank = 256
    # Uniform verification of 6 to 16 requests. Smaller steps skip the quantizing attention join.
    verify_rows = tuple(range(6 * 9, 16 * 9 + 1, 9))
    fallback_rows = verify_rows[-1]
    _alignment = 256
    _timeout_name = "ErgoDecodeExperts"
    # Reserve the rounded fabric mapping and the device pointer tables.
    _mapping_floor = 514 << 20
    # Both ranks' BF16 rows, once for the inputs and once for the partial outputs.
    _pair_bytes = 2 * fallback_rows * 8192 * 2

    @classmethod
    def _workspace_bytes(cls, size: int) -> int:
        start = (size + cls._alignment - 1) // cls._alignment * cls._alignment
        return start + 2 * cls._pair_bytes + cls._alignment

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        size = self.peer_buffers[0].numel()
        base = size - 2 * self._pair_bytes - self._alignment

        def views(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            arena = self.peer_buffers[rank]
            rows = arena[base : base + self._pair_bytes].view(torch.bfloat16).view(-1, 8192)
            end = base + 2 * self._pair_bytes
            partials = arena[base + self._pair_bytes : end].view(torch.bfloat16).view(-1, 8192)
            return rows, partials, arena[end : end + 8 * COUNTERS].view(torch.int64)

        partner = self.ep_rank ^ 1
        self.pair = PairBuffers(*views(self.ep_rank), *views(partner))

    def inputs(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if rows not in self.verify_rows:
            raise ValueError(f"Unsupported DEP{self.ep_size} verification row count")
        return super().inputs(rows)

    def experts(self, layer: LayerWeights) -> ExpertShard | None:
        """The expert weights of `layer` that the launch reads: every slot with replica slots."""
        return layer.slots if self.replicas else layer.owner

    def owns_inputs(
        self, data: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> bool:
        """The kernel reads these four operands from the local workspace."""
        if data.ndim != 2:
            return False
        rows = data.shape[0]
        return rows in self.verify_rows and all(
            value.data_ptr() == slot.data_ptr()
            and value.shape == slot.shape
            and value.dtype == slot.dtype
            and value.device == slot.device
            and value.is_contiguous()
            for value, slot in zip(
                (data, scales, ids, weights),
                (*self.inputs(rows), self.ids[:rows], self.weights[:rows]),
                strict=True,
            )
        )
