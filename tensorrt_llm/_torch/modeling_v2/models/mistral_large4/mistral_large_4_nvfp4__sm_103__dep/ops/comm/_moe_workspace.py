# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workspaces for the attention-DP expert path's one-shot Lamport collectives and MNNVL alltoall.

Not an entry: holds ``MoeCommWorkspace`` (built at load by ``build_moe_comm_workspace`` for
``lamport_moe_dispatch`` / ``lamport_moe_combine``) and ``MoeAlltoAllWorkspace`` (built at load by
``build_moe_alltoall`` directly over ``MnnvlMemory`` and ``torch.ops.trtllm.moe_a2a_*`` for
``a2a_moe_dispatch`` / ``a2a_moe_combine``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
    ensure_process_group,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport_topology import (
    check_lamport_topology,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm._a2a_workspace import (
    MoeAlltoAllWorkspace as MoeAlltoAllWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm._a2a_workspace import (
    _plan_a2a_workspace_layout as _plan_a2a_workspace_layout,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm._a2a_workspace import (
    build_moe_alltoall as build_moe_alltoall,
)
from tensorrt_llm.mapping import Mapping

from ...kernels.comm import _moe_lamport_kernel as _k

_SLOTS = int(_k.SLOTS.value)
#: Bitwise bf16 -0.0, the in-band "not arrived" word, as an int16 fill value.
_SENTINEL = int(_k.SENTINEL.value)
#: Trailing 64B-aligned words (divisible by 32) per peer slot reserved for multi-round in-band acks.
_ACK_WORDS = 32
#: Total-row ceiling where one-shot Lamport beats MNNVL AlltoAll when tiled Lamport is off.
_A2A_ONE_SHOT_TOTAL_ROWS = 3072
#: Maximum remote peer buffer pointers passed to the Lamport Triton kernels (supports world <= 16).
_MAX_REMOTE_PEERS = 15


@dataclass(frozen=True)
class MoeCommWorkspace:
    """The slots the attention-DP expert path's one-shot and tiled gather/reduce-scatter move rows
    through (``lamport_moe_dispatch``, ``lamport_moe_combine``, ``lamport_moe_combine_sparse``;
    kernels in ``_moe_lamport_kernel``).

    ``buffer`` is this rank's ``[3, world, region]`` bf16 symmetric buffer where
    ``region = max_rows * hidden + 32`` (trailing 64B-aligned ack words), region ``p`` of a slot
    holding what rank ``p`` sent this rank, every word -0.0 until a row lands on it and again once
    its receiver has read it. ``peers`` holds every rank's buffer address, mapped into this rank,
    in rank order. ``state`` is the ``[2]`` int32 device slot counter and its arrival count: every
    launch of either kernel reads and advances it, so the tensors are shared state although the
    dataclass is frozen. One workspace per rank per process.
    """

    hidden: int
    max_rows: int
    rank: int
    world: int
    #: The most programs one launch takes: the device's SMs, so every program is resident.
    programs: int
    buffer: torch.Tensor
    handle: object
    peers: torch.Tensor
    state: torch.Tensor
    region: int = 0
    peer_buffers: tuple[torch.Tensor, ...] = ()

    @property
    def region_words(self) -> int:
        return self.region if self.region > 0 else self.max_rows * self.hidden

    @property
    def ack_off(self) -> int:
        return self.max_rows * self.hidden

    def remote_peers(self, dtype: torch.dtype = torch.int16) -> tuple[torch.Tensor, ...]:
        """Return 15 remote peer buffer views in rotated order ``(rank + 1..world-1) % world``,
        padded with ``self.buffer`` for unused peer slots so Triton sees 16B-aligned pointer args."""
        self_v = self.buffer.view(dtype)
        if not self.peer_buffers:
            return (self_v,) * _MAX_REMOTE_PEERS
        rems = [
            self.peer_buffers[(self.rank + step) % self.world].view(dtype)
            for step in range(1, self.world)
        ]
        while len(rems) < _MAX_REMOTE_PEERS:
            rems.append(self_v)
        return tuple(rems)


def build_moe_comm_workspace(hidden: int, max_rows: int, rank: int, world: int) -> MoeCommWorkspace:
    """Bring up the group, pin and rendezvous the slots, fill them not-ready.

    Collective: every rank of the group calls it with the same ``hidden`` and ``max_rows``,
    outside any graph capture. Allocates ``3 * world * (max_rows * hidden + 32)`` bf16 of symmetric
    memory per rank and compiles nothing (the kernels are Triton, compiled on their first
    launch). Returns once every rank's slots hold the sentinel, so no rank's first row lands on
    unfilled memory.

    A group this call brought up (``ensure_process_group``) is torn down before it returns, and
    the rendezvous address it set is taken back out of the environment: nothing after the
    rendezvous uses the group (the kernels reach the peers through ``peers`` and synchronize
    in-band). A group that was already up is left as it is.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    already_up = dist.is_initialized()
    ensure_process_group(rank, world)
    created = not already_up
    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
        check_lamport_topology(probe, world)
        del probe
        region = max_rows * hidden + _ACK_WORDS
        buffer = symm_mem.empty((_SLOTS, world, region), dtype=torch.bfloat16, device=dev)
        buffer.view(torch.int16).fill_(_SENTINEL)
        group = dist.group.WORLD
        handle = symm_mem.rendezvous(buffer, group=getattr(group, "group_name", group))
        peer_buffers = tuple(
            handle.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)
        )
        peers = torch.tensor(
            [buf.data_ptr() for buf in peer_buffers],
            dtype=torch.int64,
            device=dev,
        )
        state = torch.zeros(2, dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group, device_ids=[dev.index])
    finally:
        if created and dist.is_initialized():
            dist.destroy_process_group()
    return MoeCommWorkspace(
        hidden=hidden,
        max_rows=max_rows,
        rank=rank,
        world=world,
        programs=torch.cuda.get_device_properties(dev).multi_processor_count,
        buffer=buffer,
        handle=handle,
        peers=peers,
        state=state,
        region=region,
        peer_buffers=peer_buffers,
    )


@dataclass(frozen=True)
class MoeCommHandle:
    """Load-time MoE communication bundle for ``moe_dispatch`` and ``moe_combine``.

    Holds the Lamport workspace (single-round up to ``one_shot_max_rows``, or multi-round tiled
    across all step sizes when ``tiled_lamport=True``) alongside the optional large-step fallback:
    MNNVL one-sided AlltoAll (allocated lazily via ``get_a2a`` only if invoked) or NCCL
    ``allgather_list`` / per-tensor ``allgather`` + ``reducescatter`` (``dp_group``, ``dp_pg``).
    """

    lamport: MoeCommWorkspace
    a2a: Optional[MoeAlltoAllWorkspace]
    dp_group: list[int]
    dp_pg: Optional[object]
    hidden: int
    one_shot_max_rows: int
    tiled_lamport: bool = False
    local_experts: int = 0
    _a2a_spec: Optional[tuple[Mapping, int, int, int]] = None
    _a2a_cache: list[Optional[MoeAlltoAllWorkspace]] = field(default_factory=lambda: [None])


def get_a2a(comm: MoeCommHandle) -> Optional[MoeAlltoAllWorkspace]:
    """Return the MNNVL AlltoAll workspace, lazily allocating it on first use if configured."""
    if comm.a2a is not None:
        return comm.a2a
    if comm._a2a_cache[0] is not None:
        return comm._a2a_cache[0]
    if comm._a2a_spec is None:
        return None
    mapping, num_experts, top_k, max_num_tokens = comm._a2a_spec
    ws = build_moe_alltoall(mapping, num_experts, top_k, max_num_tokens, comm.hidden)
    comm._a2a_cache[0] = ws
    return ws


def build_moe_comm_handle(
    mapping: Mapping,
    hidden: int,
    num_experts: int,
    top_k: int,
    max_num_tokens: int,
    one_shot_max_rows: int,
    a2a_world: int | Sequence[int],
    dp_pg: Optional[object],
    lamport_max_rows: Optional[int] = None,
) -> MoeCommHandle:
    """Build the rank's load-time MoE communication workspaces and select the large-step backend."""
    dp_group = list(mapping.tp_group)
    ring_rows = (
        one_shot_max_rows if lamport_max_rows is None else max(one_shot_max_rows, lamport_max_rows)
    )
    lamport = build_moe_comm_workspace(hidden, ring_rows, mapping.tp_rank, len(dp_group))
    a2a_worlds = (a2a_world,) if isinstance(a2a_world, int) else tuple(a2a_world)
    tiled_lamport = len(dp_group) in a2a_worlds
    a2a_spec = (
        (mapping, num_experts, top_k, max_num_tokens)
        if max_num_tokens > one_shot_max_rows and len(dp_group) in a2a_worlds
        else None
    )
    world = len(dp_group)
    local_experts = num_experts // world if (world > 0 and num_experts % world == 0) else 0
    if (
        local_experts > 0
        and top_k == 4
        and hidden % 256 == 0
        and 8 <= world <= 16
        and isinstance(getattr(lamport, "buffer", None), torch.Tensor)
        and lamport.buffer.is_cuda
    ):
        from .lamport_moe_dispatch import precompile_sparse_dispatch

        precompile_sparse_dispatch(
            lamport.buffer.device.index,
            hidden=hidden,
            world=world,
            local_experts=local_experts,
        )
    return MoeCommHandle(
        lamport=lamport,
        a2a=None,
        dp_group=dp_group,
        dp_pg=dp_pg,
        hidden=hidden,
        one_shot_max_rows=one_shot_max_rows,
        tiled_lamport=tiled_lamport,
        local_experts=local_experts,
        _a2a_spec=a2a_spec,
    )


def _has_a2a(comm: MoeCommHandle) -> bool:
    return comm.a2a is not None or comm._a2a_cache[0] is not None or comm._a2a_spec is not None


def use_one_shot(counts: Sequence[int], comm: MoeCommHandle) -> bool:
    """Return True when ``counts`` routes through Lamport rather than A2A or NCCL."""
    widest = max(counts)
    if comm.tiled_lamport:
        if widest <= comm.one_shot_max_rows or not _has_a2a(comm):
            return True
        world = len(comm.dp_group)
        if world == 4:
            return False
        if world == 8:
            # At W=8, MNNVL A2A wins across widest <= 8192 and fill > 33%, while tiled sparse
            # Lamport wins on extreme ragged large steps (1P7D/2P6D at widest > 8192).
            return widest > 8192 and 3 * sum(counts) <= world * widest
        return widest > 8192 and 20 * sum(counts) <= 3 * world * widest
    if widest > comm.one_shot_max_rows:
        return False
    return not _has_a2a(comm) or sum(counts) <= _A2A_ONE_SHOT_TOTAL_ROWS


def moe_combine_payload(counts: Sequence[int], comm: MoeCommHandle) -> Optional[torch.Tensor]:
    """Return the in-workspace combine payload when this step uses MNNVL AlltoAll, else None."""
    if use_one_shot(counts, comm):
        return None
    a2a = get_a2a(comm)
    if a2a is None:
        return None
    return a2a.get_combine_payload_tensor_in_workspace(max(counts), comm.hidden, torch.bfloat16)
