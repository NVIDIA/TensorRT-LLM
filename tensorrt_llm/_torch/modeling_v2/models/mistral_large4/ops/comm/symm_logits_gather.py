# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vocabulary gather of the lm_head's column shards, widened to fp32 and soft-capped: every
rank stores its bf16 shard into every rank's symmetric buffer over NVLink, executes a device
barrier over the buffer's signal pads, then widens and soft-caps its own buffer locally.

It replaces the NCCL all-gather, shard reorder, fp32 upcast, and three soft-cap ops of decode
logits (target and draft alike). Output is bit-identical to the reference torch chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _widen_softcap_kernel
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
    ensure_process_group,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport_topology import (
    check_lamport_topology,
)

from ...kernels.comm import _symm_logits_gather_kernel

#: Vocabulary columns per CTA of the scatter and of the soft-capped read.
_BLOCK_V = 4096


@dataclass(frozen=True)
class LogitsGatherWorkspace:
    """One ``[slots, world, rows, shard]`` bf16 symmetric buffer per rank, block ``p`` of a slot
    holding rank ``p``'s shard, and the peers' slot bases.

    Slot 0 serves the target's logits and slot 1 the draft's. A slot is rewritten one step
    later, past the step's all-reduces, which every rank reaches only after its read of the
    slot: those collectives order a rank's next write behind every peer's last read.
    """

    rank: int
    world: int
    rows: int
    shard: int
    buffer: torch.Tensor
    handle: object
    #: ``[slots, world]`` int64: the device address of every rank's slot, mapped into this rank.
    peer_slots: torch.Tensor


def build_workspace(
    rows: int, shard: int, rank: int, world: int, slots: int = 2
) -> LogitsGatherWorkspace:
    """Bring up the process group if needed, allocate and rendezvous the symmetric buffer.

    Collective over the TP ranks; call on every rank with identical arguments outside CUDA-graph
    capture.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    ensure_process_group(rank, world)
    dev = torch.device("cuda", torch.cuda.current_device())
    probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
    check_lamport_topology(probe, world)
    del probe
    buffer = symm_mem.empty((slots, world, rows, shard), dtype=torch.bfloat16, device=dev)
    group = dist.group.WORLD
    handle = symm_mem.rendezvous(buffer, group=getattr(group, "group_name", group))
    peers = [handle.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)]
    peer_slots = torch.tensor(
        [[peers[peer][slot].data_ptr() for peer in range(world)] for slot in range(slots)],
        dtype=torch.int64,
        device=dev,
    )
    return LogitsGatherWorkspace(rank, world, rows, shard, buffer, handle, peer_slots)


# MV2-EXCEPTION(op): scatter_shard_kernel, symmetric-memory barrier, and softcap_gather_kernel
# form a tightly coupled collective gather + softcap fusion over a single shared symmetric buffer
# slot; splitting them into separate ops would expose an unsynchronized intermediate peer buffer.
class SymmLogitsGatherSoftcap(OpWrapper):
    """``cap * tanh(allgather(local, dim=-1).float() / cap)`` over the workspace's ranks.

    ``local`` is this rank's ``[rows, shard]`` bf16 lm_head output, ``rows <= workspace.rows``;
    returns ``[rows, world * shard]`` fp32. Every rank calls it with the same rows and slot.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    note = """
    Collective. A call with more rows than the workspace holds must take the NCCL path on every
    rank; the caller decides from the step's row count, which every rank shares.
    """
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 C1 target logits (4 rows)",
            spec=dict(world=4, rows=4, shard=204800 // 4, cap=30.0),
        ),
        Cell(
            why="tp4 C1 draft logits (3 rows)",
            spec=dict(world=4, rows=3, shard=204800 // 4, cap=30.0),
        ),
        Cell(
            why="tp4 C16 target logits (64 rows)",
            spec=dict(world=4, rows=64, shard=204800 // 4, cap=30.0),
        ),
        Cell(
            why="tp8 C1 target logits (4 rows, two-node MNNVL)",
            spec=dict(world=8, rows=4, shard=204800 // 8, cap=30.0),
        ),
        Cell(
            why="tp16 C1 target logits (4 rows, multi-node MNNVL)",
            spec=dict(world=16, rows=4, shard=204800 // 16, cap=30.0),
        ),
        Cell(
            why="tp16 C1 draft logits (3 rows, multi-node MNNVL)",
            spec=dict(world=16, rows=3, shard=204800 // 16, cap=30.0),
        ),
    )

    def __call__(
        self, local: torch.Tensor, workspace: LogitsGatherWorkspace, slot: int, cap: float
    ) -> torch.Tensor:
        rows, shard = local.shape
        chunks = triton.cdiv(shard, _BLOCK_V)
        _symm_logits_gather_kernel.scatter_shard_kernel[(rows, chunks)](
            local,
            local.stride(0),
            workspace.peer_slots[slot],
            workspace.rank,
            workspace.rows,
            shard,
            WORLD=workspace.world,
            BLOCK_V=_BLOCK_V,
            num_warps=4,
        )
        workspace.handle.barrier(channel=0)
        out = local.new_empty((rows, workspace.world * shard), dtype=torch.float32)
        inv_cap = float(np.float32(1.0) / np.float32(cap))
        _widen_softcap_kernel.softcap_gather_kernel[(rows, workspace.world, chunks)](
            workspace.buffer[slot],
            workspace.rows,
            shard,
            out,
            out.stride(0),
            inv_cap,
            float(cap),
            BLOCK_V=_BLOCK_V,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    def reference(
        self, local: torch.Tensor, workspace: LogitsGatherWorkspace, slot: int, cap: float
    ) -> torch.Tensor:
        import torch.distributed as dist

        shards = [torch.empty_like(local) for _ in range(workspace.world)]
        dist.all_gather(shards, local.contiguous())
        return torch.tanh(torch.cat(shards, dim=-1).float() / cap) * cap

    def is_valid(
        self, local: torch.Tensor, workspace: LogitsGatherWorkspace, slot: int, cap: float
    ) -> None:
        if local.dtype != torch.bfloat16 or local.dim() != 2 or local.stride(-1) != 1:
            raise ValueError(
                f"symm_logits_gather_softcap: local must be 2-D bf16 with unit last stride, "
                f"got {local.dtype} {tuple(local.shape)} strides {tuple(local.stride())}"
            )
        rows, shard = local.shape
        if rows > workspace.rows:
            raise ValueError(
                f"symm_logits_gather_softcap: {rows} rows exceed workspace capacity {workspace.rows}"
            )
        if shard != workspace.shard:
            raise ValueError(
                f"symm_logits_gather_softcap: shard width {shard} != workspace shard {workspace.shard}"
            )
        num_slots = int(workspace.peer_slots.shape[0])
        if not (0 <= slot < num_slots):
            raise ValueError(
                f"symm_logits_gather_softcap: slot {slot} out of range [0, {num_slots})"
            )
        if not (math.isfinite(cap) and cap != 0.0):
            raise ValueError(
                f"symm_logits_gather_softcap: cap must be finite and non-zero, got {cap!r}"
            )


symm_logits_gather_softcap = SymmLogitsGatherSoftcap()
