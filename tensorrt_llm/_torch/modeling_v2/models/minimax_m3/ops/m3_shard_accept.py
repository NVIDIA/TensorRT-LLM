# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused greedy Eagle3 verification for the MiniMax-M3 target head (vocab-sharded TP head, verify rows <= 48).

Replaces the all-gather of the target logits, the argmax and the strict-acceptance ops of a greedy verify step with
one kernel over this rank's BF16 logits shard (the target lm_head's own local GEMM output):

* Every logit becomes a 64-bit key ``ordered(value) << 32 | ~global_index`` (ties pick the lowest index, as
  ``torch.argmax``), max-reduced per row: warp shuffles, then ``atomicMax``.
* The last CTA to finish pushes the rank's per-row key into every rank's exchange slot through a multicast mapping
  (Lamport: 0 = empty, the key is never 0), polls its own slots for all ranks, takes the global argmax, re-arms the
  slots and runs the strict acceptance. Call n uses slot half n % 2.

The argmax is taken over the BF16 logits without arithmetic, so the tokens are those of the in-tree path's argmax
over the gathered logits. The kernel is compiled into TensorRT-LLM (cpp/tensorrt_llm/kernels/minimaxM3/
shardAccept.cu) and reached through the ``ops/spec`` entry ``m3_shard_accept``.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch

#: Verify rows per call, and exchange rows per call half of the workspace.
SHARD_ROWS = 48  # capacity: fixed: DECODE_MAX_TOKENS verify rows


@dataclass(eq=False)
class AcceptWorkspace:
    """Per-rank exchange slots ([2 halves][SHARD_ROWS rows][world] uint64) behind one multicast mapping, the local
    key accumulators and the (finished CTAs, call) counters."""

    uc: torch.Tensor
    mc_ptr: int
    keys: torch.Tensor
    counters: torch.Tensor
    rank: int
    world_size: int
    handle: Any = None
    comm: Any = None


_NUM_SMS: Optional[int] = None


def create_workspace(mapping, device, slot_rows: int) -> AcceptWorkspace:
    """Exchange slots ([2 halves][slot_rows rows][world] uint64) behind one multicast mapping over the TP group, the
    local key accumulators [slot_rows] and the (finished CTAs, call) counters. Collective over the TP group; call
    outside CUDA-graph capture, in the same order on every rank."""
    words = 2 * slot_rows * max(mapping.tp_size, 1)
    if mapping.tp_size > 1:
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )
        from tensorrt_llm._utils import mpi_disabled

        comm = _get_mnnvl_workspace_comm(mapping)
        if not _mnnvl_workspace_all_succeeded(comm, True):
            if not mpi_disabled():
                comm.Free()
            raise RuntimeError("exchange workspace creation failed on another rank")
        handle = _make_mnnvl_mcast_buffer(
            comm, max(words * 8, 4096), mapping, mapping.is_multi_node()
        )
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int64, 0)
        mc = handle.get_mc_buffer((words,), torch.int64, 0)
        uc.zero_()
        torch.cuda.synchronize()
        if not _mnnvl_workspace_all_succeeded(comm, True):
            raise RuntimeError("exchange workspace creation failed on another rank")
        mc_ptr, rank = mc.data_ptr(), mapping.tp_rank
    else:
        uc = torch.zeros(words, dtype=torch.int64, device=device)
        mc_ptr, rank, handle, comm = uc.data_ptr(), 0, None, None
    return AcceptWorkspace(
        uc=uc,
        mc_ptr=mc_ptr,
        keys=torch.zeros(slot_rows, dtype=torch.int64, device=uc.device),
        counters=torch.zeros(2, dtype=torch.int32, device=uc.device),
        rank=rank,
        world_size=max(mapping.tp_size, 1),
        handle=handle,
        comm=comm,
    )
