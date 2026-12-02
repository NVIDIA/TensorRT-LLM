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

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.accept_workspace import (
    create_accept_workspace,
)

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
    return create_accept_workspace(mapping, device, slot_rows, AcceptWorkspace)
