# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The v2 protocol's transport: its symmetric sync region, its epochs, its spin budget.

The v2 kernels synchronise through a small symmetric MNNVL region of their own, beside the
one-sided workspace (whose buffers and layouts they share with the stock kernels):

* two epoch words per rank, ``E_d`` (written by the dispatch, read by the combine) and ``E_c``
  (written by the combine, read by the dispatch); a kernel reads only the word the other kernel
  writes, so every CTA of a launch sees the same epoch, and the kernels advance them -- the
  round counter lives on the device, so a CUDA-graph replay (which runs no host code) advances
  it like an eager round;
* the combine's readiness flags, one 128-B line per source;
* the LL dispatch headers ``[source][slot]`` and the LL rows ``[source][slot][8 KB]``.

One region per shared workspace (every MoE layer of the model shares one), allocated at load,
collectively, zeroed and fenced by a barrier before any round. ``epoch_resync`` is the abandon
path: a v2 dispatch whose combine never ran (``reset_state``) leaves ``E_d`` one ahead of
``E_c``; a one-thread kernel sets both to their maximum, so the next dispatch's epoch has not
been used by any LL word or flag. Every rank must take it together, as with any aborted round.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import torch

#: The key of the region's state in the shared workspace state (``NVLinkOneSided._workspace_state``).
SYNC_KEY = "d8_a2a_v2_sync"

#: The shipped protocol settings (measured defaults; module constants, no env):
#: LL dispatch rows, the pull combine with 4 CTAs per token, v2 rounds up to 256 tokens per rank (DFlash verify
#: steps: 32 requests x 8 rows).
DISPATCH_LL = True
COMBINE_SPLIT = 4
MAX_TOKENS = 256


def sync_bytes(v2: Any, ep_size: int) -> int:
    """The region the LL dispatch + pull combine use at ``ep_size`` ranks: the LL layout without the
    push combine's rows (17.3 MB at 8 ranks)."""
    report = v2.sizes(ep_size)
    return report[3] - ep_size * report[4] * report[7]


def attach(comm: Any, v2: Any) -> Dict[str, Any]:
    """The sync region of ``comm``'s shared workspace, allocated on first use (collective over the
    workspace's group: every rank must attach the same communicators in the same order).

    Also resolves, once, the workspace offsets the kernels read (``topk_target_ranks`` /
    ``topk_send_indices``) and an empty int32 tensor for the dispatch's absent EPLB statistics.
    """
    from tensorrt_llm._mnnvl_utils import MnnvlMemory
    from tensorrt_llm.bindings import internal as _tllm_internal

    state = comm._workspace_state.get(SYNC_KEY)
    need = sync_bytes(v2, comm.ep_size)
    if state is None or state["bytes"] < need:
        mem = MnnvlMemory(comm.mapping, need)
        sync = mem.as_torch_strided_tensor(torch.uint8)
        sync[comm.ep_rank].zero_()
        torch.cuda.synchronize()
        MnnvlMemory.get_comm(comm.mapping).barrier()  # every peer's region is zero before any round
        thop = _tllm_internal.thop
        meta = comm.moe_a2a_metainfo
        state = {
            "mem": mem,
            "sync": sync,
            "bytes": need,
            "topk_offsets": (
                int(meta[int(thop.MOE_A2A_TOPK_TARGET_RANKS_OFFSET_INDEX)]),
                int(meta[int(thop.MOE_A2A_TOPK_SEND_INDICES_OFFSET_INDEX)]),
            ),
        }
        comm._workspace_state[SYNC_KEY] = state
    return state


def epoch_resync(sync: torch.Tensor, ep_rank: int) -> None:
    """Abandon a v2 dispatch without its combine: ``E_c = E_d = max(E_c, E_d)`` on this rank, on the
    current stream (one thread)."""
    from ...ops.comm._a2a import library

    v2 = library.a2a_v2()
    rc = v2.lib.dep8_a2a_v2_epoch_resync(
        sync.data_ptr() + ep_rank * sync.stride(0), torch.cuda.current_stream().cuda_stream
    )
    if rc != 0:
        raise RuntimeError(f"[musespark_open] dep8 a2a_decode: epoch resync failed (rc={rc})")


def timeout_cycles() -> int:
    """The kernels' spin budget in ``clock64`` cycles: the engine's own A2A budget
    (``TRTLLM_MOE_A2A_TIMEOUT_SEC``, ``TRTLLM_MOE_A2A_WARMUP_TIMEOUT_SEC``; 300 / 1,800 s) at a nominal
    2 GHz, like the stock kernels' ``moeA2AGetTimeoutCycles``. The warm-up state is not visible here,
    so the larger budget is used. A safety setting, not a composition switch."""

    def seconds(name: str, default: int) -> int:
        try:
            return max(int(os.environ.get(name, str(default)) or default), 1)
        except ValueError:
            return default

    return (
        max(
            seconds("TRTLLM_MOE_A2A_TIMEOUT_SEC", 300),
            seconds("TRTLLM_MOE_A2A_WARMUP_TIMEOUT_SEC", 1800),
        )
        * 2_000_000_000
    )
