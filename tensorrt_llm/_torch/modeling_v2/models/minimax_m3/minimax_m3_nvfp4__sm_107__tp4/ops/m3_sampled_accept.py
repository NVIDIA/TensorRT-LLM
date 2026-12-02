# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused sampled verification for the MiniMax-M3 Eagle3 target head (TP-sharded vocabulary, decode rows <= 48).

Replaces, per decode step, the full-vocabulary all-gather of the target logits, the fused sampling kernel and the
strict-acceptance ops for rows sampled with temperature and top-p (the AgentX contract). Rows with top-k or min-p
active must stay on the generic path; the caller decides.

Sampling is top-p rejection sampling, distributed over the TP ranks. With w = exp(logit / T - max) over the FULL
vocabulary and Z = sum(w), a token is in the nucleus iff the mass strictly above its weight is at most top_p * Z
(the fused sampling kernel's kept set, ties included). A candidate is drawn proportionally to w and accepted iff it
is in the nucleus; a rejected candidate lies below the nucleus, so the next candidate is drawn over the tokens heavier
than it. The accepted token is distributed as w restricted to the nucleus. The first candidate lands in the nucleus
with probability >= top_p, so most rows decide on their second exchange.

Per verify row, 8 CTAs (rows <= 32) or 4 CTAs (more rows) on every rank each own a slice of the rank's logits shard,
staged in shared memory once. A candidate is drawn in two stages without per-token noise: each CTA draws a local
candidate by inverse CDF over its slice, and the CTA whose log-mass plus Gumbel noise is largest supplies the
candidate (CTA j wins with probability T_j / sum T, its token with w / T_j). Uniforms come from a counter-based Philox
keyed by the request's seed and offset, the row, the attempt and the CTA. Each round every CTA multicasts one 4-word
record (key, candidate logit, and max and mass in round 0 or the mass above the current candidate later) and reads
the records of all CTAs of the row on all ranks. Every CTA takes the same decision from the same records in the same
order, so all ranks agree without any intra-GPU handshake. Words carry the call's tag: a slot needs no clearing and
two call halves keep a rank one call ahead from overwriting a slot still being read.
"""

import torch

from ...ops.spec.m3_sampled_accept_ws_words import m3_sampled_accept_ws_words as _ws_words_op

# The kernel is compiled into TensorRT-LLM (cpp/tensorrt_llm/kernels/minimaxM3Sm107Tp4/sampledAccept.cu: a row's CTAs
# launch as one thread-block cluster, bounded record polls) and reached through the ops/spec entry m3_sampled_accept.
MAX_ROWS = 48  # capacity: fixed: the kernel's built rows (decode steps)


class SampledAcceptWorkspace:
    """Exchange slots behind one multicast mapping (two call halves), the (finished rows, call) counters, the per-row
    token scratch, an extra-attempt counter and the SA-1R round-0 decided counter. Created collectively, outside
    CUDA-graph capture."""

    def __init__(self, uc, mc_ptr, rank, world, handle=None, comm=None):
        self.uc, self.mc_ptr, self.rank, self.world = uc, mc_ptr, rank, world
        self.handle, self.comm = handle, comm
        dev = uc.device
        self.counters = torch.zeros(2, dtype=torch.int32, device=dev)
        self.tokens = torch.zeros(MAX_ROWS, dtype=torch.int32, device=dev)
        self.extra_attempts = torch.zeros(1, dtype=torch.int32, device=dev)
        self.decided = torch.zeros(1, dtype=torch.int32, device=dev)

    @classmethod
    def create(cls, mapping, device, one_round_k: int) -> "SampledAcceptWorkspace":
        # SA-1R's records carry the round-0 list words: the size depends on the variant (``one_round_k``).
        words = int(_ws_words_op(max(mapping.tp_size, 1), one_round_k))
        if mapping.tp_size == 1:
            uc = torch.zeros(words, dtype=torch.int64, device=device)
            return cls(uc, uc.data_ptr(), 0, 1)
        from tensorrt_llm._torch.distributed.ops import (
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )
        from tensorrt_llm._utils import mpi_comm

        session = mpi_comm()
        session_group = session.Get_group()
        group = session_group.Incl(mapping.tp_group)
        session_group.Free()
        comm = session.Create_group(group)
        group.Free()
        ok = not torch.cuda.is_current_stream_capturing()
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            comm.Free()
            raise RuntimeError(
                "SampledAcceptWorkspace.create must run outside CUDA-graph capture on every rank"
            )
        handle = _make_mnnvl_mcast_buffer(comm, words * 8, mapping, mapping.is_multi_node())
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int64, 0)
        mc = handle.get_mc_buffer((words,), torch.int64, 0)
        uc.zero_()
        torch.cuda.synchronize()
        if not _mnnvl_workspace_all_succeeded(comm, True):
            raise RuntimeError("SampledAcceptWorkspace.create failed on another rank")
        return cls(uc, mc.data_ptr(), mapping.tp_rank, mapping.tp_size, handle, comm)
