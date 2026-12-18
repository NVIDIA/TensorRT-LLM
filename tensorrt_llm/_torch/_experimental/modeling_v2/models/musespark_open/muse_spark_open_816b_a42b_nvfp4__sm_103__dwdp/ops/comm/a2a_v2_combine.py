# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's part of a decode-sized MoE combine over the one-sided NVLink workspace, in one kernel.

The stock fence protocol runs a prepare kernel (whose only job, with the payload already in the
workspace, is ``flag_val += 1``) and then the combine. This one (``a2a_v2.cuh``,
``v2_combine_kernel``) is a single kernel of ``split`` CTAs per local token: CTA 0 writes this
rank's readiness flag (the round's combine epoch) to every peer, every CTA waits for every peer's
flag (the combine stays a full barrier, which the workspace reuse of the next round relies on),
then pulls its slice of the token's at most 8 contributions -- the rows the expert ranks
finalized into their combine regions -- and reduces them with exactly the stock tree
((0+1), (2+3), (4+5), (6+7) -> (01+23), (45+67) -> sum, FP32, one RNE store to BF16), so the
output is bitwise the stock combine's.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def combine_reference(
    per_rank_regions: Sequence[torch.Tensor],
    topk_target: torch.Tensor,
    topk_send: torch.Tensor,
    ep_rank: int,
) -> torch.Tensor:
    """The stock combine's sum for this rank's tokens, from every rank's combine region.

    ``per_rank_regions[r]`` is rank ``r``'s ``[ep, rmax, hidden]`` BF16 region (row ``[s, j]``: what
    ``r`` finalized for slot ``j`` of source ``s``); ``topk_target`` / ``topk_send`` are this rank's
    ``[L, 8]`` routing as the dispatch wrote it (-1: a repeated target, contributes +0). The 8
    contributions are summed in FP32 in the stock tree order and rounded once to BF16.
    """
    tokens, top_k = topk_target.shape
    assert top_k == 8, "the stock tree is the top-8 one"
    hidden = per_rank_regions[0].shape[-1]
    parts = torch.zeros((top_k, tokens, hidden), dtype=torch.float32)
    target, send = topk_target.cpu().long(), topk_send.cpu().long()
    regions = [region.cpu() for region in per_rank_regions]
    for t in range(tokens):
        for k in range(top_k):
            if int(send[t, k]) >= 0:
                parts[k, t] = regions[int(target[t, k])][ep_rank, int(send[t, k])].float()
    p = parts
    s01, s23, s45, s67 = p[0] + p[1], p[2] + p[3], p[4] + p[5], p[6] + p[7]
    return ((s01 + s23) + (s45 + s67)).to(torch.bfloat16)


class A2AV2Combine(OpWrapper):
    """This rank's combine of a round the v2 dispatch sent: ``out[t]`` = the sum of token ``t``'s
    contributions from the expert ranks' combine regions at ``combine_offset``.

    Every rank of the EP group calls it in the same round, after its own finalize wrote its
    combine region; it returns when every peer has signalled readiness and this rank's tokens are
    reduced into ``out`` (``[local_num_tokens, hidden]`` BF16; None when the rank has no tokens).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # The dep8 caller combines the flat MoE chain's BF16 finalize (hidden 4,096, top 8) at every
    # decode batch size 1..32 and at the prefill-graph buckets up to 128 tokens per rank. The cells
    # span those row counts, the hot-rank shape (one contribution per token) and zero-token ranks
    # (which still signal and wait: the barrier is the whole round's).
    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token per rank", spec=dict(tokens=1, routing="uniform")),
        Cell(
            why="decode batch 32 per rank (the served decode graph)",
            spec=dict(tokens=32, routing="uniform"),
        ),
        Cell(
            why="the envelope's edge: 128 tokens per rank", spec=dict(tokens=128, routing="uniform")
        ),
        Cell(
            why="every token's 8 experts on one rank (one contribution per token, 7 dropped k)",
            spec=dict(tokens=32, routing="one_rank"),
        ),
        Cell(
            why="uneven counts with zero-token ranks (L = 0 still signals and waits)",
            spec=dict(tokens="uneven", routing="uniform"),
        ),
    )

    note = """
    Collective, and the second half of the v2 protocol: it reads the epoch ``a2a_v2_dispatch``
    advanced, so the round's dispatch must have been the v2 one on every rank. ``split`` CTAs per
    token (the target ships 4) only change how many bytes each SM has in flight, not the sum. The
    payload must be BF16 and already in the combine region (the caller stages it there otherwise).
    """

    def __call__(
        self,
        workspace: torch.Tensor,
        sync: torch.Tensor,
        combine_offset: int,
        topk_target_offset: int,
        topk_send_offset: int,
        out: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        hidden: int,
        split: int,
        timeout_cycles: int,
    ) -> None:
        """``workspace`` / ``sync`` are the symmetric MNNVL views ``[ep_size, bytes]``;
        ``combine_offset`` is the combine region's offset in every rank's row."""
        from ._a2a import library

        v2 = library.a2a_v2()
        a = v2.CombineArgs()
        a.ws0, a.ws_stride = workspace.data_ptr(), workspace.stride(0)
        a.sy0, a.sy_stride = sync.data_ptr(), sync.stride(0)
        a.comb_off = int(combine_offset)
        a.off_topk_target, a.off_topk_send = int(topk_target_offset), int(topk_send_offset)
        a.out = out.data_ptr() if (out is not None and local_num_tokens > 0) else 0
        a.ep, a.me, a.L = int(ep_size), int(ep_rank), int(local_num_tokens)
        a.rmax, a.hidden = int(runtime_max_tokens_per_rank), int(hidden)
        a.split, a.sig_fence = int(split), 0
        a.timeout = int(timeout_cycles)
        a.stamps = 0
        rc = v2.lib.dep8_a2a_v2_combine(
            v2.ctypes.byref(a), 0, torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(
                f"a2a_v2_combine: launch failed (rc={rc}; < 0: outside the kernel's envelope)"
            )

    def reference(
        self,
        per_rank_regions: Sequence[torch.Tensor],
        topk_target: torch.Tensor,
        topk_send: torch.Tensor,
        ep_rank: int,
    ) -> torch.Tensor:
        """The collectives' exception to mirroring ``__call__``: every rank's combine region in
        rank order plus this rank's routing as the dispatch wrote it (``combine_reference``)."""
        return combine_reference(per_rank_regions, topk_target, topk_send, ep_rank)

    def is_valid(
        self,
        workspace: torch.Tensor,
        sync: torch.Tensor,
        combine_offset: int,
        topk_target_offset: int,
        topk_send_offset: int,
        out: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        hidden: int,
        split: int,
        timeout_cycles: int,
    ) -> None:
        if local_num_tokens > 0:
            assert out is not None and out.dtype == torch.bfloat16 and out.is_contiguous(), (
                "out must be a contiguous BF16 tensor: the kernel stores BF16 rows at t * hidden"
            )
            assert tuple(out.shape) == (local_num_tokens, hidden), (
                f"out is {tuple(out.shape)}, the kernel writes [{local_num_tokens}, {hidden}]"
            )
        end = int(combine_offset) + ep_size * int(runtime_max_tokens_per_rank) * int(hidden) * 2
        assert end <= workspace.shape[1], (
            f"the combine region ends at {end} B, past the {workspace.shape[1]} B workspace row: "
            "peers would pull rows from beyond it"
        )


a2a_v2_combine = A2AV2Combine()
