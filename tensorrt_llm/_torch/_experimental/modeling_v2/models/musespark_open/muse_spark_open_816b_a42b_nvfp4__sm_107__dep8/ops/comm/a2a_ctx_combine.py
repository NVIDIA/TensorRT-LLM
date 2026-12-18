# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's combine of a large (prefill-sized) MoE round as one persistent-grid kernel.

The stock combine runs one CTA per token (8,000 CTAs of 512 threads at a prefill step, one per SM
at its register count), and every CTA repeats the readiness poll, the acquire fence and the
routing loads before one round of at most 8 remote 16-B loads per thread. This one
(``ctx_a2a.cuh``: ``ctx_prepare_combine_kernel`` + ``ctx_combine_kernel<256, 2, 1>``) is the stock
prepare-combine with the payload already in the workspace (``flag_val += 1``) followed by a grid
of only the resident CTAs (two of 256 threads per SM): one readiness barrier per CTA -- the stock
protocol's own words, values and instructions (``st.relaxed.sys`` signal by CTA 0,
``ld.relaxed.sys`` polls, ``fence.acquire.sys``) -- then a loop over tokens with every
contribution's two 16-B vectors per thread in flight (``ld.global.cg``) and the next token's
routing prefetched. Per element the sum is the stock tree in FP32 rounded once to BF16, so the
output is bitwise the stock combine's, and a round combined here interleaves with rounds the stock
kernels or the v2 protocol combine.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .a2a_v2_combine import combine_reference


class A2ACtxCombine(OpWrapper):
    """This rank's combine of a stock-dispatched round whose BF16 payload is already in this rank's
    combine region at ``combine_offset``: ``out[t]`` = the sum of token ``t``'s contributions.

    Every rank of the EP group combines the round in the same order, with this kernel or the stock
    one (the two are wire-compatible); it returns when every peer has signalled readiness and this
    rank's tokens are reduced into ``out`` (``[local_num_tokens, hidden]`` BF16; None when the rank
    has no tokens).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # The dep8 caller engages it at runtime_max_tokens_per_rank >= 129 (prefill and mixed steps, the
    # prefill-graph buckets 256..3072), with the flat MoE chain's BF16 finalize in the workspace
    # (hidden 4,096, top 8). The cells span the threshold, the graph buckets, the full prefill step
    # and the workspace's capacity, hot-rank routing, and uneven counts with zero-token ranks.
    CELLS: tuple[Cell, ...] = (
        Cell(why="the threshold: 129 tokens per rank", spec=dict(tokens=129, routing="uniform")),
        Cell(why="the prefill-graph bucket 1,792", spec=dict(tokens=1792, routing="uniform")),
        Cell(
            why="the full prefill step: 8,000 tokens per rank",
            spec=dict(tokens=8000, routing="uniform"),
        ),
        Cell(
            why="the workspace's capacity: 8,192 tokens per rank",
            spec=dict(tokens=8192, routing="uniform"),
        ),
        Cell(
            why="8,000 tokens, every token's 8 experts on one rank (one contribution per token)",
            spec=dict(tokens=8000, routing="one_rank"),
        ),
        Cell(
            why="uneven 8,000 / 6,000 / 4,000 with zero-token ranks (L = 0 still signals and waits)",
            spec=dict(tokens="uneven_ctx", routing="uniform"),
        ),
    )

    note = """
    Collective, and a combine of the stock protocol: it reads the topk_target_ranks /
    topk_send_indices the stock dispatch wrote and the stock flag_val, so the round's dispatch must
    have been the stock one. It reads the payload from the combine region only: the caller's
    finalize must have written it there (the target's finalize_in_workspace does; otherwise the
    target keeps the stock combine, whose prepare kernel stages the payload). The grid is the
    resident set, so progress needs no more co-residency than the stock kernel's.
    """

    def __call__(
        self,
        workspace: torch.Tensor,
        combine_offset: int,
        flag_val_offset: int,
        combine_flags_offset: int,
        topk_target_offset: int,
        topk_send_offset: int,
        out: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        hidden: int,
        timeout_cycles: int,
        pdl: bool,
    ) -> None:
        """``workspace`` is the symmetric MNNVL view ``[ep_size, bytes]``; the offsets are the stock
        protocol's (``moe_a2a_metainfo``) and the combine region's; ``pdl`` launches both kernels
        with programmatic dependent launch."""
        from ._a2a import library

        ctx = library.a2a_ctx()
        a = ctx.CombineArgs()
        a.ws0, a.ws_stride, a.comb_off = (
            workspace.data_ptr(),
            workspace.stride(0),
            int(combine_offset),
        )
        a.off_flag_val, a.off_combine_flags = int(flag_val_offset), int(combine_flags_offset)
        a.off_topk_target, a.off_topk_send = int(topk_target_offset), int(topk_send_offset)
        a.out = out.data_ptr() if (out is not None and local_num_tokens > 0) else 0
        a.ep, a.me, a.L = int(ep_size), int(ep_rank), int(local_num_tokens)
        a.rmax, a.hidden = int(runtime_max_tokens_per_rank), int(hidden)
        a.timeout = int(timeout_cycles)
        a.stamps = 0
        rc = ctx.lib.dep8_ctx_a2a_combine(
            ctx.ctypes.byref(a), 1 if pdl else 0, torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(
                f"a2a_ctx_combine: launch failed (rc={rc}; -1: outside the kernel's envelope)"
            )

    def reference(
        self,
        per_rank_regions: Sequence[torch.Tensor],
        topk_target: torch.Tensor,
        topk_send: torch.Tensor,
        ep_rank: int,
    ) -> torch.Tensor:
        """The collectives' exception to mirroring ``__call__``: every rank's combine region in rank
        order plus this rank's routing as the dispatch wrote it (the stock tree, rounded once)."""
        return combine_reference(per_rank_regions, topk_target, topk_send, ep_rank)

    def is_valid(
        self,
        workspace: torch.Tensor,
        combine_offset: int,
        flag_val_offset: int,
        combine_flags_offset: int,
        topk_target_offset: int,
        topk_send_offset: int,
        out: Optional[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        hidden: int,
        timeout_cycles: int,
        pdl: bool,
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
        assert local_num_tokens <= runtime_max_tokens_per_rank, (
            "more local tokens than the round's maximum: the routing words of the extra tokens were "
            "never written by the dispatch"
        )


a2a_ctx_combine = A2ACtxCombine()
