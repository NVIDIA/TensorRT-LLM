# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's combine of a stack round: poll this rank's tokens' contributions in its combine-in buffer, reduce.

``hop_kernels.cuh``'s ``shc_combine_kernel`` (the a2a_hop push combine's reduce part): the expert ranks' finalize
(``ops/moe/finalize_push``) already stored every finalized row into its source's combine-in buffer
``CIN[parity][expert rank][slot]`` as 64-bit words over the sentinel ``~0``; this kernel, ``split`` CTAs per local
token, reads the token's routing from the one-sided workspace (``topk_target_ranks`` / ``topk_send_indices``, which
the stack's dispatch wrote), polls its at most 8 contributions until no word is the sentinel, reduces them with
exactly the stock tree ((0+1), (2+3), (4+5), (6+7) -> (01+23), (45+67) -> sum, FP32, one RNE store to BF16) and
puts the sentinel back. CTA 0 advances the round's combine epoch ``E_c = E_d + 1``. No readiness barrier and no
remote load: a combine completes when its own tokens' contributions arrived. ``griddepcontrol.wait`` runs at the
kernel's end (its completion then implies its predecessor's).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class A2AStackCombine(OpWrapper):
    """This rank's combine of a round the stack dispatched: ``out[t]`` = the stock-tree sum of token ``t``'s
    contributions, which the expert ranks pushed into this rank's combine-in buffer.

    Every rank calls it in the same round (it advances the round's epoch on every rank, a rank with no tokens
    included); it returns when this rank's tokens are reduced into ``out`` (``[local_num_tokens, hidden]`` BF16).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # The dep8 caller combines the stack rounds of the 60 NVFP4 layers: 20..128 tokens per rank at EP8, hidden
    # 4,096, top 8. The cells span those row counts, the one-contribution shape and zero-token ranks.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the smallest round the stack takes at EP8 (20 tokens per rank)",
            spec=dict(tokens=20, routing="uniform"),
        ),
        Cell(
            why="decode batch 32 per rank (the served decode graph)",
            spec=dict(tokens=32, routing="uniform"),
        ),
        Cell(why="128 tokens per rank", spec=dict(tokens=128, routing="uniform")),
        Cell(
            why="the envelope's edge: 256 tokens per rank (a DFlash verify step of 32 requests x 8 rows)",
            spec=dict(tokens=256, routing="uniform"),
        ),
        Cell(
            why="every token's 8 experts on one rank (one contribution per token, 7 dropped k)",
            spec=dict(tokens=32, routing="one_rank"),
        ),
        Cell(
            why="uneven counts with a zero-token rank (L = 0 still advances the epoch)",
            spec=dict(tokens="uneven", routing="uniform"),
        ),
    )

    note = """
    The third kernel of the stack's round: its contributions come from ``finalize_push`` of the same round and
    parity, its routing words from ``a2a_stack_dispatch`` of the same round. Bitwise the stock combine's sum of the
    same finalized rows (the same tree on the same FP32 values; a pushed word equal to the sentinel can only be a
    NaN quad, which the finalize rewrites as another NaN and the reduce outputs as the canonical NaN either way).
    ``split`` CTAs per token only change the bytes each SM has in flight. Pre-wait reads: its epoch word and this
    round's routing words (written by the dispatch, a grid that completed before the finalize, this kernel's
    launch predecessor, passed its own wait) and the combine-in words (synchronised by the sentinel protocol).
    """

    def __call__(
        self,
        workspace: torch.Tensor,
        hop: torch.Tensor,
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
        pdl: bool = True,
    ) -> None:
        """``workspace`` / ``hop`` are the symmetric MNNVL views ``[ep_size, bytes]``."""
        from ._a2a import library

        lib = library.a2a_stack()
        a = lib.CombineArgs()
        a.ws0, a.ws_stride = workspace.data_ptr(), workspace.stride(0)
        a.sy0, a.sy_stride = hop.data_ptr(), hop.stride(0)
        a.comb_off = 0
        a.off_topk_target, a.off_topk_send = int(topk_target_offset), int(topk_send_offset)
        a.out = out.data_ptr() if (out is not None and local_num_tokens > 0) else 0
        a.ep, a.me, a.L = int(ep_size), int(ep_rank), int(local_num_tokens)
        a.rmax, a.hidden = int(runtime_max_tokens_per_rank), int(hidden)
        a.split, a.sig_fence = int(split), 0
        a.timeout, a.stamps = int(timeout_cycles), 0
        rc = lib.lib.dep8_a2a_stack_combine(
            lib.ctypes.byref(a), 1 if pdl else 0, torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(
                f"a2a_stack_combine: launch failed (rc={rc}; < 0: outside the kernel's envelope)"
            )

    def reference(
        self,
        per_rank_rows: Sequence[torch.Tensor],
        topk_target: torch.Tensor,
        topk_send: torch.Tensor,
        ep_rank: int,
        runtime_max_tokens_per_rank: int,
    ) -> torch.Tensor:
        """The stock combine's sum for this rank's tokens (the collectives' exception to mirroring ``__call__``):
        ``per_rank_rows[r]`` is rank ``r``'s finalized ``[ep * rmax, hidden]`` BF16 rows (row ``s * rmax + c``: what
        ``r`` finalized for token ``c`` of source ``s``); ``topk_target`` / ``topk_send`` this rank's routing words."""
        from .a2a_v2_combine import combine_reference

        rmax = int(runtime_max_tokens_per_rank)
        regions = [rows.reshape(len(per_rank_rows), rmax, -1) for rows in per_rank_rows]
        return combine_reference(regions, topk_target, topk_send, ep_rank)

    def is_valid(
        self,
        workspace: torch.Tensor,
        hop: torch.Tensor,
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
        pdl: bool = True,
    ) -> None:
        from ._a2a import library

        if local_num_tokens > 0:
            assert out is not None and out.dtype == torch.bfloat16 and out.is_contiguous(), (
                "out must be a contiguous BF16 tensor: the kernel stores BF16 rows at t * hidden"
            )
            assert tuple(out.shape) == (local_num_tokens, hidden), (
                f"out is {tuple(out.shape)}, the kernel writes [{local_num_tokens}, {hidden}]"
            )
        assert hop.shape[1] >= library.a2a_stack().sizes(ep_size)[5], (
            "the hop region is smaller than the combine-in buffers the kernel polls"
        )
        end = int(max(topk_target_offset, topk_send_offset)) + int(local_num_tokens) * 8 * 4
        assert end <= workspace.shape[1], "the routing words lie past the workspace row"


a2a_stack_combine = A2AStackCombine()
