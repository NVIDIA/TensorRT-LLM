# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hyper-Connections post-mapping over an EP2 pull combine's two partials in one launch: bit for bit `hc_post_mapping`
of the combined rows, without writing and re-reading them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.moe_pull_combine import (
    moe_pull_reduce,
    moe_pull_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import _ZERO_BLOCK, zero_grid

_BLOCK = 1024


@dataclass
class PulledRows:
    """An EP2 pull combine left to its consumer: both partials (at send indices or token rows), the shared expert's
    `addend` and the region to zero; valid until the next dispatch."""

    own: (
        torch.Tensor
    )  # [rows, H] bf16, this rank's combine region slot of its own tokens ([n, H] with token rows)
    peer: (
        torch.Tensor
    )  # [rows, H] bf16, the peer's region slot of this rank's tokens ([n, H] with token rows)
    target_ranks: Optional[torch.Tensor]  # [n, top_k] int32; None: token rows
    send_indices: Optional[torch.Tensor]  # [n, top_k] int32; None: token rows
    ep_rank: int
    addend: Optional[torch.Tensor]  # [n, H] bf16 or None
    n: int
    # bytes of the other combine region to zero (a multiple of 8), or None
    zero: Optional[torch.Tensor] = None
    zeroed: Optional[torch.Tensor] = None  # int64 [1]: its zeroed-bytes tag

    @property
    def shape(self):
        return torch.Size((self.n, self.own.shape[-1]))

    @property
    def token_rows(self) -> bool:
        """Whether the partials sit at their tokens' rows (`own[t]`, `peer[t]`) rather than at send indices; zeroed
        regions and partials that are never -0.0 make the sums those of the send-index layout bit for bit."""
        return self.send_indices is None

    def materialize(self) -> torch.Tensor:
        """The combined rows (`moe_pull_reduce`, or `moe_pull_rows` with token rows: the shared expert's output added,
        the other region zeroed)."""
        out = self.own.new_empty(self.n, self.own.shape[-1])
        if self.token_rows:
            return moe_pull_rows(self.own, self.peer, out, self.addend, self.zero, self.zeroed)
        return moe_pull_reduce(
            self.own, self.peer, self.target_ranks, self.send_indices, self.ep_rank, out, self.addend, self.zero,
            self.zeroed,
        )  # fmt: skip


@triton.jit(do_not_specialize=["n", "zero_words", "zero_words_per_program"])
def _pulled_post_mapping_kernel(
    n,
    own_ptr,
    peer_ptr,
    ranks_ptr,
    indices_ptr,
    addend_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    ep_rank,
    zero_ptr,
    zero_words,
    zero_words_per_program,
    zeroed_ptr,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    HAS_ZERO: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    TOKEN_ROWS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token < n:  # programs past the rows only zero
        if (
            TOKEN_ROWS
        ):  # each token's partials at its own row (zero where it has no expert on that rank)
            own_row = token
            peer_row = token
        else:
            own_row = -1
            peer_row = -1
            for k in tl.static_range(TOP_K):
                rank = tl.load(ranks_ptr + token * TOP_K + k)
                index = tl.load(indices_ptr + token * TOP_K + k)
                own_row = tl.where((index >= 0) & (rank == ep_rank), index, own_row)
                peer_row = tl.where((index >= 0) & (rank != ep_rank), index, peer_row)
        offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < HIDDEN
        # The peer's partial first: its NVLink reads take the longest.
        peer = tl.load(
            peer_ptr + tl.maximum(peer_row, 0).to(tl.int64) * HIDDEN + offsets,
            mask=mask & (peer_row >= 0),
            other=0.0,
        ).to(tl.float32)
        own = tl.load(
            own_ptr + tl.maximum(own_row, 0).to(tl.int64) * HIDDEN + offsets,
            mask=mask & (own_row >= 0),
            other=0.0,
        ).to(tl.float32)
        x = (own + peer).to(tl.bfloat16)
        if HAS_ADDEND:
            shared = tl.load(addend_ptr + token * HIDDEN + offsets, mask=mask, other=0.0)
            x = (shared.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16)
        x = x.to(tl.float32)
        routes = residual_ptr + token * (4 * HIDDEN) + offsets
        r0 = tl.load(routes, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(routes + HIDDEN, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(routes + 2 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(routes + 3 * HIDDEN, mask=mask, other=0.0).to(tl.float32)
        out = out_ptr + token * (4 * HIDDEN) + offsets
        # Each mix weight loaded into every lane: tl.fma takes operands of one shape.
        comb = comb_ptr + token * 16 + tl.zeros((BLOCK,), dtype=tl.int32)
        for j in tl.static_range(4):
            acc = tl.load(post_ptr + token * 4 + j) * x
            acc = tl.fma(tl.load(comb + j), r0, acc)
            acc = tl.fma(tl.load(comb + 4 + j), r1, acc)
            acc = tl.fma(tl.load(comb + 8 + j), r2, acc)
            acc = tl.fma(tl.load(comb + 12 + j), r3, acc)
            tl.store(out + j * HIDDEN, acc.to(tl.bfloat16), mask=mask)
    if HAS_ZERO:
        # pull_reduce's zeroing, spread over the whole grid (`zero_grid`); nothing reads the tag before the kernel
        # ends, so one program records the whole range
        program = token * tl.num_programs(1) + tl.program_id(1)
        start = program * zero_words_per_program
        end = tl.minimum(start + zero_words_per_program, zero_words)
        for offset in range(start, end, ZERO_BLOCK):
            words = offset + tl.arange(0, ZERO_BLOCK)
            tl.store(zero_ptr + words, tl.zeros((ZERO_BLOCK,), dtype=tl.int64), mask=words < end)
        if program == 0:
            tl.store(zeroed_ptr, zero_words.to(tl.int64) * 8)


class HcPulledPostMapping(OpWrapper):
    """`-> [n, 4, H]` bf16: `hc_post_mapping(rows.materialize(), residual, post, comb)` in one launch (also zeroing
    `rows.zero`); `comb` fp32 `[n, 4, 4]` is [token, source copy, destination copy]."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="dep2 decoder-pass exit: 840 rows, top-6 over 2 ranks", spec=dict(n=840, rows=2048, top_k=6, d=5120)),
        Cell(why="dep2 Engram-layer exit of a 16K pass", spec=dict(n=16000, rows=16384, top_k=6, d=5120)),
        Cell(why="a rank's tokens all on the peer, no addend", spec=dict(n=300, rows=512, top_k=6, d=5120,
                                                                         addend=False)),
        Cell(why="dep2 attention-DP light rank of an imbalanced pass: 4 rows", spec=dict(n=4, rows=512, top_k=6,
                                                                                          d=5120)),
        Cell(why="dep2 token-row pull (FC12 row map): a decoder-pass exit of 840 rows",
             spec=dict(n=840, rows=840, top_k=6, d=5120, token_rows=True)),
        Cell(why="dep2 decoder-pass exit that also zeroes the other combine region (3 MiB)",
             spec=dict(n=840, rows=2048, top_k=6, d=5120, zero_bytes=3 << 20)),
        Cell(why="attention-DP light rank of one row zeroing a peer-sized region (2 x 16384 rows of H bf16)",
             spec=dict(n=1, rows=2048, top_k=6, d=5120, zero_bytes=2 * 16384 * 5120 * 2)),
        Cell(why="light rank of 300 rows zeroing a peer-sized region", spec=dict(n=300, rows=2048, top_k=6, d=5120,
                                                                                  zero_bytes=2 * 16384 * 5120 * 2)),
    )  # fmt: skip
    note = "Elementwise; bit for bit the composition (pull_reduce's two roundings, then mhcPostMappingKernel's)."

    def __call__(
        self, rows: PulledRows, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ):
        n, hc, hidden = residual.shape
        post = post.reshape(n, 4).contiguous()
        comb = comb.reshape(n, 4, 4).contiguous()
        addend = rows.addend
        out = torch.empty_like(residual)
        if n == 0:
            return out
        zero_words = 0 if rows.zero is None else rows.zero.numel() // 8
        columns = triton.cdiv(hidden, _BLOCK)
        grid = zero_grid(n, columns, zero_words, residual.device)
        _pulled_post_mapping_kernel[(grid, columns)](
            n,
            rows.own,
            rows.peer,
            rows.own if rows.token_rows else rows.target_ranks,
            rows.own if rows.token_rows else rows.send_indices,
            addend if addend is not None else rows.own,
            residual,
            post,
            comb,
            out,
            rows.ep_rank,
            rows.zero.view(torch.int64) if zero_words else out,
            zero_words,
            triton.cdiv(zero_words, grid * columns),
            rows.zeroed if zero_words else out,
            HIDDEN=hidden,
            TOP_K=1 if rows.token_rows else rows.target_ranks.shape[1],
            BLOCK=_BLOCK,
            HAS_ADDEND=addend is not None,
            HAS_ZERO=zero_words > 0,
            ZERO_BLOCK=_ZERO_BLOCK,
            TOKEN_ROWS=rows.token_rows,
            num_warps=4,
        )
        return out

    def reference(
        self, rows: PulledRows, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ):
        """`hc_post_mapping`'s reference of the materialized rows (the partials summed, then the addend added)."""
        own = torch.zeros(rows.n, rows.own.shape[-1], dtype=torch.float32, device=rows.own.device)
        peer = torch.zeros_like(own)
        if rows.token_rows:
            own, peer = rows.own[: rows.n].float(), rows.peer[: rows.n].float()
        for k in range(0 if rows.token_rows else rows.target_ranks.shape[1]):
            idx = rows.send_indices[:, k].long()
            mine = (idx >= 0) & (rows.target_ranks[:, k] == rows.ep_rank)
            theirs = (idx >= 0) & (rows.target_ranks[:, k] != rows.ep_rank)
            own[mine] = rows.own[idx[mine]].float()
            peer[theirs] = rows.peer[idx[theirs]].float()
        x = (own + peer).to(torch.bfloat16)
        if rows.addend is not None:
            x = (rows.addend.float() + x.float()).to(torch.bfloat16)
        # the other combine region, zeroed whole, and its zeroed-bytes tag
        if rows.zero is not None:
            rows.zero.zero_()
            rows.zeroed.fill_(rows.zero.numel())
        return hc_post_mapping.reference(x, residual, post, comb)

    def is_valid(
        self, rows: PulledRows, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ) -> None:
        n, hc, hidden = residual.shape
        assert hc == 4 and rows.n == n and rows.own.shape[-1] == rows.peer.shape[-1] == hidden
        assert residual.dtype == rows.own.dtype == rows.peer.dtype == torch.bfloat16
        assert residual.is_contiguous() and rows.own.is_contiguous() and rows.peer.is_contiguous()
        if rows.token_rows:
            assert rows.target_ranks is None and rows.own.shape == rows.peer.shape == (n, hidden)
        else:
            assert (
                rows.target_ranks.shape
                == rows.send_indices.shape
                == (n, rows.target_ranks.shape[1])
            )
            assert rows.target_ranks.dtype == rows.send_indices.dtype == torch.int32
        assert rows.addend is None or (
            rows.addend.shape == (n, hidden) and rows.addend.is_contiguous()
        )
        assert rows.zero is None or (rows.zero.is_contiguous() and rows.zero.numel() % 8 == 0)
        assert post.dtype == comb.dtype == torch.float32


hc_pulled_post_mapping = HcPulledPostMapping()
