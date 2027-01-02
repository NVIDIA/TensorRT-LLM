# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The EP2 pull combine's kernels (the engine's `pull_combine.py`, stock's `NVLinkOneSided` pull combine) for routed
experts that write their partial sums into the one-sided all-to-all's combine region (`moe_a2a`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import (
    PullCombineRegions,
    PullCombineSync,
    pull_reduce,
    pull_rows,
    token_row_map,
    zero_grid,
    zero_region,
)

_ARCHS = frozenset({Arch.SM_103, Arch.SM_107})


class MoePullHandshake(OpWrapper):
    """`sync.signal_wait(timeout_s, round_word)`: bump `round_word` (keeps native rounds in parity), raise the peer's
    flag to this rank's next epoch (system-scope release) and wait for the peer's; graph capturable (device epoch)."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(
            why="dep2 EP2 pull step, the peer's flag already raised (one rank's view)",
            spec=dict(epoch=0),
        ),
        Cell(why="the same after many steps (64-bit epoch)", spec=dict(epoch=2**33)),
    )
    note = "Synchronization only: the round step is the one value it writes besides the flags and the epoch."

    def __call__(self, sync: PullCombineSync, timeout_s: int, round_word: torch.Tensor) -> None:
        sync.signal_wait(timeout_s, round_word=round_word)

    def reference(self, sync: PullCombineSync, timeout_s: int, round_word: torch.Tensor) -> None:
        """The round step (the flags' exchange has no single-rank value)."""
        round_word.add_(1)

    def is_valid(self, sync: PullCombineSync, timeout_s: int, round_word: torch.Tensor) -> None:
        assert isinstance(sync, PullCombineSync) and timeout_s > 0
        assert round_word.dtype == torch.int32 and round_word.numel() == 1 and round_word.is_cuda


class MoePullEnsureZero(OpWrapper):
    """`regions.ensure_zero(index, region)`: zero `region` (bytes from the start of combine region `index`) unless its
    zeroed-bytes tag already covers it, then clear the tag (the routed experts are about to write the region)."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(why="dep2 48K pass: a region the last pull zeroed (tag covers it)", spec=dict(rows=24576, tag="covers")),
        Cell(why="dep2 48K pass: a region written since (tag 0)", spec=dict(rows=24576, tag="none")),
        Cell(why="a step larger than the last pull's zeroing", spec=dict(rows=4096, tag="short")),
    )  # fmt: skip
    note = (
        "Stores zeros only where the tag does not cover the region; the tag becomes 0 either way."
    )

    def __call__(self, regions: PullCombineRegions, index: int, region: torch.Tensor) -> None:
        regions.ensure_zero(index, region)

    def reference(self, regions: PullCombineRegions, index: int, region: torch.Tensor) -> None:
        if int(regions.zeroed[index]) < region.numel():
            region.zero_()
        regions.zeroed[index] = 0

    def is_valid(self, regions: PullCombineRegions, index: int, region: torch.Tensor) -> None:
        assert index in (0, 1) and region.dtype == torch.uint8 and region.is_contiguous()
        assert region.numel() % 8 == 0 and region.is_cuda


class MoePullReduce(OpWrapper):
    """`out [n, H] bf16`: `bf16(own + peer)` of each token's two partials (at send indices; -1: none), `+ addend`
    rounded once; also zeroes `zero` and stores its bytes in `zeroed`, here or in its own launch on a light rank."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(why="dep2 decoder-pass exit: 840 rows, top-6 over 2 ranks", spec=dict(n=840, rows=2048, top_k=6, d=5120)),
        Cell(why="dep2 16K pass", spec=dict(n=16000, rows=16384, top_k=6, d=5120)),
        Cell(why="a rank's tokens all on the peer, no addend", spec=dict(n=300, rows=512, top_k=6, d=5120,
                                                                         addend=False)),
        Cell(why="an attention-DP light rank zeroing a 16K peer's region: 4 rows", spec=dict(n=4, rows=512, top_k=6,
                                                                                              d=5120, zero=16384)),
        Cell(why="a busy rank zeroing in the pull's own launch: 4096 rows", spec=dict(n=4096, rows=4096, top_k=6,
                                                                                       d=5120, zero=4096)),
    )  # fmt: skip
    note = "Elementwise per token: FP32 sum of the two partials, one BF16 rounding, then the addend's add and rounding."

    def __call__(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        target_ranks: torch.Tensor,
        send_indices: torch.Tensor,
        ep_rank: int,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = out.shape[0]
        if zero is not None and zero_grid(n, 1, zero.numel() // 8, out.device) > n:
            # too few rows for the sum's own zeroing (one program per row) to reach full bandwidth
            zero_region(zero, zeroed)
            zero = zeroed = None
        return pull_reduce(
            own_rows, peer_rows, target_ranks, send_indices, ep_rank, out, addend, zero, zeroed
        )

    def reference(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        target_ranks: torch.Tensor,
        send_indices: torch.Tensor,
        ep_rank: int,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n, hidden = out.shape
        own = torch.zeros(n, hidden, dtype=torch.float32, device=out.device)
        peer = torch.zeros_like(own)
        for k in range(target_ranks.shape[1]):
            idx = send_indices[:, k].long()
            mine = (idx >= 0) & (target_ranks[:, k] == ep_rank)
            theirs = (idx >= 0) & (target_ranks[:, k] != ep_rank)
            own[mine] = own_rows[idx[mine]].float()
            peer[theirs] = peer_rows[idx[theirs]].float()
        x = (own + peer).to(torch.bfloat16)
        if addend is not None:
            x = (addend.float() + x.float()).to(torch.bfloat16)
        if zero is not None:
            zero.zero_()
            zeroed.fill_(zero.numel())
        return out.copy_(x)

    def is_valid(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        target_ranks: torch.Tensor,
        send_indices: torch.Tensor,
        ep_rank: int,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> None:
        n, hidden = out.shape
        assert ep_rank in (0, 1), "two EP ranks"
        assert own_rows.dtype == peer_rows.dtype == out.dtype == torch.bfloat16
        assert own_rows.shape[-1] == peer_rows.shape[-1] == hidden
        assert all(t.is_contiguous() for t in (own_rows, peer_rows, out))
        assert target_ranks.shape == send_indices.shape and target_ranks.shape[0] == n
        assert target_ranks.dtype == send_indices.dtype == torch.int32
        assert addend is None or (addend.shape == out.shape and addend.is_contiguous())
        assert (zero is None) == (zeroed is None)
        assert zero is None or (zero.is_contiguous() and zero.numel() % 8 == 0)


class MoeTokenRowMap(OpWrapper):
    """`row_map [2 * rows] int32`: the owner token row (`src * rows + t`) of each received row, from both ranks'
    dispatch routes (send index -1: nothing sent); rows no token reached stay unset (no routed id reads them)."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(why="dep2 decoder-pass exit: 840 rows per rank, top-6 over 2 ranks", spec=dict(own=840, peer=700,
                                                                                            rows=840, top_k=6)),
        Cell(why="dep2 48K pass: 24576 rows per rank", spec=dict(own=24576, peer=24576, rows=24576, top_k=6)),
        Cell(why="an attention-DP light rank: 4 own tokens beside a busy peer", spec=dict(own=4, peer=4096,
                                                                                          rows=4096, top_k=6)),
    )  # fmt: skip
    note = (
        "Index arithmetic only (integer stores); every received row has exactly one source token."
    )

    def __call__(self, own_routes, peer_routes, ep_rank: int, rows_per_rank: int) -> torch.Tensor:
        return token_row_map(own_routes, peer_routes, ep_rank, rows_per_rank)

    def reference(self, own_routes, peer_routes, ep_rank: int, rows_per_rank: int) -> torch.Tensor:
        row_map = torch.full(
            (2 * rows_per_rank,), -1, dtype=torch.int32, device=own_routes[0].device
        )
        for src, (ranks, indices) in ((ep_rank, own_routes), (1 - ep_rank, peer_routes)):
            hit = (ranks == ep_rank) & (indices >= 0)
            tok = torch.arange(ranks.shape[0], device=ranks.device)[:, None].expand_as(ranks)
            row_map[src * rows_per_rank + indices[hit].long()] = (
                src * rows_per_rank + tok[hit]
            ).to(torch.int32)
        return row_map

    def is_valid(self, own_routes, peer_routes, ep_rank: int, rows_per_rank: int) -> None:
        assert ep_rank in (0, 1), "two EP ranks"
        for ranks, indices in (own_routes, peer_routes):
            assert ranks.shape == indices.shape and ranks.dtype == indices.dtype == torch.int32
            assert (
                ranks.shape[0] <= rows_per_rank
                and ranks.is_contiguous()
                and indices.is_contiguous()
            )
        assert own_routes[0].shape[1] == peer_routes[0].shape[1]


class MoePullRows(OpWrapper):
    """`moe_pull_reduce` on partials at their tokens' rows (zero where a token has no expert on that rank), with its
    bits: the partials, accumulated into zeroed regions, are never -0.0; `zero` / `zeroed` as there."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(why="dep2 decoder-pass exit in token rows: 840 rows", spec=dict(n=840, d=5120)),
        Cell(why="dep2 16K pass in token rows", spec=dict(n=16000, d=5120)),
        Cell(why="an attention-DP light rank zeroing a 16K peer's region: 4 rows", spec=dict(n=4, d=5120,
                                                                                              zero=16384)),
    )  # fmt: skip
    note = "Elementwise per token: FP32 sum of the two partials, one BF16 rounding, then the addend's add and rounding."

    def __call__(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = out.shape[0]
        if zero is not None and zero_grid(n, 1, zero.numel() // 8, out.device) > n:
            # too few rows for the sum's own zeroing (one program per row) to reach full bandwidth
            zero_region(zero, zeroed)
            zero = zeroed = None
        return pull_rows(own_rows, peer_rows, out, addend, zero, zeroed)

    def reference(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = out.shape[0]
        x = (own_rows[:n].float() + peer_rows[:n].float()).to(torch.bfloat16)
        if addend is not None:
            x = (addend.float() + x.float()).to(torch.bfloat16)
        if zero is not None:
            zero.zero_()
            zeroed.fill_(zero.numel())
        return out.copy_(x)

    def is_valid(
        self,
        own_rows: torch.Tensor,
        peer_rows: torch.Tensor,
        out: torch.Tensor,
        addend: Optional[torch.Tensor] = None,
        zero: Optional[torch.Tensor] = None,
        zeroed: Optional[torch.Tensor] = None,
    ) -> None:
        n, hidden = out.shape
        assert own_rows.dtype == peer_rows.dtype == out.dtype == torch.bfloat16
        assert own_rows.shape == peer_rows.shape == (n, hidden), (
            "token rows: one row per token on both blocks"
        )
        assert all(t.is_contiguous() for t in (own_rows, peer_rows, out))
        assert addend is None or (addend.shape == out.shape and addend.is_contiguous())
        assert (zero is None) == (zeroed is None)
        assert zero is None or (zero.is_contiguous() and zero.numel() % 8 == 0)


class MoePullZeroRegion(OpWrapper):
    """`zero` (contiguous bytes, a multiple of 8) zeroed over a grid sized to them, and their count recorded in `zeroed`
    (int64 [1], the region's zeroed-bytes tag): what a pull's launch zeroes, in a launch of its own."""

    ARCHS = _ARCHS
    CELLS = (
        Cell(why="dep2 48K pass: the peer-sized combine region of a 24576-row step", spec=dict(rows=24576, d=5120)),
        Cell(why="dep2 decoder pass: a 2048-row step's region", spec=dict(rows=2048, d=5120)),
    )  # fmt: skip
    note = "Integer zero stores; the tag records the bytes zeroed."

    def __call__(self, zero: torch.Tensor, zeroed: torch.Tensor) -> None:
        zero_region(zero, zeroed)

    def reference(self, zero: torch.Tensor, zeroed: torch.Tensor) -> None:
        zero.zero_()
        zeroed.fill_(zero.numel())

    def is_valid(self, zero: torch.Tensor, zeroed: torch.Tensor) -> None:
        assert (
            zero.dtype == torch.uint8
            and zero.is_contiguous()
            and zero.numel() % 8 == 0
            and zero.is_cuda
        )
        assert zeroed.dtype == torch.int64 and zeroed.numel() == 1 and zeroed.device == zero.device


moe_pull_handshake = MoePullHandshake()
moe_pull_ensure_zero = MoePullEnsureZero()
moe_pull_reduce = MoePullReduce()
moe_token_row_map = MoeTokenRowMap()
moe_pull_rows = MoePullRows()
moe_pull_zero_region = MoePullZeroRegion()
