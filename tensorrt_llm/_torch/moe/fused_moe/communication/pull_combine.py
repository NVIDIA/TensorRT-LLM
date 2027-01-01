# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pull combine for the two-rank NVLink one-sided MoE all-to-all.

With two EP ranks and the expert output in the workspace, a rank's token has at most two partial
outputs: its own experts' row in the local combine payload and the peer's row in the peer's
payload, both at the token's send index. After a handshake that orders both ranks' FC2 before any
read, one kernel per token reads the two rows (the peer's over NVLink) and writes their FP32 sum
in BF16, optionally plus an addend (the shared expert's output) with the rounding of a separate
add. It replaces the native prepare-combine and combine kernels and the add, with their bits:
the native combine also sums a token's partials in FP32 with zeros for absent ones, and the
partials, accumulated from a zeroed buffer, are never -0.0.

A caller that pulls every layer can alternate between the workspace's combine region and a second
one (``PullCombineRegions``): each pull then also zeroes the region the previous layer used, in the
same launch, so the next layer's experts find it zeroed without a memset of their own. Each
region's device tag of zeroed bytes keeps that correct in any order (``ensure_zero``).

With token rows the routed experts write each partial at its owner's token row instead of its send
index (``token_row_map`` derives that row for every received row from both ranks' dispatch routes),
so a token's two partials are row ``t`` of both blocks and ``pull_rows`` sums them without the
routes.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm.mapping import Mapping

# Combines whose busiest rank has fewer tokens keep the native combine.
PULL_COMBINE_MIN_TOKENS = 4096
_FLAG_BYTES = 256


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise("trap;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _handshake_kernel(
    epoch_ptr, peer_flag_ptr, own_flag_ptr, round_ptr, timeout_ns, HAS_ROUND: tl.constexpr
):
    # Both ranks run the same sequence of handshakes; this rank's count is the epoch (64-bit, so it
    # does not wrap). The system release publishes this rank's earlier work (its FC2 rows) before
    # the flag; the acquire after the wait orders the following reads of the peer's rows after the
    # peer's FC2. A peer later than the MoE communication timeout traps, as in the native combine.
    if HAS_ROUND:
        # The caller's round step, published by the release below like the rest of its work.
        tl.store(round_ptr, tl.load(round_ptr) + 1)
    epoch = tl.load(epoch_ptr) + 1
    tl.atomic_xchg(peer_flag_ptr, epoch, sem="release", scope="sys")
    deadline = _globaltimer() + timeout_ns
    seen = tl.load(own_flag_ptr, volatile=True)
    while seen < epoch:
        if _globaltimer() > deadline:
            _trap()
        seen = tl.load(own_flag_ptr, volatile=True)
    tl.atomic_add(own_flag_ptr, 0, sem="acquire", scope="sys")
    tl.store(epoch_ptr, epoch)


@triton.jit(do_not_specialize=["num_words"])
def _ensure_zero_kernel(region_ptr, num_words, zeroed_ptr, done_ptr, BLOCK: tl.constexpr):
    # Zero the first num_words words unless the zeroed tag covers them, then clear the tag (last program, after reads).
    zeroed = tl.load(zeroed_ptr, volatile=True)
    if zeroed < num_words.to(tl.int64) * 8:
        step = tl.num_programs(0).to(tl.int64) * BLOCK
        for offset in range(tl.program_id(0).to(tl.int64) * BLOCK, num_words, step):
            words = offset + tl.arange(0, BLOCK)
            tl.store(region_ptr + words, tl.zeros((BLOCK,), dtype=tl.int64), mask=words < num_words)
    if tl.atomic_add(done_ptr, 1, sem="acq_rel") == tl.num_programs(0) - 1:
        tl.store(zeroed_ptr, 0)
        tl.store(done_ptr, 0)


@triton.jit(do_not_specialize=["zero_words", "zero_words_per_program"])
def _pull_reduce_kernel(
    own_ptr,
    peer_ptr,
    ranks_ptr,
    indices_ptr,
    addend_ptr,
    out_ptr,
    hidden,
    ep_rank,
    zero_ptr,
    zero_words,
    zero_words_per_program,
    zeroed_ptr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    HAS_ZERO: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
):
    # A duplicate target rank carries send index -1, so each rank holds at most one valid slot.
    token = tl.program_id(0).to(tl.int64)
    own_row = -1
    peer_row = -1
    for k in tl.static_range(TOP_K):
        rank = tl.load(ranks_ptr + token * TOP_K + k)
        index = tl.load(indices_ptr + token * TOP_K + k)
        own_row = tl.where((index >= 0) & (rank == ep_rank), index, own_row)
        peer_row = tl.where((index >= 0) & (rank != ep_rank), index, peer_row)
    own_base = own_ptr + tl.maximum(own_row, 0).to(tl.int64) * hidden
    peer_base = peer_ptr + tl.maximum(peer_row, 0).to(tl.int64) * hidden
    for start in range(0, hidden, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < hidden
        own = tl.load(own_base + offsets, mask=mask & (own_row >= 0), other=0.0).to(tl.float32)
        peer = tl.load(peer_base + offsets, mask=mask & (peer_row >= 0), other=0.0).to(tl.float32)
        out = (own + peer).to(tl.bfloat16)
        if HAS_ADDEND:
            shared = tl.load(addend_ptr + token * hidden + offsets, mask=mask, other=0.0)
            out = (shared.to(tl.float32) + out.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + token * hidden + offsets, out, mask=mask)
    if HAS_ZERO:
        # The kernel ends before anything reads the tag, so one program can record the whole range.
        start = token * zero_words_per_program
        end = tl.minimum(start + zero_words_per_program, zero_words)
        for offset in range(start, end, ZERO_BLOCK):
            words = offset + tl.arange(0, ZERO_BLOCK)
            tl.store(zero_ptr + words, tl.zeros((ZERO_BLOCK,), dtype=tl.int64), mask=words < end)
        if token == 0:
            tl.store(zeroed_ptr, zero_words.to(tl.int64) * 8)


@triton.jit(do_not_specialize=["zero_words", "zero_words_per_program"])
def _pull_rows_kernel(
    own_ptr,
    peer_ptr,
    addend_ptr,
    out_ptr,
    hidden,
    zero_ptr,
    zero_words,
    zero_words_per_program,
    zeroed_ptr,
    BLOCK: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    HAS_ZERO: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
):
    # Token t's partials are row t of both blocks (zero rows where it has no expert on that rank).
    token = tl.program_id(0).to(tl.int64)
    for start in range(0, hidden, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < hidden
        own = tl.load(own_ptr + token * hidden + offsets, mask=mask, other=0.0).to(tl.float32)
        peer = tl.load(peer_ptr + token * hidden + offsets, mask=mask, other=0.0).to(tl.float32)
        out = (own + peer).to(tl.bfloat16)
        if HAS_ADDEND:
            shared = tl.load(addend_ptr + token * hidden + offsets, mask=mask, other=0.0)
            out = (shared.to(tl.float32) + out.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + token * hidden + offsets, out, mask=mask)
    if HAS_ZERO:
        start = token * zero_words_per_program
        end = tl.minimum(start + zero_words_per_program, zero_words)
        for offset in range(start, end, ZERO_BLOCK):
            words = offset + tl.arange(0, ZERO_BLOCK)
            tl.store(zero_ptr + words, tl.zeros((ZERO_BLOCK,), dtype=tl.int64), mask=words < end)
        if token == 0:
            tl.store(zeroed_ptr, zero_words.to(tl.int64) * 8)


@triton.jit
def _map_source_rows(
    ranks_ptr, indices_ptr, num_tokens, row_map_ptr, src, ep_rank, rows_per_rank, TOP_K, BLOCK
):
    # Token t of rank src at send index j: receive row src * rows_per_rank + j, owner row src * rows_per_rank + t.
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = tokens < num_tokens
    base = src * rows_per_rank
    for k in tl.static_range(TOP_K):
        rank = tl.load(ranks_ptr + tokens * TOP_K + k, mask=mask, other=-1)
        index = tl.load(indices_ptr + tokens * TOP_K + k, mask=mask, other=-1)
        hit = mask & (rank == ep_rank) & (index >= 0)
        tl.store(row_map_ptr + base + index, base + tokens, mask=hit)


@triton.jit
def _token_row_map_kernel(
    own_ranks_ptr,
    own_indices_ptr,
    own_tokens,
    peer_ranks_ptr,
    peer_indices_ptr,
    peer_tokens,
    row_map_ptr,
    ep_rank,
    rows_per_rank,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _map_source_rows(
            own_ranks_ptr,
            own_indices_ptr,
            own_tokens,
            row_map_ptr,
            ep_rank,
            ep_rank,
            rows_per_rank,
            TOP_K,
            BLOCK,
        )
    else:
        _map_source_rows(
            peer_ranks_ptr,
            peer_indices_ptr,
            peer_tokens,
            row_map_ptr,
            1 - ep_rank,
            ep_rank,
            rows_per_rank,
            TOP_K,
            BLOCK,
        )


def token_row_map(
    own_routes: tuple[torch.Tensor, torch.Tensor],
    peer_routes: tuple[torch.Tensor, torch.Tensor],
    ep_rank: int,
    rows_per_rank: int,
) -> torch.Tensor:
    """The int32 owner token row of each of this rank's ``2 * rows_per_rank`` receive rows (unreached rows stay
    unset), from both ranks' dispatch routes ``(target ranks, send indices)``."""
    own_ranks, own_indices = own_routes
    peer_ranks, peer_indices = peer_routes
    row_map = torch.empty(2 * rows_per_rank, dtype=torch.int32, device=own_ranks.device)
    block = 256
    tokens = max(own_ranks.shape[0], peer_ranks.shape[0])
    if tokens:
        _token_row_map_kernel[(triton.cdiv(tokens, block), 2)](
            own_ranks,
            own_indices,
            own_ranks.shape[0],
            peer_ranks,
            peer_indices,
            peer_ranks.shape[0],
            row_map,
            ep_rank,
            rows_per_rank,
            TOP_K=own_ranks.shape[1],
            BLOCK=block,
        )
    return row_map


class PullCombineSync:
    """The handshake flags of one EP2 workspace, in their own NVLink memory, and this rank's epoch.

    Construction is collective (an MNNVL allocation and a barrier), at communicator construction.
    """

    def __init__(self, mapping: Mapping, ep_rank: int):
        self._memory = MnnvlMemory(mapping, _FLAG_BYTES)
        # The DLPack-backed tensor must outlive every view of its storage, so views are
        # taken per use rather than kept.
        self._flags = self._memory.as_torch_strided_tensor(torch.uint8)
        self._ep_rank = ep_rank
        self._flag(ep_rank).zero_()
        self._epoch = torch.zeros(1, dtype=torch.int64, device=self._flags.device)
        torch.cuda.synchronize()
        # Both flags are zero before either rank can raise its peer's.
        MnnvlMemory.get_comm(mapping).barrier()

    def _flag(self, rank: int) -> torch.Tensor:
        # Each rank's row starts its own allocation-aligned segment, so the 8-byte view is aligned.
        return self._flags[rank, :8].view(torch.int64)

    def signal_wait(self, timeout_s: int, round_word: Optional[torch.Tensor] = None) -> None:
        """On the current stream: release this rank's earlier work to the peer and wait for the
        peer's, trapping after ``timeout_s`` (graph capturable: the epoch lives on the device).
        ``round_word`` (one int32) is incremented first, in the same launch."""
        _handshake_kernel[(1,)](
            self._epoch,
            self._flag(1 - self._ep_rank),
            self._flag(self._ep_rank),
            round_word if round_word is not None else self._epoch,
            timeout_s * 1_000_000_000,
            HAS_ROUND=round_word is not None,
            num_warps=1,
        )


class PullCombineRegions:
    """The second combine region of an EP2 workspace in its own NVLink memory, and both regions' zeroed-bytes tags;
    construction is collective (an MNNVL allocation)."""

    def __init__(self, mapping: Mapping, nbytes: int):
        self.nbytes = nbytes
        self._memory = MnnvlMemory(mapping, nbytes)
        self._regions = self._memory.as_torch_strided_tensor(torch.uint8)
        self.zeroed = torch.zeros(2, dtype=torch.int64, device=self._regions.device)
        self._done = torch.zeros(2, dtype=torch.int32, device=self._regions.device)

    def region(self, rank: int) -> torch.Tensor:
        """``rank``'s second combine region (bytes)."""
        return self._regions[rank, : self.nbytes]

    def ensure_zero(self, index: int, region: torch.Tensor) -> None:
        """On the current stream: zero ``region`` (the start of region ``index``) unless the last pull
        zeroed at least as much of it, and mark the region as written."""
        words = region.numel() // 8
        if words == 0:
            return
        block = 4096
        # About two programs per SM: stores at full bandwidth, and the tag-covered no-op launch stays cheap.
        programs = min(triton.cdiv(words, block), 2 * _sm_count(region.device))
        _ensure_zero_kernel[(programs,)](
            region.view(torch.int64),
            words,
            self.zeroed[index : index + 1],
            self._done[index : index + 1],
            BLOCK=block,
            num_warps=8,
        )

    def invalidate(self, index: int) -> None:
        """Region ``index`` was written by something other than the routed experts."""
        self.zeroed[index : index + 1].zero_()


@functools.cache
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


_ZERO_BLOCK = 1024
# A zeroing grid covers the peer-sized combine region with this many programs per SM, whatever the rank's own rows.
_ZERO_PROGRAMS_PER_SM = 4


def zero_grid(rows: int, columns: int, zero_words: int, device: torch.device) -> int:
    """The grid's first dimension for ``rows`` row programs that also zero ``zero_words`` int64 words: ``rows``, or
    more where zeroing needs more programs."""
    if zero_words == 0:
        return rows
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    programs = min(triton.cdiv(zero_words, _ZERO_BLOCK), _ZERO_PROGRAMS_PER_SM * _sm_count(device))
    return max(rows, triton.cdiv(programs, columns))


@triton.jit(do_not_specialize=["zero_words", "zero_words_per_program"])
def _zero_region_kernel(
    zero_ptr, zero_words, zero_words_per_program, zeroed_ptr, ZERO_BLOCK: tl.constexpr
):
    program = tl.program_id(0).to(tl.int64)
    start = program * zero_words_per_program
    end = tl.minimum(start + zero_words_per_program, zero_words)
    for offset in range(start, end, ZERO_BLOCK):
        words = offset + tl.arange(0, ZERO_BLOCK)
        tl.store(zero_ptr + words, tl.zeros((ZERO_BLOCK,), dtype=tl.int64), mask=words < end)
    if program == 0:
        tl.store(zeroed_ptr, zero_words.to(tl.int64) * 8)


def zero_region(zero: torch.Tensor, zeroed: torch.Tensor) -> None:
    """``pull_reduce``'s zeroing alone: zero the contiguous bytes ``zero`` (a multiple of 8) over a grid
    sized to them and record their count in the one-element int64 tensor ``zeroed``."""
    if zero.numel() == 0:
        return
    if not zero.is_contiguous() or zero.numel() % 8:
        raise ValueError("zero_region zeroes contiguous whole int64 words")
    words = zero.numel() // 8
    grid = zero_grid(0, 1, words, zero.device)
    _zero_region_kernel[(grid,)](
        zero.view(torch.int64),
        words,
        triton.cdiv(words, grid),
        zeroed,
        ZERO_BLOCK=_ZERO_BLOCK,
        num_warps=4,
    )


def pull_reduce(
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
    """``out[t] = bf16(own + peer)`` of token ``t``'s two partials [``+ addend[t]``, rounded once].

    ``own_rows`` / ``peer_rows``: contiguous ``[rows, hidden]`` BF16 payload rows of this rank's
    tokens, indexed by send index; ``target_ranks`` / ``send_indices``: the dispatch's
    ``[tokens, top_k]`` int32 metadata. ``zero``: contiguous bytes (a multiple of 8) to zero in
    the same launch, whose count is then stored in the one-element int64 tensor ``zeroed``.
    """
    num_tokens, hidden = out.shape
    if num_tokens == 0:
        return out
    if not all(t.is_contiguous() for t in (own_rows, peer_rows, out)):
        raise ValueError("pull_reduce needs contiguous payload rows and output")
    if addend is not None and (addend.shape != out.shape or not addend.is_contiguous()):
        raise ValueError("pull_reduce needs a contiguous addend shaped like the output")
    zero_words = 0 if zero is None else zero.numel() // 8
    if zero is not None and (zeroed is None or not zero.is_contiguous() or zero.numel() % 8):
        raise ValueError(
            "pull_reduce zeroes contiguous whole int64 words and records them in zeroed"
        )
    _pull_reduce_kernel[(num_tokens,)](
        own_rows,
        peer_rows,
        target_ranks,
        send_indices,
        addend if addend is not None else out,
        out,
        hidden,
        ep_rank,
        zero.view(torch.int64) if zero_words else out,
        zero_words,
        triton.cdiv(zero_words, num_tokens),
        zeroed if zero_words else out,
        TOP_K=target_ranks.shape[1],
        # A token's whole row in one block, so all its loads are in flight at once (the peer's NVLink reads bound it).
        BLOCK=min(triton.next_power_of_2(hidden), 8192),
        HAS_ADDEND=addend is not None,
        HAS_ZERO=zero_words > 0,
        ZERO_BLOCK=_ZERO_BLOCK,
        num_warps=8,
    )
    return out


def pull_rows(
    own_rows: torch.Tensor,
    peer_rows: torch.Tensor,
    out: torch.Tensor,
    addend: Optional[torch.Tensor] = None,
    zero: Optional[torch.Tensor] = None,
    zeroed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[t] = bf16(own_rows[t] + peer_rows[t])`` (plus ``addend[t]``, rounded once): ``pull_reduce`` on token-row
    partials, zero where a rank holds none of the token's experts."""
    num_tokens, hidden = out.shape
    if num_tokens == 0:
        return out
    if not all(t.is_contiguous() for t in (own_rows, peer_rows, out)):
        raise ValueError("pull_rows needs contiguous partial rows and output")
    if addend is not None and (addend.shape != out.shape or not addend.is_contiguous()):
        raise ValueError("pull_rows needs a contiguous addend shaped like the output")
    zero_words = 0 if zero is None else zero.numel() // 8
    if zero is not None and (zeroed is None or not zero.is_contiguous() or zero.numel() % 8):
        raise ValueError("pull_rows zeroes contiguous whole int64 words and records them in zeroed")
    _pull_rows_kernel[(num_tokens,)](
        own_rows,
        peer_rows,
        addend if addend is not None else out,
        out,
        hidden,
        zero.view(torch.int64) if zero_words else out,
        zero_words,
        triton.cdiv(zero_words, num_tokens),
        zeroed if zero_words else out,
        BLOCK=min(triton.next_power_of_2(hidden), 8192),
        HAS_ADDEND=addend is not None,
        HAS_ZERO=zero_words > 0,
        ZERO_BLOCK=_ZERO_BLOCK,
        num_warps=8,
    )
    return out
