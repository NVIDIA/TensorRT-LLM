# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain speculative sampling (rejection acceptance) of one-model MTP on many programs per request (Triton),
reading each request's draft distributions in place from the slot-indexed buffer: the computation of
``torch.ops.trtllm.chain_speculative_sampling`` on ``draft_probs[slot_ids[b], :num_draft, :vocab]``.

Request ``b`` checks its draft tokens in order: draft ``i`` is accepted when ``u_i * q_i(x_i) < p_i(x_i)``. At the
first rejection ``k`` (``k = D`` when every draft is accepted) it draws one token by inverse CDF from the residual
``max(0, p_k - q_k)``, or from ``p_k`` when ``k = D`` or the residual has no mass: the first index with mass at which
the running sum exceeds ``(1 - u) * total``, or, when rounding leaves that threshold past every running sum, the last
index with mass. It emits the accepted drafts, the drawn token, then ``-1``, and ``k + 1`` tokens.

The uniforms are the stock kernel's: ``curand_uniform`` of the Philox stream ``curand_init(seed, 2^63 | offset, 0)``,
draw ``i`` for draft ``i`` and the next one for the inverse CDF. The acceptance decisions read the same values and
the same uniforms, so they are the stock kernel's bit for bit. The inverse CDF sums tiles of 4096 entries in index
order as the stock kernel does, but adds them in another association, so the drawn token can differ from the stock
kernel's only where the threshold falls within a rounding error of a running sum.

Two launches: ``batch x tiles`` programs that each repeat the request's acceptance and sum one tile of the
distribution to draw from (both variants, the residual and the target, with the last index that has mass), then one
program per request that finds the tile the threshold falls in, scans it and writes the outputs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .philox import curand_row_uniforms, curand_row_uniforms_reference

#: Entries per tile: the stock kernel's 1024 threads times 4.
TILE = 4096
MAX_TILES = 64
#: Draft lengths the op takes: the eight uniforms one Philox pair of counters gives cover D + 1 draws.
MAX_DRAFT = 7
TILE_WARPS = 8
FINISH_WARPS = 8


@triton.jit
def _acceptance(
    target, draft, tokens, slots, seeds, offsets, b, num_draft, vocab, slot_stride, step_stride
):
    """The request's first rejected draft position (``num_draft`` when every draft is accepted), its slot, and the
    eight uniforms of its stream."""
    u = curand_row_uniforms(tl.load(seeds + b), tl.load(offsets + b))
    i = tl.arange(0, 8)
    iv = i < num_draft
    x = tl.load(tokens + b * num_draft + i, mask=iv, other=0)
    x = tl.minimum(tl.maximum(x, 0), vocab - 1).to(tl.int64)
    slot = tl.load(slots + b)
    p = tl.load(target + ((b * (num_draft + 1) + i).to(tl.int64) * vocab + x), mask=iv, other=0.0)
    q = tl.load(draft + slot * slot_stride + i * step_stride + x, mask=iv, other=0.0)
    # Not "u * q >= p": a NaN probability rejects, as the stock kernel's failed "u * q < p" does.
    accepted = tl.where(u * q < p, 1, 0)
    pos = tl.min(tl.where(iv & (accepted == 0), i, num_draft), axis=0)
    return pos, slot, u


@triton.jit
def _tile_values(target, draft, b, pos, slot, num_draft, vocab, slot_stride, step_stride, col):
    """The target probabilities ``p_pos`` and the residual ``max(0, p_pos - q_pos)`` (``p_pos`` itself without a
    draft at ``pos``) at ``col``."""
    live = col < vocab
    row = (b * (num_draft + 1) + pos).to(tl.int64)
    p = tl.load(target + row * vocab + col, mask=live, other=0.0)
    has_draft = pos < num_draft
    q = tl.load(
        draft + slot * slot_stride + pos * step_stride + col, mask=live & has_draft, other=0.0
    )
    return p, tl.maximum(p - q, 0.0)


@triton.jit(
    do_not_specialize=["num_draft", "vocab", "num_tiles"],
    do_not_specialize_on_alignment=["tokens", "slots", "seeds", "offsets"],
)
def _chain_tiles_kernel(
    target,  # [batch, num_draft + 1, vocab] FP32
    draft,  # the slot-indexed draft probabilities, FP32
    tokens,  # [batch, num_draft] int32
    slots,  # [batch] int64
    seeds,  # [batch] int64
    offsets,  # [batch] int64
    sums,  # [batch, num_tiles, 2] FP32: residual mass, target mass
    lasts,  # [batch, num_tiles, 2] int32: last index with residual mass, with target mass (-1: none)
    first_rejected,  # [batch] int32
    num_draft,
    vocab,
    num_tiles,
    slot_stride,
    step_stride,
    TILE: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    pos, slot, _ = _acceptance(
        target, draft, tokens, slots, seeds, offsets, b, num_draft, vocab, slot_stride, step_stride
    )
    col = t * TILE + tl.arange(0, TILE)
    p, residual = _tile_values(
        target, draft, b, pos, slot, num_draft, vocab, slot_stride, step_stride, col
    )
    base = (b * num_tiles + t) * 2
    tl.store(sums + base, tl.sum(residual, axis=0))
    tl.store(sums + base + 1, tl.sum(p, axis=0))
    tl.store(lasts + base, tl.max(tl.where(residual > 0.0, col, -1), axis=0))
    tl.store(lasts + base + 1, tl.max(tl.where(p > 0.0, col, -1), axis=0))
    if t == 0:
        tl.store(first_rejected + b, pos)


@triton.jit(
    do_not_specialize=["num_draft", "vocab", "num_tiles"],
    do_not_specialize_on_alignment=["tokens", "slots", "seeds", "offsets"],
)
def _chain_finish_kernel(
    target,
    draft,
    tokens,
    slots,
    seeds,
    offsets,
    sums,
    lasts,
    first_rejected,
    out_tokens,  # [batch, num_draft + 1] int32
    out_counts,  # [batch] int32
    num_draft,
    vocab,
    num_tiles,
    slot_stride,
    step_stride,
    TILE: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(first_rejected + b)
    slot = tl.load(slots + b)
    u = curand_row_uniforms(tl.load(seeds + b), tl.load(offsets + b))
    i = tl.arange(0, 8)
    # The draw after the acceptance's: pos + 1 after a rejection at pos, num_draft after none.
    draw = tl.minimum(pos + 1, num_draft)
    threshold_u = 1.0 - tl.sum(tl.where(i == draw, u, 0.0), axis=0)
    ts = tl.arange(0, MAX_TILES)
    tm = ts < num_tiles
    base = (b * num_tiles + ts) * 2
    residual = tl.load(sums + base, mask=tm, other=0.0)
    total_residual = tl.sum(residual, axis=0)
    target_only = (pos >= num_draft) | (total_residual <= 0.0) | (total_residual != total_residual)
    values = tl.where(target_only, tl.load(sums + base + 1, mask=tm, other=0.0), residual)
    last = tl.where(
        target_only,
        tl.load(lasts + base + 1, mask=tm, other=-1),
        tl.load(lasts + base, mask=tm, other=-1),
    )
    threshold = threshold_u * tl.sum(values, axis=0)
    running = tl.cumsum(values, axis=0)
    hit = tl.min(tl.where(tm & (running > threshold), ts, num_tiles), axis=0)
    fallback = tl.maximum(tl.max(tl.where(tm & (ts <= hit), last, -1), axis=0), 0)
    winner = vocab
    if hit < num_tiles:
        prefix = tl.sum(tl.where(ts == hit, running - values, 0.0), axis=0)
        col = hit * TILE + tl.arange(0, TILE)
        p, res = _tile_values(
            target, draft, b, pos, slot, num_draft, vocab, slot_stride, step_stride, col
        )
        v = tl.where(target_only, p, res)
        inside = (col < vocab) & (v > 0.0) & (prefix + tl.cumsum(v, axis=0) > threshold)
        winner = tl.min(tl.where(inside, col, vocab), axis=0)
    token = tl.where(winner < vocab, winner, fallback)
    j = tl.arange(0, 8)
    jm = j <= num_draft
    drafts = tl.load(tokens + b * num_draft + j, mask=j < num_draft, other=0)
    row = tl.where(j < pos, drafts, tl.where(j == pos, token, -1))
    tl.store(out_tokens + b * (num_draft + 1) + j, row.to(tl.int32), mask=jm)
    tl.store(out_counts + b, (pos + 1).to(tl.int32))


class ChainAccept(OpWrapper):
    """The rejection acceptance of one-model MTP with the draft distributions read in place from their slots (see
    the module docstring): ``torch.ops.trtllm.chain_speculative_sampling(draft_buf[slot_ids, :num_draft, :vocab],
    draft_token_ids, target_probs, seed, offset)``.

    ``draft_buf`` is the slot-indexed ``[slots + 1, draft steps, >= vocab]`` FP32 buffer, ``slot_ids`` the ``[batch]``
    int64 slots, ``draft_token_ids`` ``[batch, num_draft]`` int32, ``target_probs`` ``[batch, num_draft + 1, vocab]``
    FP32, ``seed`` / ``offset`` ``[batch]`` int64. Returns ``(accepted tokens [batch, num_draft + 1] int32, emitted
    counts [batch] int32)``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode request, MTP-3, GLM-5.3-Flash's 154880-entry vocabulary",
            spec=dict(batch=1, num_draft=3, vocab=154880),
        ),
        Cell(
            why="28 requests in scattered slots, MTP-3",
            spec=dict(batch=28, num_draft=3, vocab=154880),
        ),
        Cell(
            why="MTP-4 and a vocabulary that is no multiple of the tile",
            spec=dict(batch=6, num_draft=4, vocab=50000),
        ),
    )

    note = """
    Gated against the stock op on the same inputs: the emitted counts and the accepted drafts bitwise (the same
    acceptance decisions), the drawn token except where the inverse CDF's threshold falls within rounding of a running
    sum, which the test bounds to a vanishing fraction of requests. ``reference`` is the same computation in torch
    (FP64 sums), for inputs the stock op is not built for.
    """

    def __call__(
        self,
        draft_buf: torch.Tensor,
        slot_ids: torch.Tensor,
        num_draft: int,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = target_probs.shape[0]
        vocab = target_probs.shape[2]
        device = target_probs.device
        out_tokens = torch.empty((batch, num_draft + 1), dtype=torch.int32, device=device)
        out_counts = torch.empty(batch, dtype=torch.int32, device=device)
        if batch == 0:
            return out_tokens, out_counts
        num_tiles = triton.cdiv(vocab, TILE)
        sums = torch.empty((batch, num_tiles, 2), dtype=torch.float32, device=device)
        lasts = torch.empty((batch, num_tiles, 2), dtype=torch.int32, device=device)
        first_rejected = torch.empty(batch, dtype=torch.int32, device=device)
        args = (
            target_probs,
            draft_buf,
            draft_token_ids,
            slot_ids,
            seed,
            offset,
            sums,
            lasts,
            first_rejected,
        )
        strides = (num_draft, vocab, num_tiles, draft_buf.stride(0), draft_buf.stride(1))
        _chain_tiles_kernel[(batch, num_tiles)](*args, *strides, TILE=TILE, num_warps=TILE_WARPS)
        _chain_finish_kernel[(batch,)](
            *args,
            out_tokens,
            out_counts,
            *strides,
            TILE=TILE,
            MAX_TILES=MAX_TILES,
            num_warps=FINISH_WARPS,
        )
        return out_tokens, out_counts

    def reference(
        self,
        draft_buf: torch.Tensor,
        slot_ids: torch.Tensor,
        num_draft: int,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same acceptance with FP64 running sums, request by request."""
        batch, _, vocab = target_probs.shape
        uniforms = curand_row_uniforms_reference(seed[:batch], offset[:batch])
        out_tokens = torch.full((batch, num_draft + 1), -1, dtype=torch.int32)
        out_counts = torch.empty(batch, dtype=torch.int32)
        for b in range(batch):
            draft = draft_buf[slot_ids[b], :num_draft, :vocab]
            pos = num_draft
            for i in range(num_draft):
                x = int(draft_token_ids[b, i])
                if not bool(uniforms[b, i] * draft[i, x] < target_probs[b, i, x]):
                    pos = i
                    break
                out_tokens[b, i] = x
            p = target_probs[b, pos].double()
            values = p
            if pos < num_draft:
                residual = (target_probs[b, pos] - draft[pos]).clamp_min(0.0).double()
                if residual.sum() > 0:
                    values = residual
            threshold = float(1.0 - uniforms[b, min(pos + 1, num_draft)]) * float(values.sum())
            running = torch.cumsum(values, 0)
            hit = torch.nonzero((values > 0) & (running > threshold))
            if hit.numel():
                token = int(hit[0])
            else:
                token = max(
                    int(torch.nonzero(values > 0).max()) if bool((values > 0).any()) else 0, 0
                )
            out_tokens[b, pos] = token
            out_counts[b] = pos + 1
        return out_tokens.to(target_probs.device), out_counts.to(target_probs.device)

    def is_valid(
        self,
        draft_buf: torch.Tensor,
        slot_ids: torch.Tensor,
        num_draft: int,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> None:
        batch, rows, vocab = target_probs.shape
        assert 1 <= num_draft <= MAX_DRAFT and rows == num_draft + 1
        assert triton.cdiv(vocab, TILE) <= MAX_TILES, (
            f"a vocabulary past {TILE * MAX_TILES} entries"
        )
        assert target_probs.dtype == torch.float32 and target_probs.is_contiguous()
        assert (
            draft_buf.dtype == torch.float32 and draft_buf.dim() == 3 and draft_buf.stride(2) == 1
        )
        assert draft_buf.shape[1] >= num_draft and draft_buf.shape[2] >= vocab
        assert draft_token_ids.dtype == torch.int32 and draft_token_ids.is_contiguous()
        assert tuple(draft_token_ids.shape) == (batch, num_draft)
        for t in (slot_ids, seed, offset):
            assert t.dtype == torch.int64 and t.is_contiguous() and t.shape[0] >= batch


chain_accept = ChainAccept()
