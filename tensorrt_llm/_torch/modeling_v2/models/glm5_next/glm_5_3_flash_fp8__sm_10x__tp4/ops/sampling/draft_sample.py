# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The draft sampler of one-model MTP rejection sampling (Triton): each row's draft token and the proposal
distribution it was drawn from, stored for the next step's acceptance.

Row ``b`` with temperature ``T`` proposes ``q = softmax(logits[b] / T)`` in FP32 and draws its token from it by
inverse CDF: with ``w_x = exp(logits[b, x] / T - max)`` and ``S = sum_x w_x``, the token is the first entry at which
the running sum of ``w`` in index order exceeds ``u * S``, for one uniform ``u`` in ``[0, 1)`` per row (the top 24
bits of the Philox-4x32-10 output keyed by the row's seed on the counter ``(0, 1, o & 0xffffffff, o >> 32)``, ``o =
offsets[b] + slot_offset``). Where rounding leaves ``u * S`` past the running sums, the last entry with mass is drawn.
``q`` is written to ``draft_probs[slot_ids[b], step, :vocab]``.

A row at or below the greedy threshold takes the argmax of its raw logits (the lowest index among equal maxima) and
a one-hot proposal. A padding row (``slot_ids[b] == dummy_row``) samples zero logits, as the stock sampler does after
zeroing them. The request's top-k / top-p / min-p filters do not shape the proposal: rejection sampling emits tokens
from the target distribution for any proposal whose probabilities it is given, so the proposal only sets how often a
draft is accepted.

Two launches of ``rows x ceil(vocab / CHUNK)`` programs: each chunk's maximum (with its index) and sum of
exponentials; then every program of a row combines the same partials in the same order into the chunks' masses,
writes its chunk of the proposal, and the program whose chunk holds the draw scans it for the token.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .philox import philox, philox4x32_10

#: Vocabulary entries per program, and the programs per row the combine reads at most.
CHUNK = 4096
MAX_SPLITS = 64
NUM_WARPS = 4
#: The temperature that stands in for a non-positive one (the stock sampler's ``kTempEpsilon``).
TEMP_EPSILON = 1e-6
#: The stock samplers' greedy threshold (``sampler/ops/vanilla.GREEDY_TEMPERATURE_THRESHOLD``).
GREEDY_THRESHOLD = 1e-4
#: The second counter word of the draft streams (curand's per-row streams keep it 0).
_STREAM = 1


@triton.jit
def _row_logits(logits, stride, temps, slots, b, col, vocab, dummy_row, greedy_threshold):
    """``logits[b, col] / T`` in FP32 (-inf past the vocabulary, 0 for a padding row), and whether the row is greedy
    (its raw logits are returned then)."""
    temp = tl.load(temps + b)
    greedy = temp <= greedy_threshold
    inv_t = tl.where(greedy, 1.0, 1.0 / tl.where(temp > 0.0, temp, 1e-6))
    live = col < vocab
    real = tl.load(slots + b) != dummy_row
    x = tl.load(logits + b * stride + col, mask=live & real, other=0.0).to(tl.float32)
    return tl.where(live, x * inv_t, float("-inf")), greedy, live


@triton.jit(
    do_not_specialize=["vocab", "nsplit", "dummy_row"],
    do_not_specialize_on_alignment=["temps", "slots"],
)
def _draft_stats_kernel(
    logits,  # [rows, stride] BF16 / FP32
    stride,
    temps,  # [rows] FP32
    slots,  # [rows] int64
    part_f,  # [rows, nsplit, 2] FP32: maximum, sum of exp
    part_i,  # [rows, nsplit] int32: the index of the maximum (the lowest among equal ones)
    vocab,
    nsplit,
    dummy_row,
    greedy_threshold,
    CHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    col = s * CHUNK + tl.arange(0, CHUNK)
    z, _, _ = _row_logits(logits, stride, temps, slots, b, col, vocab, dummy_row, greedy_threshold)
    m, i = tl.max(z, axis=0, return_indices=True, return_indices_tie_break_left=True)
    base = (b * nsplit + s) * 2
    tl.store(part_f + base, m)
    # A chunk of -inf logits has no mass.
    tl.store(part_f + base + 1, tl.sum(tl.exp(z - tl.where(m > float("-inf"), m, 0.0)), axis=0))
    tl.store(part_i + b * nsplit + s, s * CHUNK + i)


@triton.jit(
    do_not_specialize=["vocab", "nsplit", "dummy_row", "step_offset", "slot_offset"],
    do_not_specialize_on_alignment=["temps", "seeds", "offsets", "slots"],
)
def _draft_write_kernel(
    logits,
    stride,
    temps,
    seeds,  # [rows] int64
    offsets,  # [rows] int64
    slots,
    part_f,
    part_i,
    probs,  # draft_probs, [slot rows, draft steps, slot_stride / draft steps] FP32
    slot_stride,
    step_offset,
    tokens,  # [rows] int32
    vocab,
    nsplit,
    dummy_row,
    slot_offset,
    greedy_threshold,
    CHUNK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    k = tl.arange(0, MAX_SPLITS)
    km = k < nsplit
    maxima = tl.load(part_f + (b * nsplit + k) * 2, mask=km, other=float("-inf"))
    top = tl.max(maxima, axis=0)
    # Each chunk's mass relative to the row maximum, in chunk order, the same in every program of the row.
    mass = tl.load(part_f + (b * nsplit + k) * 2 + 1, mask=km, other=0.0) * tl.exp(maxima - top)
    total = tl.sum(mass, axis=0)
    col = s * CHUNK + tl.arange(0, CHUNK)
    z, greedy, live = _row_logits(
        logits, stride, temps, slots, b, col, vocab, dummy_row, greedy_threshold
    )
    w = tl.exp(z - top)
    argmax = tl.load(part_i + b * nsplit + tl.argmax(maxima, axis=0))
    q = tl.where(greedy, tl.where(col == argmax, 1.0, 0.0), w * (1.0 / total))
    slot = tl.load(slots + b)
    tl.store(probs + slot * slot_stride + step_offset + col, q, mask=live)
    # The draw: the chunk whose running mass first exceeds u * total holds the token.
    off = tl.load(offsets + b) + slot_offset
    lane = tl.arange(0, 2).to(tl.uint32)
    zero = lane * 0
    r, _, _, _ = philox(
        tl.load(seeds + b),
        zero,
        zero + 1,
        zero + (off & 0xFFFFFFFF).to(tl.uint32),
        zero + ((off >> 32) & 0xFFFFFFFF).to(tl.uint32),
    )
    u = tl.max((r >> 8).to(tl.float32), axis=0) * 5.9604644775390625e-08
    threshold = u * total
    running = tl.cumsum(mass, axis=0)
    holds = km & (running > threshold)
    last_with_mass = tl.max(tl.where(km & (mass > 0.0), k, 0), axis=0)
    first_holding = tl.min(tl.where(holds, k, nsplit), axis=0)
    chunk = tl.where(first_holding < nsplit, first_holding, last_with_mass)
    if greedy:
        if s == 0:
            tl.store(tokens + b, argmax.to(tl.int32))
    elif s == chunk:
        before = tl.sum(tl.where(k == chunk, running - mass, 0.0), axis=0)
        inside = live & (w > 0.0) & (before + tl.cumsum(w, axis=0) > threshold)
        first = tl.min(tl.where(inside, col, vocab), axis=0)
        fallback = tl.max(tl.where(live & (w > 0.0), col, -1), axis=0)
        tl.store(tokens + b, tl.where(first < vocab, first, fallback).to(tl.int32))


class DraftSample(OpWrapper):
    """Draw each row's draft token from ``softmax(logits / T)`` and store that proposal for the acceptance (see the
    module docstring).

    ``logits`` is ``[rows, vocab]`` (the gathered draft logits, BF16 or FP32, rows contiguous); ``temperatures``,
    ``seeds``, ``offsets`` and ``slot_ids`` hold one entry per row (at least ``rows``); ``slot_offset`` is added to
    every offset (the step's Philox slot times its span). ``draft_probs`` is the slot-indexed ``[slots + 1,
    draft steps, >= vocab]`` FP32 buffer; ``step`` selects the draft step. Returns the ``[rows]`` int32 tokens, written
    into ``out`` when given.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode request's draft step: one row of GLM-5.3-Flash's 154880-entry vocabulary",
            spec=dict(rows=1, vocab=154880, dtype=torch.bfloat16),
        ),
        Cell(
            why="28 requests, the third draft step, temperatures mixed with greedy rows and a padding row",
            spec=dict(
                rows=28, vocab=154880, dtype=torch.bfloat16, step=2, greedy=(3, 17), padding=(27,)
            ),
        ),
        Cell(
            why="FP32 logits of a vocabulary that is no multiple of the chunk",
            spec=dict(rows=5, vocab=50000, dtype=torch.float32, step=1),
        ),
    )

    note = """
    The stored proposal is ``softmax(logits / T)`` within FP32 rounding of the exponentials and of the sums (per chunk,
    then per row), and exactly one-hot for greedy rows. The token is gated against ``reference``, the same inverse CDF
    with the torch Philox and FP64 sums: the two differ only where ``u * S`` falls within rounding of a running sum.
    Over many seeds the tokens' frequencies follow ``q`` (the test's chi-square).
    """

    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slot_offset: int,
        slot_ids: torch.Tensor,
        dummy_row: int,
        draft_probs: torch.Tensor,
        step: int,
        out: Optional[torch.Tensor] = None,
        greedy_threshold: float = GREEDY_THRESHOLD,
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        tokens = torch.empty(rows, dtype=torch.int32, device=logits.device) if out is None else out
        if rows == 0:
            return tokens
        nsplit = triton.cdiv(vocab, CHUNK)
        part_f = torch.empty((rows, nsplit, 2), dtype=torch.float32, device=logits.device)
        part_i = torch.empty((rows, nsplit), dtype=torch.int32, device=logits.device)
        grid = (rows, nsplit)
        _draft_stats_kernel[grid](
            logits,
            logits.stride(0),
            temperatures,
            slot_ids,
            part_f,
            part_i,
            vocab,
            nsplit,
            dummy_row,
            greedy_threshold,
            CHUNK=CHUNK,
            num_warps=NUM_WARPS,
        )
        _draft_write_kernel[grid](
            logits,
            logits.stride(0),
            temperatures,
            seeds,
            offsets,
            slot_ids,
            part_f,
            part_i,
            draft_probs,
            draft_probs.stride(0),
            step * draft_probs.stride(1),
            tokens,
            vocab,
            nsplit,
            dummy_row,
            slot_offset,
            greedy_threshold,
            CHUNK=CHUNK,
            MAX_SPLITS=MAX_SPLITS,
            num_warps=NUM_WARPS,
        )
        return tokens

    def reference(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slot_offset: int,
        slot_ids: torch.Tensor,
        dummy_row: int,
        draft_probs: torch.Tensor,
        step: int,
        out: Optional[torch.Tensor] = None,
        greedy_threshold: float = GREEDY_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(tokens [rows] int64, proposals [rows, vocab] FP32)``: the proposal rows the op stores (in row order, not
        written to ``draft_probs``) and the inverse-CDF draw with the torch Philox, summed in FP64. ``out`` is
        ignored."""
        rows, vocab = logits.shape
        temps = temperatures[:rows].float()
        greedy = temps <= greedy_threshold
        inv_t = torch.where(
            greedy, torch.ones_like(temps), 1.0 / torch.where(temps > 0, temps, TEMP_EPSILON)
        )
        real = slot_ids[:rows] != dummy_row
        z = torch.where(
            real[:, None], logits.float(), torch.zeros_like(logits, dtype=torch.float32)
        )
        z = z * inv_t[:, None]
        proposal = torch.softmax(z.double(), dim=-1).float()
        argmax = z.argmax(dim=-1)
        onehot = torch.nn.functional.one_hot(argmax, vocab).float()
        proposal = torch.where(greedy[:, None], onehot, proposal)
        off = offsets[:rows].to(torch.int64) + slot_offset
        zero = torch.zeros_like(off)
        r, _, _, _ = philox4x32_10(
            seeds[:rows], zero, zero + _STREAM, off & 0xFFFFFFFF, (off >> 32) & 0xFFFFFFFF
        )
        u = (r >> 8).double() * 2.0**-24
        w = torch.exp(z.double() - z.double().amax(dim=-1, keepdim=True))
        running = torch.cumsum(w, dim=-1)
        threshold = u[:, None] * running[:, -1:]
        inside = (w > 0) & (running > threshold)
        col = torch.arange(vocab, device=logits.device)
        first = torch.where(inside, col, vocab).amin(dim=-1)
        last = torch.where(w > 0, col, -1).amax(dim=-1)
        tokens = torch.where(greedy, argmax, torch.where(first < vocab, first, last))
        return tokens, proposal

    def is_valid(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        slot_offset: int,
        slot_ids: torch.Tensor,
        dummy_row: int,
        draft_probs: torch.Tensor,
        step: int,
        out: Optional[torch.Tensor] = None,
        greedy_threshold: float = GREEDY_THRESHOLD,
    ) -> None:
        rows, vocab = logits.shape
        assert logits.stride(1) == 1, "the logits rows must be contiguous"
        assert triton.cdiv(vocab, CHUNK) <= MAX_SPLITS, (
            f"a vocabulary past {CHUNK * MAX_SPLITS} entries"
        )
        assert (
            draft_probs.dim() == 3 and draft_probs.stride(2) == 1 and draft_probs.shape[2] >= vocab
        )
        assert draft_probs.dtype == torch.float32 and 0 <= step < draft_probs.shape[1]
        for t, dtype in (
            (temperatures, torch.float32),
            (seeds, torch.int64),
            (offsets, torch.int64),
        ):
            assert t.dtype == dtype and t.is_contiguous() and t.shape[0] >= rows
        assert (
            slot_ids.dtype == torch.int64 and slot_ids.is_contiguous() and slot_ids.shape[0] >= rows
        )
        assert out is None or (
            out.dtype == torch.int32 and out.is_contiguous() and out.numel() == rows
        )


draft_sample = DraftSample()
