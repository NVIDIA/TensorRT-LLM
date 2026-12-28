# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark ancestral draft block of this ModelCore, through `speculative/dspark.set_ancestral_block_override`.

Sampled drafts of the Markov-head drafter are drawn ancestrally: position k is drawn from
`q_k = softmax((base_k + bias(d_{k-1})) / T)` by Gumbel-max, the token being the argmax of `(base_k + bias) / T + g`
with `g` Gumbel noise from a Philox stream keyed by the request's draft `(seed, offset)` of position k, so every
graph replay draws the same token; `q_k` is stored as the position's proposal. The draws run on the family's
Markov-block ops (`minimax_m31_markov_pick` / `_draw` / `_proposal`): the anchor pick, then per position the
Markov bias GEMM (`F.linear`) and the draw with its fused pick, then one proposal launch for every `q_k`.
CUDA-graph padding rows (the dummy slot) draw from the bias alone. The draws and the proposal move the block's
one-touch data (base logits, bias rows, biased logits, `q_k`) with evict-first cache hints (`evict_first`), so more
of `markov_w2` stays in L2 between the bias GEMMs; the values are the same.

The drafter head pulls its logits position by position on a side stream (`lmhead_tp.pull_by_position`, armed by
`worker.DepDSparkWorker`); position k's draw waits for position k's pull, so the later positions are pulled while
the earlier ones are drawn. A block this sampler declines (operands outside its contract) first waits for every pull,
and the stock ancestral loop runs.

Inside a captured decode graph whose drafter head kept its shards (`lmhead_tp.keep_shards`, armed by the worker when
`markov_vp.ready`), the block is drawn vocab-parallel over the head's node-local group (`markov_vp.sample_block`):
the same tokens and q bits, the head's logits never pulled.

`sample_markov_block` is the family's `ops/markov_sampling.sample_markov_block` with the per-position wait before
each draw; it is kept here because the family function has no such wait.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

from ...native import family_ops
from . import lmhead_tp, markov_vp

BLOCK = 2048
_FLOAT = (torch.float32, torch.bfloat16)


class _Ops:
    """(pick, draw, proposal), fixed at load."""

    pick = None
    draw = None
    proposal = None


def prepare() -> None:
    ops = family_ops()
    _Ops.pick = ops.minimax_m31_markov_pick
    _Ops.draw = ops.minimax_m31_markov_draw
    _Ops.proposal = ops.minimax_m31_markov_proposal


def outside_contract(
    logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    draft_probs: Optional[torch.Tensor],
    slot_ids: torch.Tensor,
) -> Optional[str]:
    """Why the ops do not take these operands, or None: contiguous bf16 / fp32 CUDA logits [gens, K, vocab >= 1]; bf16 /
    fp32 w1 / w2 of one dtype, w2 [vocab, rank]; int32 / int64 anchors; int64 seeds, offsets and slot ids; fp32
    temperatures, one per row; an fp32 3-D draft_probs with a unit last stride, or none; one CUDA device."""
    tensors = (logits, anchors, markov_w1, markov_w2, temperatures, seeds, offsets, slot_ids)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return "an operand is not a tensor"
    if (
        logits.dim() != 3
        or logits.dtype not in _FLOAT
        or not logits.is_cuda
        or not logits.is_contiguous()
    ):
        return f"logits {logits.dtype} {tuple(logits.shape)}"
    rows, num_pos, vocab = logits.shape
    if not 1 <= vocab < 2**31 or (vocab + BLOCK - 1) // BLOCK > 65535:
        return f"vocab {vocab}"
    if (
        markov_w1.dim() != 2
        or markov_w1.shape[0] < vocab
        or markov_w2.dim() != 2
        or tuple(markov_w2.shape) != (vocab, markov_w1.shape[1])
        or markov_w1.dtype not in _FLOAT
        or markov_w2.dtype != markov_w1.dtype
        or markov_w1.stride(1) != 1
    ):
        return f"markov_w1 {markov_w1.dtype} / markov_w2 {markov_w2.dtype}"
    if anchors.dtype not in (torch.int32, torch.int64) or anchors.numel() != rows:
        return f"anchors {anchors.dtype} {tuple(anchors.shape)}"
    if any(t.dtype != torch.int64 for t in (seeds, offsets, slot_ids)):
        return f"seeds {seeds.dtype} / offsets {offsets.dtype} / slots {slot_ids.dtype}"
    if slot_ids.numel() != rows:
        return f"slots {tuple(slot_ids.shape)} for {rows} rows"
    if temperatures.dtype != torch.float32 or temperatures.numel() != rows:
        return f"temperatures {temperatures.dtype} {tuple(temperatures.shape)}"
    if draft_probs is not None and (
        not isinstance(draft_probs, torch.Tensor)
        or draft_probs.dtype != torch.float32
        or draft_probs.dim() != 3
        or draft_probs.stride(2) != 1
        or draft_probs.shape[1] < num_pos
        or draft_probs.shape[2] < vocab
    ):
        return f"draft_probs {getattr(draft_probs, 'dtype', None)}"
    devices = {t.device for t in tensors}
    if draft_probs is not None:
        devices.add(draft_probs.device)
    if len(devices) != 1:
        return "operands on more than one device"
    return None


def sample_markov_block(
    logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    offset_step: int,
    draft_probs: Optional[torch.Tensor],
    slot_ids: torch.Tensor,
    padding_slot: int,
    pos_ready: Optional[list] = None,
) -> torch.Tensor:
    """Draw the `[num_gens, K]` int32 block from contiguous `[num_gens, K, vocab]` base `logits` (read only).
    Position k draws at Philox offset `offsets + k * offset_step`; `q_k` goes to
    `draft_probs[slot_ids, k, :vocab]` unless `draft_probs` is None. `pos_ready`: one CUDA event per position,
    position k's logits written once events[k] completes; position k's draw waits for it. No host synchronization."""
    num_gens, num_pos, vocab = logits.shape
    rank = markov_w1.shape[1]
    num_chunks = (vocab + BLOCK - 1) // BLOCK
    device = logits.device
    tokens = torch.empty(num_gens, num_pos, dtype=torch.int32, device=device)
    emb = torch.empty(num_gens, rank, dtype=markov_w1.dtype, device=device)
    keys = torch.empty(num_gens, num_chunks, dtype=torch.float32, device=device)
    indices = torch.empty(num_gens, num_chunks, dtype=torch.int32, device=device)
    run_max = torch.empty(num_gens, num_pos, num_chunks, dtype=torch.float32, device=device)
    run_sum = torch.empty_like(run_max)
    # The biased logits the draws scale, kept in float32 for the proposal kernel to recompute exactly.
    biased = torch.empty(num_gens, num_pos, vocab, dtype=torch.float32, device=device)
    # The fused pick's per-row arrival counters: zero here, reset by each row's last chunk CTA.
    arrivals = torch.zeros(num_gens, dtype=torch.int32, device=device)
    _Ops.pick(
        keys,
        indices,
        tokens,
        anchors.contiguous(),
        0,
        num_pos,
        markov_w1,
        emb,
        vocab,
        num_chunks,
        False,
        False,
    )
    if pos_ready is not None and len(pos_ready) != num_pos:
        torch.cuda.current_stream().wait_event(pos_ready[-1])
        pos_ready = None
    for k in range(num_pos):
        bias = F.linear(emb, markov_w2)
        if pos_ready is not None:
            torch.cuda.current_stream().wait_event(pos_ready[k])
        _Ops.draw(
            logits, biased, bias, temperatures, seeds, offsets, slot_ids, keys, indices, run_max, run_sum,
            k, num_pos, offset_step, padding_slot, vocab, num_chunks, arrivals, tokens, markov_w1, emb, False, True,
        )  # fmt: skip
    if draft_probs is not None:
        _Ops.proposal(
            biased,
            temperatures,
            run_max,
            run_sum,
            slot_ids,
            draft_probs,
            vocab,
            num_chunks,
            num_pos,
            False,
            True,
        )
    return tokens


def draw_block(worker, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size):
    """The ancestral block override: (int32 tokens [rows, K], vocab) or None (the stock ancestral loop)."""
    shards = lmhead_tp.take_shards(gen_logits)
    if shards is not None:
        return _draw_block_vocab_parallel(
            worker, draft_model, gen_logits, shards, inputs, spec_metadata, num_contexts, batch_size
        )
    pos_ready = lmhead_tp.take_pending(gen_logits)
    # The chain indexes the full Markov table; verification reads full-vocab q.
    gen_logits = worker.maybe_gather_sharded_draft_logits(gen_logits, spec_metadata)
    temperatures = spec_metadata.request_temperatures[num_contexts:batch_size]
    slots = spec_metadata.batch_slot_ids[num_contexts:batch_size]
    anchors = inputs["first_prev_tokens"]
    w1, w2 = draft_model.markov_w1, draft_model.markov_w2
    draft_probs = spec_metadata.draft_probs
    seed, offset = worker._rng_state_per_request(
        spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(0)
    )
    if (
        outside_contract(
            gen_logits, anchors, w1, w2, temperatures, seed, offset, draft_probs, slots
        )
        is not None
    ):
        if pos_ready:
            torch.cuda.current_stream().wait_event(pos_ready[-1])
        return None
    # A dummy_slot_row of 0 is not published yet: row 0 is then a live request's, not padding.
    padding_slot = getattr(spec_metadata, "dummy_slot_row", 0)
    vocab = gen_logits.shape[-1]
    tokens = sample_markov_block(
        gen_logits.contiguous(),
        anchors,
        w1,
        w2,
        temperatures,
        seed,
        offset,
        _RNG_SLOT_SPAN,
        draft_probs,
        slots,
        padding_slot if padding_slot > 0 else -1,
        pos_ready=pos_ready,
    )
    if draft_probs is not None:
        spec_metadata.draft_probs_last_dim = vocab
    return tokens, vocab


def _draw_block_vocab_parallel(
    worker, draft_model, gen_logits, shards, inputs, spec_metadata, num_contexts, batch_size
):
    """The block of a drafter head call that kept its shards (`gen_logits` is unwritten): `markov_vp.sample_block`
    on the operands `markov_vp.ready` accepted."""
    seed, offset = worker._rng_state_per_request(
        spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(0)
    )
    # A dummy_slot_row of 0 is not published yet: row 0 is then a live request's, not padding.
    padding_slot = getattr(spec_metadata, "dummy_slot_row", 0)
    draft_probs = spec_metadata.draft_probs
    tokens = markov_vp.sample_block(
        shards,
        inputs["first_prev_tokens"],
        draft_model.markov_w1,
        spec_metadata.request_temperatures[num_contexts:batch_size],
        seed,
        offset,
        _RNG_SLOT_SPAN,
        draft_probs,
        spec_metadata.batch_slot_ids[num_contexts:batch_size],
        padding_slot if padding_slot > 0 else -1,
    )
    vocab = gen_logits.shape[-1]
    if draft_probs is not None:
        spec_metadata.draft_probs_last_dim = vocab
    return tokens, vocab
