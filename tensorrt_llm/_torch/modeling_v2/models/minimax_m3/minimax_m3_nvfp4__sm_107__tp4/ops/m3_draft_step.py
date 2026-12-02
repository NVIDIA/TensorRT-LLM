# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused greedy Eagle3 draft pass for the MiniMax-M3 drafter's vocab-sharded BF16 head (TP decode, <= 8 requests).

One kernel replaces a draft pass's head and the draft loop's per-pass bookkeeping, at the in-tree precision:

* The drafter's BF16 lm_head shard is kept a second time, built by ``prepare_head`` before the executor's warmup, in
  ``mma.m16n8k16`` A-fragment order (``bf16_fragments``, the same values). The kernel streams it with BF16 MMAs and
  FP32 accumulation over the BF16 head input rows.
* Each logit is rounded to BF16 (the in-tree logits are the BF16 head GEMM's output) and keyed
  ``ordered(value) << 32 | ~global_index`` with -0 as +0, so the larger value wins and ties take the lowest index, as
  the in-tree ``torch.max`` / ``torch.argmax`` over the gathered logits (``greedy_sample_draft_with_tp_gather``).
* The last CTA exchanges each row's key across the TP ranks through a multicast mapping (Lamport slots, see
  ``m3_shard_accept``), then stores the draft token, the next pass's input id and position, and advances the draft KV
  lengths as the in-tree draft loop does between passes.

The kernel is compiled into TensorRT-LLM (cpp/tensorrt_llm/kernels/minimaxM3/draftStep.cu) and called through the
catalog entry ``ops.spec.m3_draft_step``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ...kernels import m3_report
from ..ops.spec.m3_draft_step import MAX_TILES_PER_CTA, MAX_TOKENS, bf16_fragments, max_tile_pieces
from ..ops.spec.m3_draft_step import m3_draft_step as _draft_step_op
from .m3_shard_accept import AcceptWorkspace, create_workspace

# The draft step launches this many CTAs instead of one per SM (3126 tiles: 200 CTAs x 15 + 9 x 14, at most 2 warp
# pieces per tile), so the CTAs own near-equal whole-tile counts and the stream does not end on the tiles' straggler
# tail (-1.04 / -1.18 us per pass at 1 / 4 rows vs 212 on Rubin TP4). A different static warp segmentation:
# exact-class.
GRID = 209  # capacity: fixed: 3126 head tiles of the TP4 shard, at most 2 warp pieces per tile on 209 CTAs
# The draft head kernel sums a tile that several warps stream in warp order (fixed by the launch shape) instead of by
# shared-memory atomics in arrival order: with fewer than 16 tiles per CTA a tile can take 3-4 pieces and the atomics'
# order changed the fp32 sum run to run; with 2 pieces the sum is the atomics' bit for bit.
FIXED_ORDER_PATH = "m3_draft_step_fixed_order"


@dataclass(eq=False)
class DraftHead:
    """The streamed copy of one rank's draft lm_head shard and its first global id: ``wf`` is the fragment-ordered
    BF16 copy (``bf16_fragments``)."""

    weight: torch.Tensor
    wf: torch.Tensor
    vocab_offset: int


def head_supported(lm_head) -> bool:
    """A bias-free BF16 head whose local shard the kernel can own: whole 16-row tiles, K a multiple of 16, at most
    MAX_TILES_PER_CTA tiles per CTA of a one-CTA-per-SM grid."""
    weight = getattr(lm_head, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    n, k = weight.shape
    if n % 16 or k % 16:
        return False
    return (n // 16 + _grid() - 1) // _grid() <= MAX_TILES_PER_CTA


def prepare_head(lm_head, tp_rank: int) -> DraftHead:
    """The streamed copy of ``lm_head``'s local shard (global ids from tp_rank * rows): the fragment-ordered BF16
    copy. Built once, eagerly, before the executor's warmup (``M3Eagle3Worker.prebuild_draft_head``)."""
    weight = lm_head.weight
    offset = tp_rank * weight.shape[0]
    with torch.no_grad():
        wf = bf16_fragments(weight.detach())
    return DraftHead(weight=weight, wf=wf, vocab_offset=offset)


_WS: Optional[AcceptWorkspace] = None
_NUM_SMS: Optional[int] = None


def _grid() -> int:
    """The draft step's CTA count: ``GRID`` (at most one per SM)."""
    return min(GRID, _num_sms())


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS


def workspace(mapping, device) -> Optional[AcceptWorkspace]:
    """The exchange workspace ([2][MAX_TOKENS][world] slots), created collectively on the first eager call; None
    during a CUDA-graph capture that finds it missing."""
    global _WS
    if _WS is not None:
        return _WS
    if torch.cuda.is_current_stream_capturing():
        # A capture that finds it missing is the caller's miss (it is built on the eager steps).
        return None
    _WS = create_workspace(mapping, device, MAX_TOKENS)
    return _WS


def _fixed_order(
    rows: int, head: DraftHead, x: torch.Tensor, num_ctas: int, split: bool = False
) -> bool:
    """The fixed warp-order tile sum where the launch lets a tile take more than 2 warp pieces (max_tile_pieces; a
    split or equal-chunk launch always), with its engagement line; False keeps the atomics, deterministic on this
    shape."""
    eq = getattr(head, "bnd", None) is not None
    if not (split or eq):
        if max_tile_pieces(head.wf.shape[0], num_ctas, x.shape[1] // 16) <= 2:
            return False
    m3_report.taken(
        FIXED_ORDER_PATH,
        rows,
        "the draft head sums shared tiles in warp order",
    )
    return True


def draft_step(
    head: DraftHead,
    x: torch.Tensor,
    rows: int,
    x_rows: Optional[torch.Tensor],
    mapping,
    draft_out: torch.Tensor,
    step: int,
    ids_next: torch.Tensor,
    pos_src: torch.Tensor,
    pos_next: torch.Tensor,
    kv_lens: torch.Tensor,
    num_acc: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    draft_len: int,
) -> bool:
    """One fused greedy draft pass over ``rows`` requests (see the module docstring); False when the exchange
    workspace is missing during a capture. Collective over the TP group.

    Args:
        head: the prepared head of this rank (``prepare_head``), BF16 fragments.
        x: [*, K] BF16 head input rows (the drafter's final-norm output); row ``x_rows[b]`` (int64) or ``b`` is
            request b's.
        draft_out: int32 [rows, >= step + 1], unit column stride: column ``step`` receives the tokens.
        ids_next / pos_next: int32 [rows]: the tokens, and ``pos_src[x_rows[b] or b] + 1`` (pos_src int32).
        kv_lens: int32 draft KV lengths: ``-= draft_len - num_acc`` with ``seq_lens = 1`` on pass 0 when ``num_acc``
            is given, ``+= 1`` on later passes.
    """
    ws = workspace(mapping, x.device)
    if ws is None:
        return False
    _draft_step_op(
        x,
        x_rows,
        rows,
        head.wf,
        head.vocab_offset,
        ws.keys,
        ws.counters,
        ws.uc,
        ws.mc_ptr,
        ws.rank,
        ws.world_size,
        draft_out,
        step,
        ids_next,
        pos_src,
        pos_next,
        kv_lens,
        num_acc,
        seq_lens,
        draft_len,
        _grid(),
        True,
        None,
        None,  # BF16 fragments: no coded exception lists
        None,
        None,
        0,
        None,  # no fold tail: the forward's tail runs the standalone one
        fixed_order=_fixed_order(rows, head, x, _grid()),
    )
    return True
