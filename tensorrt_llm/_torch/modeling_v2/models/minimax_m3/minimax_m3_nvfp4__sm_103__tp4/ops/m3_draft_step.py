# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused greedy Eagle3 draft pass's head copy, built at load for the MiniMax-M3 drafter's vocab-sharded BF16
head (TP decode, <= 8 requests); the worker calls the pass's op (``ops.spec.m3_draft_step``) with it.

One kernel replaces a draft pass's head and the draft loop's per-pass bookkeeping, at the in-tree precision:

* The drafter's BF16 lm_head shard is kept a second time, built by ``prepare_head`` before the executor's warmup: in
  the lossless 12-bit coding of the target head (``ops.gemm.m3_target_head``; 75% of the bytes, kept only when it
  decodes to the BF16 shard bit for bit), else in ``mma.m16n8k16`` A-fragment order (``bf16_fragments``, the same
  values). The kernel streams it with BF16 MMAs and FP32 accumulation over the BF16 head input rows; a coded
  exception decodes to +0 and its exact product x * w is added at its tile's flush.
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

from ...ops.gemm.m3_target_head import encode_chunked, round_trip_ok
from ..ops.spec.m3_draft_step import MAX_TILES_PER_CTA, bf16_fragments


@dataclass(eq=False)
class DraftHead:
    """The streamed copy of one rank's draft lm_head shard and its first global id: ``wf`` is the 12-bit coded stream
    with its exception lists (``coded``), or the fragment-ordered BF16 copy (``bf16_fragments``)."""

    weight: torch.Tensor
    wf: torch.Tensor
    vocab_offset: int
    coded: bool = False
    exc_off: Optional[torch.Tensor] = None
    exc_pos: Optional[torch.Tensor] = None
    exc_w: Optional[torch.Tensor] = None
    exp_base: int = 0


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
    return (n // 16 + _num_sms() - 1) // _num_sms() <= MAX_TILES_PER_CTA


def prepare_head(lm_head, tp_rank: int, coded: bool) -> DraftHead:
    """The streamed copy of ``lm_head``'s local shard (global ids from tp_rank * rows): its 12-bit coding when
    ``coded``, K is a multiple of 64 and the coding decodes to the shard bit for bit, else (fail
    closed) the fragment-ordered BF16 copy.
    Built once, eagerly, before the executor's warmup (``M3Eagle3Worker.prebuild``)."""
    weight = lm_head.weight
    offset = tp_rank * weight.shape[0]
    with torch.no_grad():
        w = weight.detach()
        if coded and w.shape[1] % 64 == 0:
            packed, base, exc_off, exc_pos, exc_w = encode_chunked(w)
            if round_trip_ok(packed, base, exc_off, exc_pos, exc_w, w):
                return DraftHead(
                    weight=weight,
                    wf=packed,
                    vocab_offset=offset,
                    coded=True,
                    exc_off=exc_off,
                    exc_pos=exc_pos,
                    exc_w=exc_w.view(-1),
                    exp_base=base,
                )
            del packed, exc_off, exc_pos, exc_w
        wf = bf16_fragments(w)
    return DraftHead(weight=weight, wf=wf, vocab_offset=offset)


_NUM_SMS: Optional[int] = None


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS
