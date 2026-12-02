# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as minimax_m3_1_flash_nvfp4__sm_107__tp8/kernels/m3_draft_step.py; not moved to the
# family because it imports its ModelCore's ../ops/spec/m3_draft_step and m3_shard_accept, which differ between the M3
# and M3.1 TP8 ModelCores.
"""Fused greedy Eagle3 draft pass for the MiniMax-M3 drafter's vocab-sharded BF16 head (TP decode, <= 8 requests).

One kernel replaces a draft pass's head and the draft loop's per-pass bookkeeping, at the in-tree precision:

* The drafter's BF16 lm_head shard is kept a second time, built by ``prepare_head`` before the executor's warmup, in
  ``mma.m16n8k16`` A-fragment order (``bf16_fragments``, the same values; on sm_107 the BF16 fragments stream rather
  than the 12-bit coding of ``ops.gemm.m3_target_head``, which is slower here). The kernel streams it with BF16 MMAs
  and FP32 accumulation over the BF16 head input rows, in one launch over the whole device.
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
from ..ops.spec.m3_draft_step import MAX_TILES_PER_CTA, MAX_TOKENS, bf16_fragments
from .m3_shard_accept import AcceptWorkspace, create_workspace

# The draft step's CTA count (at most one per SM; 0 = one per SM).
GRID = 208  # capacity: fixed: a launch-grid choice, not a size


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
    """The draft step's CTA count: GRID when set (at most one per SM), else one per SM."""
    return min(GRID, _num_sms()) if GRID > 0 else _num_sms()


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS


def workspace(mapping, device) -> Optional[AcceptWorkspace]:
    """The exchange workspace ([2][MAX_TOKENS][world] slots), created collectively on the first eager call; a
    CUDA-graph capture that finds it missing is a miss."""
    global _WS
    if _WS is not None:
        return _WS
    if torch.cuda.is_current_stream_capturing():
        m3_report.capture_missed("m3_draft_step", None, "the draft-step exchange workspace")
        return None
    _WS = create_workspace(mapping, device, MAX_TOKENS)
    return _WS
