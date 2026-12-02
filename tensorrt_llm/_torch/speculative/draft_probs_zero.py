# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Zeroing of the ``draft_probs`` rows a sampled draft step writes, as one Triton launch.

``MUSESPARK_OPEN_DRAFT_PROBS_ZERO_FUSED=1`` (default off) stores the zeros of
``draft_probs[slots, :rows, :vocab] = 0`` with one launch over ``requests x rows x
vocab / BLOCK`` programs instead of the advanced-index assignment's ``index_put``, which
runs well below the store bandwidth at these vocabulary widths. The words written are the
assignment's (a store of 0.0), so the buffer is bitwise the built-in one.
"""

import os

import torch
import triton
import triton.language as tl

#: Read once at import: a captured CUDA graph replays the launch it recorded.
_ZERO_FUSED = os.environ.get("MUSESPARK_OPEN_DRAFT_PROBS_ZERO_FUSED", "0") == "1"
#: Elements of one (slot, row) per program, and warps per program.
_BLOCK = 2048
_NUM_WARPS = 8


@triton.jit
def _zero_draft_probs_kernel(probs, slots, stride_slot, stride_row, vocab, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    row = tl.program_id(1)
    offs = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + request).to(tl.int64)
    base = probs + slot * stride_slot + row.to(tl.int64) * stride_row
    tl.store(base + offs, tl.zeros([BLOCK], dtype=probs.dtype.element_ty), mask=offs < vocab)


def _fused_applies(draft_probs: torch.Tensor, slots: torch.Tensor) -> bool:
    return (
        _ZERO_FUSED
        and draft_probs.is_cuda
        and draft_probs.dim() == 3
        and draft_probs.stride(2) == 1
        and slots.is_cuda
        and slots.dim() == 1
        and slots.dtype in (torch.int32, torch.int64)
    )


def zero_draft_probs(draft_probs: torch.Tensor, slots: torch.Tensor, rows: int, vocab: int) -> None:
    """``draft_probs[slots, :rows, :vocab] = 0``, on one launch when the knob is on."""
    if not _fused_applies(draft_probs, slots):
        # A device-side zero: CUDA graph capture rejects copying a Python scalar.
        draft_probs[slots, :rows, :vocab] = draft_probs.new_zeros(())
        return
    grid = (slots.shape[0], rows, triton.cdiv(vocab, _BLOCK))
    _zero_draft_probs_kernel[grid](
        draft_probs,
        slots,
        draft_probs.stride(0),
        draft_probs.stride(1),
        vocab,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
