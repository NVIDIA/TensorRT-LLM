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

"""Select ascending cache ordinals from local or TP-wide scores."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fold_union_ranks_kernel(
    gathered_rows,
    selection_scores_rows,
    request_count,
    TP_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
):
    """Max-fold TP-gathered rank-local rows into each global union row."""
    request = tl.program_id(0)
    token_block = tl.program_id(1)
    token = token_block * BLOCK + tl.arange(0, BLOCK)
    mask = token < WIDTH
    folded = tl.full((BLOCK,), -float("inf"), tl.float32)
    for rank in tl.static_range(0, TP_SIZE):
        value = tl.load(
            gathered_rows + (rank * request_count + request) * WIDTH + token,
            mask=mask,
            other=-float("inf"),
        )
        folded = tl.maximum(folded, value)
    tl.store(selection_scores_rows + request * WIDTH + token, folded, mask=mask)


def fold_union_ranks(gathered: torch.Tensor, scores: torch.Tensor, *, request_count: int) -> None:
    """Reduce the ranks that serve the same requests."""
    width, block = scores.shape[1], 1024
    ranks = gathered.shape[0] // request_count
    _fold_union_ranks_kernel[(request_count, triton.cdiv(width, block))](
        gathered, scores, request_count, TP_SIZE=ranks, WIDTH=width, BLOCK=block
    )


@triton.jit
def _settle_ties_kernel(
    selection_scores_rows,
    selection_row_lengths,
    prompt_lengths,
    provisional_rows,
    kept_ordinal_rows,
    WIDTH: tl.constexpr,
    KEEP_COUNT: tl.constexpr,
    SELECTION_ROWS: tl.constexpr,
    BLOCK: tl.constexpr = 256,
):
    """Settle score ties by lowest index and sort the kept-token indices."""
    request = tl.program_id(0)
    selection_domain = tl.program_id(1)
    row = request * SELECTION_ROWS + selection_domain
    row_output = kept_ordinal_rows + row * KEEP_COUNT
    row_scores = selection_scores_rows + row * WIDTH
    row_selected = provisional_rows + row * KEEP_COUNT
    # Rebases the decode-relative ordinals to absolute positions (per request:
    # every selection row of a request shares its pinned prompt length).
    prompt_length = tl.load(prompt_lengths + request)

    threshold = float("inf")
    for start in tl.static_range(0, KEEP_COUNT, BLOCK):
        selected_offset = start + tl.arange(0, BLOCK)
        selected_mask = selected_offset < KEEP_COUNT
        token_index = tl.load(
            row_selected + selected_offset,
            mask=selected_mask,
            other=0,
        )
        # Mask the top-k's -1 pad sentinels so no lane dereferences ``row_scores - 1``.
        selected_valid = selected_mask & (token_index >= 0)
        selected_score = tl.load(
            row_scores + token_index,
            mask=selected_valid,
            other=float("inf"),
        ).to(tl.float32)
        threshold = tl.minimum(threshold, tl.min(selected_score, axis=0))

    row_length = tl.load(selection_row_lengths + row)
    greater_count = 0
    for start in tl.static_range(0, WIDTH, BLOCK):
        token_index = start + tl.arange(0, BLOCK)
        valid = (token_index < WIDTH) & (token_index < row_length)
        score = tl.load(
            row_scores + token_index,
            mask=valid,
            other=float("-inf"),
        ).to(tl.float32)
        greater_count += tl.sum((valid & (score > threshold)).to(tl.int32))

    tie_quota = KEEP_COUNT - greater_count
    output_count = 0
    ties_seen = 0
    for start in tl.static_range(0, WIDTH, BLOCK):
        token_index = start + tl.arange(0, BLOCK)
        valid = (token_index < WIDTH) & (token_index < row_length)
        score = tl.load(
            row_scores + token_index,
            mask=valid,
            other=float("-inf"),
        ).to(tl.float32)
        greater = valid & (score > threshold)
        tied = valid & (score == threshold)
        tied_i32 = tied.to(tl.int32)
        tie_rank = ties_seen + tl.cumsum(tied_i32, axis=0) - tied_i32
        selected = greater | (tied & (tie_rank < tie_quota))
        selected_i32 = selected.to(tl.int32)
        write_offset = output_count + tl.cumsum(selected_i32, axis=0) - selected_i32
        tl.store(
            row_output + write_offset,
            token_index + prompt_length,
            mask=selected,
        )
        output_count += tl.sum(selected_i32)
        ties_seen += tl.sum(tied_i32)


def settle_ties(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    prompts: torch.Tensor,
    provisional: torch.Tensor,
    kept: torch.Tensor,
    *,
    request_count: int,
) -> None:
    """Settle TopK ties into ascending absolute token positions."""
    rows = scores.shape[0] // request_count
    _settle_ties_kernel[(request_count, rows)](
        scores,
        lengths,
        prompts,
        provisional,
        kept,
        WIDTH=scores.shape[1],
        KEEP_COUNT=kept.shape[1],
        SELECTION_ROWS=rows,
    )
