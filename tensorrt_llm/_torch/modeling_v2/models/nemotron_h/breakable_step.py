# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side row layout of one padded Ultra breakable-prefill step."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class BreakableStepLayout:
    """Actual rows, independent of the common attention-DP capture bucket."""

    context_requests: int
    context_tokens: int
    generation_requests: int
    generation_tokens: int
    active_tokens: int
    verify_width: int


def make_breakable_step_layout(
    num_contexts: int,
    num_ctx_tokens: int,
    num_seqs: int,
    num_tokens: int,
    *,
    runtime_draft_len: int,
    generation_lengths: Sequence[int],
) -> BreakableStepLayout:
    """Validate the unpadded metadata without reading any device tensor."""
    counts = (num_contexts, num_ctx_tokens, num_seqs, num_tokens, runtime_draft_len)
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Ultra breakable step counts must be nonnegative host integers")
    if num_contexts > num_seqs or num_ctx_tokens > num_tokens:
        raise ValueError("Ultra breakable step context counts exceed the batch")
    if (num_contexts == 0) != (num_ctx_tokens == 0) or num_ctx_tokens < num_contexts:
        raise ValueError("Ultra breakable context requests must each have a positive token count")
    generation_requests = num_seqs - num_contexts
    generation_tokens = num_tokens - num_ctx_tokens
    width = runtime_draft_len + 1 if generation_requests else 0
    # Verification reshapes the flat input by request. Even a divisible total
    # can span request boundaries when the individual draft lengths differ.
    if (
        len(generation_lengths) != generation_requests
        or generation_tokens != generation_requests * width
        or any(type(length) is not int or length != width for length in generation_lengths)
    ):
        raise ValueError("Ultra breakable generation rows do not match the verify width")
    return BreakableStepLayout(
        num_contexts,
        num_ctx_tokens,
        generation_requests,
        generation_tokens,
        num_tokens,
        width,
    )
