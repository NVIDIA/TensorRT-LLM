# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side row layout of one padded Ultra breakable-prefill step."""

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
    verify: bool,
) -> BreakableStepLayout:
    """Validate the unpadded metadata without reading any device tensor."""
    counts = (num_contexts, num_ctx_tokens, num_seqs, num_tokens)
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Ultra breakable step counts must be nonnegative host integers")
    if num_contexts > num_seqs or num_ctx_tokens > num_tokens:
        raise ValueError("Ultra breakable step context counts exceed the batch")
    if (num_contexts == 0) != (num_ctx_tokens == 0) or num_ctx_tokens < num_contexts:
        raise ValueError("Ultra breakable context requests must each have a positive token count")
    generation_requests = num_seqs - num_contexts
    generation_tokens = num_tokens - num_ctx_tokens
    if generation_requests == 0:
        if generation_tokens:
            raise ValueError("Ultra breakable step has generation tokens without requests")
        width = 0
    else:
        width, remainder = divmod(generation_tokens, generation_requests)
        if remainder or width < 1 or (not verify and width != 1):
            raise ValueError("Ultra breakable generation rows do not match the verify width")
    return BreakableStepLayout(
        num_contexts,
        num_ctx_tokens,
        generation_requests,
        generation_tokens,
        num_tokens,
        width,
    )
