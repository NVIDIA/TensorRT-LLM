# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ZMQ-free Whisper token suppression validation and logits-processor attachment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm.sampling_params import SamplingParams

__all__ = ["MAX_SUPPRESS_TOKEN_IDS", "attach_whisper_suppress_tokens"]

# Bound per-field suppression lists to prevent event-loop stalls and unbounded GPU allocations.
MAX_SUPPRESS_TOKEN_IDS = 4096


def attach_whisper_suppress_tokens(
    sp: SamplingParams,
    suppress_token_ids: Sequence[int],
    begin_suppress_token_ids: Sequence[int],
    *,
    vocab_size: int | None = None,
) -> None:
    """Validate, deduplicate, and attach ``_WhisperSuppressTokensLogitsProcessor`` to ``sp``."""
    if not suppress_token_ids and not begin_suppress_token_ids:
        return
    effective_vocab = (
        vocab_size
        if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0
        else None
    )
    cleaned: list[tuple[int, ...]] = []
    for field_name, raw_tokens in (
        ("suppress_token_ids", suppress_token_ids),
        ("begin_suppress_token_ids", begin_suppress_token_ids),
    ):
        if len(raw_tokens) > MAX_SUPPRESS_TOKEN_IDS:
            raise ValueError(
                f"{field_name} exceeds maximum length of {MAX_SUPPRESS_TOKEN_IDS} (got {len(raw_tokens)})"
            )
        deduped: dict[int, None] = {}
        for raw in raw_tokens:
            token = int(raw)
            if token < 0 or (effective_vocab is not None and token >= effective_vocab):
                raise ValueError(
                    f"{field_name} contains invalid token ID {token} (vocab_size={effective_vocab})"
                )
            deduped[token] = None
        cleaned.append(tuple(deduped))

    from tensorrt_llm._whisper_logits import _WhisperSuppressTokensLogitsProcessor

    proc = _WhisperSuppressTokensLogitsProcessor(
        suppress_token_ids=cleaned[0], begin_suppress_token_ids=cleaned[1]
    )
    existing = getattr(sp, "logits_processor", None)
    if existing is None:
        sp.logits_processor = [proc]
    elif isinstance(existing, list):
        sp.logits_processor = [*existing, proc]
    else:
        sp.logits_processor = [existing, proc]
    sp._begin_suppress_token_ids = ()
