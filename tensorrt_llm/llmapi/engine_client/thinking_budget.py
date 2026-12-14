# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Client-side thinking-token budget state machine for ``trtllm.engine.v1``."""

from __future__ import annotations

from ..thinking_budget import (
    ThinkingBudgetLogitsProcessor,
    _find_last_sequence_index,
    _longest_suffix_prefix_len,
)


class ThinkingBudget:
    """Track reasoning boundaries in the original prompt and subsequent engine tokens."""

    def __init__(self, config: ThinkingBudgetLogitsProcessor, prompt: list[int]) -> None:
        self._budget = config.thinking_token_budget
        self._start_tokens = list(config.reasoning_start_token_ids)
        self._end_tokens = list(config.reasoning_end_token_ids)
        self._tokens = list(prompt)
        self._emitted = len(prompt)
        start = _find_last_sequence_index(prompt, self._start_tokens)
        end = _find_last_sequence_index(prompt, self._end_tokens)
        self._reasoning_start = (
            start + len(self._start_tokens) if start >= 0 and end <= start else None
        )

    def _partial_end_length(self, start: int, pos: int) -> int:
        tail_start = max(start, pos - len(self._end_tokens) + 1)
        return _longest_suffix_prefix_len(self._tokens[tail_start:pos], self._end_tokens)

    def advance(
        self, tokens: list[int], *, final: bool, terminal: bool = False
    ) -> tuple[int, list[int]]:
        """Return how many buffered tokens to emit and any end-tag suffix to synthesize."""
        previous_len = len(self._tokens)
        self._tokens.extend(tokens)
        closing_through = -1
        for pos in range(previous_len, len(self._tokens) + 1) if tokens else ():
            if pos <= closing_through:
                continue
            if pos > previous_len:
                if self._tokens[max(0, pos - len(self._start_tokens)) : pos] == self._start_tokens:
                    self._reasoning_start = pos
                elif self._tokens[max(0, pos - len(self._end_tokens)) : pos] == self._end_tokens:
                    self._reasoning_start = None
            start = self._reasoning_start
            if start is None or pos - start < self._budget:
                continue
            partial = self._partial_end_length(start, pos)
            if pos - start - partial < self._budget:
                continue

            # A cutoff inside the original prompt cannot discard the prompt's tokens.
            cutoff = max(start + self._budget, min(self._emitted, pos - partial))
            matched = 0
            for actual, expected in zip(
                self._tokens[cutoff : cutoff + len(self._end_tokens)], self._end_tokens
            ):
                if actual != expected:
                    break
                matched += 1
            self._reasoning_start = None
            if matched == len(self._end_tokens):
                closing_through = cutoff + matched
                continue

            keep_through = cutoff + matched
            if terminal and keep_through == len(self._tokens):
                break
            suffix = self._end_tokens[matched:]
            self._tokens[keep_through:] = suffix
            keep = keep_through - self._emitted
            self._emitted = len(self._tokens)
            return keep, suffix

        emit_through = len(self._tokens)
        start = self._reasoning_start
        if not final and start is not None and emit_through - start >= self._budget:
            # A partial end tag may turn into reasoning tokens if its next token
            # fails to match. Hold the uncommitted part until that is known.
            emit_through = max(
                self._emitted, emit_through - self._partial_end_length(start, emit_through)
            )
        keep = emit_through - self._emitted
        self._emitted = emit_through
        return keep, []


__all__ = ["ThinkingBudget"]
