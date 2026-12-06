# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Client-side helper for ``SamplingParams.thinking_token_budget``.

``thinking_budget`` is not part of the ``trtllm.engine.v1`` wire protocol; instead, serving
frontends and offline clients share this client-side monitor and cancel-and-continue helper:

  1. Normal requests stay on the fast path with zero engine-side logits processor (preserving
     in-graph sampling, one-model speculative decoding, and zero custom-engine burden).
  2. As tokens stream in, :class:`ThinkingBudgetMonitor` tracks the active reasoning block
     using the same boundary rules as ``ThinkingBudgetLogitsProcessor`` (starting from
     ``prompt_token_ids + generated_token_ids``).
  3. Only when an open reasoning block reaches ``budget`` tokens without emitting its closing
     tag (``end_tokens``), the caller cancels the in-flight engine request, trims any
     overshoot tokens beyond the budget point, appends the missing suffix of ``end_tokens``,
     and continues generation with a follow-up request whose prompt is
     ``original_prompt + kept_generated_tokens + appended_end_tokens`` and whose remaining
     ``max_tokens`` budget is decremented accordingly.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

__all__ = [
    "BudgetTrigger",
    "ThinkingBudgetController",
    "ThinkingBudgetMonitor",
    "ThinkingBudgetSpec",
    "resolve_thinking_budget_spec",
]


def _find_last_sequence_index(token_ids: Sequence[int], sequence: Sequence[int]) -> int:
    n = len(token_ids)
    m = len(sequence)
    if m == 0 or m > n:
        return -1
    seq_list = list(sequence)
    for idx in range(n - m, -1, -1):
        if list(token_ids[idx : idx + m]) == seq_list:
            return idx
    return -1


def _longest_suffix_prefix_len(token_ids: Sequence[int], sequence: Sequence[int]) -> int:
    max_len = min(len(token_ids), len(sequence) - 1)
    seq_list = list(sequence)
    for length in range(max_len, 0, -1):
        if list(token_ids[-length:]) == seq_list[:length]:
            return length
    return 0


@dataclasses.dataclass(frozen=True)
class ThinkingBudgetSpec:
    """Validated client-side thinking budget parameters."""

    budget: int
    start_tokens: tuple[int, ...]
    end_tokens: tuple[int, ...]


def _get_reasoning_boundary(parser: object, boundary: str) -> str:
    candidates = (
        ("reasoning_start", "CHANNEL_OPEN")
        if boundary == "start"
        else ("reasoning_end", "CHANNEL_CLOSE")
    )
    for attr in candidates:
        value = getattr(parser, attr, None)
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        f"Reasoning parser {type(parser).__name__} does not define a reasoning {boundary} string"
    )


def _encode_boundary_token_ids(tokenizer: object, text: str) -> list[int]:
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    encode_fn = getattr(hf_tok, "encode", None)
    if not callable(encode_fn):
        raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not implement encode()")
    try:
        ids = encode_fn(text, add_special_tokens=False)
    except TypeError:
        ids = encode_fn(text)
    if not isinstance(ids, Sequence):
        raise ValueError(f"Tokenizer encode() returned non-sequence: {type(ids).__name__}")
    return [int(t) for t in ids]


def resolve_thinking_budget_spec(
    sampling_params: object | None,
    tokenizer: object | None,
    *,
    reasoning_parser: str | None = None,
    chat_template_kwargs: Mapping[str, object] | None = None,
) -> ThinkingBudgetSpec | None:
    """Resolve ``sampling_params.thinking_token_budget`` into a :class:`ThinkingBudgetSpec`.

    Returns ``None`` if ``thinking_token_budget`` is unset or ``-1`` (unlimited).
    Raises ``ValueError`` for invalid values or missing ``reasoning_parser`` / ``tokenizer``.
    """
    if sampling_params is None:
        return None
    budget = getattr(sampling_params, "thinking_token_budget", None)
    if budget is None or budget == -1:
        return None
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"thinking_token_budget must be a non-negative int, got {budget!r}")

    parser: object | None = None
    if reasoning_parser:
        from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory

        parser = ReasoningParserFactory.create_reasoning_parser(
            reasoning_parser,
            dict(chat_template_kwargs) if chat_template_kwargs is not None else None,
        )
        if not getattr(parser, "supports_thinking_budget", True):
            raise ValueError(
                f"thinking_token_budget is not supported with the {reasoning_parser} reasoning parser"
            )

    start_ids = getattr(sampling_params, "_thinking_start_token_ids", None)
    end_ids = getattr(sampling_params, "_thinking_end_token_ids", None)
    if start_ids is None or end_ids is None:
        if parser is None:
            raise ValueError("thinking_token_budget requires a configured reasoning_parser")
        if tokenizer is None:
            raise ValueError("thinking_token_budget requires a tokenizer")
        start_ids = _encode_boundary_token_ids(tokenizer, _get_reasoning_boundary(parser, "start"))
        end_ids = _encode_boundary_token_ids(tokenizer, _get_reasoning_boundary(parser, "end"))

    start_t = tuple(int(t) for t in start_ids)
    end_t = tuple(int(t) for t in end_ids)
    if not start_t or not end_t:
        raise ValueError("thinking_budget start_tokens and end_tokens must be non-empty")
    return ThinkingBudgetSpec(budget=int(budget), start_tokens=start_t, end_tokens=end_t)


@dataclasses.dataclass(frozen=True)
class BudgetTrigger:
    """Exact cutoff decision when the active thinking block hits ``budget``."""

    # Number of generated tokens (from the beginning of the current leg) to keep before
    # appending ``append_end_tokens``. Overshoot tokens after ``keep_generated_len`` are dropped.
    keep_generated_len: int
    # Remaining suffix of ``end_tokens`` to inject (handles partial end-tag already emitted).
    append_end_tokens: tuple[int, ...]
    # Number of generated tokens discarded as overshoot in the current step/frame.
    overshoot_tokens: int


class ThinkingBudgetMonitor:
    """Incremental token-level detector for client-side thinking budget enforcement."""

    def __init__(self, spec: ThinkingBudgetSpec, prompt_token_ids: Sequence[int]) -> None:
        self.spec = spec
        self._prompt_len = len(prompt_token_ids)
        self._all_tokens: list[int] = [int(t) for t in prompt_token_ids]

    def check_step(self, new_tokens: Sequence[int]) -> BudgetTrigger | None:
        """Feed newly generated tokens from one step/frame and check if the budget was reached.

        Inspects token-by-token so that if multiple tokens arrive in one frame (speculative
        decoding, stream_interval > 1, or coalesced frames), the cutoff happens at the exact
        first token reaching ``budget`` and the remaining tokens in the batch are counted as
        ``overshoot_tokens``.
        """
        start_seq = self.spec.start_tokens
        end_seq = self.spec.end_tokens
        budget = self.spec.budget
        prev_all_len = len(self._all_tokens)
        gen_before = prev_all_len - self._prompt_len

        for tok in new_tokens:
            self._all_tokens.append(int(tok))
            trigger = self._inspect_prefix(self._all_tokens, start_seq, end_seq, budget)
            if trigger is not None:
                keep_all_len, append_end = trigger
                if keep_all_len < prev_all_len:
                    keep_all_len = prev_all_len
                    start_idx = _find_last_sequence_index(
                        self._all_tokens[:keep_all_len], start_seq
                    )
                    reasoning_start = start_idx + len(start_seq) if start_idx != -1 else 0
                    overlap = _longest_suffix_prefix_len(
                        self._all_tokens[reasoning_start:keep_all_len], end_seq
                    )
                    append_end = end_seq[overlap:]
                keep_gen_len = max(0, keep_all_len - self._prompt_len)
                total_gen_after = gen_before + len(new_tokens)
                overshoot = max(0, total_gen_after - keep_gen_len)
                return BudgetTrigger(
                    keep_generated_len=keep_gen_len,
                    append_end_tokens=append_end,
                    overshoot_tokens=overshoot,
                )
        return None

    def reset_for_continuation(self, full_prompt_token_ids: Sequence[int]) -> None:
        """Reset monitor state for a continuation leg starting from the new extended prompt."""
        self._prompt_len = len(full_prompt_token_ids)
        self._all_tokens = [int(t) for t in full_prompt_token_ids]

    @staticmethod
    def _inspect_prefix(
        tokens: Sequence[int],
        start_seq: tuple[int, ...],
        end_seq: tuple[int, ...],
        budget: int,
    ) -> tuple[int, tuple[int, ...]] | None:
        start_idx = _find_last_sequence_index(tokens, start_seq)
        if start_idx == -1:
            return None
        reasoning_start = start_idx + len(start_seq)
        reasoning_tokens = tokens[reasoning_start:]
        if _find_last_sequence_index(reasoning_tokens, end_seq) != -1:
            return None

        reasoning_len = len(reasoning_tokens)
        partial_end = _longest_suffix_prefix_len(reasoning_tokens, end_seq)

        # If the model is currently mid-way through naturally emitting end_seq:
        #   - Allow natural completion when reasoning_len <= budget and tokens before the
        #     partial end-tag are still < budget, or when no reasoning content preceded the
        #     closing tag yet (before_partial == 0 < budget, so a 3+ token end_seq can still
        #     close naturally on small budgets such as budget=1).
        #   - Trigger and complete end_seq[partial_end:] once tokens before the partial end-tag
        #     reach budget, or once reasoning_len exceeds budget after reasoning content.
        if partial_end > 0:
            before_partial = reasoning_len - partial_end
            if before_partial >= budget:
                return len(tokens), end_seq[partial_end:]
            if reasoning_len <= budget or before_partial == 0:
                return None
            return len(tokens), end_seq[partial_end:]

        # Not mid-way through end_seq: trigger once reasoning_len reaches budget.
        # Compute suffix-prefix overlap on tokens[reasoning_start:cut_len] so any partial
        # closing-tag prefix already present at cut_len is completed rather than duplicated.
        if reasoning_len >= budget:
            cut_len = reasoning_start + budget
            overlap = _longest_suffix_prefix_len(reasoning_tokens[:budget], end_seq)
            return cut_len, end_seq[overlap:]
        return None


ThinkingBudgetController = ThinkingBudgetMonitor
