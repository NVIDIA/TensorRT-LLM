# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base Labs Mammoth-1 checkpoint contract validation and prompt rendering."""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import json
import math
import re
import uuid
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

from tensorrt_llm.logger import logger

from .decisions import (
    DecisionRequestError,
    LargePromptEncodeGate,
    ReadQuestion,
    RenderedDecision,
    _check_prompt_token_limit,
    _control_pattern,
    _escape_text,
    _OpenReasoningError,
    _render_text,
    read_added_tokens,
    resolve_template_source,
)
from .resources import RenderResources

# OneJev qev-labels-v2 prompt constants for baselabs/mammoth-1 and baselabs/elephant-1.
MAMMOTH_SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
MAMMOTH_MAX_SEQ_LEN = 16384

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Fixed training-time slot exclusion table from Base Labs OneJev qev-labels-v2
# (qev/prompt.py): these 25 two-letter labels tokenize as two BPE pieces under
# the Qwen3.5 tokenizer and are omitted in fixed order so every subsequent slot
# index matches the checkpoint's trained label assignment.
_NOT_ONE_TOKEN = frozenset(
    {
        "BQ",
        "BZ",
        "CJ",
        "CQ",
        "CZ",
        "DQ",
        "DZ",
        "EJ",
        "EY",
        "FJ",
        "FQ",
        "FV",
        "FZ",
        "GJ",
        "GK",
        "GQ",
        "GZ",
        "HJ",
        "IY",
        "JF",
        "JG",
        "JH",
        "JL",
        "JN",
        "JQ",
    }
)
MAMMOTH_SLOT_LABELS: tuple[str, ...] = tuple(
    list(_LETTERS)
    + [a + b for a in _LETTERS for b in _LETTERS if a + b not in _NOT_ONE_TOKEN][
        : 256 - len(_LETTERS)
    ]
)

_NOUL_DEFAULT_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
_NOUL_DEFAULT_TRUE = "the statement is true / the answer is yes"
_NOUL_DEFAULT_FALSE = "the statement is false / the answer is no"
_CHOICE_DEFAULT_INSTRUCTIONS = "Which option applies to the state?"
_SCORE_DEFAULT_INSTRUCTIONS = "Which level describes the state?"


def load_mammoth_decision_config(path: Path) -> dict[str, Any] | None:
    """Load and validate Mammoth-1 ``modeling_overrides``/``readout.json``, or return ``None``."""
    config_path = path / "config.json"
    readout_path = path / "readout.json"
    if not config_path.is_file():
        return None
    try:
        config_data = json.loads(config_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config_data, dict):
        return None

    overrides = config_data.get("modeling_overrides")
    if not isinstance(overrides, dict):
        return None
    attn = overrides.get("attention")
    if not isinstance(attn, dict):
        return None
    full_attn = attn.get("full_attention", "causal")
    if full_attn == "causal":
        return None
    if full_attn != "block_bidirectional":
        raise ValueError(
            f"unsupported decision checkpoint full_attention mask {full_attn!r}; "
            "expected 'block_bidirectional'"
        )
    linear_attn = attn.get("linear_attention", "causal")
    if linear_attn != "causal":
        raise ValueError(
            f"unsupported decision checkpoint linear_attention mask {linear_attn!r}; "
            "expected 'causal'"
        )

    readout_fields: dict[str, Any] = {}
    if readout_path.is_file():
        try:
            parsed_readout = json.loads(readout_path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"unreadable readout.json configuration: {exc!r}") from exc
        if not isinstance(parsed_readout, dict):
            raise ValueError("unreadable readout.json configuration: expected a JSON object")
        readout_fields = parsed_readout
        if "attention" in readout_fields and readout_fields["attention"] != "noncausal":
            raise ValueError(
                f"readout.json attention {readout_fields['attention']!r} conflicts with "
                "config.json modeling_overrides full_attention='block_bidirectional'"
            )

    readout = overrides.get("readout", readout_fields.get("readout", "slot_lm"))
    if readout != "slot_lm":
        raise ValueError(
            f"unsupported decision checkpoint readout {readout!r}; only 'slot_lm' is supported"
        )

    n_slots = overrides.get("n_slots", readout_fields.get("n_slots", len(MAMMOTH_SLOT_LABELS)))
    if (
        not isinstance(n_slots, int)
        or isinstance(n_slots, bool)
        or n_slots < len(_LETTERS)
        or n_slots > len(MAMMOTH_SLOT_LABELS)
    ):
        raise ValueError(
            f"unsupported decision checkpoint n_slots={n_slots!r}; "
            f"expected an integer in [{len(_LETTERS)}, {len(MAMMOTH_SLOT_LABELS)}]"
        )

    temperatures: dict[str, float] = {}
    calibration_path = path / "calibration.json"
    if calibration_path.is_file():
        try:
            cal_data = json.loads(calibration_path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"unreadable calibration.json: {exc!r}") from exc
        if not isinstance(cal_data, dict):
            raise ValueError("unreadable calibration.json: expected a JSON object")
        raw_temps = cal_data.get("temperatures", {})
        if not isinstance(raw_temps, Mapping):
            raise ValueError("unreadable calibration.json: temperatures must be an object")
        for key, raw_val in raw_temps.items():
            try:
                temp = float(raw_val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"invalid calibration temperature for {key!r}: {raw_val!r}"
                ) from exc
            if not (0.0 < temp < math.inf):
                raise ValueError(
                    f"calibration temperature for {key!r} must be finite and positive, got {temp}"
                )
            temperatures[str(key)] = temp

    return {
        "attention": "block_bidirectional",
        "readout": "slot_lm",
        "n_slots": n_slots,
        "temperatures": temperatures,
        "max_seq_len": MAMMOTH_MAX_SEQ_LEN,
    }


def verify_mammoth_slots(tokenizer: Any, n_slots: int = len(MAMMOTH_SLOT_LABELS)) -> list[int]:
    """Resolve and verify single-token round-trip IDs for Mammoth-1 answer slots."""

    def _one(label: str) -> int | None:
        enc = tokenizer.encode(label, add_special_tokens=False)
        if len(enc) != 1:
            return None
        tid = int(enc[0])
        if tokenizer.decode([tid]) != label:
            return None
        return tid

    base_ids = [_one(letter) for letter in _LETTERS]
    if any(tid is None for tid in base_ids):
        bad = [letter for letter, tid in zip(_LETTERS, base_ids, strict=True) if tid is None]
        raise ValueError(f"Mammoth answer slots {bad} are not single round-trip tokens")
    slot_ids = [tid for tid in base_ids if tid is not None]

    target = min(n_slots, len(MAMMOTH_SLOT_LABELS))
    if target > len(_LETTERS):
        extra_labels = MAMMOTH_SLOT_LABELS[len(_LETTERS) : target]
        extra = [_one(label) for label in extra_labels]
        if all(tid is not None for tid in extra):
            slot_ids.extend(tid for tid in extra if tid is not None)
        else:
            first_bad = next(
                label for label, tid in zip(extra_labels, extra, strict=True) if tid is None
            )
            logger.warning(
                "Mammoth two-letter slot label %r is not a single round-trip token for this "
                "tokenizer; falling back to %d single-letter answer slots.",
                first_bad,
                len(slot_ids),
            )

    if len(set(slot_ids)) != len(slot_ids):
        raise ValueError("Mammoth answer slot tokens collide")
    return slot_ids


def mammoth_temperature(temperatures: Mapping[str, float], kind: str, n_options: int) -> float:
    """Resolve calibrated temperature for ``(kind, n_options)``, defaulting to ``1.0``."""
    if f"{kind}:{n_options}" in temperatures:
        return temperatures[f"{kind}:{n_options}"]
    return temperatures.get(kind, 1.0)


def _render_entry(entry: Any, controls: re.Pattern[str] | None) -> str:
    if entry is None:
        return ""
    if isinstance(entry, str):
        raw = entry.strip()
    else:
        raw = json.dumps(entry, ensure_ascii=False, indent=2)
    return _escape_text(raw, controls)


def _render_state(state: Any, controls: re.Pattern[str] | None) -> str:
    if state is None:
        return ""
    raw = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
    return _escape_text(raw, controls)


def mammoth_state_block(state: Any, controls: re.Pattern[str] | None = None) -> str:
    """Format the shared Mammoth-1 ``<state>`` prefix block."""
    return f"<state>\n{_render_state(state, controls)}\n</state>\n\n"


def mammoth_question_suffix(
    q: ReadQuestion,
    max_slots: int,
    controls: re.Pattern[str] | None = None,
) -> tuple[str, int]:
    """Render one decision question into Mammoth-1's ``qev-labels-v2`` suffix and option count."""
    if q.kind == "noul":
        header = "Question:"
        instructions = _render_entry(q.instructions, controls) or _NOUL_DEFAULT_INSTRUCTIONS
        true_desc = (
            _NOUL_DEFAULT_TRUE
            if q.descriptions[0] is None
            else _render_entry(q.descriptions[0], controls)
        )
        false_desc = (
            _NOUL_DEFAULT_FALSE
            if q.descriptions[1] is None
            else _render_entry(q.descriptions[1], controls)
        )
        names = ["yes", "no"]
        descs = [true_desc, false_desc]
    elif q.kind == "choice":
        header = "Question:"
        instructions = _render_entry(q.instructions, controls) or _CHOICE_DEFAULT_INSTRUCTIONS
        names = [_escape_text(name, controls) for name in q.names]
        descs = [_render_entry(desc, controls) for desc in q.descriptions]
    elif q.kind == "score":
        header = "Rate the state:"
        instructions = _render_entry(q.instructions, controls) or _SCORE_DEFAULT_INSTRUCTIONS
        names = [f"level {i}" for i in range(len(q.descriptions))]
        descs = [_render_entry(desc, controls) for desc in q.descriptions]
    else:
        raise ValueError(f"unsupported decision question kind {q.kind!r}")

    n_options = len(names)
    if n_options > max_slots:
        raise DecisionRequestError(f"This model supports at most {max_slots} choices per question.")

    letters = MAMMOTH_SLOT_LABELS[:n_options]
    lines: list[str] = []
    for letter, name, desc in zip(letters, names, descs, strict=True):
        if desc:
            lines.append(f"{letter}. {name}: {desc}")
        else:
            lines.append(f"{letter}. {name}")
    answer_template = (
        "Answer with one letter: {letters}."
        if n_options <= len(_LETTERS)
        else "Answer with one label: {letters}."
    )
    suffix = (
        f"{header} {instructions}\n\n"
        f"Options:\n"
        + "\n".join(lines)
        + "\n\n"
        + answer_template.format(letters=", ".join(letters))
    )
    return suffix, n_options


def _pick_boundary_sentinel(state_prefix: str, suffix: str) -> str:
    """Return a unique ASCII marker absent from both ``state_prefix`` and ``suffix``."""
    while True:
        marker = f"__MAMMOTH_BLOCK_BOUNDARY_{uuid.uuid4().hex}__"
        if marker not in state_prefix and marker not in suffix:
            return marker


def _split_rendered_boundary(rendered: str, marker: str) -> tuple[str, int]:
    """Strip ``marker`` from ``rendered`` and return ``(clean_text, suffix_start)``."""
    first = rendered.find(marker)
    if first < 0 or rendered.find(marker, first + len(marker)) >= 0:
        raise DecisionRequestError(
            "The chat template did not preserve the state/question boundary for Mammoth."
        )
    clean_text = rendered[:first] + rendered[first + len(marker) :]
    return clean_text, first


def _encode_mammoth_branch(
    tokenizer: Any,
    text: str,
    suffix_start: int,
    *,
    max_prompt_tokens: int | None,
    max_context: int | None,
    standalone_prefix_cache: dict[str, list[int]] | None = None,
) -> tuple[list[int], int]:
    """Tokenize one Mammoth-1 branch and locate its exact Block 0 prefix boundary ``P``."""
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    _check_prompt_token_limit(
        len(ids),
        max_prompt_tokens=max_prompt_tokens,
        max_context=max_context,
    )
    prefix_text = text[:suffix_start]
    prefix_ids = (
        standalone_prefix_cache.get(prefix_text) if standalone_prefix_cache is not None else None
    )
    if prefix_ids is None:
        prefix_ids = [int(t) for t in tokenizer.encode(prefix_text, add_special_tokens=False)]
        if standalone_prefix_cache is not None:
            standalone_prefix_cache[prefix_text] = prefix_ids
    if len(prefix_ids) > 0 and ids[: len(prefix_ids)] == prefix_ids:
        return ids, len(prefix_ids)

    # Fallback matching OneJev's token_layout when a BPE merge straddles suffix_start.
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.get("offset_mapping")
    if offsets is None:
        raise ValueError("cannot determine block_bidirectional prefix boundary for this tokenizer")
    ends = [e for _, e in offsets]
    prefix_len = bisect.bisect_right(ends, suffix_start)
    if prefix_len <= 0 or prefix_len > len(ids):
        raise ValueError(
            f"invalid block_bidirectional prefix boundary {prefix_len} for {len(ids)} tokens"
        )
    return ids, prefix_len


def _mammoth_cache_salt(prefix_token_ids: list[int]) -> str:
    """Derive a per-state cache salt so different states never share bidirectional Block 0 KV."""
    payload = ",".join(str(tid) for tid in prefix_token_ids).encode("ascii")
    return f"mammoth-v1:{hashlib.sha256(payload).hexdigest()[:32]}"


async def render_mammoth_decisions(
    res: RenderResources,
    state: Any,
    questions: list[ReadQuestion],
    slot_ids: list[int],
    *,
    temperatures: Mapping[str, float] | None = None,
    controls: re.Pattern[str] | None = None,
    controls_ready: bool = False,
    max_prompt_tokens: int | None = MAMMOTH_MAX_SEQ_LEN,
    max_context: int | None = MAMMOTH_MAX_SEQ_LEN,
    large_encode_gate: LargePromptEncodeGate | None = None,
) -> AsyncGenerator[RenderedDecision, None]:
    """Render decision questions into Mammoth-1 prompts with Block 0 prefix boundary and salt."""
    if res.use_harmony or res.tokenizer is None:
        raise ValueError(
            "decision scoring requires a tokenizer with an answer-position chat template"
        )
    unavailable = res.extension.decision_unavailable_reason()
    if unavailable is not None:
        raise ValueError(unavailable)
    tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    if not controls_ready:
        added_tokens = read_added_tokens(tokenizer)
        controls = _control_pattern(
            tokenizer,
            template_source=resolve_template_source(res),
            added_tokens=added_tokens,
        )
    state_prefix = await asyncio.to_thread(mammoth_state_block, state, controls)
    temps = temperatures or {}
    salt_by_prefix: dict[tuple[int, ...], str] = {}
    standalone_prefix_cache: dict[str, list[int]] = {}

    for index, q in enumerate(questions):
        try:
            suffix, n_options = await asyncio.to_thread(
                mammoth_question_suffix, q, len(slot_ids), controls
            )
        except DecisionRequestError as exc:
            exc.index = index
            raise
        marker = _pick_boundary_sentinel(state_prefix, suffix)
        body = state_prefix + marker + suffix
        try:
            rendered = await _render_text(res, body, MAMMOTH_SYSTEM_PROMPT)
        except _OpenReasoningError as exc:
            err = DecisionRequestError(
                "The chat template turned reasoning on for this question's text."
            )
            err.index = index
            raise err from exc
        try:
            text, suffix_start = _split_rendered_boundary(rendered, marker)
        except DecisionRequestError as exc:
            exc.index = index
            raise
        try:
            ids, prefix_len = await (
                large_encode_gate.run(
                    text,
                    _encode_mammoth_branch,
                    tokenizer,
                    text,
                    suffix_start,
                    max_prompt_tokens=max_prompt_tokens,
                    max_context=max_context,
                    standalone_prefix_cache=standalone_prefix_cache,
                )
                if large_encode_gate is not None
                else asyncio.to_thread(
                    _encode_mammoth_branch,
                    tokenizer,
                    text,
                    suffix_start,
                    max_prompt_tokens=max_prompt_tokens,
                    max_context=max_context,
                    standalone_prefix_cache=standalone_prefix_cache,
                )
            )
        except DecisionRequestError as exc:
            exc.index = index
            raise
        prefix_ids = ids[:prefix_len]
        prefix_key = tuple(prefix_ids)
        salt = salt_by_prefix.get(prefix_key)
        if salt is None:
            salt = _mammoth_cache_salt(prefix_ids)
            salt_by_prefix[prefix_key] = salt
        yield RenderedDecision(
            token_ids=ids,
            label_ids=list(slot_ids[:n_options]),
            code_indices=None,
            attention_block_prefix_len=prefix_len,
            cache_salt=salt,
            temperature=mammoth_temperature(temps, q.kind, n_options),
        )
