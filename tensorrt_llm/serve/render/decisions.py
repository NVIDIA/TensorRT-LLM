# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render generic generation-model decision questions and resolve candidate labels."""

from __future__ import annotations

import asyncio
import contextvars
import json
import re
import string
import threading
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal, TypeVar

import jinja2
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from tensorrt_llm.inputs.chat_template_guard import validate_chat_template_kwargs
from tensorrt_llm.inputs.utils import (
    apply_chat_template,
    resolve_hf_chat_template,
    uses_tokenizer_native_renderer,
)
from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines
from tensorrt_llm.tokenizer.deepseek_v4 import DeepseekV4Tokenizer
from tensorrt_llm.tokenizer.deepseek_v32 import DeepseekV32Tokenizer
from tensorrt_llm.tokenizer.deepseek_v41 import DeepseekV41Tokenizer

from .chat import _finish, _is_passthrough_model, _template_kwargs, render_conversation
from .resources import RenderResources

_NOUL_YES_VARIANTS = ("yes", "Yes", "YES")
_NOUL_NO_VARIANTS = ("no", "No", "NO")
_PAIR_SAMPLE_LABELS = ("AA", "BB", "CC", "DD")
_PROBE_BODY = "decision probe 7f3a only."
_PROBE_ASSISTANT = "decision answer 9c4e"
_OPEN_REASONING_TAGS = (
    ("<think>", "</think>"),
    ("<mm:think>", "</mm:think>"),
    ("<seed:think>", "</seed:think>"),
    ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
)
_OPEN_REASONING_SET = frozenset(tag for pair in _OPEN_REASONING_TAGS for tag in pair)
_LARGE_PROMPT_ENCODE_CHARS = 1024 * 1024
_MAX_CONCURRENT_LARGE_ENCODES = 2
_T = TypeVar("_T")


class LargePromptEncodeGate:
    """Cap concurrent large-prompt worker encodes per frontend, releasing on worker exit."""

    def __init__(
        self,
        *,
        max_concurrent: int = _MAX_CONCURRENT_LARGE_ENCODES,
        min_chars: int = _LARGE_PROMPT_ENCODE_CHARS,
    ) -> None:
        self._max_concurrent = max_concurrent
        self._min_chars = min_chars
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sem: asyncio.Semaphore | None = None

    def _semaphore(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        if self._sem is None or self._loop is not loop:
            self._loop = loop
            self._sem = asyncio.Semaphore(self._max_concurrent)
        return self._sem

    async def run(self, text: str, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        """Run ``fn(*args, **kwargs)`` on the executor, gating prompts over ``min_chars``."""
        if len(text) <= self._min_chars:
            return await asyncio.to_thread(fn, *args, **kwargs)
        loop = asyncio.get_running_loop()
        sem = self._semaphore(loop)
        await sem.acquire()
        cancelled = threading.Event()
        ctx = contextvars.copy_context()

        def _worker() -> _T:
            if cancelled.is_set():
                raise asyncio.CancelledError
            return fn(*args, **kwargs)

        def _run_in_context() -> _T:
            return ctx.run(_worker)

        try:
            fut: asyncio.Future[_T] = loop.run_in_executor(None, _run_in_context)
        except BaseException:
            sem.release()
            raise

        def _on_done(done_fut: asyncio.Future[_T]) -> None:
            sem.release()
            if cancelled.is_set() and not done_fut.cancelled():
                try:
                    done_fut.exception()
                except asyncio.CancelledError:
                    pass

        fut.add_done_callback(_on_done)
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            cancelled.set()
            if fut.done() and not fut.cancelled():
                try:
                    fut.exception()
                except asyncio.CancelledError:
                    pass
            raise


class DecisionRequestError(ValueError):
    """A request this deployment cannot answer as sent.

    ``index`` is the position of the question that caused it, when known, and ``question`` is
    that question's name or parameter path in the client's protocol.
    """

    def __init__(self, message: str, *, context_length: bool = False) -> None:
        super().__init__(message)
        self.context_length = context_length
        self.index: int | None = None
        self.question: str | None = None


class _OpenReasoningError(ValueError):
    """Raised when a rendered prompt leaves a reasoning block open at the answer position."""


def _context_length_exceeded_message(max_context: int, num_tokens: int) -> str:
    return (
        f"This model's maximum context length is {max_context} tokens. "
        f"However, your messages resulted in {num_tokens} tokens. "
        "Please reduce the length of the messages."
    )


def _is_control_marker(token: str) -> bool:
    return (
        len(token) > 2
        and not token[0].isalnum()
        and token[0] != "\\"
        and not any(c.isspace() for c in token)
    )


def read_added_tokens(tokenizer: Any) -> dict[str, tuple[int, bool]]:
    """Return ``{token: (id, is_special)}`` with at most one read of ``added_tokens_decoder``."""
    result: dict[str, tuple[int, bool]] = {}
    try:
        decoder = getattr(tokenizer, "added_tokens_decoder", None)
    except NotImplementedError:
        decoder = None
    if isinstance(decoder, Mapping) and decoder:
        for tid, added in decoder.items():
            content = getattr(added, "content", None)
            if isinstance(content, str):
                result[content] = (int(tid), bool(getattr(added, "special", False)))
    for token, tid in tokenizer.get_added_vocab().items():
        if isinstance(token, str) and token not in result:
            result[token] = (int(tid), True)
    return result


def added_vocab_ids(
    tokenizer: Any,
    *,
    added_tokens: Mapping[str, tuple[int, bool]] | None = None,
) -> frozenset[int]:
    """Return the set of added-vocabulary token IDs for ``tokenizer``."""
    tokens = read_added_tokens(tokenizer) if added_tokens is None else added_tokens
    return frozenset(tid for tid, _ in tokens.values())


def resolve_template_source(res: RenderResources) -> str | None:
    """Return the Jinja chat template string when inspectable, or ``None`` for Python renderers."""
    if res.tokenizer is None or isinstance(
        res.tokenizer, (DeepseekV32Tokenizer, DeepseekV4Tokenizer, DeepseekV41Tokenizer)
    ):
        return None
    tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    if uses_tokenizer_native_renderer(tokenizer, res.processor, res.default_chat_template):
        return None
    try:
        template = resolve_hf_chat_template(
            tokenizer, res.processor, res.default_chat_template, None
        )
    except (ValueError, TypeError):
        return None
    return template if isinstance(template, str) else None


def _render_trie(root: dict[str, Any]) -> str:
    rendered: dict[int, str] = {}
    stack: list[tuple[dict[str, Any], bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if "" in node:
            rendered[id(node)] = ""
            continue
        if not ready:
            stack.append((node, True))
            for ch in sorted(node):
                sub = node[ch]
                if "" not in sub:
                    stack.append((sub, False))
            continue
        leaves: list[str] = []
        branches: list[str] = []
        for ch in sorted(node):
            sub = node[ch]
            if "" in sub:
                leaves.append(ch)
            else:
                branches.append(re.escape(ch) + rendered[id(sub)])
        if len(leaves) == 1:
            branches.append(re.escape(leaves[0]))
        elif len(leaves) > 1:
            branches.append("[" + "".join(re.escape(c) for c in leaves) + "]")
        rendered[id(node)] = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    return rendered[id(root)]


def _build_trie_regex(tails: Iterable[str]) -> str:
    root: dict[str, Any] = {}
    for tail in tails:
        if not tail:
            continue
        node = root
        for ch in tail:
            if "" in node:
                break
            node = node.setdefault(ch, {})
        else:
            node.clear()
            node[""] = None
    return _render_trie(root)


def _should_escape_marker(token: str, is_special: bool, template_source: str | None) -> bool:
    if not _is_control_marker(token):
        return False
    if (
        template_source is None
        or is_special
        or token in _OPEN_REASONING_SET
        or token.startswith(("<|", "<｜"))
    ):
        return True
    return token in template_source


def _control_pattern(
    tokenizer: Any,
    *,
    template_source: str | None = None,
    added_tokens: Mapping[str, tuple[int, bool]] | None = None,
) -> re.Pattern[str] | None:
    """Match the start of each added control-marker token, such as ``<|im_end|>`` or ``[INST]``.

    Markers are punctuation-prefixed, whitespace-free added tokens. When ``template_source`` is
    available, non-special added tokens outside ``_OPEN_REASONING_SET`` and pipe-framed control
    delimiters (``<|...|>``) that do not appear in the chat template (such as Gemma's HTML tags)
    are left untouched.
    """
    tokens = read_added_tokens(tokenizer) if added_tokens is None else added_tokens
    rests: dict[str, set[str]] = {}
    for token, (_tid, is_special) in tokens.items():
        if _should_escape_marker(token, is_special, template_source):
            rests.setdefault(token[0], set()).add(token[1:])
    if not rests:
        return None
    return re.compile(
        "|".join(
            re.escape(first) + r"\\*(?=" + _build_trie_regex(tails) + ")"
            for first, tails in sorted(rests.items())
        )
    )


def control_marker_token_ids(
    tokenizer: Any,
    *,
    template_source: str | None = None,
    extra_eos_ids: Iterable[int] = (),
    added_tokens: Mapping[str, tuple[int, bool]] | None = None,
) -> dict[int, str]:
    """Return escaped control-marker token IDs, excluding BOS/EOS/PAD/UNK and ``extra_eos_ids``."""
    tokens = read_added_tokens(tokenizer) if added_tokens is None else added_tokens
    standard_specials = {
        tid
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
        if (tid := getattr(tokenizer, attr, None)) is not None
    }
    standard_specials.update(extra_eos_ids)
    return {
        tid: token
        for token, (tid, is_special) in tokens.items()
        if _should_escape_marker(token, is_special, template_source)
        and tid not in standard_specials
    }


def _escape_text(text: str, controls: re.Pattern[str] | None) -> str:
    """Quote punctuation-prefixed, whitespace-free added marker tokens in client text.

    A backslash after the marker's first character, plus any backslashes already there, keeps
    distinct inputs distinct so those control markers cannot encode as added tokens. Added tokens
    that start with alphanumerics or contain spaces are outside this escape.
    """
    return text if controls is None else controls.sub(lambda match: match[0] + "\\", text)


@dataclass
class ReadQuestion:
    kind: Literal["noul", "choice", "score"]
    instructions: Any
    names: list[str]
    descriptions: list[Any]


def _text(value: Any, *, compact: bool = True) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":") if compact else None)


def _format_escaped(value: Any, controls: re.Pattern[str] | None, *, compact: bool = True) -> str:
    return _escape_text(_text(value, compact=compact), controls)


def _generic_body(
    state_text: str,
    q: ReadQuestion,
    labels: list[str],
    controls: re.Pattern[str] | None = None,
) -> str:
    instruction = "" if q.instructions is None else _format_escaped(q.instructions, controls)
    lines = [state_text, ""]
    if q.kind == "noul":
        lines.append(
            f"Is the following true? {instruction}" if instruction else "Is the following true?"
        )
        lines.extend(
            f"{label}: {_escape_text(raw_desc, controls)}"
            for label, desc in zip(labels, q.descriptions, strict=True)
            if desc is not None and (raw_desc := _text(desc))
        )
        lines.append("Answer with yes or no only.")
    else:
        if instruction:
            lines.append(f"Question: {instruction}")
        if q.kind == "score":
            lines.extend(
                f"{label}: {_format_escaped(desc, controls)}"
                for label, desc in zip(labels, q.descriptions, strict=True)
            )
            lines.append("Answer with the number of one level only.")
        else:
            for label, name, desc in zip(labels, q.names, q.descriptions, strict=True):
                item = f"{label}: {_escape_text(name, controls)}"
                if desc is not None and (raw_desc := _text(desc)):
                    item += f" - {_escape_text(raw_desc, controls)}"
                lines.append(item)
            lines.append("Answer with the letter of one option only.")
    return "\n".join(lines)


def _boundary(
    tokenizer: Any,
    text: str,
    ids: list[int],
    *,
    added_ids: frozenset[int] | None = None,
) -> tuple[str, list[int]]:
    """After the last added token, a tokenizer can often check a short independent suffix."""
    added = added_ids if added_ids is not None else frozenset(tokenizer.get_added_vocab().values())
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] in added:
            marker = tokenizer.convert_ids_to_tokens(ids[i])
            start = text.rfind(marker)
            if start >= 0:
                suffix = text[start + len(marker) :]
                if tokenizer.encode(suffix, add_special_tokens=False) == ids[i + 1 :]:
                    return suffix, ids[i + 1 :]
            break
    return text, ids


def _single_token(tokenizer: Any, prefix: str, ids: list[int], label: str) -> int | None:
    full = tokenizer.encode(prefix + label, add_special_tokens=False)
    if len(full) == len(ids) + 1 and full[:-1] == ids:
        return full[-1]
    return None


def _extended_token(
    tokenizer: Any,
    prefix: str,
    ids: list[int],
    leading_ids: tuple[int, ...],
    rendered_label: str,
) -> int | None:
    full = tokenizer.encode(prefix + rendered_label, add_special_tokens=False)
    expected = ids + list(leading_ids)
    if len(full) == len(expected) + 1 and full[:-1] == expected:
        token = full[-1]
        if token != getattr(tokenizer, "unk_token_id", None):
            return token
    return None


def _check_prompt_token_limit(
    num_tokens: int,
    *,
    max_prompt_tokens: int | None,
    max_context: int | None,
) -> None:
    if max_prompt_tokens is not None and num_tokens > max_prompt_tokens:
        reported = max_context if max_context is not None else max_prompt_tokens
        raise DecisionRequestError(
            _context_length_exceeded_message(reported, num_tokens),
            context_length=True,
        )


def _read_labels(
    tokenizer: Any,
    text: str,
    labels: list[str],
    ids: list[int] | None = None,
    *,
    leading_ids: tuple[int, ...] = (),
    rendered_labels: dict[str, str] | None = None,
    added_ids: frozenset[int] | None = None,
    max_prompt_tokens: int | None = None,
    max_context: int | None = None,
) -> tuple[list[int], list[int]]:
    if ids is None:
        ids = tokenizer.encode(text, add_special_tokens=False)
    _check_prompt_token_limit(
        len(ids) + len(leading_ids),
        max_prompt_tokens=max_prompt_tokens,
        max_context=max_context,
    )
    prefix, tail = _boundary(tokenizer, text, ids, added_ids=added_ids)
    label_ids: list[int] = []
    for label in labels:
        rendered = rendered_labels[label] if rendered_labels and label in rendered_labels else label
        token = (
            _extended_token(tokenizer, prefix, tail, leading_ids, rendered)
            if leading_ids or rendered_labels is not None
            else _single_token(tokenizer, prefix, tail, rendered)
        )
        if token is None or token in label_ids:
            raise ValueError(
                f"answer label {label!r} does not add one distinct token to this prompt"
            )
        label_ids.append(token)
    return ids + list(leading_ids), label_ids


def _read_noul_groups(
    tokenizer: Any,
    text: str,
    *,
    leading_ids: tuple[int, ...],
    rendered_labels: dict[str, str],
    added_ids: frozenset[int] | None = None,
    max_prompt_tokens: int | None = None,
    max_context: int | None = None,
) -> tuple[list[int], list[int], list[list[int]]]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    _check_prompt_token_limit(
        len(ids) + len(leading_ids),
        max_prompt_tokens=max_prompt_tokens,
        max_context=max_context,
    )
    prefix, tail = _boundary(tokenizer, text, ids, added_ids=added_ids)
    groups: list[list[int]] = []
    seen: set[int] = set()
    for variants in (_NOUL_YES_VARIANTS, _NOUL_NO_VARIANTS):
        group = []
        for variant in variants:
            if variant not in rendered_labels:
                continue
            token = _extended_token(tokenizer, prefix, tail, leading_ids, rendered_labels[variant])
            if token is not None and token not in seen and token not in group:
                group.append(token)
        if not group:
            raise ValueError("yes/no answer labels do not resolve to distinct single tokens")
        seen.update(group)
        groups.append(group)
    flat_ids = [tid for group in groups for tid in group]
    return ids + list(leading_ids), flat_ids, groups


def _pair_labels(
    tokenizer: Any,
    probe: str,
    count: int,
    *,
    leading_ids: tuple[int, ...] = (),
    label_prefix: str = "",
    added_ids: frozenset[int] | None = None,
) -> list[str]:
    ids = tokenizer.encode(probe, add_special_tokens=False)
    prefix, tail = _boundary(tokenizer, probe, ids, added_ids=added_ids)
    labels: list[str] = []
    tokens: set[int] = set()
    for pair in product(string.ascii_uppercase, repeat=2):
        label = "".join(pair)
        rendered = f"{label_prefix}{label}"
        token = (
            _extended_token(tokenizer, prefix, tail, leading_ids, rendered)
            if leading_ids or label_prefix
            else _single_token(tokenizer, prefix, tail, label)
        )
        if (
            token is not None
            and token != getattr(tokenizer, "unk_token_id", None)
            and token not in tokens
        ):
            labels.append(label)
            tokens.add(token)
        if len(labels) == count:
            return labels
    raise DecisionRequestError(f"This model supports at most {len(labels)} choices per question.")


@dataclass(frozen=True)
class _ProbedKind:
    leading_ids: tuple[int, ...]
    rendered: dict[str, str]
    label_prefix: str = ""


def _common_suffix_len(seqs: list[Any], *, max_len: int) -> int:
    limit = min(max_len, *(len(s) for s in seqs))
    length = 0
    while length < limit:
        idx = -(length + 1)
        val = seqs[0][idx]
        if all(s[idx] == val for s in seqs[1:]):
            length += 1
        else:
            break
    return length


def _common_prefix_len(seqs: list[Any], *, max_len: int) -> int:
    limit = min(max_len, *(len(s) for s in seqs))
    length = 0
    while length < limit:
        val = seqs[0][length]
        if all(s[length] == val for s in seqs[1:]):
            length += 1
        else:
            break
    return length


def _analyze_probe_outputs(
    tokenizer: Any,
    base_text: str,
    labels: list[str],
    full_texts: list[str | None],
    *,
    added_ids: frozenset[int] | None = None,
) -> _ProbedKind:
    fallback = _ProbedKind(leading_ids=(), rendered={label: label for label in labels})
    if len(labels) < 2:
        return fallback
    if any(ft is None or not ft.startswith(base_text) for ft in full_texts):
        return fallback
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    full_ids_list = [
        tokenizer.encode(ft, add_special_tokens=False) for ft in full_texts if ft is not None
    ]
    if any(
        len(fids) <= len(base_ids) or fids[: len(base_ids)] != base_ids for fids in full_ids_list
    ):
        return fallback

    id_suffixes = [fids[len(base_ids) :] for fids in full_ids_list]
    text_suffixes = [ft[len(base_text) :] for ft in full_texts if ft is not None]

    min_id_len = min(len(s) for s in id_suffixes)
    trailing_id_len = _common_suffix_len(id_suffixes, max_len=min_id_len - 1)
    trimmed_ids = [s[:-trailing_id_len] if trailing_id_len else s for s in id_suffixes]

    min_trimmed_len = min(len(s) for s in trimmed_ids)
    leading_id_len = _common_prefix_len(trimmed_ids, max_len=min_trimmed_len - 1)
    leading_ids = tuple(trimmed_ids[0][:leading_id_len])

    min_text_len = min(len(ts) for ts in text_suffixes)
    trailing_text_len = _common_suffix_len(text_suffixes, max_len=min_text_len - 1)
    trimmed_texts = [ts[:-trailing_text_len] if trailing_text_len else ts for ts in text_suffixes]

    base_prefix, base_tail = _boundary(tokenizer, base_text, base_ids, added_ids=added_ids)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    rendered: dict[str, str] = {}
    label_prefixes: set[str] = set()
    for label, rt, tids in zip(labels, trimmed_texts, trimmed_ids, strict=True):
        core = tids[leading_id_len:]
        if len(core) != 1 or (unk_id is not None and core[0] == unk_id):
            continue
        if tokenizer.encode(base_prefix + rt, add_special_tokens=False) == base_tail + tids:
            rendered[label] = rt
            if rt.endswith(label):
                label_prefixes.add(rt[: len(rt) - len(label)])
    if not rendered:
        return fallback
    common_label_prefix = next(iter(label_prefixes)) if len(label_prefixes) == 1 else ""
    return _ProbedKind(
        leading_ids=leading_ids,
        rendered=rendered,
        label_prefix=common_label_prefix,
    )


@dataclass
class RenderedDecision:
    token_ids: list[int]
    label_ids: list[int]
    code_indices: list[int] | None
    label_groups: list[list[int]] | None = None


def _decision_template_kwargs(res: RenderResources) -> tuple[dict[str, Any], list[str]]:
    extra = res.extension.decision_chat_template_kwargs()
    kwargs: dict[str, Any] = {"enable_thinking": False, "thinking": False, **extra}
    return kwargs, sorted(extra)


def _check_answer_boundary(text: str, body: str) -> None:
    parts = text.rsplit(body, 1)
    if len(parts) == 1:
        parts = text.rsplit(body.strip(), 1)
    if len(parts) > 1:
        tail = parts[-1]
        for open_tag, close_tag in _OPEN_REASONING_TAGS:
            if tail.rfind(open_tag) > tail.rfind(close_tag):
                raise _OpenReasoningError(
                    "the chat template leaves reasoning open at the answer position"
                )
        return
    # When a template edits the body (for example stripping /no_think), anchor on the closing line.
    closing = body.rstrip().rsplit("\n", 1)[-1]
    if closing:
        closing_parts = text.rsplit(closing, 1)
        if len(closing_parts) > 1:
            tail = closing_parts[-1]
            for open_tag, close_tag in _OPEN_REASONING_TAGS:
                if tail.rfind(open_tag) > tail.rfind(close_tag):
                    raise _OpenReasoningError(
                        "the chat template leaves reasoning open at the answer position"
                    )
            return
    stripped = text.rstrip()
    for open_tag, _ in _OPEN_REASONING_TAGS:
        if stripped.endswith(open_tag):
            raise _OpenReasoningError(
                "the chat template leaves reasoning open at the answer position"
            )


def _render_probe_sync(
    res: RenderResources,
    body: str = _PROBE_BODY,
    *,
    system: str = "",
    assistant_content: str | None = None,
) -> str:
    conversation: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    conversation.append({"role": "user", "content": body})
    if assistant_content is not None:
        conversation.append({"role": "assistant", "content": assistant_content})
    add_generation_prompt = assistant_content is None
    kwargs, injected = _decision_template_kwargs(res)
    if isinstance(res.tokenizer, (DeepseekV32Tokenizer, DeepseekV4Tokenizer, DeepseekV41Tokenizer)):
        ds_conversation = [{**msg, "media": []} for msg in conversation]
        rendered = apply_chat_template(
            **_template_kwargs(
                res,
                conversation=ds_conversation,
                mm_placeholder_counts=[{} for _ in ds_conversation],
                add_generation_prompt=add_generation_prompt,
                tools=None,
                documents=None,
                chat_template=None,
                chat_template_kwargs=kwargs,
                injected_chat_template_kwargs=injected or None,
                enable_tokenize=False,
            )
        )
    else:
        tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
        if uses_tokenizer_native_renderer(tokenizer, res.processor, res.default_chat_template):
            rendered = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        else:
            hf_chat_template = resolve_hf_chat_template(
                tokenizer, res.processor, res.default_chat_template, None
            )
            if hf_chat_template is None:
                raise ValueError("No chat template found for the given tokenizer.")
            validate_chat_template_kwargs(hf_chat_template, kwargs, injected_keys=injected or None)
            if res.model_type in ("kimi_k3", "kimi_linear") and callable(
                getattr(tokenizer, "_encode_chat_segments", None)
            ):
                rendered = PreTrainedTokenizerBase.apply_chat_template(
                    tokenizer,
                    conversation=conversation,
                    tokenize=False,
                    return_dict=False,
                    add_generation_prompt=add_generation_prompt,
                    chat_template=hf_chat_template,
                    **kwargs,
                )
            else:
                rendered = tokenizer.apply_chat_template(
                    conversation=conversation,
                    tokenize=False,
                    return_dict=False,
                    add_generation_prompt=add_generation_prompt,
                    chat_template=hf_chat_template,
                    **kwargs,
                )
    finished = _finish(
        res,
        rendered,
        forced_prefix=None,
        tokenize=False,
        add_special_tokens=False,
        truncate_prompt_tokens=None,
        encode_rendered=None,
    )
    text = finished.text
    if text is None:
        raise ValueError("decision scoring requires a losslessly tokenizable chat template")
    if assistant_content is None:
        _check_answer_boundary(text, body)
        if body not in text:
            raise ValueError("the chat template dropped plain text user content")
    elif assistant_content not in text:
        raise ValueError("the chat template dropped plain text assistant content")
    return text


def probe_decision_template(
    res: RenderResources,
    *,
    check_assistant_turn: bool = True,
    system: str = "",
) -> None:
    """Verify synchronously at mount time that the model's tokenizer and template can serve decisions.

    Args:
        res: Server rendering resources.
        check_assistant_turn: Whether to also verify that the template renders a plain-text
            assistant turn (required for generation-logit label probing).
        system: Optional fixed system message sent by the readout on every request.

    Raises:
        ValueError: If the model, tokenizer, or chat template cannot serve first-token decisions.
    """
    if res.use_harmony:
        raise ValueError("Harmony checkpoints are not supported")
    unavailable = res.extension.decision_unavailable_reason()
    if unavailable is not None:
        raise ValueError(unavailable)
    try:
        if _is_passthrough_model(res):
            raise ValueError(
                "this model renders its prompt in its input processor, which decision reads skip"
            )
    except ImportError as exc:
        raise ValueError(f"unable to inspect model content format: {exc}") from exc
    if res.tokenizer is None:
        raise ValueError("decision scoring requires a tokenizer")
    tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise ValueError(
            "decision scoring requires a Hugging Face tokenizer with an answer-position template"
        )
    if not callable(getattr(tokenizer, "get_added_vocab", None)):
        raise ValueError("decision scoring requires a tokenizer with get_added_vocab()")
    _render_probe_sync(res, _PROBE_BODY, system=system)
    if check_assistant_turn:
        _render_probe_sync(res, _PROBE_BODY, system=system, assistant_content=_PROBE_ASSISTANT)


async def _render_messages(
    res: RenderResources,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> str | None:
    conversation, media, counts, *_ = parse_chat_messages_coroutines(
        messages, res.hf_config, res.multimodal_server_config, resolve_media=False
    )
    await media
    kwargs, injected = _decision_template_kwargs(res)
    rendered = await render_conversation(
        res,
        conversation=conversation,
        mm_placeholder_counts=counts,
        add_generation_prompt=add_generation_prompt,
        chat_template_kwargs=kwargs,
        injected_chat_template_kwargs=injected or None,
        # The readouts need the prompt as text, and client text is escaped before it gets here
        # (``_escape_text``); encoding control-token text as text would return token ids.
        control_tokens_as_text=False,
    )
    return rendered.text


async def _render_text(res: RenderResources, body: str, system: str) -> str:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": body})
    text = await _render_messages(res, messages, add_generation_prompt=True)
    if text is None:
        raise ValueError("decision scoring requires a losslessly tokenizable chat template")
    _check_answer_boundary(text, body)
    return text


async def _probe_kind(
    res: RenderResources,
    tokenizer: Any,
    cache: dict[str, Any],
    kind_key: str,
    labels: list[str],
    *,
    added_ids: frozenset[int] | None = None,
) -> _ProbedKind:
    cached = cache.get(kind_key)
    if cached is not None:
        return cached
    base_text = cache.get("_probe_base")
    if base_text is None:
        base_text = await _render_text(res, _PROBE_BODY, "")
        cache["_probe_base"] = base_text
    try:
        full_texts = [
            await _render_messages(
                res,
                [{"role": "user", "content": _PROBE_BODY}, {"role": "assistant", "content": label}],
                add_generation_prompt=False,
            )
            for label in labels
        ]
    except (ValueError, TypeError, jinja2.TemplateError):
        probed = _ProbedKind(leading_ids=(), rendered={label: label for label in labels})
        cache[kind_key] = probed
        return probed
    probed = await asyncio.to_thread(
        _analyze_probe_outputs,
        tokenizer,
        base_text,
        labels,
        full_texts,
        added_ids=added_ids,
    )
    cache[kind_key] = probed
    return probed


async def render_generation_decisions(
    res: RenderResources,
    state: Any,
    questions: list[ReadQuestion],
    label_cache: dict[str, Any] | None = None,
    *,
    controls: re.Pattern[str] | None = None,
    controls_ready: bool = False,
    added_ids: frozenset[int] | None = None,
    max_prompt_tokens: int | None = None,
    max_context: int | None = None,
    large_encode_gate: LargePromptEncodeGate | None = None,
) -> AsyncGenerator[RenderedDecision, None]:
    """Render decision questions for first-token generation-logit readout.

    Args:
        res: Rendering resources (tokenizer, chat template, model config, serving extension).
        state: Shared evidence text or JSON value serialized and escaped once per request.
        questions: Normalized decision questions in request order.
        label_cache: Optional per-server cache for template-probed label tokens.
        controls: Optional precompiled control-marker escape pattern.
        controls_ready: Whether ``controls`` was already precomputed for this server.
        added_ids: Optional precomputed set of added-vocabulary token IDs.
        max_prompt_tokens: Optional prompt token budget enforced before label discovery.
        max_context: Optional context length reported in context-length errors.
        large_encode_gate: Optional per-frontend concurrency gate for prompts over 1 MiB.

    Yields:
        A :class:`RenderedDecision` for each question in request order.
    """
    if res.use_harmony or res.tokenizer is None:
        raise ValueError(
            "decision scoring requires a tokenizer with an answer-position chat template"
        )
    unavailable = res.extension.decision_unavailable_reason()
    if unavailable is not None:
        raise ValueError(unavailable)
    tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    if not controls_ready or added_ids is None:
        added_tokens = read_added_tokens(tokenizer)
        if not controls_ready:
            controls = _control_pattern(
                tokenizer,
                template_source=resolve_template_source(res),
                added_tokens=added_tokens,
            )
        if added_ids is None:
            added_ids = added_vocab_ids(tokenizer, added_tokens=added_tokens)
    state_text = await asyncio.to_thread(_format_escaped, state, controls, compact=True)
    cache = label_cache if label_cache is not None else {}

    for index, q in enumerate(questions):
        try:
            labels = q.names
            if q.kind == "noul":
                probed = await _probe_kind(
                    res,
                    tokenizer,
                    cache,
                    "noul",
                    [*_NOUL_YES_VARIANTS, *_NOUL_NO_VARIANTS],
                    added_ids=added_ids,
                )
            elif q.kind == "score":
                probed = await _probe_kind(
                    res,
                    tokenizer,
                    cache,
                    "score",
                    [str(i) for i in range(10)],
                    added_ids=added_ids,
                )
            else:
                count = len(q.names)
                if count > len(string.ascii_uppercase):
                    probed = await _probe_kind(
                        res,
                        tokenizer,
                        cache,
                        "choice_pair",
                        list(_PAIR_SAMPLE_LABELS),
                        added_ids=added_ids,
                    )
                    pair_labels: list[str] = cache.get("_pair_labels", [])
                    if len(pair_labels) < count:
                        probe = cache.get("_probe_base")
                        if probe is None:
                            probe = await _render_text(res, _PROBE_BODY, "")
                            cache["_probe_base"] = probe
                        computed_pairs = await asyncio.to_thread(
                            _pair_labels,
                            tokenizer,
                            probe,
                            count,
                            leading_ids=probed.leading_ids,
                            label_prefix=probed.label_prefix,
                            added_ids=added_ids,
                        )
                        if len(computed_pairs) > len(cache.get("_pair_labels", ())):
                            cache["_pair_labels"] = computed_pairs
                        pair_labels = cache["_pair_labels"]
                    labels = pair_labels[:count]
                else:
                    probed = await _probe_kind(
                        res,
                        tokenizer,
                        cache,
                        "choice_single",
                        list(string.ascii_uppercase),
                        added_ids=added_ids,
                    )
                    labels = list(string.ascii_uppercase[:count])
            body = await asyncio.to_thread(_generic_body, state_text, q, labels, controls)
        except DecisionRequestError as exc:
            exc.index = index
            raise

        try:
            text = await _render_text(res, body, "")
        except _OpenReasoningError as exc:
            err = DecisionRequestError(
                "The chat template turned reasoning on for this question's text."
            )
            err.index = index
            raise err from exc

        try:
            if q.kind == "noul":
                noul_kwargs: dict[str, Any] = {
                    "leading_ids": probed.leading_ids,
                    "rendered_labels": probed.rendered,
                    "added_ids": added_ids,
                    "max_prompt_tokens": max_prompt_tokens,
                    "max_context": max_context,
                }
                ids, label_ids, label_groups = await (
                    large_encode_gate.run(text, _read_noul_groups, tokenizer, text, **noul_kwargs)
                    if large_encode_gate is not None
                    else asyncio.to_thread(_read_noul_groups, tokenizer, text, **noul_kwargs)
                )
                yield RenderedDecision(ids, label_ids, None, label_groups=label_groups)
            else:
                wide_choice = q.kind == "choice" and len(q.names) > len(string.ascii_uppercase)
                rendered_map = (
                    {label: f"{probed.label_prefix}{label}" for label in labels}
                    if wide_choice
                    else probed.rendered
                )
                label_kwargs: dict[str, Any] = {
                    "leading_ids": probed.leading_ids,
                    "rendered_labels": rendered_map,
                    "added_ids": added_ids,
                    "max_prompt_tokens": max_prompt_tokens,
                    "max_context": max_context,
                }
                ids, label_ids = await (
                    large_encode_gate.run(
                        text, _read_labels, tokenizer, text, labels, **label_kwargs
                    )
                    if large_encode_gate is not None
                    else asyncio.to_thread(_read_labels, tokenizer, text, labels, **label_kwargs)
                )
                yield RenderedDecision(ids, label_ids, None)
        except ValueError as exc:
            if isinstance(exc, DecisionRequestError):
                exc.index = index
                raise
            err = DecisionRequestError(
                f"This model cannot encode the answer labels for {q.kind!r} questions."
            )
            err.index = index
            raise err from exc
