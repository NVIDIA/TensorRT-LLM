# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend postprocessing process pool for trtllm.engine.v1 (sharded by handle/request_id)."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import enum
import hashlib
import importlib
import inspect
import logging
import multiprocessing
import multiprocessing.context
import multiprocessing.process
import multiprocessing.queues
import os
import queue
import sys
import time
import traceback
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypeVar, cast

from .postproc_dispatch import PostprocResultView, postprocess_step

if TYPE_CHECKING:
    from tensorrt_llm.executor.postprocessor_hook import PostProcessorHook
    from tensorrt_llm.serve.detokenize import IncrementalDetokenizer, StopMatch
    from tensorrt_llm.tokenizer import TransformersTokenizer

_T = TypeVar("_T")


class _PostprocParamsLike(Protocol):
    @property
    def post_processor(self) -> Callable[..., object] | None: ...

    @property
    def postproc_args(self) -> object: ...


class _WorkerCompletionOutput(Protocol):
    index: int
    text: str
    token_ids: list[int]
    logprobs: list[object]
    prompt_logprobs: list[object] | None
    finish_reason: str | None
    stop_reason: int | str | None
    disaggregated_params: object
    _last_text_len: int
    _last_token_ids_len: int
    _last_logprobs_len: int
    _postprocess_result: object


__all__ = [
    "POSTPROC_PENDING_EVENT_LIMIT",
    "POST_PROCESSOR_MODULE_PREFIX",
    "DetokOptions",
    "PPClose",
    "PPEvent",
    "PPMessage",
    "PPOpen",
    "PPOutputFinished",
    "PPPrefillReady",
    "PPPromptInfo",
    "PPResult",
    "PPTokenDelta",
    "PPTokenLogprob",
    "PPUsage",
    "PostprocDataError",
    "PostprocError",
    "PostprocOverflowError",
    "PostprocPool",
    "PostprocResult",
    "PostprocSession",
    "PostprocWorkItem",
    "PostprocWorkerError",
    "StepJoiner",
    "check_plain_data",
    "create_postproc_pool",
    "plain_sampling_params",
    "post_processor_path",
    "resolve_post_processor",
    "shard_for_handle",
]

logger = logging.getLogger(__name__)

# Maximum unacknowledged events per request before raising PostprocOverflowError.
POSTPROC_PENDING_EVENT_LIMIT = 4096

# Allowed module prefix for postprocessors imported by dotted path in worker processes.
POST_PROCESSOR_MODULE_PREFIX = "tensorrt_llm.serve."

# SamplingParams fields that cannot cross into a worker process and are unused by detokenization.
_SAMPLING_FIELDS_LEFT_BEHIND = ("logits_processor", "embedding_bias")

_PLAIN_SCALARS = (type(None), bool, int, float, str, bytes)
_OBJECT_GETSTATE = getattr(object, "__getstate__", None)


# --- Errors -------------------------------------------------------------------


class PostprocDataError(TypeError):
    """Raised when non-plain data is passed across the postprocessing process boundary."""


class PostprocError(RuntimeError):
    """Postprocessing a request failed in a worker process."""

    http_status: ClassVar[int] = 500


class PostprocWorkerError(PostprocError):
    """Raised when a postprocessing worker process fails, exits, or the pool is closed."""


class PostprocOverflowError(PostprocError):
    """Raised when pending unacknowledged events for a request exceed the limit."""

    http_status: ClassVar[int] = 503


class UnfinishedOutputsError(RuntimeError):
    """Raised when a request closes as done while outputs remain unfinished."""


# --- Plain-data validation & postprocessor import resolution ------------------


def post_processor_path(post_processor: object) -> str:
    """Return the validated dotted import path of a module-level postprocessor function."""
    if not inspect.isfunction(post_processor):
        raise PostprocDataError(f"{post_processor!r} is not a function")
    module = getattr(post_processor, "__module__", None)
    qualname = getattr(post_processor, "__qualname__", None)
    if not module or not qualname or "<" in qualname or "." in qualname:
        raise PostprocDataError(f"{post_processor!r} is not a module-level function")
    path = f"{module}.{qualname}"
    if resolve_post_processor(path) is not post_processor:
        raise PostprocDataError(f"{path} does not import back to {post_processor!r}")
    return path


def resolve_post_processor(path: str) -> Callable[..., object]:
    """Import a postprocessor by its dotted path under :data:`POST_PROCESSOR_MODULE_PREFIX`."""
    if not path.startswith(POST_PROCESSOR_MODULE_PREFIX):
        raise PostprocDataError(
            f"postprocessors must come from {POST_PROCESSOR_MODULE_PREFIX}*, got {path!r}"
        )
    module_name, _, name = path.rpartition(".")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise PostprocDataError(f"cannot import {module_name} for {path!r}: {error}") from error
    function = getattr(module, name, None)
    if not inspect.isfunction(function):
        raise PostprocDataError(f"{path!r} is not a function")
    if getattr(function, "__module__", None) != module_name:
        raise PostprocDataError(f"{path!r} is not defined in {module_name}")
    return function


def _importable(cls: type) -> bool:
    owner: object = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split("."):
        owner = getattr(owner, part, None)
    return owner is cls


def _is_plain_named_tuple(item: object) -> bool:
    cls = type(item)
    return (
        isinstance(item, tuple)
        and hasattr(cls, "_fields")
        and _importable(cls)
        and not hasattr(item, "__dict__")
    )


def check_plain_data(value: object, *, path: str = "postproc_args") -> None:
    """Verify ``value`` contains only plain picklable data safe to send to a worker process."""
    seen: set[int] = set()

    def check(item: object, where: str) -> None:
        if type(item) in _PLAIN_SCALARS:
            return
        is_record = isinstance(item, enum.Enum) or (
            dataclasses.is_dataclass(item) and not isinstance(item, type)
        )
        model_fields = getattr(type(item), "model_fields", None)
        is_record = is_record or (isinstance(model_fields, dict) and hasattr(item, "model_dump"))
        if is_record and not _importable(type(item)):
            raise PostprocDataError(
                f"{where} is a {type(item).__qualname__}, which pickle cannot import by name"
            )
        if isinstance(item, enum.Enum):
            check(item.value, f"{where}.value")
            return
        if id(item) in seen:
            return
        seen.add(id(item))
        if type(item) in (list, tuple, set, frozenset) or _is_plain_named_tuple(item):
            assert isinstance(item, (list, tuple, set, frozenset))
            for i, element in enumerate(item):
                check(element, f"{where}[{i}]")
            return
        if type(item) is dict:
            for key, element in item.items():
                check(key, f"{where}.keys()")
                check(element, f"{where}[{key!r}]")
            return
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            names = [f.name for f in dataclasses.fields(item)]
            names += [name for name in getattr(item, "__dict__", {}) if name not in names]
            for name in names:
                if hasattr(item, name):
                    check(getattr(item, name), f"{where}.{name}")
                elif getattr(type(item), "__getstate__", None) is not _OBJECT_GETSTATE:
                    raise PostprocDataError(f"{where}.{name} is not set")
            return
        if isinstance(model_fields, dict) and hasattr(item, "model_dump"):
            attributes = dict(getattr(item, "__dict__", {}))
            attributes.update(getattr(item, "__pydantic_extra__", None) or {})
            attributes.update(getattr(item, "__pydantic_private__", None) or {})
            for name, element in attributes.items():
                check(element, f"{where}.{name}")
            return
        raise PostprocDataError(f"{where} is a {type(item).__qualname__}, which is not plain data")

    check(value, path)


def plain_sampling_params(sampling_params: _T) -> _T:
    """Return a plain-data copy of ``sampling_params`` safe to send to a postproc worker."""
    plain = copy.copy(sampling_params)
    for name in _SAMPLING_FIELDS_LEFT_BEHIND:
        if hasattr(plain, name):
            setattr(plain, name, None)
    check_plain_data(plain, path="sampling_params")
    return plain


def _plain_postproc_args(
    postproc_args: _T, sampling_params: object = None, plain_params: object = None
) -> _T:
    """Return a plain-data copy of ``postproc_args`` without live objects rebuilt in workers."""
    from tensorrt_llm.serve.postprocess_handlers import ResponsesAPIPostprocArgs

    plain = copy.copy(postproc_args)
    if hasattr(plain, "tokenizer"):
        setattr(plain, "tokenizer", None)
    if isinstance(plain, ResponsesAPIPostprocArgs):
        if plain_params is not None and plain.sampling_params is sampling_params:
            setattr(plain, "sampling_params", plain_params)
        elif plain.sampling_params is not None:
            plain.sampling_params = plain_sampling_params(plain.sampling_params)
        processor = plain.streaming_processor
        if processor is not None:
            plain.streaming_created_time = processor.response_creation_time
            plain.streaming_processor = None
    check_plain_data(plain)
    return plain


def _rebuild_live_args(postproc_args: object, tokenizer: object, num_prompt_tokens: int) -> None:
    """Restore worker-side live objects stripped by :func:`_plain_postproc_args`."""
    from tensorrt_llm.serve.postprocess_handlers import ResponsesAPIPostprocArgs

    setattr(postproc_args, "tokenizer", tokenizer)
    setattr(postproc_args, "num_prompt_tokens", num_prompt_tokens)
    streaming_created_time = getattr(postproc_args, "streaming_created_time", None)
    if isinstance(postproc_args, ResponsesAPIPostprocArgs) and streaming_created_time is not None:
        from tensorrt_llm.serve.responses_utils import ResponsesStreamingProcessor

        postproc_args.streaming_processor = ResponsesStreamingProcessor(
            request=postproc_args.request,
            sampling_params=postproc_args.sampling_params,
            model_name=postproc_args.model,
            create_time=streaming_created_time,
            use_harmony=postproc_args.use_harmony,
            reasoning_parser=postproc_args.reasoning_parser,
            tool_parser=postproc_args.tool_parser,
        )


# --- Event & message types for trtllm.engine.v1 postprocessing ----------------


@dataclasses.dataclass(frozen=True)
class PPTokenLogprob:
    """One token's logprob, optional rank, and top candidates."""

    token_id: int
    logprob: float
    rank: int | None = None
    top: tuple[tuple[int, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class PPUsage:
    """Token counts associated with an OutputFinished or PrefillReady event."""

    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int | None = None


@dataclasses.dataclass(frozen=True)
class PPPromptInfo:
    """Prompt token logprobs sent once before generated tokens."""

    token_logprobs: tuple[PPTokenLogprob, ...] = ()


@dataclasses.dataclass(frozen=True)
class PPTokenDelta:
    """Incremental generated tokens (and optional logprobs) for one output sequence."""

    output_index: int
    token_ids: tuple[int, ...]
    logprobs: tuple[PPTokenLogprob, ...] | None = None


@dataclasses.dataclass(frozen=True)
class PPOutputFinished:
    """Terminal completion event for one output sequence."""

    output_index: int
    reason: str
    eos_token_id: int | None = None
    stop_token_id: int | None = None
    stop_text: str | None = None
    stop_token_ids: tuple[int, ...] = ()
    stop_trimmed: bool = False
    usage: PPUsage | None = None


@dataclasses.dataclass(frozen=True)
class PPPrefillReady:
    """Context-only disaggregated prefill handoff marker for one output sequence."""

    output_index: int
    ctx_request_id: int | None = None
    usage: PPUsage | None = None


PPEngineEvent = PPPromptInfo | PPTokenDelta | PPOutputFinished | PPPrefillReady


@dataclasses.dataclass(frozen=True)
class DetokOptions:
    """Per-request detokenization and stop-string options sent to a worker."""

    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    stop: tuple[str, ...] | None = None
    include_stop_str_in_output: bool = False
    min_tokens: int = 0
    engine_stop: bool = False


@dataclasses.dataclass(frozen=True)
class PPOpen:
    """Open a request record inside a postprocessing worker."""

    request_id: str
    streaming: bool
    n: int
    post_processor: str
    postproc_args: object
    detok: DetokOptions
    num_prompt_tokens: int
    sampling_params: object
    max_tokens: tuple[int | None, ...] | None = None


@dataclasses.dataclass(frozen=True)
class PPEvent:
    """Deliver one engine event for an open request in arrival order."""

    request_id: str
    event: PPEngineEvent


@dataclasses.dataclass(frozen=True)
class PPClose:
    """Close a request record in a postprocessing worker."""

    request_id: str
    reason: Literal["done", "cancelled"]


@dataclasses.dataclass(frozen=True)
class PPResult:
    """Postprocessed output produced by a worker for one step."""

    request_id: str
    chunks: object
    is_final: bool
    stop_hit: tuple[int, ...] | None = None
    usage_fix: PPUsage | None = None


PPMessage = PPOpen | PPEvent | PPClose | PPResult


# --- Handle-sharded low-level work/result types -------------------------------


def shard_for_handle(handle: int | str, num_workers: int) -> int:
    """Deterministic shard assignment by handle so every row of a request stays strictly ordered."""
    if num_workers <= 1:
        return 0
    if isinstance(handle, int):
        return int(handle) % num_workers
    digest = hashlib.blake2b(str(handle).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % num_workers


@dataclasses.dataclass(frozen=True)
class PostprocWorkItem:
    """One serialized work unit sent from the frontend event loop to a postproc worker."""

    handle: int | str
    kind: str  # "step" | "close" | "open" | "event"
    payload: object = None


@dataclasses.dataclass(frozen=True)
class PostprocResult:
    """Result produced by a postprocessing worker for one handle step."""

    handle: int | str
    output: object = None
    is_final: bool = False
    error: str | None = None
    error_exc: BaseException | None = None
    worker_id: int | None = None
    worker_pid: int | None = None


# --- Worker-side assembler, StepJoiner, and request handler -------------------


class StepJoiner:
    """Groups assembler changes so an output hitting ``max_tokens`` joins with its finish step."""

    def __init__(
        self, assembler: _WorkerResponseAssembler, max_tokens: Sequence[int | None]
    ) -> None:
        self.assembler = assembler
        self._max_tokens = list(max_tokens)
        self._tokens_received = [0] * len(assembler.outputs)
        self._held_starts: list[tuple[int, int, int]] | None = None

    def apply(self, event: PPEngineEvent) -> bool:
        changed = self.assembler.apply(event)
        if isinstance(event, PPTokenDelta):
            self._tokens_received[event.output_index] += len(event.token_ids)
        if self._held_starts is None:
            if not changed or not self._finish_due():
                return changed
            self._held_starts = [
                (output._last_text_len, output._last_token_ids_len, output._last_logprobs_len)
                for output in self.assembler.outputs
            ]
        if self._finish_due():
            return False
        self.release()
        return True

    def release(self) -> bool:
        if self._held_starts is None:
            return False
        for output, (text, token_ids, logprobs) in zip(self.assembler.outputs, self._held_starts):
            output._last_text_len = text
            output._last_token_ids_len = token_ids
            output._last_logprobs_len = logprobs
        self._held_starts = None
        return True

    def _finish_due(self) -> bool:
        return any(
            output.finish_reason is None and limit is not None and received >= limit
            for output, limit, received in zip(
                self.assembler.outputs, self._max_tokens, self._tokens_received
            )
        )


def _decode_fallback(
    tokenizer: object,
    token_ids: Sequence[int],
    *,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
) -> str:
    if tokenizer is None or not token_ids:
        return ""
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    decode_fn = getattr(hf_tok, "decode", None)
    if callable(decode_fn):
        try:
            return str(
                decode_fn(
                    list(token_ids),
                    skip_special_tokens=skip_special_tokens,
                    spaces_between_special_tokens=spaces_between_special_tokens,
                )
            )
        except TypeError:
            return str(decode_fn(list(token_ids)))
    return ""


class _WorkerResponseAssembler:
    """Assembles ``CompletionOutput`` objects in a postproc worker from ``PPEngineEvent``s."""

    def __init__(
        self,
        *,
        sampling_params: object,
        tokenizer: object,
        num_outputs: int,
        engine_stop_texts: bool = False,
    ) -> None:
        from tensorrt_llm.llmapi.engine_client.grpc.errors import make_completion_output

        self.outputs: list[_WorkerCompletionOutput] = [
            cast("_WorkerCompletionOutput", make_completion_output(i)) for i in range(num_outputs)
        ]
        self._held: list[tuple[list[int], list[object]]] = [([], []) for _ in range(num_outputs)]
        self.cached_tokens = 0
        self._usage_seen = False
        self._engine_stop = bool(engine_stop_texts)
        self._include_stop = bool(getattr(sampling_params, "include_stop_str_in_output", False))
        self._detokenize = bool(getattr(sampling_params, "detokenize", True))
        self._skip_special = bool(getattr(sampling_params, "skip_special_tokens", True))
        self._spaces_between = bool(getattr(sampling_params, "spaces_between_special_tokens", True))
        self._ignore_eos = bool(getattr(sampling_params, "ignore_eos", False))
        raw_stop = getattr(sampling_params, "stop", None)
        if self._ignore_eos or raw_stop is None:
            self._stop: tuple[str, ...] = ()
        elif isinstance(raw_stop, str):
            self._stop = (raw_stop,)
        else:
            self._stop = tuple(dict.fromkeys(raw_stop))
        self._min_tokens: int | None = getattr(sampling_params, "min_tokens", None)
        self._match_token_ids = bool(self._stop and not self._engine_stop and not self._ignore_eos)
        self._needs_detokenizer = bool(self._detokenize or self._match_token_ids)
        self._tokenizer = tokenizer
        self._inc_tokenizer: TransformersTokenizer | None = None
        self._detokenizers: list[IncrementalDetokenizer | None] = [None] * num_outputs
        self._use_inc_detok = False
        if self._needs_detokenizer and tokenizer is not None:
            try:
                from tensorrt_llm.tokenizer import TransformersTokenizer

                if isinstance(tokenizer, TransformersTokenizer):
                    self._use_inc_detok = True
                    self._inc_tokenizer = tokenizer
            except Exception:
                self._use_inc_detok = False
        self._encoded_stop: list[tuple[str, tuple[int, ...]]] | None = None
        self._logprobs: int | None = getattr(sampling_params, "logprobs", None)
        self._logprobs_simple = bool(getattr(sampling_params, "logprobs_simple_format", False))
        self._prompt_logprobs: int | None = getattr(sampling_params, "prompt_logprobs", None)
        self._prompt_logprobs_simple = bool(
            getattr(sampling_params, "prompt_logprobs_simple_format", False)
        )

    @property
    def finished(self) -> bool:
        return all(output.finish_reason is not None for output in self.outputs)

    def _start_step(self) -> None:
        for output in self.outputs:
            output._last_text_len = len(output.text)
            output._last_token_ids_len = len(output.token_ids)
            output._last_logprobs_len = len(output.logprobs)

    def apply(self, event: PPEngineEvent) -> bool:
        if isinstance(event, PPTokenDelta):
            return self._apply_tokens(event)
        if isinstance(event, (PPOutputFinished, PPPrefillReady)):
            if event.usage is not None and not self._usage_seen:
                self._usage_seen = True
                self.cached_tokens = event.usage.cached_prompt_tokens or 0
            if isinstance(event, PPPrefillReady):
                return self._apply_prefill_ready(event)
            return self._apply_finished(event)
        if isinstance(event, PPPromptInfo):
            self._apply_prompt(event)
        return False

    def finish_cancelled(self) -> None:
        self._start_step()
        for index, (output, detok) in enumerate(zip(self.outputs, self._detokenizers)):
            if output.finish_reason is not None:
                continue
            if detok is not None:
                delta = detok.finish()
                output.text += delta.text
                if delta.stop is not None and not self._engine_stop:
                    self._end_at_stop(index, delta.stop)
                    continue
            self._release_tokens(index, 0)
            output.finish_reason = "cancelled"

    def _detokenizer(self, index: int) -> IncrementalDetokenizer | None:
        if not self._needs_detokenizer or not self._use_inc_detok or self._inc_tokenizer is None:
            return None
        detok = self._detokenizers[index]
        if detok is None:
            from tensorrt_llm.serve.detokenize import IncrementalDetokenizer, encode_stop

            if not self._engine_stop and self._encoded_stop is None:
                self._encoded_stop = (
                    encode_stop(self._inc_tokenizer, self._stop) if self._match_token_ids else []
                )
            detok = IncrementalDetokenizer(
                self._inc_tokenizer,
                stop=() if self._ignore_eos else self._stop,
                include_stop_str_in_output=self._include_stop,
                skip_special_tokens=self._skip_special,
                spaces_between_special_tokens=self._spaces_between,
                min_tokens=self._min_tokens,
                engine_stop=self._engine_stop,
                detokenize=self._detokenize,
                encoded_stop=self._encoded_stop,
            )
            self._detokenizers[index] = detok
        return detok

    def _release_tokens(self, index: int, hold: int) -> None:
        output = self.outputs[index]
        held_ids, held_logprobs = self._held[index]
        count_ids = len(held_ids) - hold
        if count_ids > 0:
            output.token_ids.extend(held_ids[:count_ids])
            del held_ids[:count_ids]
        count_logprobs = len(held_logprobs) - hold
        if count_logprobs > 0:
            output.logprobs.extend(held_logprobs[:count_logprobs])
            del held_logprobs[:count_logprobs]

    def _end_at_stop(self, index: int, stop: StopMatch) -> None:
        self._release_tokens(index, 0)
        output = self.outputs[index]
        keep = stop.token_index + 1
        if not self._include_stop:
            keep -= stop.num_stop_tokens
        del output.token_ids[keep:]
        del output.logprobs[keep:]
        output.finish_reason = "stop"
        output.stop_reason = stop.stop_str

    def _apply_tokens(self, event: PPTokenDelta) -> bool:
        output = self.outputs[event.output_index]
        if output.finish_reason is not None:
            return False
        self._start_step()
        held_ids, held_logprobs = self._held[event.output_index]
        held_ids.extend(event.token_ids)
        if self._logprobs is not None and event.logprobs is not None:
            held_logprobs.extend(self._output_logprob(info) for info in event.logprobs)
        detok = self._detokenizer(event.output_index)
        hold = 0
        if detok is not None:
            delta = detok.step(event.token_ids)
            output.text += delta.text
            if delta.stop is not None:
                self._end_at_stop(event.output_index, delta.stop)
                return True
            hold = detok.held_tokens
            self._release_tokens(event.output_index, hold)
        else:
            self._release_tokens(event.output_index, 0)
            if self._detokenize:
                output.text = _decode_fallback(
                    self._tokenizer,
                    output.token_ids,
                    skip_special_tokens=self._skip_special,
                    spaces_between_special_tokens=self._spaces_between,
                )
        return True

    def _trim_trailing_stop(
        self,
        output: _WorkerCompletionOutput,
        *,
        stop_token_id: int | None,
        stop_text: str | None,
        stop_token_ids: tuple[int, ...],
        redecode_text: bool,
    ) -> None:
        if self._include_stop:
            return
        seq_tokens = stop_token_ids
        if not seq_tokens and stop_token_id is not None:
            seq_tokens = (int(stop_token_id),)
        trimmed = False
        if seq_tokens and len(output.token_ids) >= len(seq_tokens):
            if tuple(output.token_ids[-len(seq_tokens) :]) == seq_tokens:
                del output.token_ids[-len(seq_tokens) :]
                if output.logprobs and len(output.logprobs) >= len(seq_tokens):
                    del output.logprobs[-len(seq_tokens) :]
                # Keep _last_*_len clamped so *_diff properties never underflow if tokens
                # were released in an earlier step and trimmed on finish.
                output._last_token_ids_len = min(output._last_token_ids_len, len(output.token_ids))
                output._last_logprobs_len = min(output._last_logprobs_len, len(output.logprobs))
                trimmed = True
        if redecode_text and self._detokenize:
            if isinstance(stop_text, str) and stop_text:
                if output.text.endswith(stop_text):
                    output.text = output.text[: -len(stop_text)]
                elif stop_text in output.text:
                    output.text = output.text.rsplit(stop_text, 1)[0]
                elif trimmed:
                    output.text = _decode_fallback(
                        self._tokenizer,
                        output.token_ids,
                        skip_special_tokens=self._skip_special,
                        spaces_between_special_tokens=self._spaces_between,
                    )
            elif trimmed:
                output.text = _decode_fallback(
                    self._tokenizer,
                    output.token_ids,
                    skip_special_tokens=self._skip_special,
                    spaces_between_special_tokens=self._spaces_between,
                )
            output._last_text_len = min(output._last_text_len, len(output.text))

    def _apply_finished(self, event: PPOutputFinished) -> bool:
        output = self.outputs[event.output_index]
        if output.finish_reason is not None:
            return False
        self._start_step()
        detok = self._detokenizers[event.output_index]
        if detok is not None:
            delta = detok.finish()
            output.text += delta.text
            if delta.stop is not None and not (self._engine_stop and event.reason == "cancelled"):
                self._end_at_stop(event.output_index, delta.stop)
                # Under engine_stop=True, IncrementalDetokenizer.finish() reports num_stop_tokens=0
                # (it trims text only); also trim trailing stop token_ids/logprobs when supplied.
                if (
                    not self._include_stop
                    and not event.stop_trimmed
                    and self._engine_stop
                    and (event.stop_token_ids or event.stop_token_id is not None)
                ):
                    self._trim_trailing_stop(
                        output,
                        stop_token_id=event.stop_token_id,
                        stop_text=event.stop_text,
                        stop_token_ids=event.stop_token_ids,
                        redecode_text=False,
                    )
                return True
        self._release_tokens(event.output_index, 0)
        if (
            not self._include_stop
            and not event.stop_trimmed
            and (
                event.stop_token_id is not None
                or event.stop_text is not None
                or event.stop_token_ids
            )
        ):
            self._trim_trailing_stop(
                output,
                stop_token_id=event.stop_token_id,
                stop_text=event.stop_text,
                stop_token_ids=event.stop_token_ids,
                redecode_text=True,
            )
        output.finish_reason = event.reason
        if event.stop_token_id is not None:
            output.stop_reason = event.stop_token_id
        elif event.stop_text is not None:
            output.stop_reason = event.stop_text
        return True

    def _apply_prefill_ready(self, event: PPPrefillReady) -> bool:
        from tensorrt_llm.llmapi.engine_client.grpc.handoff import ClientDisaggregatedParams

        output = self.outputs[event.output_index]
        if output.finish_reason is not None:
            return False
        self._start_step()
        self._release_tokens(event.output_index, 0)
        output.finish_reason = "length"
        # Minimal placeholder; ServeEngineRequestOutput overwrites with the full unpacked
        # SignedHandoff on is_final in the frontend process.
        output.disaggregated_params = ClientDisaggregatedParams(
            request_type="context_only",
            ctx_request_id=event.ctx_request_id,
        )
        return True

    def _apply_prompt(self, event: PPPromptInfo) -> None:
        if self._prompt_logprobs is None:
            return
        entries = [self._prompt_logprob(info) for info in event.token_logprobs]
        for output in self.outputs:
            output.prompt_logprobs = list(entries)

    def _output_logprob(self, info: PPTokenLogprob) -> float | dict[int, object]:
        from tensorrt_llm.llmapi.engine_client.grpc.errors import make_logprob

        if self._logprobs_simple:
            return info.logprob
        entry: dict[int, object] = {info.token_id: make_logprob(info.logprob, rank=info.rank)}
        top_n = self._logprobs or 0
        for rank, (token_id, logprob) in enumerate(info.top[:top_n], start=1):
            entry[token_id] = make_logprob(logprob, rank=rank)
        return entry

    def _prompt_logprob(self, info: PPTokenLogprob) -> float | dict[int, object]:
        from tensorrt_llm.llmapi.engine_client.grpc.errors import make_logprob

        if self._prompt_logprobs_simple:
            return info.logprob
        top_n = self._prompt_logprobs or 0
        entry: dict[int, object] = {
            token_id: make_logprob(logprob, rank=rank)
            for rank, (token_id, logprob) in enumerate(info.top[:top_n], start=1)
        }
        if info.token_id not in entry:
            entry[info.token_id] = make_logprob(info.logprob, rank=info.rank)
        return entry


class _RequestRecord:
    """One active request inside a postproc worker process."""

    def __init__(self, message: PPOpen, tokenizer: object, hook: PostProcessorHook | None) -> None:
        self.request_id = message.request_id
        self.streaming = message.streaming
        self.post_processor = resolve_post_processor(message.post_processor)
        self.args = message.postproc_args
        _rebuild_live_args(self.args, tokenizer, message.num_prompt_tokens)
        self.hook = hook
        self.assembler = _WorkerResponseAssembler(
            sampling_params=message.sampling_params,
            tokenizer=tokenizer,
            num_outputs=message.n,
            engine_stop_texts=message.detok.engine_stop,
        )
        self._abort_requested = False
        self.result = PostprocResultView(
            message.request_id, self.assembler.outputs, abort=self._request_abort
        )
        self.final = False
        self._stop_hit: list[int] = []
        max_tokens = message.max_tokens
        if max_tokens is None:
            max_tokens = (getattr(message.sampling_params, "max_tokens", None),) * message.n
        self._steps = StepJoiner(self.assembler, max_tokens)

    def _request_abort(self) -> None:
        self._abort_requested = True

    def on_event(self, event: PPEngineEvent) -> PPResult | None:
        before = [output.finish_reason for output in self.assembler.outputs]
        changed = self._steps.apply(event)
        self.result.cached_tokens = self.assembler.cached_tokens
        finished_index = event.output_index if isinstance(event, PPOutputFinished) else None
        for output, previous in zip(self.assembler.outputs, before):
            if (
                previous is None
                and output.finish_reason == "stop"
                and isinstance(output.stop_reason, str)
                and output.index != finished_index
            ):
                self._stop_hit.append(output.index)
        return self._step(changed, closing=False)

    def on_close(self, reason: Literal["done", "cancelled"]) -> PPResult | None:
        changed = False
        if not self.assembler.finished:
            if reason == "done":
                raise UnfinishedOutputsError("the engine ended the request before its outputs")
            self.result._aborted = True
            self.assembler.finish_cancelled()
            changed = True
        if self._steps.release():
            changed = True
        return self._step(changed, closing=True)

    def _step(self, changed: bool, *, closing: bool) -> PPResult | None:
        if self.final:
            return None
        done = closing or self.assembler.finished
        if not done and self.streaming and not changed:
            return None
        stop_hit = tuple(self._stop_hit) or None
        self._stop_hit = []
        if not done and not self.streaming:
            return PPResult(self.request_id, None, False, stop_hit=stop_hit) if stop_hit else None
        self.result._done = done
        chunks = self._postprocess()
        if self._abort_requested and not self.result._done:
            self.assembler.finish_cancelled()
            self.result._done = True
            final_chunks = self._postprocess()
            assert isinstance(chunks, Iterable) and isinstance(final_chunks, Iterable)
            chunks = [*chunks, *final_chunks]
        self.final = self.result._done
        return PPResult(self.request_id, chunks, self.final, stop_hit=stop_hit)

    def _postprocess(self) -> object:
        return postprocess_step(
            self.result, self.post_processor, self.args, hook=self.hook, streaming=self.streaming
        )


@dataclasses.dataclass(frozen=True)
class _TokenizerSpec:
    """Picklable tokenizer loading spec passed to spawned postproc workers."""

    tokenizer_dir: str
    trust_remote_code: bool = False
    use_fast: bool = True
    custom_tokenizer: str | None = None

    @classmethod
    def from_args(cls, args: object, tokenizer_dir: str) -> _TokenizerSpec:
        return cls(
            tokenizer_dir=tokenizer_dir,
            trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
            use_fast=getattr(args, "tokenizer_mode", "auto") != "slow",
            custom_tokenizer=getattr(args, "custom_tokenizer", None),
        )

    def load(self) -> object:
        from tensorrt_llm.tokenizer.tokenizer import load_custom_tokenizer, load_hf_tokenizer

        if self.custom_tokenizer:
            return load_custom_tokenizer(
                self.custom_tokenizer,
                self.tokenizer_dir,
                trust_remote_code=self.trust_remote_code,
                use_fast=self.use_fast,
            )
        tokenizer = load_hf_tokenizer(
            self.tokenizer_dir, trust_remote_code=self.trust_remote_code, use_fast=self.use_fast
        )
        if tokenizer is None:
            raise RuntimeError(f"cannot load a tokenizer from {self.tokenizer_dir}")
        return tokenizer


class _ProtocolHandlerFactory:
    """Picklable handler factory that loads tokenizer + optional hook inside each worker."""

    def __init__(self, tokenizer_spec: _TokenizerSpec | None, hook_path: str | None) -> None:
        self._tokenizer_spec = tokenizer_spec
        self._hook_path = hook_path

    def __call__(self) -> Callable[[PostprocWorkItem], PostprocResult | None]:
        tokenizer = self._tokenizer_spec.load() if self._tokenizer_spec is not None else None
        hook = None
        if self._hook_path:
            from tensorrt_llm.executor.postprocessor_hook import load_post_processor_hook

            hook = load_post_processor_hook(self._hook_path)
        records: dict[str, _RequestRecord] = {}

        def _handle_item(item: PostprocWorkItem) -> PostprocResult | None:
            msg = item.payload
            if isinstance(msg, PPOpen):
                records[msg.request_id] = _RequestRecord(msg, tokenizer, hook)
                return None
            if isinstance(msg, PPEvent):
                rec = records.get(msg.request_id)
                if rec is None:
                    return None
                pp_res = rec.on_event(msg.event)
                if rec.final:
                    records.pop(msg.request_id, None)
                if pp_res is None:
                    return None
                return PostprocResult(handle=item.handle, output=pp_res, is_final=pp_res.is_final)
            if isinstance(msg, PPClose):
                rec = records.get(msg.request_id)
                if rec is None:
                    return None
                pp_res = rec.on_close(msg.reason)
                records.pop(msg.request_id, None)
                if pp_res is None:
                    return None
                return PostprocResult(handle=item.handle, output=pp_res, is_final=pp_res.is_final)
            return _default_passthrough_handler(item)

        return _handle_item


def _worker_main(
    worker_id: int,
    in_queue: multiprocessing.queues.Queue[PostprocWorkItem | None],
    out_queue: multiprocessing.queues.Queue[PostprocResult],
    handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]] | None,
    ctrl_queue: multiprocessing.queues.Queue[PostprocResult] | None = None,
) -> None:
    """Subprocess loop: runs handle-pinned detokenize/parser/hook handler in arrival order."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    pid = os.getpid()
    sentinel_queue = ctrl_queue if ctrl_queue is not None else out_queue
    try:
        handler = handler_factory() if handler_factory is not None else _default_passthrough_handler
    except Exception:
        sentinel_queue.put(
            PostprocResult(
                handle=-1,
                is_final=True,
                error=f"Postproc worker {worker_id} init failed:\n{traceback.format_exc()}",
                worker_id=worker_id,
                worker_pid=pid,
            )
        )
        return
    sentinel_queue.put(
        PostprocResult(
            handle=-2,
            is_final=False,
            worker_id=worker_id,
            worker_pid=pid,
        )
    )

    parent = multiprocessing.parent_process()
    while True:
        try:
            item = in_queue.get(timeout=1.0)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        except (EOFError, OSError):
            return
        if item is None:
            return
        try:
            res = handler(item)
            if res is not None:
                out_queue.put(res)
        except Exception:
            out_queue.put(
                PostprocResult(
                    handle=item.handle,
                    is_final=True,
                    error=traceback.format_exc(),
                )
            )


def _default_passthrough_handler(item: PostprocWorkItem) -> PostprocResult:
    return PostprocResult(
        handle=item.handle,
        output=item.payload,
        is_final=(item.kind == "close"),
    )


# --- Frontend session & pool classes ------------------------------------------


class PostprocSession:
    """Per-request handle session on a :class:`PostprocPool`."""

    def __init__(self, pool: PostprocPool, handle: int | str) -> None:
        self._pool = pool
        self.handle = handle
        self._queue: asyncio.Queue[PostprocResult | None] = asyncio.Queue()
        self._closed = False
        self._failed = False

    def submit(self, payload: object) -> None:
        if self._failed:
            raise PostprocWorkerError(f"Postproc session {self.handle!r} has already failed")
        if not self._closed:
            self._pool._enqueue(PostprocWorkItem(handle=self.handle, kind="step", payload=payload))

    def close(self, payload: object = None) -> None:
        if not self._closed:
            self._closed = True
            if self._failed:
                return
            try:
                self._pool._enqueue(
                    PostprocWorkItem(handle=self.handle, kind="close", payload=payload)
                )
            except PostprocWorkerError:
                pass

    def _deliver(self, result: PostprocResult) -> None:
        if self._failed:
            return
        self._queue.put_nowait(result)
        if result.is_final:
            self._queue.put_nowait(None)

    def _fail(self, message: str | BaseException) -> None:
        if self._failed:
            return
        self._failed = True
        if isinstance(message, BaseException):
            res = PostprocResult(
                handle=self.handle,
                is_final=True,
                error=str(message),
                error_exc=message,
            )
        else:
            res = PostprocResult(handle=self.handle, is_final=True, error=message)
        self._queue.put_nowait(res)
        self._queue.put_nowait(None)

    def __aiter__(self) -> AsyncIterator[PostprocResult]:
        return self

    async def __anext__(self) -> PostprocResult:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if item.error_exc is not None:
            raise item.error_exc
        if item.error is not None:
            raise PostprocWorkerError(item.error)
        return item


class _ProtocolPostprocSession:
    """High-level per-request postproc session adapting ``send`` / ``close`` / ``PPResult``."""

    def __init__(
        self,
        pool: PostprocPool,
        request_id: str,
        raw: PostprocSession,
        *,
        streaming: bool = True,
    ) -> None:
        self._pool = pool
        self.request_id = request_id
        self._raw = raw
        self._streaming = bool(streaming)
        self._pending = 0
        self._closed = False
        self._ended = False

    def send(self, event: PPEngineEvent) -> None:
        if getattr(self._raw, "_failed", False):
            self._closed = True
            self._ended = True
            raise PostprocWorkerError(f"Postproc session {self.request_id!r} has already failed")
        if self._closed or self._ended:
            return
        if self._streaming and not isinstance(event, PPPromptInfo):
            if self._pending >= POSTPROC_PENDING_EVENT_LIMIT:
                err = PostprocOverflowError(
                    f"postprocessing fell {self._pending} events behind on one request"
                )
                self._closed = True
                self._ended = True
                try:
                    self._raw.close(PPClose(self.request_id, "cancelled"))
                except Exception:
                    pass
                self._raw._fail(err)
                if self._pool is not None:
                    self._pool._sessions.pop(self._raw.handle, None)
                raise err
            self._pending += 1
        self._raw.submit(PPEvent(self.request_id, event))

    def close(self, reason: Literal["done", "cancelled"] = "done") -> None:
        if self._closed:
            return
        self._closed = True
        if not self._ended:
            self._raw.close(PPClose(self.request_id, reason))

    async def __aiter__(self) -> AsyncIterator[PPResult]:
        try:
            async for res in self._raw:
                self._pending = max(0, self._pending - 1)
                pp_res = res.output
                if isinstance(pp_res, PPResult):
                    if pp_res.is_final:
                        self._ended = True
                    yield pp_res
                    if pp_res.is_final:
                        return
                else:
                    if res.is_final:
                        self._ended = True
                    yield PPResult(self.request_id, pp_res, res.is_final)
                    if res.is_final:
                        return
        finally:
            self._ended = True


class PostprocPool:
    """Handle-sharded multiprocessing postprocessing pool for trtllm.engine.v1 frontends.

    Every handle/request_id maps deterministically to one worker (:func:`shard_for_handle`),
    guaranteeing strict per-request ordering for incremental detokenization, reasoning/tool
    parsers, and ``post_processor_hook`` without cross-worker synchronization.
    """

    def __init__(
        self,
        num_workers: int,
        *,
        handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]]
        | None = None,
        start_method: str | None = None,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self._num_workers = int(num_workers)
        self._handler_factory = handler_factory
        self._ctx: multiprocessing.context.BaseContext = (
            multiprocessing.get_context(start_method)
            if start_method is not None
            else multiprocessing.get_context("spawn")
        )
        self._in_queues: list[multiprocessing.queues.Queue[PostprocWorkItem | None]] = []
        self._out_queue: multiprocessing.queues.Queue[PostprocResult] | None = None
        self._ctrl_queue: multiprocessing.queues.Queue[PostprocResult] | None = None
        self._procs: list[multiprocessing.process.BaseProcess] = []
        self._worker_ready: list[bool] = []
        self._worker_ever_ready: bool = False
        self._startup_init_failed: dict[int, tuple[object, str]] = {}
        self._respawn_times: list[list[float]] = []
        self._max_respawns_per_window = 3
        self._respawn_window_s = 60.0
        self._sessions: dict[int | str, PostprocSession] = {}
        self._drain_task: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False

    @property
    def num_workers(self) -> int:
        return self._num_workers

    @property
    def size(self) -> int:
        return self._num_workers

    def _spawn_worker(
        self, wid: int
    ) -> tuple[
        multiprocessing.queues.Queue[PostprocWorkItem | None], multiprocessing.process.BaseProcess
    ]:
        inq: multiprocessing.queues.Queue[PostprocWorkItem | None] = self._ctx.Queue()
        process_cls = getattr(self._ctx, "Process")
        proc: multiprocessing.process.BaseProcess = process_cls(
            target=_worker_main,
            args=(wid, inq, self._out_queue, self._handler_factory, self._ctrl_queue),
            daemon=True,
            name=f"grpc-fe-postproc-{wid}",
        )
        proc.start()
        return inq, proc

    def start(self) -> None:
        """Spawn worker processes and start the result routing loop (if an event loop is running)."""
        if self._started or self._closed:
            return
        self._out_queue = self._ctx.Queue()
        self._ctrl_queue = self._ctx.Queue()
        self._respawn_times = [[] for _ in range(self._num_workers)]
        self._worker_ready = [False for _ in range(self._num_workers)]
        self._worker_ever_ready = False
        self._startup_init_failed.clear()
        for wid in range(self._num_workers):
            inq, proc = self._spawn_worker(wid)
            self._in_queues.append(inq)
            self._procs.append(proc)
        self._started = True
        try:
            loop = asyncio.get_running_loop()
            self._drain_task = loop.create_task(self._drain_loop(), name="grpc-fe-postproc-drain")
        except RuntimeError:
            pass

    def open_session(self, handle: int | str) -> PostprocSession:
        """Open a raw handle-sharded session on the pool."""
        if self._closed:
            raise PostprocWorkerError("PostprocPool is closed")
        if not self._started:
            self.start()
        if self._drain_task is None:
            loop = asyncio.get_running_loop()
            self._drain_task = loop.create_task(self._drain_loop(), name="grpc-fe-postproc-drain")
        session = PostprocSession(self, handle)
        self._sessions[handle] = session
        return session

    def open(
        self,
        request_id: str,
        postproc_params: _PostprocParamsLike,
        sampling_params: object,
        *,
        streaming: bool,
        num_outputs: int,
        num_prompt_tokens: int,
        engine_stop_texts: bool = False,
        max_tokens: Sequence[int | None] | None = None,
    ) -> _ProtocolPostprocSession:
        """Open a request-level postprocessing session routed by ``request_id``."""
        if self._closed:
            raise PostprocWorkerError("PostprocPool is closed")
        if request_id in self._sessions:
            raise PostprocError(f"request id {request_id!r} is already being postprocessed")
        plain_params = plain_sampling_params(sampling_params)
        ignore_eos = bool(getattr(plain_params, "ignore_eos", False))
        raw_stop = getattr(plain_params, "stop", None)
        stop_tuple = (
            None
            if ignore_eos
            else (tuple([raw_stop] if isinstance(raw_stop, str) else raw_stop or ()) or None)
        )
        detok = DetokOptions(
            skip_special_tokens=bool(getattr(plain_params, "skip_special_tokens", True)),
            spaces_between_special_tokens=bool(
                getattr(plain_params, "spaces_between_special_tokens", True)
            ),
            stop=stop_tuple,
            include_stop_str_in_output=bool(
                getattr(plain_params, "include_stop_str_in_output", False)
            ),
            min_tokens=int(getattr(plain_params, "min_tokens", None) or 0),
            engine_stop=bool(engine_stop_texts),
        )
        open_msg = PPOpen(
            request_id=request_id,
            streaming=bool(streaming),
            n=int(num_outputs),
            post_processor=post_processor_path(postproc_params.post_processor),
            postproc_args=_plain_postproc_args(
                postproc_params.postproc_args, sampling_params, plain_params
            ),
            detok=detok,
            num_prompt_tokens=int(num_prompt_tokens),
            sampling_params=plain_params,
            max_tokens=None if max_tokens is None else tuple(max_tokens),
        )
        raw_sess = self.open_session(request_id)
        try:
            self._enqueue(PostprocWorkItem(handle=request_id, kind="open", payload=open_msg))
        except BaseException:
            self._sessions.pop(request_id, None)
            raise
        return _ProtocolPostprocSession(self, request_id, raw_sess, streaming=bool(streaming))

    def _enqueue(self, item: PostprocWorkItem) -> None:
        if (
            self._closed
            or not self._started
            or (self._drain_task is not None and self._drain_task.done())
        ):
            raise PostprocWorkerError("PostprocPool is not running")
        if item.kind != "open" and item.handle not in self._sessions:
            raise PostprocWorkerError(
                f"Postproc session {item.handle!r} is no longer active (worker may have respawned)"
            )
        shard = shard_for_handle(item.handle, self._num_workers)
        if shard >= len(self._procs) or not self._procs[shard].is_alive():
            if shard < len(self._procs):
                self._drain_pending_control_sentinels()
            if self._closed:
                raise PostprocWorkerError("PostprocPool is not running")
            if shard in self._startup_init_failed:
                _, init_err = self._startup_init_failed[shard]
                raise PostprocWorkerError(init_err)
            if shard >= len(self._procs) or not self._procs[shard].is_alive():
                if item.kind == "open":
                    self._handle_dead_worker(shard, exclude_handles={item.handle})
                else:
                    self._check_dead_workers()
            if self._closed or shard >= len(self._procs) or not self._procs[shard].is_alive():
                raise PostprocWorkerError(f"Postproc worker {shard} is not alive")
            # A dead worker was respawned on this shard; fail non-open items targeting the old
            # worker state so callers don't send orphan events to a fresh worker without PPOpen.
            if item.kind != "open":
                raise PostprocWorkerError(
                    f"Postproc worker {shard} exited unexpectedly and was respawned"
                )
        try:
            self._in_queues[shard].put_nowait(item)
        except Exception as exc:
            raise PostprocWorkerError(f"Postproc worker {shard} enqueue failed: {exc}") from exc

    def _handle_dead_worker(
        self,
        wid: int,
        *,
        exclude_handles: set[int | str] | None = None,
        error_message: str | None = None,
    ) -> None:
        """Fail sessions on dead shard *wid* and respawn its worker subject to rate limiting."""
        proc = self._procs[wid]
        exitcode = proc.exitcode
        if wid < len(self._worker_ready):
            self._worker_ready[wid] = False
        try:
            proc.join(0)
        except Exception:
            pass
        fail_msg = (
            error_message
            if error_message
            else f"Postproc worker {wid} exited unexpectedly (exitcode={exitcode})"
        )
        for handle, sess in list(self._sessions.items()):
            if exclude_handles and handle in exclude_handles:
                continue
            if shard_for_handle(handle, self._num_workers) == wid:
                sess._fail(fail_msg)
                self._sessions.pop(handle, None)

        old_q = self._in_queues[wid]
        try:
            old_q.close()
        except Exception:
            pass
        try:
            old_q.cancel_join_thread()
        except Exception:
            pass

        if self._closed or self._out_queue is None:
            return

        now = time.monotonic()
        if wid >= len(self._respawn_times):
            self._respawn_times.extend([] for _ in range(wid + 1 - len(self._respawn_times)))
        window_starts = [t for t in self._respawn_times[wid] if now - t <= self._respawn_window_s]
        if len(window_starts) >= self._max_respawns_per_window:
            self._respawn_times[wid] = window_starts
            logger.error(
                "Postproc worker %d exceeded respawn limit (%d in %.0fs); closing PostprocPool",
                wid,
                self._max_respawns_per_window,
                self._respawn_window_s,
            )
            self._closed = True
            for handle, sess in list(self._sessions.items()):
                if exclude_handles and handle in exclude_handles:
                    continue
                sess._fail(
                    error_message
                    if error_message
                    else f"PostprocPool closed after repeated crashes on worker {wid}"
                )
            self._sessions.clear()
            return

        window_starts.append(now)
        self._respawn_times[wid] = window_starts
        try:
            new_q, new_proc = self._spawn_worker(wid)
            self._in_queues[wid] = new_q
            self._procs[wid] = new_proc
            if wid < len(self._worker_ready):
                self._worker_ready[wid] = False
            else:
                self._worker_ready.extend(False for _ in range(wid + 1 - len(self._worker_ready)))
            logger.warning(
                "Respawned postproc worker %d after unexpected exit (exitcode=%s)", wid, exitcode
            )
        except Exception as exc:
            logger.error("Failed to respawn postproc worker %d: %r; closing PostprocPool", wid, exc)
            self._closed = True
            for handle, sess in list(self._sessions.items()):
                if exclude_handles and handle in exclude_handles:
                    continue
                sess._fail(f"Postproc worker {wid} respawn failed: {exc}")
            self._sessions.clear()

    def _check_dead_workers(self) -> None:
        """Detect unexpectedly dead workers, fail their active sessions, and respawn them."""
        if self._closed:
            return
        has_dead_unready = any(
            not self._procs[wid].is_alive()
            and (wid >= len(self._worker_ready) or not self._worker_ready[wid])
            and wid not in self._startup_init_failed
            for wid in range(len(self._procs))
        )
        if has_dead_unready:
            self._drain_pending_control_sentinels()
            if self._closed:
                return
        for wid in range(len(self._procs)):
            if self._closed:
                return
            if wid in self._startup_init_failed:
                continue
            if not self._procs[wid].is_alive():
                self._handle_dead_worker(wid)
        if not self._closed and self._startup_init_failed and not self._worker_ever_ready:
            has_other_starting = any(
                i not in self._startup_init_failed and p.is_alive()
                for i, p in enumerate(self._procs)
            )
            if not has_other_starting:
                _, first_err = next(iter(self._startup_init_failed.values()))
                self._fail_pool_with_error(first_err)

    def _fail_pool_with_error(self, error_message: str) -> None:
        self._closed = True
        self._startup_init_failed.clear()
        for sess in list(self._sessions.values()):
            sess._fail(error_message)
        self._sessions.clear()

    def _flush_deferred_startup_failures(self) -> None:
        """Recover shards whose cold-start init failure arrived before a healthy peer became ready."""
        if not self._startup_init_failed or self._closed:
            return
        pending = list(self._startup_init_failed.items())
        self._startup_init_failed.clear()
        for wid, (proc, err_msg) in pending:
            if self._closed:
                return
            if 0 <= wid < len(self._procs) and self._procs[wid] is proc:
                self._handle_dead_worker(wid, error_message=err_msg)

    def _handle_worker_ready_sentinel(self, res: PostprocResult) -> None:
        wid = res.worker_id
        if wid is None or not (0 <= wid < len(self._procs)):
            return
        proc_pid = getattr(self._procs[wid], "pid", None)
        if res.worker_pid is not None and proc_pid is not None and proc_pid != res.worker_pid:
            return
        if wid >= len(self._worker_ready):
            self._worker_ready.extend(False for _ in range(wid + 1 - len(self._worker_ready)))
        self._worker_ready[wid] = True
        self._worker_ever_ready = True
        self._startup_init_failed.pop(wid, None)
        self._flush_deferred_startup_failures()

    def _process_init_failure_sync(self, res: PostprocResult) -> bool:
        """Process a ``handle=-1`` init-failure sentinel without awaiting.

        Returns True if the pool was fatally closed and the caller should stop draining.
        """
        assert res.error is not None
        logger.error("PostprocPool worker init failure: %s", res.error)
        wid = res.worker_id
        if wid is None or not (0 <= wid < len(self._procs)):
            self._fail_pool_with_error(res.error)
            return True
        proc = self._procs[wid]
        proc_pid = getattr(proc, "pid", None)
        if res.worker_pid is not None and proc_pid is not None and proc_pid != res.worker_pid:
            logger.debug(
                "Ignoring stale init-failure sentinel for worker %d (pid=%s, current=%s)",
                wid,
                res.worker_pid,
                proc_pid,
            )
            return False
        if self._worker_ever_ready:
            self._handle_dead_worker(wid, error_message=res.error)
            return self._closed
        self._startup_init_failed[wid] = (proc, res.error)
        has_other_starting = any(
            i != wid and i not in self._startup_init_failed and p.is_alive()
            for i, p in enumerate(self._procs)
        )
        if not has_other_starting:
            self._fail_pool_with_error(res.error)
            return True
        return False

    def _drain_pending_control_sentinels(self) -> None:
        """Non-blockingly drain ``-1``/``-2`` worker lifecycle sentinels from ``_ctrl_queue``."""
        if self._ctrl_queue is None or self._closed:
            return
        for _ in range(max(4, self._num_workers * 4)):
            if self._closed:
                return
            try:
                queued: PostprocResult = self._ctrl_queue.get_nowait()
            except (queue.Empty, EOFError, OSError, ValueError):
                return
            if queued.handle == -2:
                self._handle_worker_ready_sentinel(queued)
            elif queued.handle == -1 and queued.error:
                if self._process_init_failure_sync(queued):
                    return

    async def _drain_loop(self) -> None:
        loop = asyncio.get_running_loop()
        last_health_check = time.monotonic()
        try:
            while not self._closed:
                self._drain_pending_control_sentinels()
                if self._closed:
                    return
                try:
                    res = await loop.run_in_executor(None, self._poll_out_queue)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("PostprocPool drain error: %r", exc)
                    break
                self._drain_pending_control_sentinels()
                if self._closed:
                    return
                now = time.monotonic()
                if res is None:
                    self._check_dead_workers()
                    last_health_check = now
                    continue
                if res.handle == -2:
                    self._handle_worker_ready_sentinel(res)
                    if now - last_health_check >= 0.5:
                        self._check_dead_workers()
                        last_health_check = now
                    continue
                if res.handle == -1 and res.error:
                    wid = res.worker_id
                    if wid is not None and 0 <= wid < len(self._procs):
                        proc = self._procs[wid]
                        proc_pid = getattr(proc, "pid", None)
                        # Ignore stale init-failure sentinels from a worker that was already
                        # replaced by _enqueue() or _check_dead_workers().
                        if (
                            res.worker_pid is not None
                            and proc_pid is not None
                            and proc_pid != res.worker_pid
                        ):
                            logger.debug(
                                "Ignoring stale init-failure sentinel for worker %d (pid=%s, current=%s)",
                                wid,
                                res.worker_pid,
                                proc_pid,
                            )
                            continue
                        if self._worker_ever_ready:
                            logger.error("PostprocPool worker init failure: %s", res.error)
                            try:
                                await asyncio.to_thread(proc.join, 2.0)
                                if proc.is_alive():
                                    proc.terminate()
                                    await asyncio.to_thread(proc.join, 1.0)
                            except Exception:
                                pass
                            # Re-verify shard wid wasn't already replaced while we awaited proc.join().
                            if self._procs[wid] is proc:
                                self._handle_dead_worker(wid, error_message=res.error)
                            continue
                    if self._process_init_failure_sync(res):
                        return
                    continue
                if now - last_health_check >= 0.5:
                    self._check_dead_workers()
                    last_health_check = now
                    if self._closed:
                        return
                target_sess = self._sessions.get(res.handle)
                if target_sess is not None:
                    target_sess._deliver(res)
                    if res.is_final:
                        self._sessions.pop(res.handle, None)
        finally:
            self._closed = True
            self._startup_init_failed.clear()
            for sess in list(self._sessions.values()):
                sess._fail("PostprocPool drain loop exited")
            self._sessions.clear()

    def _poll_out_queue(self) -> PostprocResult | None:
        if self._out_queue is None:
            return None
        try:
            res: PostprocResult = self._out_queue.get(timeout=0.05)
            return res
        except queue.Empty:
            return None
        except (EOFError, OSError, ValueError):
            return None

    async def aclose(self) -> None:
        was_closed = self._closed
        self._closed = True
        if (
            was_closed
            and not self._procs
            and not self._in_queues
            and self._out_queue is None
            and self._ctrl_queue is None
        ):
            return
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            try:
                await self._drain_task
            except (asyncio.CancelledError, Exception):
                pass
        self._drain_task = None
        for inq in self._in_queues:
            try:
                inq.put_nowait(None)
            except Exception:
                pass
        for proc in self._procs:
            await asyncio.to_thread(proc.join, 2.0)
            if proc.is_alive():
                proc.terminate()
                await asyncio.to_thread(proc.join, 1.0)
        for q in (*self._in_queues, self._out_queue, self._ctrl_queue):
            if q is not None:
                try:
                    q.close()
                except Exception:
                    pass
        self._in_queues.clear()
        self._procs.clear()
        self._out_queue = None
        self._ctrl_queue = None
        for sess in list(self._sessions.values()):
            sess._fail("PostprocPool closed")
        self._sessions.clear()


def create_postproc_pool(
    num_workers: int,
    *,
    args: object = None,
    tokenizer_dir: str | None = None,
    handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]]
    | None = None,
    start_method: str | None = None,
) -> PostprocPool | None:
    """Create a :class:`PostprocPool` when ``num_workers > 0``, else return None.

    When ``handler_factory`` is omitted and ``tokenizer_dir`` is provided, workers
    initialize a request-level detokenizer/postprocessor handler using ``tokenizer_dir``
    and any ``post_processor_hook`` configured on ``args``.
    """
    if num_workers <= 0:
        return None
    if handler_factory is None and tokenizer_dir:
        hook_path = getattr(args, "post_processor_hook", None) if args is not None else None
        if hook_path:
            from tensorrt_llm.executor.postprocessor_hook import load_post_processor_hook

            # Fail fast at startup on an invalid hook path, matching in-process LLM.
            load_post_processor_hook(hook_path)
        tok_spec = _TokenizerSpec.from_args(args, tokenizer_dir)
        handler_factory = _ProtocolHandlerFactory(tok_spec, hook_path)
    return PostprocPool(
        num_workers=num_workers,
        handler_factory=handler_factory,
        start_method=start_method,
    )
