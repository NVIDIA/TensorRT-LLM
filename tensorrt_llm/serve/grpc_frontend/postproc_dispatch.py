# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained postprocessing dispatch, request-data detection, and generate counter helpers.

This module is imported by ``OpenAIServer`` at module load time, so at module level it
imports only the standard library and logger (never gRPC, protobuf, ZeroMQ, or torch).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import socket
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.executor.postprocessor_hook import PostProcessorHook

__all__ = [
    "BUCKET_AGGREGATED",
    "COUNTER_READ_TIMEOUT_S",
    "DefaultPostprocDispatch",
    "FacadePostprocDispatch",
    "GenerateCounter",
    "PostprocDispatch",
    "PostprocResultView",
    "REQUEST_BUCKETS",
    "REQUEST_TYPE_CONTEXT_ONLY",
    "REQUEST_TYPE_GENERATION_ONLY",
    "SERVE_COUNTERS",
    "SERVE_COUNTER_ADDRESS",
    "SERVE_COUNTER_DIR_ENV",
    "SERVE_COUNTER_GENERATE_SENT",
    "SERVE_COUNTER_GENERATE_SENT_BUCKETS",
    "SERVE_COUNTER_HANDOFF_UNREGISTERED_ATTRIBUTES",
    "SERVE_COUNTER_HTTP_RECEIVED_BUCKETS",
    "SERVE_COUNTER_HTTP_REJECTED",
    "SERVE_COUNTER_PREFILL_READY_RECEIVED",
    "create_postproc_dispatch",
    "postprocess_step",
    "read_generate_sent",
    "read_generate_sent_by_pid",
    "read_serve_counters",
    "read_serve_counters_by_pid",
    "run_hook",
    "takes_request_data",
]

_UNSET: object = object()

# Request-type buckets and serving-side counter names.
REQUEST_TYPE_CONTEXT_ONLY = "context_only"
REQUEST_TYPE_GENERATION_ONLY = "generation_only"
BUCKET_AGGREGATED = "aggregated"
REQUEST_BUCKETS = (
    REQUEST_TYPE_CONTEXT_ONLY,
    REQUEST_TYPE_GENERATION_ONLY,
    BUCKET_AGGREGATED,
)

SERVE_COUNTER_GENERATE_SENT = "generate_sent"
SERVE_COUNTER_DIR_ENV = "TLLM_ENGINE_GRPC_COUNTER_DIR"
SERVE_COUNTER_ADDRESS = "address"
SERVE_COUNTER_GENERATE_SENT_BUCKETS = MappingProxyType(
    {bucket: f"{SERVE_COUNTER_GENERATE_SENT}.{bucket}" for bucket in REQUEST_BUCKETS}
)
SERVE_COUNTER_PREFILL_READY_RECEIVED = "prefill_ready_received"
SERVE_COUNTER_HTTP_RECEIVED_BUCKETS = MappingProxyType(
    {bucket: f"http_received.{bucket}" for bucket in REQUEST_BUCKETS}
)
SERVE_COUNTER_HTTP_REJECTED = "http_rejected"
SERVE_COUNTER_HANDOFF_UNREGISTERED_ATTRIBUTES = "handoff_unregistered_attributes"

SERVE_COUNTERS = (
    SERVE_COUNTER_GENERATE_SENT,
    *SERVE_COUNTER_GENERATE_SENT_BUCKETS.values(),
    SERVE_COUNTER_PREFILL_READY_RECEIVED,
    *SERVE_COUNTER_HTTP_RECEIVED_BUCKETS.values(),
    SERVE_COUNTER_HTTP_REJECTED,
    SERVE_COUNTER_HANDOFF_UNREGISTERED_ATTRIBUTES,
)

_GENERATE_SENT_KEYS = frozenset(
    (SERVE_COUNTER_GENERATE_SENT, *SERVE_COUNTER_GENERATE_SENT_BUCKETS.values())
)

COUNTER_READ_TIMEOUT_S = 5.0
_COUNTER_ACCEPT_RETRY_S = 0.1


# --- Request-data capability detection ----------------------------------------


def takes_request_data(generator: object) -> bool:
    """Whether ``generator`` accepts thinking budgets and ``logit_bias`` as request data.

    True when the generator's class sets ``takes_request_data = True``. For such a
    generator ``OpenAIServer`` skips building an in-process thinking-budget logits
    processor or materializing an embedding-bias tensor, and instead forwards
    ``logit_bias``, ``reasoning_parser``, ``tokenizer``, and ``chat_template_kwargs``
    to ``generate_async``.
    """
    return getattr(type(generator), "takes_request_data", False) is True


# --- Postprocessing dispatch --------------------------------------------------

_ParamsT = TypeVar("_ParamsT")
_ResultT = TypeVar("_ResultT", bound="_HasOutputs")
_ArgsT = TypeVar("_ArgsT")
_OutT = TypeVar("_OutT")


class _CompletionOutputLike(Protocol):
    _last_text_len: int
    _last_token_ids_len: int
    _last_logprobs_len: int
    _postprocess_result: object


class _PostprocArgsLike(Protocol):
    num_prompt_tokens: int | None


class _PromiseLike(Protocol):
    @property
    def prompt_token_ids(self) -> Sequence[int]: ...


class _PostprocParamsLike(Protocol):
    @property
    def post_processor(self) -> Callable[..., object] | None: ...

    @property
    def postproc_args(self) -> _PostprocArgsLike | None: ...


class _HasOutputs(Protocol):
    @property
    def outputs(self) -> Sequence[_CompletionOutputLike]: ...


class PostprocDispatch(Protocol):
    """Where ``OpenAIServer`` runs a request's postprocessor.

    When ``enabled`` is True, postprocessing runs outside the HTTP handler: the
    handler forwards ``PostprocParams`` to ``generate_async`` and reads each step's
    result from ``output.outputs[0]._postprocess_result``. Otherwise the handler
    runs the postprocessor directly.
    """

    @property
    def enabled(self) -> bool: ...

    def generate_params(self, postproc_params: _ParamsT) -> _ParamsT | None:
        """Return the ``_postproc_params`` argument to pass to ``generate_async``."""
        ...

    def prepare(
        self,
        postproc_args: _PostprocArgsLike,
        promise: _PromiseLike,
        *,
        tokenizer: object = _UNSET,
    ) -> None:
        """Populate handler-run postprocessor args once the request has started."""
        ...

    def result(self, output: _HasOutputs, postproc_params: _PostprocParamsLike | None) -> object:
        """Return the postprocessed result for one ``RequestOutput`` step."""
        ...


class PostprocResultView:
    """Minimal request-output view passed to ``post_processor_hook`` and endpoint formatters."""

    def __init__(
        self,
        request_id: object,
        outputs: Sequence[_CompletionOutputLike],
        *,
        cached_tokens: int = 0,
        done: bool = False,
        abort: Callable[[], None] | None = None,
        context_logits: object = None,
        avg_decoded_tokens_per_iter: float | None = None,
        disaggregated_params: object = None,
        sampling_params: object = None,
    ) -> None:
        self.id = request_id
        self.request_id = request_id
        self.outputs = outputs
        self.cached_tokens = cached_tokens
        self.context_logits = context_logits
        self.avg_decoded_tokens_per_iter = avg_decoded_tokens_per_iter
        self.disaggregated_params = disaggregated_params
        self._sampling_params = sampling_params
        self._done = done
        self._aborted = False
        self._abort = abort
        self._terminal_error: BaseException | None = None

    @property
    def sampling_params(self) -> object:
        return self._sampling_params

    @property
    def finished(self) -> bool:
        return self._done

    def abort(self) -> None:
        self._aborted = True
        if self._abort is not None:
            self._abort()


def run_hook(result: _HasOutputs, hook: PostProcessorHook, *, streaming: bool) -> None:
    """Run ``post_processor_hook`` on one step of a request, in place."""
    from tensorrt_llm.executor.postprocessor_hook import apply_post_processor_hook

    if not streaming:
        for output in result.outputs:
            output._last_text_len = 0
            output._last_token_ids_len = 0
            output._last_logprobs_len = 0
    apply_post_processor_hook(hook, result, streaming=streaming)


def postprocess_step(
    result: _ResultT,
    post_processor: Callable[[_ResultT, _ArgsT], _OutT],
    postproc_args: _ArgsT,
    *,
    hook: PostProcessorHook | None,
    streaming: bool,
) -> _OutT:
    """Run the optional ``post_processor_hook`` and then the endpoint postprocessor."""
    if hook is not None:
        run_hook(result, hook, streaming=streaming)
    return post_processor(result, postproc_args)


def _streaming_of(post_processor: Callable[..., object]) -> bool:
    """Return whether ``post_processor`` is a streaming handler postprocessor."""
    from tensorrt_llm.serve import postprocess_handlers as handlers

    streaming = (
        handlers.chat_stream_post_processor,
        handlers.completion_stream_post_processor,
        handlers.chat_harmony_streaming_post_processor,
        handlers.responses_api_streaming_post_processor,
    )
    non_streaming = (
        handlers.chat_response_post_processor,
        handlers.completion_response_post_processor,
        handlers.chat_harmony_post_processor,
        handlers.responses_api_post_processor,
    )
    if post_processor in streaming:
        return True
    if post_processor in non_streaming:
        return False
    raise ValueError(
        f"unknown postprocessor {getattr(post_processor, '__name__', post_processor)!r}"
    )


@dataclass(frozen=True)
class DefaultPostprocDispatch:
    """Postprocess outside the handler when ``enabled``, else in the handler."""

    enabled: bool

    def generate_params(self, postproc_params: _ParamsT) -> _ParamsT | None:
        return postproc_params if self.enabled else None

    def prepare(
        self,
        postproc_args: _PostprocArgsLike,
        promise: _PromiseLike,
        *,
        tokenizer: object = _UNSET,
    ) -> None:
        if self.enabled:
            return
        if tokenizer is not _UNSET:
            setattr(postproc_args, "tokenizer", tokenizer)
        postproc_args.num_prompt_tokens = len(promise.prompt_token_ids)

    def result(self, output: _HasOutputs, postproc_params: _PostprocParamsLike | None) -> object:
        if self.enabled:
            return output.outputs[0]._postprocess_result
        if postproc_params is None or postproc_params.post_processor is None:
            raise TypeError("postproc_params.post_processor must be callable")
        return postproc_params.post_processor(output, postproc_params.postproc_args)


def _finalize_dropped_hook_request(
    hook: PostProcessorHook,
    active: dict[object, weakref.finalize | None],
    request_id: object,
) -> None:
    """Fallback cleanup when a non-pooled request with hook state is dropped before finishing."""
    if active.pop(request_id, _UNSET) is _UNSET:
        return
    from tensorrt_llm.executor.postprocessor_hook import end_post_processor_hook

    end_post_processor_hook(hook, cast("int", request_id), "error")


@dataclass(frozen=True)
class FacadePostprocDispatch(DefaultPostprocDispatch):
    """Postprocessing dispatch for a remote-engine facade (``ServeEngineLLM``).

    With a postproc pool, reads precomputed results from ``outputs[0]._postprocess_result``
    for pooled requests. Requests that fall back to in-process execution (e.g. beam search
    or ``best_of > n``) run any configured ``post_processor_hook`` and endpoint postprocessor
    in the handler process.
    """

    hook: PostProcessorHook | None = None
    _terminated: weakref.WeakSet[object] = dataclasses.field(
        default_factory=weakref.WeakSet, compare=False
    )
    _terminal_errors: weakref.WeakKeyDictionary[object, BaseException] = dataclasses.field(
        default_factory=weakref.WeakKeyDictionary, compare=False
    )
    _active_hook_requests: dict[object, weakref.finalize | None] = dataclasses.field(
        default_factory=dict, compare=False
    )

    def _mark_terminated(self, output: object) -> None:
        try:
            self._terminated.add(output)
        except TypeError:
            try:
                setattr(output, "_hook_terminated", True)
            except (AttributeError, TypeError):
                pass

    def _is_terminated(self, output: object) -> bool:
        try:
            if output in self._terminated:
                return True
        except TypeError:
            pass
        return bool(getattr(output, "_hook_terminated", False))

    def _record_terminal_error(self, output: object, error: BaseException) -> None:
        try:
            setattr(output, "_terminal_error", error)
        except (AttributeError, TypeError):
            pass
        try:
            self._terminal_errors[output] = error
        except TypeError:
            pass

    def _raise_if_terminal_error(self, output: object) -> None:
        terminal_err = getattr(output, "_terminal_error", None)
        if not isinstance(terminal_err, BaseException):
            try:
                terminal_err = self._terminal_errors.get(output)
            except TypeError:
                terminal_err = None
        if isinstance(terminal_err, BaseException):
            raise terminal_err

    def _disarm_hook_request(self, request_id: object) -> bool:
        finalizer = self._active_hook_requests.pop(request_id, _UNSET)
        if finalizer is _UNSET:
            return False
        if isinstance(finalizer, weakref.finalize):
            finalizer.detach()
        return True

    def _track_hook_request(self, output: object, request_id: object) -> None:
        if self.hook is None or request_id in self._active_hook_requests:
            return
        finalizer: weakref.finalize | None = None
        try:
            finalizer = weakref.finalize(
                output,
                _finalize_dropped_hook_request,
                self.hook,
                self._active_hook_requests,
                request_id,
            )
            finalizer.atexit = False
        except TypeError:
            finalizer = None
        self._active_hook_requests[request_id] = finalizer
        register_cb = getattr(output, "add_end_callback", None)
        if callable(register_cb):
            register_cb(lambda reason: self.notify_request_end(request_id, reason))

    def notify_request_end(self, request_id: object, reason: str = "error") -> None:
        """Notify ``self.hook`` that an in-process request ended without a final chunk."""
        if self.hook is None:
            return
        if not self._disarm_hook_request(request_id):
            return
        from tensorrt_llm.executor.postprocessor_hook import end_post_processor_hook

        end_post_processor_hook(self.hook, cast("int", request_id), reason)

    def _run_hook_checked(
        self,
        output: _HasOutputs,
        view: PostprocResultView,
        *,
        streaming: bool,
    ) -> bool:
        assert self.hook is not None
        req_id = view.id
        was_done = bool(getattr(output, "_done", False))
        was_aborted = view._aborted
        try:
            run_hook(view, self.hook, streaming=streaming)
        except Exception as exc:
            self._disarm_hook_request(req_id)
            terminal_err = view._terminal_error if view._terminal_error is not None else exc
            self._record_terminal_error(output, terminal_err)
            self._mark_terminated(output)
            raise
        terminated_by_hook = (view._done and not was_done) or (view._aborted and not was_aborted)
        if terminated_by_hook or (view._done and view._aborted):
            # A TERMINATE verdict sets view._done=True while sibling outputs (n > 1) may still
            # have finish_reason=None; finalize unfinished siblings to match PostprocPool.
            for out in view.outputs:
                if getattr(out, "finish_reason", None) is None:
                    setattr(out, "finish_reason", "cancelled")
            view._done = True
        if view._done:
            self._disarm_hook_request(req_id)
        else:
            self._track_hook_request(output, req_id)
        if terminated_by_hook and (streaming or not was_done):
            self._mark_terminated(output)
        return terminated_by_hook

    def _uses_pool_for_prepare(self, promise: object) -> bool:
        if not self.enabled:
            return False
        if getattr(promise, "_pp_session", None) is not None:
            return True
        # Deferred-upload promises do not open a pool session until _ensure_submitted() runs.
        # Populate postproc_args eagerly so an in-process fallback remains valid if the pool
        # closes before submission completes.
        if hasattr(promise, "_pp_session"):
            return False
        return bool(getattr(promise, "uses_postproc_pool", self.enabled))

    def _uses_pool_for_result(self, output: object) -> bool:
        if not self.enabled:
            return False
        if getattr(output, "_pp_session", None) is not None:
            return True
        outputs = getattr(output, "outputs", None)
        if outputs and getattr(outputs[0], "_postprocess_result", None) is not None:
            return True
        # For objects that track a pool session attribute (e.g. ServeEngineRequestOutput),
        # neither an active _pp_session nor a precomputed _postprocess_result means this output
        # did not go through the pool and must fall back to in-process postprocessing.
        if hasattr(output, "_pp_session"):
            return False
        return bool(getattr(output, "uses_postproc_pool", self.enabled))

    def uses_pool_for_result(self, output: object) -> bool:
        """Public check for whether ``output`` carries a pool-computed postprocess result."""
        return self._uses_pool_for_result(output)

    def prepare(
        self,
        postproc_args: _PostprocArgsLike,
        promise: _PromiseLike,
        *,
        tokenizer: object = _UNSET,
    ) -> None:
        if self._uses_pool_for_prepare(promise):
            return
        if tokenizer is not _UNSET:
            setattr(postproc_args, "tokenizer", tokenizer)
        postproc_args.num_prompt_tokens = len(promise.prompt_token_ids)

    def result(self, output: _HasOutputs, postproc_params: _PostprocParamsLike | None) -> object:
        if self._uses_pool_for_result(output):
            return output.outputs[0]._postprocess_result
        if postproc_params is None or postproc_params.post_processor is None:
            raise TypeError("postproc_params.post_processor must be callable")
        postproc_args = postproc_params.postproc_args
        if postproc_args is not None:
            if getattr(postproc_args, "tokenizer", None) is None:
                facade_tok = getattr(getattr(output, "_facade", None), "tokenizer", None)
                if facade_tok is not None:
                    setattr(postproc_args, "tokenizer", facade_tok)
            prompt_token_ids = getattr(output, "prompt_token_ids", None)
            if prompt_token_ids is not None:
                cur_len = len(prompt_token_ids)
                if getattr(postproc_args, "num_prompt_tokens", None) != cur_len:
                    postproc_args.num_prompt_tokens = cur_len
        post_processor = postproc_params.post_processor
        if self.hook is None:
            return post_processor(output, postproc_args)
        streaming = _streaming_of(post_processor)
        self._raise_if_terminal_error(output)
        if self._is_terminated(output):
            if streaming:
                return []
            raise RuntimeError(
                f"Postprocessing for request {getattr(output, 'id', output)!r} "
                "was already terminated"
            )
        view = self._view(output)
        self._run_hook_checked(output, view, streaming=streaming)
        try:
            chunks = post_processor(view, postproc_args)
        except Exception:
            if not view._done:
                self.notify_request_end(view.id, "postprocessing_error")
            raise
        return chunks

    def apply_hook(self, output: _HasOutputs) -> None:
        """Run the hook on a finished non-streaming output formatted outside ``result``."""
        if self._uses_pool_for_result(output) or self.hook is None:
            return
        self._raise_if_terminal_error(output)
        if self._is_terminated(output):
            return
        view = self._view(output)
        self._run_hook_checked(output, view, streaming=False)

    def _view(self, output: _HasOutputs) -> PostprocResultView:
        req_id = getattr(output, "id")
        abort_fn = getattr(output, "abort")
        wrapped_abort: Callable[[], None] | None = None
        if callable(abort_fn):

            def _hook_abort() -> None:
                self._disarm_hook_request(req_id)
                abort_fn()

            wrapped_abort = _hook_abort
        view = PostprocResultView(
            req_id,
            output.outputs,
            cached_tokens=getattr(output, "cached_tokens"),
            done=getattr(output, "_done"),
            abort=wrapped_abort,
            context_logits=getattr(output, "context_logits", None),
            avg_decoded_tokens_per_iter=getattr(output, "avg_decoded_tokens_per_iter", None),
            disaggregated_params=getattr(output, "disaggregated_params", None),
            sampling_params=getattr(output, "sampling_params", None),
        )
        view._aborted = bool(getattr(output, "_aborted", False))
        return view


def create_postproc_dispatch(generator: object, *, is_visual_gen: bool) -> PostprocDispatch:
    """Create the ``PostprocDispatch`` for ``OpenAIServer`` serving ``generator``."""
    if is_visual_gen:
        return DefaultPostprocDispatch(enabled=False)
    if getattr(type(generator), "postproc_host", False) is True:
        pool = getattr(generator, "postproc_pool", None)
        hook = None
        args = getattr(generator, "args", None)
        hook_path = getattr(args, "post_processor_hook", None) if args is not None else None
        if hook_path:
            from tensorrt_llm.executor.postprocessor_hook import load_post_processor_hook

            hook = load_post_processor_hook(hook_path)
        return FacadePostprocDispatch(enabled=pool is not None, hook=hook)
    args = getattr(generator, "args", None)
    num_workers = int(getattr(args, "num_postprocess_workers", 0) or 0)
    return DefaultPostprocDispatch(enabled=num_workers > 0)


# --- Generate-call counter ----------------------------------------------------


def _check_count(count: object) -> None:
    if type(count) is not int or count < 0:
        raise ValueError(f"a count is a non-negative int, got {count!r}")


class GenerateCounter:
    """Counts Generate requests sent by a frontend, optionally publishing via a counter dir.

    When ``counter_dir`` is set (or ``TLLM_ENGINE_GRPC_COUNTER_DIR`` is in the
    environment), :meth:`start` publishes ``<counter_dir>/<pid>.json`` and serves live
    reads over a Linux abstract Unix socket. :meth:`close` writes the final snapshot
    atomically and shuts down the listener thread.
    """

    def __init__(self, counter_dir: str | os.PathLike[str] | None | object = _UNSET) -> None:
        if counter_dir is _UNSET:
            resolved_dir: str | os.PathLike[str] | None = (
                os.environ.get(SERVE_COUNTER_DIR_ENV) or None
            )
        elif counter_dir is None or isinstance(counter_dir, (str, os.PathLike)):
            resolved_dir = counter_dir
        else:
            raise TypeError(f"counter_dir must be a path or None, got {type(counter_dir).__name__}")
        self._dir = Path(resolved_dir) if resolved_dir is not None else None
        self._value = 0
        self._counts: dict[str, int] = {}
        self._published: dict[str, int] = {SERVE_COUNTER_GENERATE_SENT: 0}
        self._lock = threading.Lock()
        self._listener: socket.socket | None = None
        self._server: threading.Thread | None = None
        self._started = False
        self._closed = False

    @property
    def value(self) -> int:
        return self._value

    def increment(self, count: int = 1, bucket: str | None = None) -> int:
        """Add ``count`` sent calls (and optionally its request bucket) and return new total."""
        _check_count(count)
        key = None
        if bucket is not None:
            key = SERVE_COUNTER_GENERATE_SENT_BUCKETS.get(bucket)
            if key is None:
                raise ValueError(f"not a request bucket: {bucket!r}")
        with self._lock:
            self._value += count
            if key is not None:
                self._counts[key] = self._counts.get(key, 0) + count
            self._publish()
            return self._value

    @property
    def counts(self) -> dict[str, int]:
        """Return a snapshot of all recorded counters."""
        return dict(self._published)

    def add(self, key: str, count: int = 1) -> int:
        """Add ``count`` to serving-side counter ``key`` and return its new value."""
        if key not in SERVE_COUNTERS or key in _GENERATE_SENT_KEYS:
            raise ValueError(f"not a serving-side counter other than generate_sent: {key!r}")
        _check_count(count)
        with self._lock:
            value = self._counts.get(key, 0) + count
            self._counts[key] = value
            self._publish()
            return value

    def _publish(self) -> None:
        self._published = {SERVE_COUNTER_GENERATE_SENT: self._value, **self._counts}
        if self._closed and self._started:
            self._write(None)

    def _record(self) -> dict[str, int]:
        return self._published

    def start(self) -> None:
        """Start publishing counters in ``counter_dir`` if configured."""
        with self._lock:
            if self._dir is None or self._started or self._closed:
                return
            address = f"trtllm-engine-grpc-counter-{os.getpid()}-{uuid.uuid4().hex}"
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server = threading.Thread(
                target=self._answer, args=(listener,), name="grpc-frontend-counter", daemon=True
            )
            self._listener, self._server = listener, server
            try:
                listener.bind("\0" + address)
                listener.listen()
                server.start()
                self._write(address)
            except BaseException:
                self._listener = self._server = None
                _stop_answering(listener)
                if server.ident is not None:
                    server.join(COUNTER_READ_TIMEOUT_S)
                raise
            self._started = True

    def close(self) -> None:
        """Write the final counter snapshot and stop the listener thread."""
        try:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                listener, self._listener = self._listener, None
                try:
                    if self._started:
                        self._write(None)
                finally:
                    if listener is not None:
                        _stop_answering(listener)
        finally:
            if self._server is not None:
                self._server.join(COUNTER_READ_TIMEOUT_S)

    def _answer(self, listener: socket.socket) -> None:
        failing = False
        while True:
            try:
                connection, _ = listener.accept()
            except OSError as error:
                if self._listener is not listener:
                    return
                if not failing:
                    logger.warning(
                        f"GenerateCounter could not accept a connection and keeps trying: {error!r}"
                    )
                    failing = True
                time.sleep(_COUNTER_ACCEPT_RETRY_S)
                continue
            failing = False
            with connection:
                answer = {"pid": os.getpid(), **self._record()}
                try:
                    connection.settimeout(COUNTER_READ_TIMEOUT_S)
                    connection.sendall(json.dumps(answer).encode())
                except OSError:
                    pass

    def _write(self, address: str | None) -> None:
        assert self._dir is not None
        pid = os.getpid()
        data: dict[str, int | str] = {"pid": pid, **self._record()}
        if address is not None:
            data[SERVE_COUNTER_ADDRESS] = address
        try:
            fd, tmp = tempfile.mkstemp(prefix=f".{pid}.", suffix=".tmp", dir=self._dir)
        except FileNotFoundError:
            self._dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=f".{pid}.", suffix=".tmp", dir=self._dir)
        try:
            with os.fdopen(fd, "w") as file:
                file.write(json.dumps(data))
            os.replace(tmp, self._dir / f"{pid}.json")
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _stop_answering(listener: socket.socket) -> None:
    with contextlib.suppress(OSError):
        listener.shutdown(socket.SHUT_RDWR)
    listener.close()


def read_generate_sent_by_pid(counter_dir: str | os.PathLike[str]) -> dict[int, int]:
    """Return each frontend's ``generate_sent`` count in ``counter_dir``, keyed by pid."""
    return {
        pid: record[SERVE_COUNTER_GENERATE_SENT]
        for pid, record in read_serve_counters_by_pid(counter_dir).items()
    }


def read_generate_sent(counter_dir: str | os.PathLike[str]) -> int:
    """Return the total ``generate_sent`` count across all frontends in ``counter_dir``."""
    return sum(read_generate_sent_by_pid(counter_dir).values())


def read_serve_counters_by_pid(counter_dir: str | os.PathLike[str]) -> dict[int, dict[str, int]]:
    """Return each frontend's serving-side counters in ``counter_dir``, keyed by pid."""
    counts: dict[int, dict[str, int]] = {}
    for path in sorted(Path(counter_dir).glob("*.json")):
        pid, record = _read_counter_file(path)
        if pid in counts:
            raise ValueError(f"more than one Generate count for pid {pid} in {counter_dir}")
        counts[pid] = {key: int(record.get(key, 0)) for key in SERVE_COUNTERS}
    return counts


def read_serve_counters(counter_dir: str | os.PathLike[str]) -> dict[str, int]:
    """Return the sum of every serving-side counter across all frontends in ``counter_dir``."""
    totals = dict.fromkeys(SERVE_COUNTERS, 0)
    for record in read_serve_counters_by_pid(counter_dir).values():
        for key, value in record.items():
            totals[key] += value
    return totals


def _read_counter_file(path: Path) -> tuple[int, dict[str, int | str]]:
    data = _counter_record(path.read_text())
    addr = data.get(SERVE_COUNTER_ADDRESS)
    if isinstance(addr, str):
        try:
            return _ask_counter(addr)
        except OSError as error:
            data = _counter_record(path.read_text())
            if SERVE_COUNTER_ADDRESS in data:
                raise OSError(
                    f"the frontend with pid {data['pid']} did not answer for its Generate count "
                    f"({path}): {error!r}"
                ) from error
    return int(data["pid"]), data


def _ask_counter(address: str) -> tuple[int, dict[str, int | str]]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(COUNTER_READ_TIMEOUT_S)
        connection.connect("\0" + address)
        chunks = []
        while chunk := connection.recv(4096):
            chunks.append(chunk)
    if not chunks:
        raise ConnectionResetError(f"no answer from {address}")
    answer = _counter_record(b"".join(chunks).decode())
    return int(answer["pid"]), answer


def _counter_record(text: str) -> dict[str, int | str]:
    data = json.loads(text)
    if not (
        isinstance(data, dict)
        and type(data.get("pid")) is int
        and type(data.get(SERVE_COUNTER_GENERATE_SENT)) is int
        and isinstance(data.get(SERVE_COUNTER_ADDRESS, ""), str)
        and all(type(data[key]) is int for key in SERVE_COUNTERS if key in data)
    ):
        raise ValueError(f"not a Generate count: {text!r}")
    return data
