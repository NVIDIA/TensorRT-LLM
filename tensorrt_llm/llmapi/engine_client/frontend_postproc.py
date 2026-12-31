# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process engine responses in the frontend that owns their formatters."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import replace
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread, current_thread
from time import monotonic
from types import MappingProxyType
from weakref import WeakKeyDictionary

import zmq

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ...disaggregated_params import DisaggregatedParams
from ...executor.utils import EngineDeadError, ErrorResponse, PostprocWorkerConfig, ResponseWrapper
from ...executor.zmq_wire.codec import ZmqStepResponse
from ...executor.zmq_wire.transport import StrictProtoWireError
from ...logger import logger
from ..utils import AsyncQueue, put_queue_front
from .postproc_worker import PostprocProcessor, PostprocWorker
from .result import CompletionOutput, GenerationResult

Response = ZmqStepResponse | ResponseWrapper | ErrorResponse | EngineDeadError
Retire = Callable[[int, GenerationResult], None]
_CompletionState = tuple[list[int], int, object, int, int]


_IMMUTABLE_SCALARS = (bool, int, float, complex, str, bytes)


def _snapshot_formatter_output(value: object) -> object:
    # Deep-copy the formatter's output so later decoding steps cannot mutate a
    # delivered streaming chunk, matching the isolation of IPC pickling.
    if value is None or type(value) in _IMMUTABLE_SCALARS:
        return value
    memo: dict[int, object] = {}
    seen: set[int] = set()
    proxies: list[MappingProxyType[object, object]] = []
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if item is None or type(item) in _IMMUTABLE_SCALARS:
            continue
        item_id = id(item)
        if item_id in seen:
            continue
        seen.add(item_id)
        if isinstance(item, CompletionOutput):
            memo[item_id] = _snapshot_completion(item)
            continue
        if isinstance(item, Mapping):
            if isinstance(item, MappingProxyType):
                proxies.append(item)
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset, deque)):
            pending.extend(item)
        attrs = getattr(item, "__dict__", None)
        if isinstance(attrs, dict):
            pending.extend(attrs.values())
        for cls in type(item).__mro__:
            slots = cls.__dict__.get("__slots__")
            if not slots:
                continue
            slot_names = (slots,) if isinstance(slots, str) else slots
            for name in slot_names:
                if name in ("__dict__", "__weakref__"):
                    continue
                stripped = cls.__name__.lstrip("_")
                attr = (
                    f"_{stripped}{name}"
                    if stripped and name.startswith("__") and not name.endswith("__")
                    else name
                )
                if hasattr(item, attr):
                    pending.append(getattr(item, attr))
    # Register every MappingProxyType in memo before populating any backing dict
    # so nested or shared MappingProxyType instances resolve regardless of order.
    proxy_backings: list[tuple[MappingProxyType[object, object], dict[object, object]]] = []
    for proxy in proxies:
        backing: dict[object, object] = {}
        memo[id(proxy)] = MappingProxyType(backing)
        proxy_backings.append((proxy, backing))
    for proxy, backing in proxy_backings:
        for k, v in proxy.items():
            backing[deepcopy(k, memo)] = deepcopy(v, memo)
    return deepcopy(value, memo)


def _snapshot_completion(output: CompletionOutput) -> CompletionOutput:
    chunk = copy(output)
    chunk.token_ids = copy(chunk.token_ids)
    chunk.logprobs = deepcopy(chunk.logprobs)
    chunk.prompt_logprobs = deepcopy(chunk.prompt_logprobs)
    if isinstance(chunk.additional_context_outputs, dict):
        chunk.additional_context_outputs = chunk.additional_context_outputs.copy()
    if isinstance(chunk.additional_generation_outputs, dict):
        chunk.additional_generation_outputs = chunk.additional_generation_outputs.copy()
    return chunk


def _handoff_completion(
    state: dict[tuple[int, int], _CompletionState],
    client_id: int,
    seq_idx: int,
    output: CompletionOutput,
    *,
    is_final: bool = False,
) -> CompletionOutput | PostprocWorker.CompletionDelta:
    key = (client_id, seq_idx)
    prev = state.get(key)
    token_ids = output.token_ids
    logprobs = output.logprobs
    can_delta = (
        not is_final
        and output.finish_reason is None
        and output._text_append_only
        and prev is not None
        and token_ids is not None
        and prev[0] is token_ids
        and len(token_ids) >= prev[1]
        and output._last_token_ids_len == prev[1]
        and output._last_text_len == prev[4]
        and len(output.text) >= prev[4]
        and (
            (prev[2] is None and logprobs is None)
            or (
                prev[2] is logprobs
                and logprobs is not None
                and len(logprobs) >= prev[3]
                and output._last_logprobs_len == prev[3]
            )
        )
    )
    if can_delta:
        assert prev is not None and token_ids is not None
        text_delta = output.text[prev[4] :]
        token_ids_delta = token_ids[prev[1] :]
        logprobs_delta = deepcopy(logprobs[prev[3] :]) if logprobs is not None else None
        state[key] = (
            token_ids,
            len(token_ids),
            logprobs,
            len(logprobs) if logprobs is not None else 0,
            len(output.text),
        )
        return PostprocWorker.CompletionDelta(
            index=output.index,
            text_delta=text_delta,
            token_ids_delta=token_ids_delta,
            logprobs_delta=logprobs_delta,
            last_text_len=output._last_text_len,
            last_token_ids_len=output._last_token_ids_len,
            last_logprobs_len=output._last_logprobs_len,
            cumulative_logprob=output.cumulative_logprob,
            prompt_logprobs=deepcopy(output.prompt_logprobs),
            finish_reason=output.finish_reason,
            stop_reason=output.stop_reason,
            generation_logits=output.generation_logits,
            additional_context_outputs=(
                output.additional_context_outputs.copy()
                if isinstance(output.additional_context_outputs, dict)
                else output.additional_context_outputs
            ),
            additional_generation_outputs=(
                output.additional_generation_outputs.copy()
                if isinstance(output.additional_generation_outputs, dict)
                else output.additional_generation_outputs
            ),
            disaggregated_params=output.disaggregated_params,
            request_perf_metrics=output.request_perf_metrics,
            wire_prompt_len=output._wire_prompt_len,
            wire_prompt_text=output._wire_prompt_text,
            spec_dec_counters=output._spec_dec_counters,
        )
    if token_ids is not None:
        state[key] = (
            token_ids,
            len(token_ids),
            logprobs,
            len(logprobs) if logprobs is not None else 0,
            len(output.text),
        )
    else:
        state.pop(key, None)
    return _snapshot_completion(output)


def _clear_completion_state(state: dict[tuple[int, int], _CompletionState], client_id: int) -> None:
    for key in [k for k in state if k[0] == client_id]:
        state.pop(key, None)


class _DiscardRecord:
    __slots__ = ("client_id", "reason")

    def __init__(self, client_id: int, reason: str = "rollback") -> None:
        self.client_id = client_id
        self.reason = reason


class _Shard:
    def __init__(
        self,
        config: PostprocWorkerConfig,
        index: int,
        process: Callable[["_Shard", Response, GenerationResult], None],
        on_exit: Callable[["_Shard"], None],
        *,
        tokenizer: object | None = None,
    ) -> None:
        self.index = index
        self.dead = False
        self.completion_state: dict[tuple[int, int], _CompletionState] = {}
        self.processor = PostprocProcessor(
            config.postprocess_tokenizer_dir,
            PostprocWorker.default_record_creator,
            config.post_processor_hook,
            allow_logits=True,
            tokenizer=tokenizer,
        )
        self.queue: SimpleQueue[tuple[Response, GenerationResult] | _DiscardRecord | None] = (
            SimpleQueue()
        )
        self._on_exit = on_exit
        # A formatter is user code and may never return. Its thread must also
        # allow the process to exit after the frontend has shut down.
        self.thread = Thread(
            target=self._run, args=(process,), name=f"frontend_postproc_{index}", daemon=True
        )

    def _run(self, process: Callable[["_Shard", Response, GenerationResult], None]) -> None:
        try:
            while (item := self.queue.get()) is not None:
                if isinstance(item, _DiscardRecord):
                    _clear_completion_state(self.completion_state, item.client_id)
                    self.processor.end_record(item.client_id, item.reason)
                else:
                    process(self, *item)
        finally:
            self.completion_state.clear()
            self.processor.close_records()
            self._on_exit(self)


class FrontendPostprocPool:
    """Run one FIFO postprocessing lane per client-id shard."""

    def __init__(self, config: PostprocWorkerConfig, *, tokenizer: object | None = None) -> None:
        self._lock = Lock()
        self._closed = False
        self._finished: WeakKeyDictionary[GenerationResult, str] = WeakKeyDictionary()
        self._pending: dict[GenerationResult, Retire] = {}
        self._pending_counts: dict[GenerationResult, int] = {}
        self._publishing_terminal: WeakKeyDictionary[
            GenerationResult, tuple[Response | PostprocWorker.Output | None, bool]
        ] = WeakKeyDictionary()
        self._terminal_delivery_events: WeakKeyDictionary[GenerationResult, Event] = (
            WeakKeyDictionary()
        )
        self._shards = [
            _Shard(
                config,
                index,
                self._process,
                self._on_shard_exit,
                tokenizer=tokenizer,
            )
            for index in range(config.num_postprocess_workers)
        ]
        for shard in self._shards:
            shard.thread.start()

    @staticmethod
    def _put_output(
        result: GenerationResult,
        output: Response | PostprocWorker.Output,
        *,
        front: bool = False,
    ) -> None:
        try:
            if front:
                put_queue_front(result.queue, output, notify=True)
            else:
                result.queue.put(output)
        except AsyncQueue.EventLoopShutdownError:
            logger.debug(f"Event loop closed for postprocessed request {result.request_id}")

    @staticmethod
    def _mark_stop_string_matched(result: GenerationResult) -> None:
        if result._aborted:
            return
        str_stopped = result.__dict__.get("_str_stopped_outputs")
        if isinstance(str_stopped, dict):
            str_stopped[0] = True

    @staticmethod
    def _abort_result_best_effort(result: GenerationResult) -> None:
        if result._aborted:
            return
        try:
            result.abort()
        except (OSError, RuntimeError, StrictProtoWireError, zmq.ZMQError) as exc:
            logger.debug(f"Unable to cancel postprocessed request {result.request_id}: {exc}")

    def _claim_final_locked(
        self,
        result: GenerationResult,
        retire: Retire,
        *,
        reason: str = "error",
        pending_output: Response | PostprocWorker.Output | None = None,
        pending_front: bool = False,
    ) -> Retire | None:
        if result in self._finished:
            return None
        self._finished[result] = reason
        pending_counts = self.__dict__.get("_pending_counts")
        if pending_counts is not None:
            pending_counts.pop(result, None)
        if pending_output is not None:
            self.__dict__.setdefault("_publishing_terminal", WeakKeyDictionary())[result] = (
                pending_output,
                pending_front,
            )
        pending_retire = self._pending.pop(result, None)
        return pending_retire if pending_retire is not None else retire

    def is_finished(self, result: GenerationResult) -> bool:
        with self._lock:
            return result in self._finished

    def pending_count(self, result: GenerationResult) -> int:
        """Return a lock-free snapshot of queued or in-flight responses for ``result``."""
        pending_counts = self.__dict__.get("_pending_counts")
        return 0 if pending_counts is None else pending_counts.get(result, 0)

    def buffered_count(
        self,
        result: GenerationResult,
        queue_depth: Callable[[object], int],
    ) -> int:
        """Return exact buffered depth across ``result.queue`` and pending shard work.

        ``_process`` publishes to ``result.queue`` and decrements ``_pending_counts``
        under ``self._lock``, so reading both under the same lock yields an exact sum.
        """
        with self._lock:
            pending_counts = self.__dict__.get("_pending_counts")
            pending = 0 if pending_counts is None else pending_counts.get(result, 0)
            return queue_depth(result.queue) + pending

    def _put_terminal_once(
        self,
        result: GenerationResult,
        output: Response | PostprocWorker.Output,
        *,
        wait_if_in_flight: bool = False,
        front: bool = False,
    ) -> None:
        events = self.__dict__.setdefault("_terminal_delivery_events", WeakKeyDictionary())
        publishing = self.__dict__.setdefault("_publishing_terminal", WeakKeyDictionary())
        with self._lock:
            done_event = events.get(result)
            if done_event is None:
                done_event = Event()
                events[result] = done_event
                publishing.pop(result, None)
                owner = True
            else:
                owner = False
        if owner:
            try:
                self._put_output(result, output, front=front)
            finally:
                done_event.set()
        elif wait_if_in_flight:
            done_event.wait()

    def _publish_terminal(
        self,
        result: GenerationResult,
        output: Response | PostprocWorker.Output | None,
        retire: Retire,
        *,
        front: bool = False,
    ) -> None:
        published = getattr(result, "_postproc_terminal_published", None)
        if published is None:
            published = Event()
            result._postproc_terminal_published = published
        publishing = self.__dict__.setdefault("_publishing_terminal", WeakKeyDictionary())
        events = self.__dict__.setdefault("_terminal_delivery_events", WeakKeyDictionary())
        if output is not None:
            with self._lock:
                if result not in events:
                    publishing[result] = (output, front)
        try:
            try:
                retire(result.request_id, result)
            finally:
                if output is not None:
                    self._put_terminal_once(result, output, wait_if_in_flight=True, front=front)
                else:
                    with self._lock:
                        publishing.pop(result, None)
        finally:
            with self._lock:
                publishing.pop(result, None)
            published.set()

    def claim_unavailable(
        self,
        result: GenerationResult,
        retire: Retire,
    ) -> tuple[bool, Callable[[], None] | None]:
        """Return whether postprocessing can still accept work for ``result``.

        When the pool is closed or this request's shard has already exited,
        terminal error delivery is claimed atomically here and the caller must
        invoke the returned callback outside its own locks to retire mappings
        before publishing the terminal error.
        """
        shard = self._shards[result.request_id % len(self._shards)]
        with self._lock:
            if result in self._finished:
                return False, None
            if self._closed:
                error = EngineDeadError(RuntimeError("Frontend postprocessing shut down"))
                reason = "shutdown"
            elif shard.dead:
                error = EngineDeadError(
                    RuntimeError(f"Frontend postprocessing shard {shard.index} exited unexpectedly")
                )
                reason = "shard_exit"
            else:
                return True, None
            claimed = self._claim_final_locked(result, retire, reason=reason)
            if claimed is None:
                return False, None

            def _finalize(
                _retire: Retire = claimed,
                _result: GenerationResult = result,
                _error: EngineDeadError = error,
            ) -> None:
                self._publish_terminal(_result, _error, _retire)

            return False, _finalize

    def discard(self, result: GenerationResult, retire: Retire) -> bool:
        """Claim terminal state for a failed submission and drop any shard state."""
        shard = self._shards[result.request_id % len(self._shards)]
        with self._lock:
            if result in self._finished:
                return False
            self._finished[result] = "rollback"
            pending_counts = self.__dict__.get("_pending_counts")
            if pending_counts is not None:
                pending_counts.pop(result, None)
            was_pending = self._pending.pop(result, None) is not None
            if was_pending and not self._closed and not shard.dead:
                shard.queue.put(_DiscardRecord(result.request_id))
        try:
            retire(result.request_id, result)
        finally:
            published = getattr(result, "_postproc_terminal_published", None)
            if published is not None:
                published.set()
        return True

    def _on_shard_exit(self, shard: _Shard) -> None:
        error = EngineDeadError(
            RuntimeError(f"Frontend postprocessing shard {shard.index} exited unexpectedly")
        )
        retired: list[tuple[GenerationResult, Retire]] = []
        with self._lock:
            shard.dead = True
            if not self._closed:
                num_shards = len(self._shards)
                for result, retire in list(self._pending.items()):
                    if result.request_id % num_shards == shard.index:
                        claimed = self._claim_final_locked(
                            result, retire, reason="shard_exit", pending_output=error
                        )
                        if claimed is not None:
                            retired.append((result, claimed))
        for result, retire in retired:
            try:
                self._abort_result_best_effort(result)
            finally:
                self._publish_terminal(result, error, retire)
        while True:
            try:
                item = shard.queue.get_nowait()
            except Empty:
                break
            if isinstance(item, tuple):
                release_undelivered_response(item[0])

    def submit(self, response: Response, result: GenerationResult, retire: Retire) -> None:
        if isinstance(response, EngineDeadError):
            self.fail(result, response, retire)
            return
        shard = self._shards[result.request_id % len(self._shards)]
        claimed_retire: Retire | None = None
        shard_error: EngineDeadError | None = None
        with self._lock:
            if not self._closed and result not in self._finished:
                if shard.dead:
                    shard_error = EngineDeadError(
                        RuntimeError(
                            f"Frontend postprocessing shard {shard.index} exited unexpectedly"
                        )
                    )
                    claimed_retire = self._claim_final_locked(
                        result, retire, reason="shard_exit", pending_output=shard_error
                    )
                else:
                    self._pending[result] = retire
                    pending_counts = self.__dict__.setdefault("_pending_counts", {})
                    pending_counts[result] = pending_counts.get(result, 0) + 1
                    shard.queue.put((response, result))
                    return
        if claimed_retire is not None:
            try:
                self._abort_result_best_effort(result)
            finally:
                self._publish_terminal(result, shard_error, claimed_retire)
        release_undelivered_response(response)

    def is_shard_thread(self, thread: Thread | None = None) -> bool:
        """Whether ``thread`` (default: current thread) is one of this pool's shard threads."""
        target = current_thread() if thread is None else thread
        return any(shard.thread is target for shard in self._shards)

    def fail(
        self,
        result: GenerationResult,
        error: EngineDeadError | ErrorResponse,
        retire: Retire,
        *,
        reason: str = "error",
        front: bool = False,
    ) -> None:
        """Deliver a terminal error even when this request's formatter is blocked.

        When ``front`` is True, enqueue ``error`` ahead of unread items in
        ``result.queue`` so slow consumers see the abort without draining backlog.
        """
        shard = self._shards[result.request_id % len(self._shards)]
        with self._lock:
            was_pending = result in self._pending
            claimed_retire = self._claim_final_locked(
                result, retire, reason=reason, pending_output=error, pending_front=front
            )
            if claimed_retire is not None and was_pending and not self._closed and not shard.dead:
                shard.queue.put(_DiscardRecord(result.request_id, reason))
        if claimed_retire is not None:
            self._publish_terminal(result, error, claimed_retire, front=front)

    def deliver_many(
        self,
        results: list[GenerationResult],
        error: EngineDeadError,
        retire: Retire,
        *,
        reason: str = "error",
    ) -> list[tuple[GenerationResult, Retire, Event]]:
        """Claim and deliver terminal errors without acquiring caller locks.

        Also wakes any result already claimed by a concurrent terminal path
        (such as ``fail()``) whose retirement is still blocked on caller locks.
        """
        claimed: list[tuple[GenerationResult, Retire, Event]] = []
        to_deliver: list[tuple[GenerationResult, Response | PostprocWorker.Output, bool]] = []
        events = self.__dict__.setdefault("_terminal_delivery_events", WeakKeyDictionary())
        publishing = self.__dict__.setdefault("_publishing_terminal", WeakKeyDictionary())
        with self._lock:
            for result in results:
                claimed_retire = self._claim_final_locked(result, retire, reason=reason)
                if claimed_retire is not None:
                    published = getattr(result, "_postproc_terminal_published", None)
                    if published is None:
                        published = Event()
                        result._postproc_terminal_published = published
                    claimed.append((result, claimed_retire, published))
                    to_deliver.append((result, error, False))
                elif result not in events and result in publishing:
                    pending_output, pending_front = publishing[result]
                    to_deliver.append(
                        (
                            result,
                            error if pending_output is None else pending_output,
                            pending_front,
                        )
                    )
        for result, output, front in to_deliver:
            try:
                self._put_terminal_once(result, output, front=front)
            except Exception:  # noqa: BLE001 - a full/closed queue must not stop the sweep
                pass
        return claimed

    @staticmethod
    def retire_many(claimed: list[tuple[GenerationResult, Retire, Event]]) -> None:
        """Retire mappings for results previously claimed by ``deliver_many``."""
        for result, claimed_retire, published in claimed:
            try:
                claimed_retire(result.request_id, result)
            except Exception:  # noqa: BLE001 - best-effort retirement during sweep
                pass
            finally:
                published.set()

    def fail_many(
        self,
        results: list[GenerationResult],
        error: EngineDeadError,
        retire: Retire,
        *,
        reason: str = "error",
    ) -> None:
        """Deliver terminal errors to all claimed results before retiring mappings."""
        claimed = self.deliver_many(results, error, retire, reason=reason)
        self.retire_many(claimed)

    def _process(self, shard: _Shard, response: Response, result: GenerationResult) -> None:
        processor = shard.processor
        client_id = result.request_id
        with self._lock:
            pending = result in self._pending
            end_reason = self._finished.get(result, "shutdown")
        if not pending:
            _clear_completion_state(shard.completion_state, client_id)
            processor.end_record(client_id, end_reason)
            release_undelivered_response(response)
            return

        abort = False
        try:
            output: Response | PostprocWorker.Output | None
            if isinstance(response, (EngineDeadError, ErrorResponse)) or response.has_error():
                _clear_completion_state(shard.completion_state, client_id)
                processor.end_record(client_id, "error")
                output = response
                final = True
            else:
                params = result.disaggregated_params
                if (
                    result._multimodal_hashes is not None
                    and getattr(response.result, "mm_embedding_handles", None) is not None
                ):
                    params = replace(
                        params or DisaggregatedParams(), multimodal_hashes=result._multimodal_hashes
                    )
                output = processor.process(
                    PostprocWorker.Input(
                        rsp=response,
                        sampling_params=result.sampling_params,
                        postproc_params=result.postproc_params,
                        disaggregated_params=params,
                        streaming=result._streaming,
                    ),
                    client_id,
                    request=result._generation_request,
                )
                if isinstance(output, PostprocWorker.Output):
                    # Each IPC handoff owns a snapshot of the mutable record.
                    value = output.res
                    if isinstance(value, CompletionOutput):
                        value = (
                            _snapshot_completion(value)
                            if result.postproc_params is not None
                            else _handoff_completion(
                                shard.completion_state,
                                client_id,
                                0,
                                value,
                                is_final=output.is_final,
                            )
                        )
                    elif isinstance(value, PostprocWorker.SequenceOutputs):
                        value = PostprocWorker.SequenceOutputs(
                            tuple(
                                _snapshot_completion(chunk)
                                if result.postproc_params is not None
                                else _handoff_completion(
                                    shard.completion_state,
                                    client_id,
                                    seq_idx,
                                    chunk,
                                    is_final=output.is_final,
                                )
                                for seq_idx, chunk in enumerate(value.outputs)
                            ),
                            value.active_index,
                        )
                    else:
                        value = _snapshot_formatter_output(value)
                    output = output._replace(
                        res=value,
                        metrics=output.metrics.copy() if output.metrics is not None else None,
                    )
                    final = output.is_final
                    abort = output.should_abort
                else:
                    final = abort = isinstance(output, ErrorResponse)
        except (
            Exception,
            asyncio.CancelledError,
        ) as exc:  # noqa: BLE001 - isolate formatter cancellation and snapshot failures
            logger.error(f"Postprocessing failed for request {client_id}: {exc}")
            _clear_completion_state(shard.completion_state, client_id)
            processor.end_record(client_id, "postprocessing_error")
            output = ErrorResponse(client_id, f"Postprocessing error: {exc}", client_id)
            final = abort = True
        if final:
            _clear_completion_state(shard.completion_state, client_id)

        retire: Retire | None = None
        end_reason = "shutdown"
        stop_matched = isinstance(output, PostprocWorker.Output) and output.stop_string_matched
        if final:
            with self._lock:
                retire = self._pending.pop(result, None)
                pending_counts = self.__dict__.get("_pending_counts")
                if pending_counts is not None:
                    pending_counts.pop(result, None)
                if retire is not None:
                    self._finished[result] = "final"
                    if output is not None:
                        # While abort is pending, publish None as a sentinel so a
                        # concurrent deliver_many() delivers its EngineDeadError
                        # rather than exposing an output with abort_sent=False.
                        self.__dict__.setdefault("_publishing_terminal", WeakKeyDictionary())[
                            result
                        ] = (None if abort else output, False)
                else:
                    end_reason = self._finished.get(result, "shutdown")
            if retire is not None:
                try:
                    if abort:
                        if stop_matched:
                            self._mark_stop_string_matched(result)
                        self._abort_result_best_effort(result)
                    if abort and result._aborted and isinstance(output, PostprocWorker.Output):
                        output = output._replace(abort_sent=True)
                finally:
                    self._publish_terminal(result, output, retire)
        else:
            with self._lock:
                pending = result in self._pending
            if abort and pending:
                if stop_matched:
                    self._mark_stop_string_matched(result)
                self._abort_result_best_effort(result)
            if abort and result._aborted and isinstance(output, PostprocWorker.Output):
                output = output._replace(abort_sent=True)
            with self._lock:
                retire = self._pending.get(result)
                if retire is not None:
                    try:
                        if output is not None:
                            self._put_output(result, output)
                    finally:
                        pending_counts = self.__dict__.get("_pending_counts")
                        if pending_counts is not None:
                            remaining = pending_counts.get(result, 0) - 1
                            if remaining <= 0:
                                pending_counts.pop(result, None)
                            else:
                                pending_counts[result] = remaining
                else:
                    end_reason = self._finished.get(result, "shutdown")
        if retire is None:
            _clear_completion_state(shard.completion_state, client_id)
            processor.end_record(client_id, end_reason)
        if retire is None or (isinstance(output, ErrorResponse) and output is not response):
            release_undelivered_response(response)

    def shutdown(self, timeout: float = 5.0, *, error: EngineDeadError | None = None) -> None:
        """Close admission and drain accepted work up to a shared deadline."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for shard in self._shards:
                shard.queue.put(None)
        deadline = monotonic() + timeout
        for shard in self._shards:
            shard.thread.join(timeout=max(0.0, deadline - monotonic()))

        if error is None:
            error = EngineDeadError(RuntimeError("Frontend postprocessing shut down"))
        retired: list[tuple[GenerationResult, Retire]] = []
        with self._lock:
            for result, retire in list(self._pending.items()):
                claimed = self._claim_final_locked(
                    result, retire, reason="shutdown", pending_output=error
                )
                if claimed is not None:
                    retired.append((result, claimed))
        for result, retire in retired:
            self._publish_terminal(result, error, retire)

        # Release any responses still waiting in any shard queue (including a
        # blocked shard or one that exited concurrently with shutdown).
        for shard in self._shards:
            while True:
                try:
                    item = shard.queue.get_nowait()
                except Empty:
                    break
                if isinstance(item, tuple):
                    release_undelivered_response(item[0])
            if shard.thread.is_alive():
                shard.queue.put(None)
