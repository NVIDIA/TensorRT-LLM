# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process engine responses in the frontend that owns their formatters."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy, deepcopy
from queue import Empty, SimpleQueue
from threading import Lock, Thread
from time import monotonic
from weakref import WeakSet

import zmq

from ..._torch.pyexecutor.llm_request import release_undelivered_response
from ...executor.utils import EngineDeadError, ErrorResponse, PostprocWorkerConfig, ResponseWrapper
from ...executor.zmq_wire.codec import ZmqStepResponse
from ...executor.zmq_wire.transport import StrictProtoWireError
from ...logger import logger
from ..utils import AsyncQueue
from .postproc_worker import PostprocProcessor, PostprocWorker
from .result import CompletionOutput, GenerationResult

Response = ZmqStepResponse | ResponseWrapper | ErrorResponse | EngineDeadError
Retire = Callable[[int, GenerationResult], None]


def _snapshot_formatter_output(value: object) -> object:
    # Copy the formatter's containers while preserving opaque values that
    # the formatter may have embedded in them.
    if type(value) not in (dict, list, tuple, set, bytearray):
        return value
    memo: dict[int, object] = {}
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if type(item) is dict:
            pending.extend(item)
            pending.extend(item.values())
        elif type(item) is list or type(item) is tuple or type(item) is set:
            pending.extend(item)
        elif type(item) is not bytearray:
            memo[id(item)] = item
    return deepcopy(value, memo)


def _snapshot_completion(output: CompletionOutput) -> CompletionOutput:
    chunk = copy(output)
    chunk.token_ids = copy(chunk.token_ids)
    chunk.logprobs = copy(chunk.logprobs)
    return chunk


class _Shard:
    def __init__(
        self,
        config: PostprocWorkerConfig,
        index: int,
        process: Callable[[PostprocProcessor, Response, GenerationResult], None],
    ) -> None:
        self.processor = PostprocProcessor(
            config.postprocess_tokenizer_dir,
            PostprocWorker.default_record_creator,
            config.post_processor_hook,
        )
        self.queue: SimpleQueue[tuple[Response, GenerationResult] | None] = SimpleQueue()
        # A formatter is user code and may never return. Its thread must also
        # allow the process to exit after the frontend has shut down.
        self.thread = Thread(
            target=self._run, args=(process,), name=f"frontend_postproc_{index}", daemon=True
        )

    def _run(
        self, process: Callable[[PostprocProcessor, Response, GenerationResult], None]
    ) -> None:
        try:
            while (item := self.queue.get()) is not None:
                process(self.processor, *item)
        finally:
            self.processor.close_records()


class FrontendPostprocPool:
    """Run one FIFO postprocessing lane per client-id shard."""

    def __init__(self, config: PostprocWorkerConfig) -> None:
        self._lock = Lock()
        self._closed = False
        self._finished: WeakSet[GenerationResult] = WeakSet()
        self._pending: dict[GenerationResult, Retire] = {}
        self._shards = [
            _Shard(config, index, self._process) for index in range(config.num_postprocess_workers)
        ]
        for shard in self._shards:
            shard.thread.start()

    def submit(self, response: Response, result: GenerationResult, retire: Retire) -> None:
        if isinstance(response, EngineDeadError):
            self.fail(result, response, retire)
            return
        shard = self._shards[result.request_id % len(self._shards)]
        with self._lock:
            if not self._closed and result not in self._finished:
                self._pending[result] = retire
                shard.queue.put((response, result))
                return
        release_undelivered_response(response)

    def fail(self, result: GenerationResult, error: EngineDeadError, retire: Retire) -> None:
        """Deliver a terminal error even when this request's formatter is blocked."""
        with self._lock:
            if result not in self._finished:
                self._publish_locked(result, retire, error, final=True)

    def _publish_locked(
        self,
        result: GenerationResult,
        retire: Retire,
        output: Response | PostprocWorker.Output,
        *,
        final: bool,
    ) -> None:
        if final:
            self._finished.add(result)
            self._pending.pop(result, None)
            retire(result.request_id, result)
        try:
            result.queue.put(output)
        except AsyncQueue.EventLoopShutdownError:
            logger.debug(f"Event loop closed for postprocessed request {result.request_id}")

    def _process(
        self, processor: PostprocProcessor, response: Response, result: GenerationResult
    ) -> None:
        client_id = result.request_id
        with self._lock:
            pending = result in self._pending
        if not pending:
            processor.end_record(client_id, "shutdown")
            release_undelivered_response(response)
            return

        abort = False
        try:
            output: Response | PostprocWorker.Output | None
            if isinstance(response, (EngineDeadError, ErrorResponse)) or response.has_error():
                processor.end_record(client_id, "error")
                output = response
                final = True
            else:
                output = processor.process(
                    PostprocWorker.Input(
                        rsp=response,
                        sampling_params=result.sampling_params,
                        postproc_params=result.postproc_params,
                        disaggregated_params=result.disaggregated_params,
                        streaming=result._streaming,
                    ),
                    client_id,
                    request=result._generation_request,
                )
                if isinstance(output, PostprocWorker.Output):
                    # Each IPC handoff owns a snapshot of the mutable record.
                    value = output.res
                    if isinstance(value, CompletionOutput):
                        value = _snapshot_completion(value)
                    elif isinstance(value, PostprocWorker.SequenceOutputs):
                        value = PostprocWorker.SequenceOutputs(
                            tuple(_snapshot_completion(chunk) for chunk in value.outputs)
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
        except Exception as exc:  # noqa: BLE001 - isolate failures copying arbitrary formatter output
            logger.error(f"Postprocessing snapshot failed for request {client_id}: {exc}")
            processor.end_record(client_id, "postprocessing_error")
            output = ErrorResponse(client_id, f"Postprocessing error: {exc}", client_id)
            final = abort = True

        with self._lock:
            pending = result in self._pending
        if abort and pending and not result._aborted:
            try:
                result.abort()
            except (OSError, StrictProtoWireError, zmq.ZMQError) as exc:
                logger.debug(f"Unable to cancel postprocessed request {client_id}: {exc}")
        if abort and result._aborted and isinstance(output, PostprocWorker.Output):
            output = output._replace(abort_sent=True)

        with self._lock:
            retire = self._pending.get(result)
            if retire is not None and output is not None:
                self._publish_locked(result, retire, output, final=final)
        if retire is None:
            processor.end_record(client_id, "shutdown")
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
        with self._lock:
            for result, retire in list(self._pending.items()):
                self._publish_locked(result, retire, error, final=True)

        # A blocked shard may still own a response. It will discard it after
        # formatting; release every response still waiting in its queue now.
        for shard in self._shards:
            if shard.thread.is_alive():
                while True:
                    try:
                        item = shard.queue.get_nowait()
                    except Empty:
                        break
                    if item is not None:
                        release_undelivered_response(item[0])
                shard.queue.put(None)
