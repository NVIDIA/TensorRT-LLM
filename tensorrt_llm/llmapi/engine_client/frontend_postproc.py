# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process engine responses in the frontend that owns their formatters."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from threading import Lock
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


class _Shard:
    def __init__(self, config: PostprocWorkerConfig, index: int) -> None:
        self.processor = PostprocProcessor(
            config.postprocess_tokenizer_dir,
            PostprocWorker.default_record_creator,
            config.post_processor_hook,
        )
        self.finished: WeakSet[GenerationResult] = WeakSet()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"frontend_postproc_{index}"
        )

    def process(self, response: Response, result: GenerationResult, retire: Retire) -> None:
        client_id = result.request_id
        if result in self.finished:
            release_undelivered_response(response)
            return

        abort = False
        if isinstance(response, (EngineDeadError, ErrorResponse)) or response.has_error():
            self.processor.end_record(client_id, "error")
            output = response
            final = True
        else:
            request = result._generation_request
            output = self.processor.process(
                PostprocWorker.Input(
                    rsp=response,
                    sampling_params=result.sampling_params,
                    postproc_params=result.postproc_params,
                    disaggregated_params=result.disaggregated_params,
                    streaming=result._streaming,
                ),
                client_id,
                request=request,
            )
            if output is None:
                return
            if isinstance(output, PostprocWorker.Output):
                # The stateful detokenizer updates the same CompletionOutput
                # on the next step. Capture this chunk before queuing it.
                if isinstance(output.res, CompletionOutput):
                    chunk = copy(output.res)
                    chunk.token_ids = copy(chunk.token_ids)
                    chunk.logprobs = copy(chunk.logprobs)
                    output = output._replace(res=chunk)
                else:
                    output = output._replace(res=_snapshot_formatter_output(output.res))
                if output.metrics is not None:
                    output = output._replace(metrics=output.metrics.copy())
                final = output.is_final
                abort = output.should_abort
            else:
                final = True
                abort = True

        if abort and not result._aborted:
            try:
                result.abort()
            except (OSError, StrictProtoWireError, zmq.ZMQError) as exc:
                logger.debug(f"Unable to cancel postprocessed request {client_id}: {exc}")
        if abort and result._aborted and isinstance(output, PostprocWorker.Output):
            output = output._replace(abort_sent=True)
        if final:
            self.finished.add(result)
            retire(client_id, result)
        try:
            result.queue.put(output)
        except AsyncQueue.EventLoopShutdownError:
            logger.debug(f"Event loop closed for postprocessed request {client_id}")


class FrontendPostprocPool:
    """Run one FIFO postprocessing lane per client-id shard."""

    def __init__(self, config: PostprocWorkerConfig) -> None:
        self._shards = [_Shard(config, index) for index in range(config.num_postprocess_workers)]
        self._lock = Lock()
        self._closed = False

    def submit(self, response: Response, result: GenerationResult, retire: Retire) -> None:
        shard = self._shards[result.request_id % len(self._shards)]
        with self._lock:
            if not self._closed:
                shard.executor.submit(shard.process, response, result, retire)
                return
        release_undelivered_response(response)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
        for shard in self._shards:
            # Drain accepted work before closing the records. The proxy can
            # then fail requests that never received a terminal response.
            shard.executor.shutdown(wait=True)
            shard.processor.close_records()
