# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A VisualGen engine that also serves streaming sessions.

A session keeps the model state for one prompt alive on the worker, delivers
results one advance at a time and takes input while it runs. The inputs it
accepts and the streams it produces are what its pipeline declares; read them
from ``session.capabilities``. With a pipeline that declares the inputs
``action`` and ``camera``::

    from tensorrt_llm.visual_gen import SessionInput, StreamingVisualGen

    engine = StreamingVisualGen(model)

    # An interactive pipeline: one call is one advance and returns its result.
    with engine.open_session("a robot arm stacks the blocks") as session:
        action = session.capabilities.input("action")
        camera = session.capabilities.input("camera")
        for move, pose in steps:
            result = session.advance(SessionInput(action, move), SessionInput(camera, pose))
            if result.done:
                break
            show(result.video)  # valid until the next advance; copy() keeps it

    # Any pipeline: submit ahead and read the results as they arrive.
    with engine.open_session("a robot arm stacks the blocks") as session:
        action = session.capabilities.input("action")
        camera = session.capabilities.input("camera")
        session.submit(SessionInput(action, move), SessionInput(camera, pose))
        with session.results() as results:
            for result in results:
                if result.done:
                    break
                show(result.video)

Each call has an async form: ``open_session_async()``, ``advance_async()``,
``submit_async()``, ``close_async()`` and ``async for`` over ``results()``.
"""

import asyncio
import secrets
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import AsyncIterator, Callable, Iterator, List, Literal, Optional, Union, overload

from tensorrt_llm._torch.visual_gen import DiffusionRequest, DiffusionResponse
from tensorrt_llm._torch.visual_gen.output import to_visual_gen_output
from tensorrt_llm._torch.visual_gen.output_stream import OutputChunk, OutputInbox, StreamRequest
from tensorrt_llm._torch.visual_gen.streaming_executor import StreamingDiffusionRemoteClient
from tensorrt_llm.llmapi.utils import set_api_status
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.output import VisualGenOutput
from tensorrt_llm.visual_gen.params import (
    VisualGenParams,
    prepare_reference_slots,
    validate_visual_gen_params,
)
from tensorrt_llm.visual_gen.session import VisualGenSession
from tensorrt_llm.visual_gen.session_errors import EngineBusy
from tensorrt_llm.visual_gen.streaming_args import StreamingVisualGenArgs
from tensorrt_llm.visual_gen.visual_gen import VisualGen, VisualGenResult

__all__ = [
    "StreamingVisualGen",
    "VisualGenOutputStream",
]


class _SessionRequestPreparation:
    """Builds a session request on a worker thread for a caller that may leave.

    The thread cannot be stopped. A request it finishes after the caller
    abandoned it is never sent, so its shared-memory payload is released: by
    the thread when it finishes later, by ``abandon`` when it already has.
    """

    def __init__(self, build: Callable[[], DiffusionRequest]):
        self._build = build
        self._lock = threading.Lock()
        self._request: Optional[DiffusionRequest] = None
        self._abandoned = False

    def run(self) -> DiffusionRequest:
        request = self._build()
        with self._lock:
            if not self._abandoned:
                self._request = request
                return request
        self._release(request)
        return request

    def abandon(self) -> None:
        with self._lock:
            self._abandoned = True
            request, self._request = self._request, None
        if request is not None:
            self._release(request)

    @staticmethod
    def _release(request: DiffusionRequest) -> None:
        try:
            # Rebuilding the references from shared memory drops the producer's hold.
            request.refs_from_shm()
        except RuntimeError as e:
            logger.warning(f"VisualGen: failed to release an unsent session request: {e}")


class _StreamingVisualGenResult(VisualGenResult):
    """A ``VisualGenResult`` of an engine that serves sessions.

    A single-prompt request the worker refused because a session holds the
    model instance raises ``EngineBusy``.
    """

    def _resolved_value(self):
        if (
            self._batch_size is None
            and isinstance(self._resolved, VisualGenOutput)
            and self._resolved.error is not None
            and getattr(self, "_error_type", None) == "busy"
        ):
            raise EngineBusy(self._resolved.error)
        return super()._resolved_value()


@set_api_status("prototype")
class VisualGenOutputStream(_StreamingVisualGenResult):
    """Read the chunks of one request in order. Use one reader at a time.

    Iterate with ``for`` or ``async for``. Use ``result()`` or ``await stream``
    to get the final metrics. Waiting for the final result consumes unread
    chunks. A failure also raises on subsequent calls to ``result()``.

    Use ``cancel()`` if you stop reading early. It stops client delivery.
    The worker can still finish the request. More than eight unread chunks
    cause a terminal error to bound memory use on the client. Finishing
    without any output chunks also raises an error.
    """

    def __init__(self, executor: StreamingDiffusionRemoteClient, inbox: OutputInbox):
        super().__init__(inbox.request_id, executor)
        self._inbox = inbox
        self._reading = threading.Lock()

    def cancel(self) -> None:
        """Discard pending and future output on this client."""
        self._inbox.stop("Output stream cancelled")

    def _consume(self, response: DiffusionResponse) -> Optional[VisualGenOutput]:
        if isinstance(response, OutputChunk):
            return to_visual_gen_output(response)
        self._resolved = self._build_resolved(response)
        self._finished = True
        self._resolved_value()
        return None

    def _begin_read(self) -> None:
        if not self._reading.acquire(blocking=False):
            raise RuntimeError("An output stream supports only one reader at a time")

    def __iter__(self) -> Iterator[VisualGenOutput]:
        while not self._finished:
            self._begin_read()
            try:
                part = self._consume(self._inbox.read().result())
            finally:
                self._reading.release()
            if part is not None:
                yield part
        self._resolved_value()

    async def __aiter__(self) -> AsyncIterator[VisualGenOutput]:
        while not self._finished:
            self._begin_read()
            try:
                part = self._consume(await asyncio.shield(asyncio.wrap_future(self._inbox.read())))
            except asyncio.CancelledError:
                self.cancel()
                raise
            finally:
                self._reading.release()
            if part is not None:
                yield part
        self._resolved_value()

    def result(self, timeout: Optional[float] = None) -> VisualGenOutput:
        """Wait for completion and return the final metrics without media."""
        self._begin_read()
        try:
            deadline = None if timeout is None else time.monotonic() + timeout
            while not self._finished:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    response = self._inbox.read().result(remaining)
                except FutureTimeout:
                    self._inbox.stop("Generation timed out")
                    response = self._inbox.read().result()
                self._consume(response)
            return self._resolved_value()
        finally:
            self._reading.release()

    async def aresult(self, timeout: Optional[float] = None) -> VisualGenOutput:
        """Wait for completion without blocking the caller's event loop."""
        self._begin_read()
        try:
            deadline = None if timeout is None else time.monotonic() + timeout
            while not self._finished:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                pending = self._inbox.read()
                if pending.done():
                    self._consume(pending.result())
                    continue
                future = asyncio.wrap_future(pending)
                try:
                    response = await asyncio.wait_for(asyncio.shield(future), remaining)
                except asyncio.TimeoutError:
                    self._inbox.stop("Generation timed out")
                    response = self._inbox.read().result()
                self._consume(response)
            return self._resolved_value()
        except asyncio.CancelledError:
            self.cancel()
            raise
        finally:
            self._reading.release()


class StreamingVisualGen(VisualGen):
    """``VisualGen`` plus streaming sessions on the same loaded model.

    ``generate()`` works as on ``VisualGen``. ``open_session()`` starts a
    session, which occupies the model instance until it has closed: meanwhile
    ``generate()`` and a second ``open_session()`` raise ``EngineBusy``.
    """

    _client_class = StreamingDiffusionRemoteClient
    executor: Optional[StreamingDiffusionRemoteClient]

    @set_api_status("prototype")
    def __init__(
        self,
        model: Union[str, Path],
        args: Optional[VisualGenArgs] = None,
    ):
        """Load ``model`` and start its workers, as ``VisualGen`` does.

        ``args`` may be a ``StreamingVisualGenArgs``, whose ``session_config``
        sets the delivery slots and the idle timeout of sessions; with any
        other ``VisualGenArgs`` (or none) sessions use that config's defaults.
        """
        super().__init__(model, args if args is not None else StreamingVisualGenArgs())

    @overload
    def generate_async(
        self, inputs: str, params: Optional[VisualGenParams] = None, *, streaming: Literal[True]
    ) -> VisualGenOutputStream: ...

    @overload
    def generate_async(
        self,
        inputs: Union[str, List[str]],
        params: Optional[VisualGenParams] = None,
        *,
        streaming: bool = False,
    ) -> VisualGenResult: ...

    @set_api_status("prototype")
    def generate_async(
        self,
        inputs: Union[str, List[str]],
        params: Optional[VisualGenParams] = None,
        *,
        streaming: bool = False,
    ) -> VisualGenResult:
        """Generate once from the supplied inputs.

        With ``streaming=True``, supply one prompt and all controls up front.
        Iterate over the returned ``VisualGenOutputStream`` to receive each
        completed chunk. The pipeline must support streaming output::

            job = engine.generate_async(prompt, params, streaming=True)
            for part in job:
                display(part.video)
            metrics = job.result().metrics

        The stream owns each returned chunk. The final result holds metrics.
        Use ``open_session()`` to supply new inputs during generation.

        Also raises ``EngineBusy`` while a streaming session holds this model
        instance and ``RuntimeError`` when the engine has shut down or is
        shutting down.
        """
        executor = self._live_executor()
        if streaming:
            if not isinstance(inputs, str):
                raise ValueError("Streaming output requires a single prompt string")
            if isinstance(params, list):
                raise ValueError("Streaming output requires a single parameter set")
            request = StreamRequest(
                request_id=next(self._req_counter),
                prompt=[inputs],
                params=self._prepare_params(params),
                _batching_finalized=True,
            )
            request.refs_to_shm()
            return VisualGenOutputStream(executor, executor.enqueue_stream(request))
        result = super().generate_async(inputs=inputs, params=params)
        return _StreamingVisualGenResult(result.request_id, result.executor, result._batch_size)

    def _live_executor(self) -> StreamingDiffusionRemoteClient:
        """Return the executor one call uses from start to end.

        A ``shutdown()`` that runs meanwhile is then answered by that executor's
        own refusal. Raises ``RuntimeError`` when the engine has shut down.
        """
        executor = self.executor
        if executor is None:
            raise RuntimeError("the engine shut down")
        return executor

    def _prepare_params(self, params: Optional[VisualGenParams]) -> VisualGenParams:
        if params is not None:
            resolved_params = params.model_copy(deep=True)
            validate_visual_gen_params(
                resolved_params,
                declared_defaults=self.executor.default_generation_params,
                extra_param_specs=self.executor.extra_param_specs,
                ref_slot_specs=self.executor.ref_slot_specs,
            )
        else:
            resolved_params = self.default_params
        if resolved_params.seed is None:
            resolved_params.seed = secrets.randbits(63)
        prepare_reference_slots(resolved_params)
        return resolved_params

    def _session_request(self, prompt: str, params: Optional[VisualGenParams]) -> DiffusionRequest:
        if not isinstance(prompt, str):
            raise ValueError("a session takes one prompt string")
        req_id = next(self._req_counter)
        resolved_params = self._prepare_params(params)
        request = DiffusionRequest(request_id=req_id, prompt=[prompt], params=resolved_params)
        request.refs_to_shm()
        return request

    @set_api_status("prototype")
    def open_session(
        self,
        prompt: str,
        params: Optional[VisualGenParams] = None,
    ) -> VisualGenSession:
        """Open a streaming session.

        The model state for ``prompt`` and ``params`` stays alive on the worker while
        the session delivers results one advance at a time and accepts input while
        it runs.

        Blocks until the worker has initialized the session; from async code use
        ``open_session_async()``, which does not block the event loop. Behind an
        ordinary ``generate()`` it waits as any request does. A model instance
        serves one session at a time: from the moment this is called until the
        session has closed, the instance takes no other work, and a second
        ``open_session`` and ``generate()`` raise ``EngineBusy`` without waiting.
        Raises ``ValueError`` when the pipeline does not support sessions (at
        once, and the model instance keeps taking other work), or when it refuses
        the request and reports the request as the cause; ``MemoryError`` when it
        lacks the capacity; ``RuntimeError`` for any other failure to open.
        """
        executor = self._live_executor()
        executor.check_sessions_supported()
        request = self._session_request(prompt, params)
        channel = executor.open_session(request)
        try:
            channel.wait_open()
        except BaseException as e:
            if not isinstance(e, Exception):
                # Interrupted while waiting (``KeyboardInterrupt``): the open may
                # still succeed with nobody holding the session, so it is closed
                # as soon as the worker acknowledges it.
                executor.session_close(channel)
            raise
        return VisualGenSession(executor, channel)

    @set_api_status("prototype")
    async def open_session_async(
        self,
        prompt: str,
        params: Optional[VisualGenParams] = None,
    ) -> VisualGenSession:
        """Asynchronous form of :meth:`open_session`, same contract.

        Cancelling the awaiting task relinquishes the session: an open that
        completes anyway is closed on the worker and its capacity released.
        """
        executor = self._live_executor()
        executor.check_sessions_supported()
        # Preparing the request validates the params and loads reference media
        # (network and file reads), so it runs off the caller's event loop.
        preparation = _SessionRequestPreparation(lambda: self._session_request(prompt, params))
        try:
            request = await asyncio.to_thread(preparation.run)
        except asyncio.CancelledError:
            preparation.abandon()
            raise
        channel = await executor.open_session_async(request)
        return VisualGenSession(executor, channel)
