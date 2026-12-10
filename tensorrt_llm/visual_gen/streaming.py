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
from pathlib import Path
from typing import Callable, List, Optional, Union

from tensorrt_llm._torch.visual_gen import DiffusionRequest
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

    @set_api_status("prototype")
    def generate_async(
        self,
        inputs: Union[str, List[str]],
        params: Optional[VisualGenParams] = None,
    ) -> VisualGenResult:
        """Asynchronous generation, as ``VisualGen.generate_async``.

        Also raises ``EngineBusy`` while a streaming session holds this model
        instance and ``RuntimeError`` when the engine has shut down or is
        shutting down.
        """
        self._live_executor()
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

    def _session_request(self, prompt: str, params: Optional[VisualGenParams]) -> DiffusionRequest:
        if not isinstance(prompt, str):
            raise ValueError("a session takes one prompt string")
        req_id = next(self._req_counter)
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
