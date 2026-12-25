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
"""The chat SSE generator (``tensorrt_llm/serve/_base/sse.py``), driven with fakes.

The server and the engine promise are local stand-ins: the generator reads
three things from the server (``_postproc``, the adjusted clock and
``_extract_stream_metrics``) and iterates the promise, and nothing else.
"""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tensorrt_llm.executor.request import PostprocParams
from tensorrt_llm.logger import logger
from tensorrt_llm.serve._base.sse import chat_stream_generator
from tensorrt_llm.serve.postprocess_handlers import select_postproc_strategy

pytestmark = pytest.mark.cpu_only


class _Promise:
    """An async iterator of engine results, as a streaming ``RequestOutput`` is."""

    def __init__(self, results, *, then=None):
        self._results = list(results)
        self._then = then

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._results:
            return self._results.pop(0)
        if self._then is not None:
            raise self._then
        raise StopAsyncIteration


def _result(frames):
    """One engine result whose post-processing worker output is ``frames``."""
    return SimpleNamespace(outputs=[SimpleNamespace(postprocess_result=frames)])


def _server(*, postproc_worker_enabled):
    return SimpleNamespace(
        _postproc=select_postproc_strategy(postproc_worker_enabled),
        _adjusted_steady_clock=SimpleNamespace(now=lambda: 7.0),
        _extract_stream_metrics=AsyncMock(),
    )


def _raw_request():
    return SimpleNamespace(state=SimpleNamespace())


async def _collect(stream):
    return [frame async for frame in stream]


@pytest.fixture
def error_records(monkeypatch):
    """Messages of the ERROR records the TRT-LLM logger emits during the test.

    The library logger does not propagate, so ``caplog`` would see nothing; a
    handler is attached to it instead.
    """
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Capture(level=logging.ERROR)
    previous_level = logger.level
    previous_py_level = logger._logger.level
    monkeypatch.setattr(logger, "_set_from_env", False)
    monkeypatch.setattr(logger, "_module_levels", {})
    logger.set_level("error")
    logger._logger.setLevel(logging.ERROR)
    logger._logger.addHandler(handler)
    try:
        yield records
    finally:
        logger._logger.removeHandler(handler)
        logger.set_level(previous_level)
        logger._logger.setLevel(previous_py_level)


def test_frames_then_done_then_metrics(error_records):
    results = [_result(["data: a\n\n"]), _result(["data: b\n\n"])]
    server = _server(postproc_worker_enabled=True)
    raw_request = _raw_request()
    # With the post-processing worker on, the generator never reads the params.
    params = PostprocParams(post_processor=None, postproc_args=None)

    frames = asyncio.run(
        _collect(chat_stream_generator(_Promise(results), params, server=server, ctx=raw_request))
    )

    assert frames == ["data: a\n\n", "data: b\n\n", "data: [DONE]\n\n"]
    assert raw_request.state.server_first_token_time == 7.0
    server._extract_stream_metrics.assert_awaited_once_with(results[-1], raw_request)
    assert error_records == []


def test_in_process_post_processor_is_used():
    results = [_result(None), _result(None)]
    server = _server(postproc_worker_enabled=False)
    raw_request = _raw_request()
    seen = []

    def post_processor(result, args):
        seen.append((result, args))
        return [f"data: {len(seen)}\n\n"]

    params = PostprocParams(post_processor=post_processor, postproc_args="the args")

    frames = asyncio.run(
        _collect(chat_stream_generator(_Promise(results), params, server=server, ctx=raw_request))
    )

    assert frames == ["data: 1\n\n", "data: 2\n\n", "data: [DONE]\n\n"]
    assert seen == [(results[0], "the args"), (results[1], "the args")]
    assert raw_request.state.server_first_token_time == 7.0
    server._extract_stream_metrics.assert_awaited_once_with(results[-1], raw_request)


def test_a_failure_is_logged_and_raised(error_records):
    server = _server(postproc_worker_enabled=True)
    promise = _Promise([_result(["data: a\n\n"])], then=RuntimeError("boom"))
    params = PostprocParams(post_processor=None, postproc_args=None)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            _collect(chat_stream_generator(promise, params, server=server, ctx=_raw_request()))
        )

    assert len(error_records) == 1, error_records
    assert "RuntimeError: boom" in error_records[0]
    server._extract_stream_metrics.assert_not_awaited()


def test_single_result_extracts_metrics_from_first_result(error_records):
    results = [_result(["data: only\n\n"])]
    server = _server(postproc_worker_enabled=True)
    raw_request = _raw_request()
    params = PostprocParams(post_processor=None, postproc_args=None)

    frames = asyncio.run(
        _collect(chat_stream_generator(_Promise(results), params, server=server, ctx=raw_request))
    )

    assert frames == ["data: only\n\n", "data: [DONE]\n\n"]
    server._extract_stream_metrics.assert_awaited_once_with(results[0], raw_request)
    assert error_records == []


def test_consumer_aclose_is_not_logged(error_records):
    results = [_result(["data: a\n\n"]), _result(["data: b\n\n"])]
    server = _server(postproc_worker_enabled=True)
    params = PostprocParams(post_processor=None, postproc_args=None)

    async def run():
        stream = chat_stream_generator(_Promise(results), params, server=server, ctx=_raw_request())
        first = await stream.__anext__()
        await stream.aclose()
        return first

    assert asyncio.run(run()) == "data: a\n\n"
    assert error_records == []
    server._extract_stream_metrics.assert_not_awaited()


def test_cancelled_consumer_is_not_logged(error_records):
    server = _server(postproc_worker_enabled=True)
    params = PostprocParams(post_processor=None, postproc_args=None)

    async def run():
        at_second = asyncio.Event()

        class _BlockingPromise:
            def __init__(self):
                self._sent_first = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._sent_first:
                    self._sent_first = True
                    return _result(["data: a\n\n"])
                at_second.set()
                await asyncio.Future()

        stream = chat_stream_generator(
            _BlockingPromise(), params, server=server, ctx=_raw_request()
        )
        seen = []

        async def consume():
            async for frame in stream:
                seen.append(frame)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(at_second.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stream.aclose()
        return seen

    assert asyncio.run(run()) == ["data: a\n\n"]
    assert error_records == []
    server._extract_stream_metrics.assert_not_awaited()
