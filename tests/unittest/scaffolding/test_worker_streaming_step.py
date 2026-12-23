# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scaffolding streaming helpers use only the public result surface.

That surface is the ``finished`` property and async iteration (``anext``).
The fake handle below deliberately implements nothing else, so a regression
back to private members (``_done``, ``_aresult_step``) fails here.
"""

import asyncio

import pytest

from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.scaffolding import TaskStatus
from tensorrt_llm.scaffolding.contrib.AsyncGeneration.stream_generation import (
    StreamGenerationTask as ContribStreamGenerationTask,
)
from tensorrt_llm.scaffolding.contrib.AsyncGeneration.stream_generation import (
    stream_generation_handler,
)
from tensorrt_llm.scaffolding.task import StreamGenerationTask
from tensorrt_llm.scaffolding.worker import TRTLLMWorker

pytestmark = pytest.mark.cpu_only


class _FakeOutput:
    def __init__(self):
        self.text = ""
        self.token_ids = []
        self.cumulative_logprob = None
        self.logprobs = []


class _FakeStreamingHandle:
    """A streaming generation handle exposing only the public surface.

    One generated token per async-iteration step; ``finished`` once
    ``total_steps`` tokens are out. No ``_done``, no ``_aresult_step``.
    """

    def __init__(self, total_steps):
        self.total_steps = total_steps
        self.steps_taken = 0
        self.outputs = [_FakeOutput()]
        self.context_logits = None

    @property
    def finished(self) -> bool:
        return self.steps_taken >= self.total_steps

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.finished:
            raise StopAsyncIteration
        await asyncio.sleep(0)
        self.steps_taken += 1
        self.outputs[0].text += "t"
        self.outputs[0].token_ids = self.outputs[0].token_ids + [self.steps_taken]
        return self


def test_streaming_generate_helper_steps_until_finished():
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    handle = _FakeStreamingHandle(total_steps=3)
    collected = []

    asyncio.run(worker.streaming_generate_helper(handle, None, collected))

    assert handle.finished
    assert handle.steps_taken == 3
    # One ScaffoldingOutput per non-final step; the last token is not queued.
    assert [out.text for out in collected] == ["t", "tt"]
    assert [out.token_ids for out in collected] == [[1], [1, 2]]


def test_streaming_generate_helper_stops_early_at_step_at_least():
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    handle = _FakeStreamingHandle(total_steps=10)
    collected = []

    asyncio.run(worker.streaming_generate_helper(handle, 2, collected))

    assert not handle.finished
    assert handle.steps_taken == 2
    assert [out.text for out in collected] == ["t", "tt"]


def test_worker_stream_generation_handler_sets_end_flag_when_finished():
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    task = StreamGenerationTask()
    task.streaming_step = 5
    task.request_handle = _FakeStreamingHandle(total_steps=2)

    status = asyncio.run(worker.stream_generation_handler(task))

    assert status == TaskStatus.SUCCESS
    assert task.end_flag
    assert task.output_str == "tt"
    assert task.output_tokens == [1, 2]


class _FakeContribWorker:
    """Only what the AsyncGeneration handler calls on a worker."""

    def convert_task_params(self, task):
        return None


def test_contrib_stream_generation_handler_sets_end_flag_when_finished():
    task = ContribStreamGenerationTask()
    task.streaming_step = 5
    task.request_handle = _FakeStreamingHandle(total_steps=3)

    status = asyncio.run(stream_generation_handler(_FakeContribWorker(), task))

    assert status == TaskStatus.SUCCESS
    assert task.end_flag
    assert task.output_str == "ttt"
    assert task.output_tokens == [1, 2, 3]


def test_contrib_stream_generation_handler_waits_for_more_steps():
    task = ContribStreamGenerationTask()
    task.streaming_step = 2
    task.request_handle = _FakeStreamingHandle(total_steps=5)

    status = asyncio.run(stream_generation_handler(_FakeContribWorker(), task))

    assert status == TaskStatus.SUCCESS
    assert not task.end_flag
    assert task.request_handle.steps_taken == 2
    assert task.output_str == "tt"
    assert task.output_tokens == [1, 2]


class _FakeAbortableHandle(_FakeStreamingHandle):
    def __init__(self, total_steps):
        super().__init__(total_steps)
        self.aborted = False

    def abort(self):
        self.aborted = True


@pytest.mark.parametrize(
    ("task_cls", "handler"),
    [
        (StreamGenerationTask, TRTLLMWorker.stream_generation_handler),
        (ContribStreamGenerationTask, stream_generation_handler),
    ],
    ids=["worker", "contrib"],
)
def test_cancel_running_stream_ignores_invalid_sampling_fields(task_cls, handler):
    """A cancel must reach the request even if the task fields are no longer valid."""
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    task = task_cls(input_str="hello")
    task.request_handle = _FakeAbortableHandle(total_steps=5)
    task.stop = [""]  # SamplingParams rejects an empty stop string.
    task.cancel_flag = True

    status = asyncio.run(handler(worker, task))

    assert status == TaskStatus.SUCCESS
    assert task.request_handle.aborted
    assert task.end_flag


class _FakeRerankingHandle:
    """A streaming handle where candidate 1 overtakes candidate 0 mid-stream."""

    def __init__(self, sampling_params):
        self.sampling_params = sampling_params
        self.steps_taken = 0
        self._outputs = [_FakeOutput(), _FakeOutput()]
        self.context_logits = None

    @property
    def finished(self) -> bool:
        return self.steps_taken >= 3

    @property
    def outputs(self):
        ranked = sorted(
            self._outputs,
            key=lambda out: (
                out.cumulative_logprob if out.cumulative_logprob is not None else float("-inf")
            ),
            reverse=True,
        )
        return ranked[: self.sampling_params.n]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.finished:
            raise StopAsyncIteration
        await asyncio.sleep(0)
        self.steps_taken += 1
        if self.steps_taken == 1:
            self._outputs[0].text, self._outputs[0].token_ids = "A", [1]
            self._outputs[0].cumulative_logprob, self._outputs[0].logprobs = -0.1, [{1: -0.1}]
            self._outputs[1].text, self._outputs[1].token_ids = "B", [2]
            self._outputs[1].cumulative_logprob, self._outputs[1].logprobs = -0.5, [{2: -0.5}]
        elif self.steps_taken == 2:
            self._outputs[0].text, self._outputs[0].token_ids = "AA", [1, 3]
            self._outputs[0].cumulative_logprob, self._outputs[0].logprobs = (
                -2.0,
                [{1: -0.1}, {3: -1.9}],
            )
            self._outputs[1].text, self._outputs[1].token_ids = "BB", [2, 4]
            self._outputs[1].cumulative_logprob, self._outputs[1].logprobs = (
                -0.9,
                [{2: -0.5}, {4: -0.4}],
            )
        else:
            self._outputs[0].text, self._outputs[0].token_ids = "AAA", [1, 3, 5]
            self._outputs[0].cumulative_logprob, self._outputs[0].logprobs = (
                -3.0,
                [{1: -0.1}, {3: -1.9}, {5: -1.0}],
            )
            self._outputs[1].text, self._outputs[1].token_ids = "BBB", [2, 4, 6]
            self._outputs[1].cumulative_logprob, self._outputs[1].logprobs = (
                -1.2,
                [{2: -0.5}, {4: -0.4}, {6: -0.3}],
            )
        return self


def test_streaming_generate_helper_defers_outputs_when_best_of_gt_n():
    """Verify helper does not emit candidate-jumping chunks while best_of > n."""
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    sp = SamplingParams(temperature=0.8, n=1, best_of=2, logprobs=1)
    handle = _FakeRerankingHandle(sp)
    collected = []

    asyncio.run(worker.streaming_generate_helper(handle, None, collected))

    assert handle.finished
    assert collected == []
    assert handle.outputs[0].text == "BBB"


@pytest.mark.parametrize(
    ("task_cls", "handler"),
    [
        (StreamGenerationTask, TRTLLMWorker.stream_generation_handler),
        (ContribStreamGenerationTask, stream_generation_handler),
    ],
    ids=["worker", "contrib"],
)
def test_stream_handlers_defer_outputs_when_best_of_gt_n(task_cls, handler):
    """Verify stream handlers wait for completion instead of jumping candidates."""
    worker = TRTLLMWorker(llm=None, tokenizer=None)
    sp = SamplingParams(temperature=0.8, n=1, best_of=2, logprobs=1)
    task = task_cls(input_str="hello", temperature=0.8, n=1, best_of=2, num_logprobs=1)
    task.streaming_step = 1
    task.request_handle = _FakeRerankingHandle(sp)

    asyncio.run(handler(worker, task))
    assert not task.end_flag
    assert task.output_str is None
    assert task.output_tokens is None

    asyncio.run(handler(worker, task))
    assert not task.end_flag
    assert task.output_str is None
    assert task.output_tokens is None

    asyncio.run(handler(worker, task))
    assert task.end_flag
    assert task.output_str == "BBB"
    assert task.output_tokens == [2, 4, 6]
