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
"""CPU unit tests for TRTLLMWorker sampling parameter conversion."""

from unittest.mock import patch

import pytest

from tensorrt_llm.scaffolding.contrib.TreeInference import TOTController
from tensorrt_llm.scaffolding.controller import NativeGenerationController
from tensorrt_llm.scaffolding.task import GenerationTask
from tensorrt_llm.scaffolding.worker import TRTLLMWorker

pytestmark = pytest.mark.cpu_only


def _make_worker() -> TRTLLMWorker:
    return TRTLLMWorker(llm=None, tokenizer=None)


def test_convert_task_params_defaults():
    """Verify default GenerationTask values map cleanly to SamplingParams."""
    worker = _make_worker()
    task = GenerationTask.create_from_prompt("hello")

    params = worker.convert_task_params(task)

    assert params.max_tokens is None
    assert params.temperature is None
    assert params.top_p is None
    assert params.top_k is None
    assert params.return_context_logits is False
    assert params.logprobs is None
    assert params.ignore_eos is False
    assert params.stop is None
    assert params.min_tokens is None
    assert params.seed is None
    assert params.presence_penalty == 0.0
    assert params.frequency_penalty == 0.0
    assert params.detokenize is True
    assert params.n == 1
    assert params.best_of == 1


def test_convert_task_params_forwards_all_fields():
    """Verify existing and newly added sampling fields are forwarded."""
    worker = _make_worker()
    task = GenerationTask(
        input_str="hello",
        max_tokens=128,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        return_context_logits=True,
        num_logprobs=3,
        ignore_eos=True,
        stop=["END", "</think>"],
        min_tokens=5,
        seed=42,
        presence_penalty=0.25,
        frequency_penalty=0.5,
        skip_detokenizer=True,
        n=2,
        best_of=4,
    )

    params = worker.convert_task_params(task)

    assert params.max_tokens == 128
    assert params.temperature == 0.7
    assert params.top_p == 0.9
    assert params.top_k == 40
    assert params.return_context_logits is True
    assert params.logprobs == 3
    assert params.ignore_eos is True
    assert params.stop == ["END", "</think>"]
    assert params.min_tokens == 5
    assert params.seed == 42
    assert params.presence_penalty == 0.25
    assert params.frequency_penalty == 0.5
    assert params.detokenize is False
    assert params.n == 2
    assert params.best_of == 4


@pytest.mark.parametrize(
    ("task_stop", "expected_stop"),
    [
        (None, None),
        ("\n", "\n"),
    ],
)
def test_convert_task_params_stop_normalization(task_stop, expected_stop):
    """Verify None and bare-string stop values pass through unchanged."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", stop=task_stop)

    params = worker.convert_task_params(task)

    assert params.stop == expected_stop


def test_convert_task_params_warns_when_n_gt_1():
    """Verify TRTLLMWorker warns once at conversion time when n > 1."""
    worker = _make_worker()

    with patch("tensorrt_llm.scaffolding.worker.logger.warning") as mock_warning:
        worker.convert_task_params(GenerationTask(input_str="hello", temperature=0.8, n=1))
        mock_warning.assert_not_called()

        worker.convert_task_params(GenerationTask(input_str="hello", temperature=0.8, n=2))
        mock_warning.assert_called_once()


def test_native_generation_controller_forwards_non_none_default_fields():
    """Verify controller sampling_params override GenerationTask non-None defaults."""
    controller = NativeGenerationController(
        sampling_params={
            "temperature": 0.7,
            "stop": ["END"],
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25,
            "skip_detokenizer": True,
            "n": 2,
            "best_of": 4,
        }
    )
    default_task = GenerationTask.create_from_prompt("hello")
    override_task = GenerationTask(
        input_str="override",
        stop=["KEEP"],
        presence_penalty=-0.1,
        n=3,
        best_of=4,
    )

    [t_default, t_override] = next(controller.process([default_task, override_task]))
    worker = _make_worker()

    default_params = worker.convert_task_params(t_default)
    assert default_params.temperature == 0.7
    assert default_params.stop == ["END"]
    assert default_params.presence_penalty == 0.5
    assert default_params.frequency_penalty == 0.25
    assert default_params.detokenize is False
    assert default_params.n == 2
    assert default_params.best_of == 4

    override_params = worker.convert_task_params(t_override)
    assert override_params.stop == ["KEEP"]
    assert override_params.presence_penalty == -0.1
    assert override_params.n == 3
    assert override_params.best_of == 4


def test_tot_final_answer_does_not_stop_at_think_tag():
    """The final answer comes after </think>, and its outputs copy back to the task."""
    controller = TOTController(NativeGenerationController(), max_depth=0)
    task = GenerationTask.create_from_prompt("hello")

    # A search depth of 0 makes the final answer task the first yield.
    gen = controller.process([task])
    [final_task] = next(gen)
    params = _make_worker().convert_task_params(final_task)
    assert params.stop is None

    final_task.output_str = "42"
    final_task.output_tokens = [42]
    with pytest.raises(StopIteration):
        next(gen)

    assert task.output_str == "42"
    assert task.output_tokens == [42]
