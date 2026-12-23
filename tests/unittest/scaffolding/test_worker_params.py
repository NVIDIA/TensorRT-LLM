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

from types import SimpleNamespace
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
        ([], None),
        ("\n", "\n"),
        (["\n", "STOP"], ["\n", "STOP"]),
    ],
)
def test_convert_task_params_stop_normalization(task_stop, expected_stop):
    """Verify empty stop list maps to None while non-empty stops pass through."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", stop=task_stop)

    params = worker.convert_task_params(task)

    assert params.stop == expected_stop


@pytest.mark.parametrize("bad_stop", ["", [""], ["STOP", ""]])
def test_convert_task_params_rejects_empty_stop_string(bad_stop):
    """Verify empty stop strings still fail SamplingParams validation."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", stop=bad_stop)

    with pytest.raises(ValueError, match="stop must not contain an empty string"):
        worker.convert_task_params(task)


@pytest.mark.parametrize(
    ("skip_detokenizer", "expected_detokenize"),
    [(False, True), (True, False)],
)
def test_convert_task_params_skip_detokenizer(skip_detokenizer, expected_detokenize):
    """Verify skip_detokenizer inverts into SamplingParams.detokenize."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", skip_detokenizer=skip_detokenizer)

    params = worker.convert_task_params(task)

    assert params.detokenize is expected_detokenize


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("presence_penalty", None),
        ("presence_penalty", -0.5),
        ("frequency_penalty", None),
        ("frequency_penalty", -0.25),
        ("min_tokens", 1),
        ("seed", 0),
    ],
)
def test_convert_task_params_scalar_edge_values(field_name, value):
    """Verify None, zero, and negative scalar values pass through unchanged."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", **{field_name: value})

    params = worker.convert_task_params(task)

    assert getattr(params, field_name) == value


def test_convert_task_params_best_of_and_n_validation(monkeypatch):
    """Verify SamplingParams validates best_of and n combinations."""
    worker = _make_worker()

    # Valid best_of > n with non-greedy sampling.
    params = worker.convert_task_params(
        GenerationTask(input_str="hello", temperature=0.8, n=1, best_of=3)
    )
    assert params.n == 1
    assert params.best_of == 3

    # Invalid: best_of < n.
    with pytest.raises(ValueError, match="cannot be less than n"):
        worker.convert_task_params(
            GenerationTask(input_str="hello", temperature=0.8, n=2, best_of=1)
        )

    # Invalid: greedy decoding with n > 1 unless env override is set.
    monkeypatch.delenv("TLLM_ALLOW_N_GREEDY_DECODING", raising=False)
    with pytest.raises(ValueError, match="Greedy decoding"):
        worker.convert_task_params(GenerationTask(input_str="hello", n=2))


def test_fill_task_with_result_warns_on_multiple_outputs():
    """Verify TRTLLMWorker warns when result contains extra unused outputs."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", temperature=0.8, n=2)
    result = SimpleNamespace(
        outputs=[
            SimpleNamespace(text="first", token_ids=[1], logprobs=None),
            SimpleNamespace(text="second", token_ids=[2], logprobs=None),
        ],
        context_logits=None,
    )

    with patch("tensorrt_llm.scaffolding.worker.logger.warning") as mock_warning:
        worker.fill_task_with_result(task, result)

    assert task.output_str == "first"
    assert task.output_tokens == [1]
    mock_warning.assert_called_once()


def test_tot_final_answer_does_not_stop_at_think_tag():
    """The final answer comes after </think>, so this tag must not stop generation."""
    controller = TOTController(NativeGenerationController(), max_depth=0)
    task = GenerationTask.create_from_prompt("hello")

    # A search depth of 0 makes the final answer task the first yield.
    [final_task] = next(controller.process([task]))
    params = _make_worker().convert_task_params(final_task)

    assert params.stop is None
