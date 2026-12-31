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
from tensorrt_llm.scaffolding.scaffolding_llm import ScaffoldingLlm
from tensorrt_llm.scaffolding.task import GenerationTask, StreamGenerationTask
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
    task.stop.append("LATER")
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


@pytest.mark.parametrize(
    "task_kwargs",
    [
        {"stop": ""},
        {"stop": [""]},
        {"temperature": 0.8, "n": 2, "best_of": 1},
        {"n": 2},
    ],
    ids=["empty-stop-str", "empty-stop-list-item", "best-of-lt-n", "greedy-n-gt-1"],
)
def test_convert_task_params_rejects_invalid_values(task_kwargs):
    """Verify invalid sampling settings reach SamplingParams validation."""
    worker = _make_worker()
    task = GenerationTask(input_str="hello", **task_kwargs)

    with pytest.raises(ValueError):
        worker.convert_task_params(task)


def test_scaffolding_llm_propagates_greedy_n_gt_1_error(monkeypatch):
    """Verify greedy n>1 raises instead of returning an empty ScaffoldingOutput."""
    monkeypatch.delenv("TLLM_ALLOW_N_GREEDY_DECODING", raising=False)
    worker = _make_worker()
    controller = NativeGenerationController(sampling_params={"n": 2})
    llm = ScaffoldingLlm(controller, {NativeGenerationController.WorkerTag.GENERATION: worker})
    try:
        with pytest.raises(ValueError, match="Greedy decoding"):
            llm.generate("hello")
    finally:
        llm.shutdown()


def test_convert_task_params_warns_when_n_gt_1():
    """Verify TRTLLMWorker warns once at conversion time when n > 1."""
    worker = _make_worker()

    with patch("tensorrt_llm.scaffolding.worker.logger.warning") as mock_warning:
        worker.convert_task_params(GenerationTask(input_str="hello", temperature=0.8, n=1))
        mock_warning.assert_not_called()

        worker.convert_task_params(GenerationTask(input_str="hello", temperature=0.8, n=2))
        mock_warning.assert_called_once()


def test_convert_task_params_warns_for_streaming_best_of_gt_n():
    """Verify TRTLLMWorker warns when streaming must wait for best_of > n ranking."""
    worker = _make_worker()

    with patch("tensorrt_llm.scaffolding.worker.logger.warning") as mock_warning:
        worker.convert_task_params(
            GenerationTask(input_str="hello", temperature=0.8, n=1, best_of=4)
        )
        mock_warning.assert_not_called()

        worker.convert_task_params(
            GenerationTask(
                input_str="hello",
                temperature=0.8,
                n=1,
                best_of=4,
                streaming_output_flag=True,
            )
        )
        mock_warning.assert_called_once()

        mock_warning.reset_mock()
        worker.convert_task_params(
            StreamGenerationTask(input_str="hello", temperature=0.8, n=1, best_of=4)
        )
        mock_warning.assert_called_once()


def test_native_generation_controller_forwards_non_none_default_fields():
    """Verify controller fills omitted fields, isolates mutable defaults, and keeps overrides."""
    controller = NativeGenerationController(
        sampling_params={
            "temperature": 0.7,
            "ignore_eos": True,
            "stop": ["END"],
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25,
            "skip_detokenizer": True,
            "n": 2,
            "best_of": 4,
        }
    )
    default_task_a = GenerationTask.create_from_prompt("hello a")
    default_task_b = GenerationTask.create_from_prompt("hello b")
    override_task = GenerationTask(
        input_str="override",
        stop=["KEEP"],
        presence_penalty=-0.1,
        n=3,
        best_of=4,
    )
    in_place_stop_task = GenerationTask.create_from_prompt("in-place")
    in_place_stop_task.stop.append("LOCAL")

    [t_a, t_b, t_override, t_in_place] = next(
        controller.process([default_task_a, default_task_b, override_task, in_place_stop_task])
    )
    worker = _make_worker()

    default_params = worker.convert_task_params(t_a)
    assert default_params.temperature == 0.7
    assert default_params.ignore_eos is True
    assert default_params.stop == ["END"]
    assert default_params.presence_penalty == 0.5
    assert default_params.frequency_penalty == 0.25
    assert default_params.detokenize is False
    assert default_params.n == 2
    assert default_params.best_of == 4

    # Mutable stop lists copied from controller defaults must be isolated per task.
    t_a.stop.append("EXTRA")
    assert t_b.stop == ["END"]
    assert controller.sampling_params["stop"] == ["END"]

    override_params = worker.convert_task_params(t_override)
    assert override_params.stop == ["KEEP"]
    assert override_params.presence_penalty == -0.1
    assert override_params.n == 3
    assert override_params.best_of == 4

    assert t_in_place.stop == ["LOCAL"]


def test_native_generation_controller_preserves_explicit_default_overrides():
    """Verify explicit default-valued task fields are not overwritten by controller defaults."""
    controller = NativeGenerationController(
        sampling_params={
            "temperature": 0.7,
            "ignore_eos": True,
            "stop": ["END"],
            "n": 2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25,
            "skip_detokenizer": True,
        }
    )
    ctor_explicit = GenerationTask(
        input_str="ctor",
        temperature=None,
        ignore_eos=False,
        stop=[],
        n=1,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        skip_detokenizer=False,
    )
    attr_explicit = GenerationTask.create_from_prompt("attr")
    attr_explicit.ignore_eos = False
    attr_explicit.stop = []
    attr_explicit.n = 1
    omitted_task = GenerationTask.create_from_prompt("omitted")

    [t_ctor, t_attr, t_omitted] = next(
        controller.process([ctor_explicit, attr_explicit, omitted_task])
    )
    worker = _make_worker()

    ctor_params = worker.convert_task_params(t_ctor)
    assert ctor_params.temperature == 0.7  # explicit None -> inherited
    assert ctor_params.ignore_eos is False
    assert ctor_params.stop is None
    assert ctor_params.n == 1
    assert ctor_params.presence_penalty == 0.0
    assert ctor_params.frequency_penalty == 0.0
    assert ctor_params.detokenize is True

    attr_params = worker.convert_task_params(t_attr)
    assert attr_params.temperature == 0.7
    assert attr_params.ignore_eos is False
    assert attr_params.stop is None
    assert attr_params.n == 1
    assert attr_params.presence_penalty == 0.5  # omitted -> inherited
    assert attr_params.detokenize is False  # omitted -> inherited

    omitted_params = worker.convert_task_params(t_omitted)
    assert omitted_params.ignore_eos is True
    assert omitted_params.stop == ["END"]
    assert omitted_params.n == 2


def test_stream_task_from_generation_task_isolates_explicit_fields():
    """Verify StreamGenerationTask copies explicit-field tracking independently."""
    source = GenerationTask(input_str="hello", n=1)
    stream = StreamGenerationTask.create_from_generation_task(source, streaming_step=2)
    stream.ignore_eos = False

    controller = NativeGenerationController(
        sampling_params={"temperature": 0.7, "n": 2, "ignore_eos": True}
    )
    [processed_source, processed_stream] = next(controller.process([source, stream]))
    worker = _make_worker()

    source_params = worker.convert_task_params(processed_source)
    stream_params = worker.convert_task_params(processed_stream)

    assert source_params.n == 1
    assert stream_params.n == 1
    assert source_params.ignore_eos is True
    assert stream_params.ignore_eos is False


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
