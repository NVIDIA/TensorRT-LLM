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
import asyncio
import copy
import json
import pickle
from dataclasses import fields
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from test_common.llm_stubs import ExecutorStubLLM, RecordingInputProcessor
from transformers import LlamaConfig

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.async_llm import AsyncLLM
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs, _read_config_eos_token_id
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.thinking_budget import (
    ThinkingBudgetLogitsProcessor,
    add_thinking_budget_logits_processor,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import (
    MAX_TOP_LOGPROBS,
    GuidedDecodingParams,
    SamplingParams,
    check_logprobs_limit,
)
from tensorrt_llm.scheduling_params import SchedulingParams
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    KVCacheTruncateRequest,
    ResponsesRequest,
    ensure_request_chat_template_allowed,
)
from tensorrt_llm.serve.resource_governor import ResourceGovernor

pytestmark = pytest.mark.cpu_only


# BaseLLM.__init__ builds a model and executor. This lightweight subclass keeps
# these method-level tests CPU-only while using the production argument types.
class _TestLLM(BaseLLM):
    def __init__(self, **args_overrides: Any) -> None:
        self.args = TorchLlmArgs(
            model="dummy",
            skip_tokenizer_init=True,
            **args_overrides,
        )


def _apply_generation_config_sampling_defaults(
    mode: str,
    sampling_params: SamplingParams,
    generation_config_explicit_values: dict,
) -> SamplingParams:
    llm = _TestLLM(generation_config=mode)
    llm._generation_config_explicit_values = generation_config_explicit_values
    llm._apply_generation_config_sampling_defaults(sampling_params)
    return sampling_params


def test_generation_config_mode_controls_sampling_defaults():
    values = {"temperature": 0.7}

    trtllm_params = _apply_generation_config_sampling_defaults(
        "trtllm", SamplingParams(end_id=1), values
    )
    auto_params = _apply_generation_config_sampling_defaults(
        "auto", SamplingParams(end_id=1), values
    )

    assert trtllm_params.temperature is None
    assert auto_params.temperature == 0.7


def test_generation_config_sampling_precedence():
    params = SamplingParams(end_id=1, temperature=0.2)
    prepared = _apply_generation_config_sampling_defaults(
        "auto",
        params,
        {
            "temperature": 0.7,
            "top_p": 0.9,
        },
    )

    # Check each precedence level:
    # 1. Request-provided values
    # 2. Generation config values
    # 3. TRT-LLM defaults
    assert prepared.temperature == 0.2
    assert prepared.top_p == 0.9
    assert prepared.top_k is None


def test_generation_config_applies_all_supported_sampling_fields():
    # Use typical_p because it is not supported by the generation config.
    values = {
        "early_stopping": True,
        "length_penalty": 0.8,
        "min_p": 0.05,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.1,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.9,
        "typical_p": 0.95,
    }

    prepared = _apply_generation_config_sampling_defaults("auto", SamplingParams(end_id=1), values)

    for field_name, expected in values.items():
        if field_name != "typical_p":
            assert getattr(prepared, field_name) == expected

    unsupported_values = _apply_generation_config_sampling_defaults(
        "auto",
        SamplingParams(end_id=1),
        {
            "top_p": None,
            "early_stopping": "never",
        },
    )
    assert unsupported_values.top_p is None
    assert unsupported_values.early_stopping is None


@pytest.mark.parametrize(
    "request_obj",
    [
        CompletionRequest(model="test", prompt="hi"),
        ChatCompletionRequest(model="test", messages=[{"role": "user", "content": "hi"}]),
        ResponsesRequest(model="test", input="hi"),
    ],
)
def test_generation_config_overrides_omitted_serve_defaults(request_obj):
    params = request_obj.to_sampling_params()

    assert params.temperature == 1.0
    prepared = _apply_generation_config_sampling_defaults(
        "auto", params, {"temperature": 0.7, "top_p": 0.9}
    )

    assert prepared.temperature == 0.7
    assert prepared.top_p == 0.9


@pytest.mark.parametrize(
    "request_obj",
    [
        CompletionRequest(model="test", prompt="hi", temperature=0.2),
        ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.2,
        ),
        ResponsesRequest(model="test", input="hi", temperature=0.2),
    ],
)
def test_explicit_serve_request_overrides_generation_config(request_obj):
    prepared = _apply_generation_config_sampling_defaults(
        "auto",
        request_obj.to_sampling_params(),
        {"temperature": 0.7},
    )

    assert prepared.temperature == 0.2


def test_absent_generation_config_value_preserves_existing_defaults():
    direct_params = _apply_generation_config_sampling_defaults("auto", SamplingParams(end_id=1), {})
    serve_params = _apply_generation_config_sampling_defaults(
        "auto",
        CompletionRequest(model="test", prompt="hi").to_sampling_params(),
        {},
    )

    assert direct_params.temperature is None
    assert serve_params.temperature == 1.0


@pytest.mark.parametrize("field", ["logprobs", "prompt_logprobs", "top_logprobs"])
def test_check_logprobs_limit(field):
    check_logprobs_limit(field, None)
    check_logprobs_limit(field, 0)
    check_logprobs_limit(field, MAX_TOP_LOGPROBS)

    with pytest.raises(ValueError, match=f"{field} must be positive"):
        check_logprobs_limit(field, -1)

    with pytest.raises(ValueError, match=f"less than or equal to {MAX_TOP_LOGPROBS}"):
        check_logprobs_limit(field, MAX_TOP_LOGPROBS + 1)


@pytest.mark.parametrize("field", ["logprobs", "prompt_logprobs"])
def test_logprobs_request_limit(field):
    SamplingParams(**{field: MAX_TOP_LOGPROBS})

    with pytest.raises(ValueError, match=f"less than or equal to {MAX_TOP_LOGPROBS}"):
        SamplingParams(**{field: MAX_TOP_LOGPROBS + 1})


def test_chat_top_logprobs_request_limit():
    with pytest.raises(ValueError, match=f"less than or equal to {MAX_TOP_LOGPROBS}"):
        ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            logprobs=True,
            top_logprobs=MAX_TOP_LOGPROBS + 1,
        )


@pytest.mark.parametrize(
    ("request_fields", "accepted"),
    [
        ({"top_logprobs": 0}, True),
        ({"logprobs": False, "top_logprobs": 0}, True),
        ({"logprobs": True, "top_logprobs": 0}, True),
        ({"logprobs": True, "top_logprobs": 2}, True),
        ({"top_logprobs": 2}, False),
        ({"logprobs": False, "top_logprobs": 2}, False),
    ],
)
def test_chat_top_logprobs_requires_logprobs_only_when_positive(request_fields, accepted):
    def build():
        return ChatCompletionRequest(
            model="test", messages=[{"role": "user", "content": "hi"}], **request_fields
        )

    if accepted:
        build()
    else:
        with pytest.raises(ValueError, match="logprobs must be true when using top_logprobs"):
            build()


def test_chat_request_with_default_logprobs_fields_round_trips():
    request = ChatCompletionRequest(model="test", messages=[{"role": "user", "content": "hi"}])

    # `top_logprobs` defaults to 0 while `logprobs` is False; sending the dump back must validate.
    assert ChatCompletionRequest.model_validate(request.model_dump()).top_logprobs == 0


@pytest.mark.parametrize(
    "template_fields",
    [
        pytest.param({"chat_template": "{{ messages }}"}, id="field"),
        pytest.param({"chat_template_kwargs": {"chat_template": "custom-template"}}, id="kwargs"),
        pytest.param({"chat_template_kwargs": {"chat_template": ""}}, id="empty-kwargs"),
    ],
)
def test_chat_template_request_override_respects_runtime_policy(
    template_fields: dict[str, str | dict[str, str]],
) -> None:
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        **template_fields,
    )

    with pytest.raises(ValueError, match="chat_template cannot be supplied"):
        ensure_request_chat_template_allowed(request, allow_request_chat_template=False)

    ensure_request_chat_template_allowed(request, allow_request_chat_template=True)


@pytest.mark.parametrize(
    "chat_template_kwargs", [None, {"chat_template": None}, {"enable_thinking": False}]
)
def test_chat_template_kwargs_without_override_are_allowed(
    chat_template_kwargs: dict[str, bool | None] | None,
) -> None:
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        chat_template_kwargs=chat_template_kwargs,
    )

    ensure_request_chat_template_allowed(request, allow_request_chat_template=False)


@pytest.mark.parametrize(
    "template_fields",
    [
        pytest.param({"chat_template": "{{ messages }}"}, id="field"),
        pytest.param({"chat_template_kwargs": {"chat_template": "custom-template"}}, id="kwargs"),
    ],
)
def test_kv_cache_truncate_chat_template_respects_runtime_policy(
    template_fields: dict[str, str | dict[str, str]],
) -> None:
    request = KVCacheTruncateRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        **template_fields,
    )

    with pytest.raises(ValueError, match="chat_template cannot be supplied"):
        ensure_request_chat_template_allowed(request, allow_request_chat_template=False)

    ensure_request_chat_template_allowed(request, allow_request_chat_template=True)


@pytest.mark.parametrize(
    "template_fields",
    [
        pytest.param({"chat_template": "{{ messages }}"}, id="field"),
        pytest.param({"chat_template_kwargs": {"chat_template": "custom-template"}}, id="kwargs"),
    ],
)
def test_resource_governor_rejects_request_chat_template_by_default(
    template_fields: dict[str, str | dict[str, str]],
) -> None:
    governor = ResourceGovernor(
        resource_governor_queue=None,
        tokenizer=None,
        model_config=None,
    )
    request = KVCacheTruncateRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        **template_fields,
    )

    response = asyncio.run(governor._truncate_kv_cache(request))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]
    assert "chat_template cannot be supplied" in json.loads(response.body)["error"]


def test_completion_logprobs_assignment_revalidates():
    request = CompletionRequest(model="test", prompt="hi", logprobs=MAX_TOP_LOGPROBS)
    request.logprobs = MAX_TOP_LOGPROBS + 1

    with pytest.raises(ValueError, match=f"less than or equal to {MAX_TOP_LOGPROBS}"):
        request.to_sampling_params(backend="pytorch")


@pytest.mark.parametrize("field", ["top_p", "min_p", "temperature"])
def test_sampling_params_rejects_nan(field):
    with pytest.raises(ValueError, match=field):
        SamplingParams(**{field: float("nan")})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("top_p", -0.1),
        ("top_p", 1.1),
        ("min_p", -0.1),
        ("min_p", 1.1),
        ("temperature", -1.0),
    ],
)
def test_sampling_params_rejects_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        SamplingParams(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("top_p", 0.0),
        ("top_p", 0.9),
        ("top_p", 1.0),
        ("min_p", 0.0),
        ("min_p", 0.5),
        ("min_p", 1.0),
        ("temperature", 0.0),
        ("temperature", 1.0),
    ],
)
def test_sampling_params_accepts_in_range_values(field, value):
    assert getattr(SamplingParams(**{field: value}), field) == value


@pytest.mark.parametrize("stop", ["", [""], ["a", ""]])
def test_sampling_params_rejects_empty_stop_string(stop):
    with pytest.raises(ValueError, match="stop must not contain an empty string"):
        SamplingParams(stop=stop)


@pytest.mark.parametrize("stop", [None, [], "a", ["a"], ["a", "b"], [" "]])
def test_sampling_params_accepts_non_empty_stop_strings(stop):
    assert SamplingParams(stop=stop).stop == stop


@pytest.mark.parametrize(
    "request_cls, base",
    [
        (CompletionRequest, {"prompt": "hi"}),
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "hi"}]}),
    ],
)
@pytest.mark.parametrize("stop", ["", [""]])
def test_serve_requests_reject_empty_stop_string(request_cls, base, stop):
    request = request_cls(model="test", stop=stop, **base)

    with pytest.raises(ValueError, match="stop must not contain an empty string"):
        request.to_sampling_params(backend="pytorch")


@pytest.mark.parametrize(
    "round_trip",
    [lambda params: pickle.loads(pickle.dumps(params)), copy.copy, copy.deepcopy],
)
def test_sampling_params_copy_round_trip_keeps_every_field(round_trip):
    # A distinct value in every field, so a field the pickling misses fails.
    params = SamplingParams()
    for f in fields(SamplingParams):
        object.__setattr__(params, f.name, f"value of {f.name}")
    restored = round_trip(params)
    assert type(restored) is SamplingParams
    for f in fields(SamplingParams):
        assert getattr(restored, f.name) == getattr(params, f.name), f.name


@pytest.mark.parametrize("value", [None, -1])
def test_thinking_token_budget_unlimited_values(value):
    assert SamplingParams(thinking_token_budget=value).thinking_token_budget is None


@pytest.mark.parametrize("value", [-2, True, 1.5, "1"])
def test_thinking_token_budget_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="thinking_token_budget"):
        SamplingParams(thinking_token_budget=value)


def test_chat_thinking_token_budget_request_validation():
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        thinking_token_budget=8,
    )

    assert request.to_sampling_params().thinking_token_budget == 8

    with pytest.raises(ValueError, match="thinking_token_budget"):
        ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            thinking_token_budget=True,
        )


def test_thinking_budget_logits_processor_forces_end_token():
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=2,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2, 3],
    )
    logits = torch.zeros(1, 1, 8)

    processor(0, logits, [[1, 5, 6]], None, None)

    assert logits[0, 0, 2] == 0
    mask = torch.ones(8, dtype=torch.bool)
    mask[2] = False
    assert torch.isneginf(logits[0, 0, mask]).all()


def test_thinking_budget_logits_processor_completes_partial_end_sequence():
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=2,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2, 3],
    )
    logits = torch.zeros(1, 1, 8)

    processor(0, logits, [[1, 5, 6, 2]], None, None)

    assert logits[0, 0, 3] == 0
    mask = torch.ones(8, dtype=torch.bool)
    mask[3] = False
    assert torch.isneginf(logits[0, 0, mask]).all()


def test_thinking_budget_logits_processor_ignores_partial_end_before_budget():
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=4,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2, 3],
    )
    logits = torch.zeros(1, 1, 8)

    processor(0, logits, [[1, 5, 6, 2]], None, None)

    assert torch.equal(logits, torch.zeros(1, 1, 8))


def test_thinking_budget_logits_processor_ignores_closed_reasoning_block():
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=1,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2],
    )
    logits = torch.zeros(1, 1, 8)

    processor(0, logits, [[1, 5, 2, 6]], None, None)

    assert torch.equal(logits, torch.zeros(1, 1, 8))


def _run(processor, token_ids):
    """Call the processor on a fresh logits row and return it."""
    logits = torch.zeros(1, 1, 8)
    processor(0, logits, token_ids, None, None)
    return logits


def test_thinking_budget_logits_processor_does_not_force_end_twice_on_stale_view():
    """Regression: a stale token view must not re-force the end tag.

    With the overlap scheduler, logits processors run one step
    behind the sampled tokens, so the call right after forcing the end token
    sees token_ids WITHOUT it. A stateless processor forces the end token a
    second time, producing e.g. `</think></think>` — the reasoning parser
    consumes the first tag and the second leaks into message.content.
    """
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=2,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2],
    )
    stale = [[1, 5, 6]]  # budget spent, forced end not visible yet

    logits = _run(processor, stale)
    assert logits[0, 0, 2] == 0 and torch.isneginf(logits[0, 0, 3])

    # Next step: the forced end token is still not visible (stale view).
    assert torch.equal(_run(processor, stale), torch.zeros(1, 1, 8))

    # Once the view catches up (end tag present), progress state resets so a
    # later reasoning block is budgeted again.
    assert torch.equal(_run(processor, [[1, 5, 6, 2, 7]]), torch.zeros(1, 1, 8))
    logits = _run(processor, [[1, 5, 6, 2, 7, 1, 8, 9]])
    assert logits[0, 0, 2] == 0 and torch.isneginf(logits[0, 0, 3])


def test_thinking_budget_logits_processor_continues_end_sequence_on_stale_view():
    """Multi-token end sequence must continue, not restart, on a stale view.

    Under the overlap scheduler the processor must continue from its
    recorded progress rather than re-derive from token_ids.
    """
    processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=2,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2, 3],
    )
    stale = [[1, 5, 6]]

    assert _run(processor, stale)[0, 0, 2] == 0

    # Stale view: forced first end token not visible; must force the SECOND
    # end token, not the first again.
    logits = _run(processor, stale)
    assert logits[0, 0, 3] == 0 and torch.isneginf(logits[0, 0, 2])

    # Sequence complete: no further forcing even while the view is stale.
    assert torch.equal(_run(processor, stale), torch.zeros(1, 1, 8))


def test_llm_prepare_sampling_params_attaches_thinking_budget() -> None:
    class Tokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"<think>": [1], "</think>": [2]}[text]

    llm = _TestLLM(reasoning_parser="qwen3")
    llm._tokenizer = Tokenizer()
    llm._hf_model_config = None
    llm._generation_config = None
    llm._generation_config_explicit_values = {}
    params = llm._prepare_sampling_params(SamplingParams(thinking_token_budget=4, end_id=2))
    assert isinstance(params.logits_processor, ThinkingBudgetLogitsProcessor)


def test_add_thinking_budget_logits_processor_uses_reasoning_parser_tokens():
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return {
                "<think>": [1],
                "</think>": [2],
            }[text]

    sampling_params = SamplingParams(thinking_token_budget=4)

    add_thinking_budget_logits_processor(
        sampling_params,
        reasoning_parser="qwen3",
        tokenizer=FakeTokenizer(),
    )

    assert isinstance(sampling_params.logits_processor, ThinkingBudgetLogitsProcessor)


@pytest.mark.parametrize("thinking_token_budget", [0, 2])
def test_thinking_budget_text_generation_caps_reasoning_tokens(thinking_token_budget):
    class FakeTokenizer:
        token_to_id = {
            "Question:": 0,
            "<think>": 1,
            "</think>": 2,
            "alpha": 3,
            "beta": 4,
            "gamma": 5,
            "delta": 6,
            "answer": 7,
        }
        id_to_token = {token_id: token for token, token_id in token_to_id.items()}

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return [self.token_to_id[token] for token in text.split()]

        def decode(self, token_ids):
            return " ".join(self.id_to_token[token_id] for token_id in token_ids)

    tokenizer = FakeTokenizer()
    sampling_params = SamplingParams(thinking_token_budget=thinking_token_budget)
    add_thinking_budget_logits_processor(
        sampling_params,
        reasoning_parser="qwen3",
        tokenizer=tokenizer,
    )

    prompt_ids = tokenizer.encode("Question:")
    generated_ids = []
    reasoning_plan = tokenizer.encode("alpha beta gamma delta")
    start_id = tokenizer.encode("<think>")[0]
    end_id = tokenizer.encode("</think>")[0]
    answer_id = tokenizer.encode("answer")[0]

    def next_model_token():
        if not generated_ids:
            return start_id
        if end_id in generated_ids:
            return answer_id
        reasoning_tokens = generated_ids[generated_ids.index(start_id) + 1 :]
        if len(reasoning_tokens) < len(reasoning_plan):
            return reasoning_plan[len(reasoning_tokens)]
        return end_id

    for _ in range(8):
        logits = torch.full((1, 1, len(tokenizer.token_to_id)), -100.0)
        logits[0, 0, next_model_token()] = 100.0
        sampling_params.logits_processor(0, logits, [prompt_ids + generated_ids], None, None)
        generated_ids.append(int(torch.argmax(logits[0, 0]).item()))
        if generated_ids[-1] == answer_id:
            break

    start_idx = generated_ids.index(start_id)
    end_idx = generated_ids.index(end_id)
    reasoning_ids = generated_ids[start_idx + 1 : end_idx]
    expected_reasoning_ids = reasoning_plan[:thinking_token_budget]

    assert tokenizer.decode(prompt_ids) == "Question:"
    assert reasoning_ids == expected_reasoning_ids
    assert len(reasoning_ids) <= thinking_token_budget
    assert generated_ids[end_idx + 1 :] == [answer_id]
    assert tokenizer.decode(generated_ids) == tokenizer.decode(
        [start_id, *expected_reasoning_ids, end_id, answer_id]
    )


class _WordTokenizer:
    """Maps each whitespace-separated word to a fixed id."""

    eos_token_id = 0
    pad_token_id = None
    vocab = {"<eos>": 0, "Hello": 1, "world": 2, "STOP": 3, "BAD": 4}

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [self.vocab[word] for word in text.split()]


def _prepare_sampling_params(
    sampling_params: SamplingParams, tokenizer, generation_config=None, config_eos_token_id=None
) -> SamplingParams:
    llm = _TestLLM()
    llm._tokenizer = tokenizer
    llm._hf_model_config = None
    llm._config_eos_token_id = config_eos_token_id
    llm._generation_config = generation_config
    llm._generation_config_explicit_values = {}
    return llm._prepare_sampling_params(sampling_params)


@pytest.mark.parametrize("end_id", [None, -1, 7])
def test_prepare_sampling_params_tokenizes_stop_and_bad_words(end_id):
    sampling_params = _prepare_sampling_params(
        SamplingParams(end_id=end_id, stop=["Hello world", "STOP"], bad="BAD"),
        _WordTokenizer(),
    )

    assert sampling_params._get_stop_words() == [[1, 2], [3]]
    assert sampling_params._get_bad_words() == [[4]]
    assert sampling_params._get_stop_reasons_and_words() == [
        ("Hello world", [1, 2]),
        ("STOP", [3]),
    ]
    expected_end_id = _WordTokenizer.eos_token_id if end_id is None else end_id
    assert sampling_params.end_id == expected_end_id


def test_prepare_sampling_params_explicit_end_id_without_stop_needs_no_tokenizer():
    sampling_params = _prepare_sampling_params(SamplingParams(end_id=7, stop=[]), None)

    assert sampling_params._get_stop_words() == []


def test_prepare_sampling_params_explicit_end_id_tokenizes_bad_words_only():
    sampling_params = _prepare_sampling_params(
        SamplingParams(end_id=7, bad=["BAD", "Hello world"]), _WordTokenizer()
    )

    assert sampling_params._get_bad_words() == [[4], [1, 2]]
    assert sampling_params._get_stop_words() == []


@pytest.mark.parametrize("words", [{"stop": "STOP"}, {"bad": "BAD"}, {"bad": ""}, {"bad": ["BAD"]}])
def test_prepare_sampling_params_explicit_end_id_strings_without_tokenizer_are_rejected(words):
    # An empty stop string is rejected by SamplingParams itself; see
    # test_sampling_params_rejects_empty_stop_string.
    with pytest.raises(ValueError, match="tokenizer is required"):
        _prepare_sampling_params(SamplingParams(end_id=7, **words), None)


@pytest.mark.parametrize("end_id", [None, -1])
def test_prepare_sampling_params_generation_config_eos_only_for_default_end_id(end_id):
    # generation_config EOS ids become extra stop tokens only when end_id is
    # defaulted; an explicit end_id (e.g. -1 to ignore EOS) must not get them.
    generation_config = SimpleNamespace(eos_token_id=[_WordTokenizer.eos_token_id, 9])

    sampling_params = _prepare_sampling_params(
        SamplingParams(end_id=end_id, stop="STOP"), _WordTokenizer(), generation_config
    )

    assert sampling_params._get_stop_words()[-1] == [3]
    if end_id is None:
        assert sampling_params.stop_token_ids == [9]
    else:
        assert sampling_params.end_id == -1
        assert sampling_params.stop_token_ids is None


_JSON_SCHEMA_GUIDE = GuidedDecodingParams(json={"type": "object"})


@pytest.mark.parametrize(
    "sampling_form, with_handoff",
    [
        pytest.param("per-prompt", False, id="ordinary-text"),
        pytest.param("per-prompt", True, id="per-prompt"),
        pytest.param("broadcast", True, id="broadcast"),
    ],
)
def test_generate_rejects_mixed_guided_batch_without_backend_before_submission(
    sampling_form: str, with_handoff: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor = RecordingInputProcessor()
    guided_params = SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)
    sampling_params: Any = guided_params if sampling_form == "broadcast" else [None, guided_params]
    handles = [
        SharedTensorContainer.from_tensor(torch.ones(4)).dump_to_dict()
        for _ in range(2 if with_handoff else 0)
    ]
    handoffs = [DisaggregatedParams(multimodal_embedding_handles=[handle]) for handle in handles]
    release_dict = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release_dict)

    try:
        with ExecutorStubLLM(
            guided_decoding_backend=None, input_processor=processor, tokenizer=_WordTokenizer()
        ) as llm:
            with pytest.raises(ValueError, match="guided_decoding_backend"):
                llm.generate(
                    ["first", "second"],
                    sampling_params=sampling_params,
                    disaggregated_params=handoffs or None,
                    use_tqdm=False,
                )
            assert len(llm._stub_executor.submitted_sampling_params) == 0
            assert processor.calls == []
            release_dict.assert_not_called()
            assert [handoff.multimodal_embedding_handles for handoff in handoffs] == [
                [handle] for handle in handles
            ]
    finally:
        for handle in handles:
            if not any(
                release_call.args[0] is handle for release_call in release_dict.call_args_list
            ):
                SharedTensorContainer.release_dict(handle)


@pytest.mark.parametrize(
    "backend, guided_decoding",
    [
        pytest.param(None, None, id="unguided"),
        pytest.param(None, GuidedDecodingParams(), id="noop-guide"),
        pytest.param("xgrammar", _JSON_SCHEMA_GUIDE, id="configured-guide"),
    ],
)
def test_generate_accepts_batch_with_supported_guided_decoding(
    backend: Optional[str], guided_decoding: Optional[GuidedDecodingParams]
) -> None:
    sampling_params = [
        SamplingParams(end_id=2),
        SamplingParams(end_id=2, guided_decoding=guided_decoding),
    ]
    with ExecutorStubLLM(guided_decoding_backend=backend) as llm:
        outputs = llm.generate(["first", "second"], sampling_params=sampling_params, use_tqdm=False)
        assert isinstance(outputs, list)
        assert len(outputs) == 2
        assert all(output.finished for output in outputs)
        assert llm._stub_executor.submitted_sampling_params == sampling_params


@pytest.mark.parametrize("call_shape", ["broadcast", "invalid-first", "invalid-last"])
def test_generate_preserves_invalid_sampling_params_type_error(call_shape: str) -> None:
    sampling_params: Any = {}
    if call_shape == "invalid-first":
        sampling_params = [{}, SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)]
    elif call_shape == "invalid-last":
        sampling_params = [SamplingParams(end_id=2), {}]
    with ExecutorStubLLM(guided_decoding_backend=None) as llm:
        with pytest.raises(
            TypeError, match="The sampling_params must be type SamplingParams or None"
        ):
            llm.generate(["first", "second"], sampling_params=sampling_params, use_tqdm=False)


@pytest.mark.parametrize(
    "engine_state, call_shape",
    [
        pytest.param("encoder-only", "batch-list", id="encoder-only-batch-list"),
        pytest.param("no-executor", "batch-list", id="no-executor-batch-list"),
        pytest.param("shutdown", "batch-list", id="shutdown-batch-list"),
        pytest.param("encoder-only", "single-list", id="encoder-only-single-list"),
        pytest.param("no-executor", "batch-scalar", id="no-executor-broadcast"),
    ],
)
def test_generate_preserves_engine_state_errors_before_guided_admission(
    engine_state: str, call_shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = ["first", "second"] if call_shape.startswith("batch") else "first"
    guided_params = SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)
    sampling_params: SamplingParams | list[SamplingParams] = guided_params
    if call_shape == "single-list":
        sampling_params = [guided_params]
    elif call_shape == "batch-list":
        sampling_params = [SamplingParams(end_id=2), guided_params]
    with ExecutorStubLLM(guided_decoding_backend=None) as llm:
        if engine_state == "encoder-only":
            llm._encode_only = True
        elif engine_state == "no-executor":
            llm._executor = None
        else:
            monkeypatch.setattr(llm._stub_executor, "is_shutdown", lambda: True)
        message = "encode_only=True" if engine_state == "encoder-only" else "LLM is shutting down"
        with pytest.raises(RuntimeError, match=message):
            llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
        assert llm._stub_executor.submitted_sampling_params == []


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [True, False], ids=["paused", "resumed"])
async def test_generate_preserves_async_pause_before_guided_admission(
    paused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StubAsyncLLM(ExecutorStubLLM, AsyncLLM):
        pass

    processor = RecordingInputProcessor()
    llm = StubAsyncLLM(guided_decoding_backend=None, input_processor=processor)
    try:
        monkeypatch.setattr(llm._stub_executor, "abort_all_requests", Mock(), raising=False)
        for method, result in (
            ("init_workers_async", None),
            ("setup_engine_remote_async", None),
            ("collective_rpc_async", []),
        ):
            monkeypatch.setattr(
                llm._stub_executor, method, AsyncMock(return_value=result), raising=False
            )
        await llm.setup_async()
        await llm.pause_generation()
        if not paused:
            await llm.resume_generation()

        guided = SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)
        sampling: SamplingParams | list[SamplingParams] = (
            guided if paused else [SamplingParams(end_id=2), guided]
        )
        with pytest.raises(
            RuntimeError if paused else ValueError,
            match="paused" if paused else "guided_decoding_backend",
        ):
            llm.generate(["first", "second"], sampling_params=sampling, use_tqdm=False)
        assert llm._stub_executor.submitted_sampling_params == []
        assert processor.calls == []
    finally:
        llm.shutdown()


@pytest.mark.parametrize(
    "guided_decoding, suggest_llguidance",
    [
        pytest.param(_JSON_SCHEMA_GUIDE, True, id="json-schema"),
        pytest.param(GuidedDecodingParams(json={}), True, id="empty-json-schema"),
        pytest.param(GuidedDecodingParams(json_object=True), True, id="json-object"),
        pytest.param(GuidedDecodingParams(regex=r"\d+"), True, id="regex"),
        pytest.param(GuidedDecodingParams(grammar='root ::= "ok"'), True, id="grammar"),
        pytest.param(
            GuidedDecodingParams(structural_tag='{"type": "structural_tag"}'),
            False,
            id="structural-tag",
        ),
    ],
)
def test_generate_async_rejects_each_active_guide_without_backend(
    guided_decoding: GuidedDecodingParams,
    suggest_llguidance: bool,
) -> None:
    sampling_params = SamplingParams(end_id=2, guided_decoding=guided_decoding)
    with ExecutorStubLLM(guided_decoding_backend=None) as llm:
        with pytest.raises(ValueError, match="guided_decoding_backend") as exc_info:
            llm.generate_async(
                PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
                sampling_params=sampling_params,
            )
        assert llm._stub_executor.submitted_sampling_params == []
    message = str(exc_info.value)
    assert "'xgrammar'" in message
    assert ("'llguidance'" in message) is suggest_llguidance


def test_generate_async_accepts_noop_and_unenforced_guides_without_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logger, "_appeared_keys", set())
    log_mock = Mock()
    monkeypatch.setattr(logger, "log", log_mock)
    noop_params = SamplingParams(end_id=2, guided_decoding=GuidedDecodingParams())
    empty_schema_params = SamplingParams(end_id=2, guided_decoding=GuidedDecodingParams(json={}))

    def _unenforced_warning_count() -> int:
        return sum(
            "will not be enforced" in " ".join(str(part) for part in call.args[1:])
            for call in log_mock.call_args_list
            if call.args[0] == logger.WARNING
        )

    with ExecutorStubLLM(guided_decoding_backend=None) as llm:
        llm.generate_async(
            PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
            sampling_params=noop_params,
        )
        llm.generate_async(
            PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
            sampling_params=noop_params,
            _allow_unenforced_guided_decoding=True,
        )
        assert len(llm._stub_executor.submitted_sampling_params) == 2
        assert _unenforced_warning_count() == 0

        llm.generate_async(
            PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
            sampling_params=empty_schema_params,
            _allow_unenforced_guided_decoding=True,
        )
        assert len(llm._stub_executor.submitted_sampling_params) == 3
        assert _unenforced_warning_count() == 1


def test_generate_async_rejects_guided_decoding_without_backend_before_preprocess() -> None:
    processor = RecordingInputProcessor()
    sampling_params = SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)
    with ExecutorStubLLM(guided_decoding_backend=None, input_processor=processor) as llm:
        for prompt in (
            "hello",
            {"prompt": "describe", "multi_modal_data": {"image": [object()]}},
        ):
            with pytest.raises(ValueError, match="guided_decoding_backend"):
                llm.generate_async(prompt, sampling_params=sampling_params)
        assert processor.calls == []
        assert llm._stub_executor.submitted_sampling_params == []


@pytest.mark.parametrize("entrypoint", ["generate_async", "preprocess"])
def test_guided_rejection_releases_handoff_without_preprocessing(
    entrypoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor = RecordingInputProcessor()
    sampling_params = SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE)
    handle = SharedTensorContainer.from_tensor(torch.ones(4)).dump_to_dict()
    handoff = DisaggregatedParams(multimodal_embedding_handles=[handle])
    release_dict = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release_dict)
    try:
        with ExecutorStubLLM(guided_decoding_backend=None, input_processor=processor) as llm:
            submit = llm.generate_async if entrypoint == "generate_async" else llm.preprocess
            with pytest.raises(ValueError, match="guided_decoding_backend"):
                submit(
                    {"prompt": "describe", "multi_modal_data": {"image": [object()]}},
                    sampling_params=sampling_params,
                    disaggregated_params=handoff,
                )
            assert processor.calls == []
            assert llm._stub_executor.submitted_sampling_params == []
            release_dict.assert_called_once_with(handle)
    finally:
        if not release_dict.called:
            SharedTensorContainer.release_dict(handle)


@pytest.mark.parametrize("entrypoint", ["generate_async", "preprocess"])
def test_releases_preprocessed_handles_on_guided_rejection(
    entrypoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = SharedTensorContainer.from_tensor(torch.ones(4)).dump_to_dict()
    multimodal_params = MultimodalParams(multimodal_data={"image": handle})
    prepared = PreprocessedInputs(prompt_token_ids=[1, 2, 3], multimodal_params=multimodal_params)
    release_dict = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release_dict)

    try:
        with ExecutorStubLLM(guided_decoding_backend=None) as llm:
            submit = llm.generate_async if entrypoint == "generate_async" else llm.preprocess
            with pytest.raises(ValueError, match="guided_decoding_backend"):
                submit(
                    prepared,
                    sampling_params=SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE),
                )
            assert llm._stub_executor.submitted_sampling_params == []

            release_dict.assert_called_once_with(handle)
            assert multimodal_params.multimodal_data == {"image": None}
    finally:
        multimodal_params.release_handles()


def test_generate_async_preserves_positional_scheduling_params_and_rejects_guided_decoding() -> (
    None
):
    scheduling = SchedulingParams(attention_dp_rank=1)
    preprocessed = PreprocessedInputs(prompt_token_ids=[1, 2, 3])
    with ExecutorStubLLM(guided_decoding_backend=None) as llm:
        llm.generate_async(
            preprocessed,
            SamplingParams(end_id=2),
            None,
            None,
            False,
            None,
            None,
            None,
            None,
            scheduling,
        )
        assert len(llm._stub_executor.submitted_sampling_params) == 1
        assert llm._stub_executor.scheduling_params == [scheduling]

        with pytest.raises(ValueError, match="guided_decoding_backend"):
            llm.generate_async(
                preprocessed,
                SamplingParams(end_id=2, guided_decoding=_JSON_SCHEMA_GUIDE),
                None,
                None,
                False,
                None,
                None,
                None,
                None,
                scheduling,
            )
        assert len(llm._stub_executor.submitted_sampling_params) == 1


def test_reused_sampling_params_refresh_model_eos_and_keep_user_stops() -> None:
    """Reusing a prepared request must neither retain old EOS ids nor hide explicit stops."""
    params = _prepare_sampling_params(
        SamplingParams(stop_token_ids=[42]), _WordTokenizer(), SimpleNamespace(eos_token_id=[0, 9])
    )
    assert params._model_eos_stop_token_ids == {9}
    params = _prepare_sampling_params(params, None)
    assert params.end_id == 0 and params.stop_token_ids == [42, 9]
    pending = pickle.loads(pickle.dumps(params))
    params = _prepare_sampling_params(
        pending, _tokenizer_with_eos(2), SimpleNamespace(eos_token_id=[2, 8])
    )
    assert pending.end_id == 0
    assert pending._get_stop_reasons_and_words() == [(42, [42]), (9, [9])]
    assert params.end_id == params.pad_id == 2
    assert params.stop_token_ids == [42, 8]
    assert params._model_eos_stop_token_ids == {8}

    params.stop_token_ids = [8]
    params.pad_id = 17
    assert not params._model_eos_stop_token_ids
    params._setup(_WordTokenizer(), None, SimpleNamespace(eos_token_id=[0, 8, 9]))
    assert params.stop_token_ids == [8, 9]
    assert params._model_eos_stop_token_ids == {9}
    assert params.pad_id == 17

    params.end_id = -1
    params = _prepare_sampling_params(
        params, _WordTokenizer(), SimpleNamespace(eos_token_id=[0, 9])
    )
    assert params.end_id == -1
    assert params.stop_token_ids == [8]
    assert not params._model_eos_stop_token_ids


def test_reused_sampling_params_keep_explicit_pad_equal_to_model_default() -> None:
    """An explicit pad remains user-owned even when it equals the first tokenizer's EOS."""
    params = _prepare_sampling_params(SamplingParams(pad_id=0), _WordTokenizer())
    params = _prepare_sampling_params(params, _tokenizer_with_eos(2))
    assert params.end_id == 2 and params.pad_id == 0


def _tokenizer_with_eos(eos_token_id: Optional[int]) -> _WordTokenizer:
    tokenizer = _WordTokenizer()
    tokenizer.eos_token_id = eos_token_id
    return tokenizer


@pytest.mark.parametrize(
    "tokenizer_eos, config_eos, generation_eos, end_id, stop_token_ids",
    [
        (2, 200006, None, 2, None),
        (None, 200006, None, 200006, None),
        (None, [7, 7, 8, 9], None, 7, [8, 9]),
        (None, 7, [9, 10], None, [9, 10]),
        (None, None, None, None, None),
    ],
    ids=[
        "tokenizer_first",
        "config",
        "list_without_a_repeated_end_id",
        "generation_config_instead",
        "none",
    ],
)
def test_prepare_sampling_params_resolves_the_end_of_generation(
    tokenizer_eos, config_eos, generation_eos, end_id, stop_token_ids
):
    """Without an EOS in the tokenizer, config.json names it, unless generation_config does.

    Multi-part chat formats may have no single terminator: the tokenizer then declares no EOS,
    and a checkpoint without generation_config.json names it only in config.json. A list's first
    entry becomes end_id, the others stop tokens; Hugging Face reads the model config only for a
    checkpoint without generation_config.json.
    """
    generation_config = (
        None if generation_eos is None else SimpleNamespace(eos_token_id=generation_eos)
    )
    params = _prepare_sampling_params(
        SamplingParams(), _tokenizer_with_eos(tokenizer_eos), generation_config, config_eos
    )
    assert params.end_id == end_id
    assert params.pad_id == end_id
    assert params.stop_token_ids == stop_token_ids


@pytest.mark.parametrize(
    "config_eos, generation_config, expected",
    [
        ([7, 8, 9, 9], None, [8, 42, 9]),
        (None, SimpleNamespace(eos_token_id=[9, 42, 10]), [8, 42, 9, 10]),
    ],
    ids=["config", "generation_config"],
)
def test_prepare_sampling_params_appends_eos_ids_to_a_copy_of_the_requests_stop_tokens(
    config_eos, generation_config, expected
):
    """The request's stop tokens stay first, and the list the request passed is not changed."""
    request_stop_token_ids = [8, 42]
    params = _prepare_sampling_params(
        SamplingParams(stop_token_ids=request_stop_token_ids),
        _tokenizer_with_eos(None),
        generation_config,
        config_eos,
    )
    assert params.stop_token_ids == expected
    assert params._get_stop_words()[-len(expected) :] == [[i] for i in expected]
    assert request_stop_token_ids == [8, 42]


@pytest.mark.parametrize(
    "generation_config, ignore_eos, warned",
    [(None, False, True), (SimpleNamespace(eos_token_id=[9]), False, False), (None, True, False)],
    ids=["nothing_ends_generation", "generation_config_stop_tokens", "ignore_eos"],
)
def test_prepare_sampling_params_warns_only_when_nothing_ends_generation(
    monkeypatch, generation_config, ignore_eos, warned
):
    import tensorrt_llm.sampling_params as sampling_params_module

    keys = []
    monkeypatch.setattr(
        sampling_params_module.logger, "warning_once", lambda *msg, key: keys.append(key)
    )
    _prepare_sampling_params(
        SamplingParams(ignore_eos=ignore_eos), _tokenizer_with_eos(None), generation_config
    )
    assert keys == (["sampling_params_no_eos"] if warned else [])


def test_prepare_sampling_params_explicit_end_id_is_not_overridden():
    params = _prepare_sampling_params(SamplingParams(end_id=42), _tokenizer_with_eos(2), None, 7)
    assert params.end_id == 42


@pytest.mark.parametrize(
    "config, hf_model_config, expected",
    [
        ({"eos_token_id": 7, "text_config": {"eos_token_id": 8}}, None, 7),
        ({"text_config": {"eos_token_id": [200006, 200010]}}, None, [200006, 200010]),
        ({"eos_token_id": [5, 300000, 6], "vocab_size": 1000}, None, [5, 6]),
        ({"eos_token_id": 300000, "vocab_size": 1000}, None, None),
        ({"eos_token_id": 5, "llm_config": {"vocab_size": 4}}, None, None),
        ({"eos_token_id": 5, "vocab_size": 1000}, SimpleNamespace(vocab_size=4), None),
        ({"model_type": "llama", "vocab_size": 128256}, LlamaConfig(), None),
        ({"eos_token_id": True}, None, None),
    ],
    ids=[
        "top_level_before_text_config",
        "text_config_list",
        "list_inside_the_vocabulary",
        "id_outside_the_vocabulary",
        "llm_config_vocabulary",
        "loaded_config_vocabulary",
        "class_default_not_taken",
        "not_an_id",
    ],
)
def test_read_config_eos_token_id(tmp_path, config, hf_model_config, expected):
    """The EOS config.json names, read from the file, within the vocabulary."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert _read_config_eos_token_id(tmp_path, hf_model_config) == expected


def test_read_config_eos_token_id_without_a_config_file(tmp_path):
    assert _read_config_eos_token_id(tmp_path, None) is None
    assert _read_config_eos_token_id(None, None) is None
    (tmp_path / "config.json").write_text("{not json")
    assert _read_config_eos_token_id(tmp_path, None) is None
