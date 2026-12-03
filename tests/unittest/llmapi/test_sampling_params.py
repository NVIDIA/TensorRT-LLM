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
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.result import GenerationResult
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs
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
from tensorrt_llm.serve import openai_server as openai_server_module
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    KVCacheTruncateRequest,
    ResponsesRequest,
    UsageInfo,
    ensure_request_chat_template_allowed,
)
from tensorrt_llm.serve.render import chat as render_chat_module
from tensorrt_llm.serve.resource_governor import ResourceGovernor

from .apps.openai_server_stub import make_stub_openai_server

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


def test_chat_template_request_override_respects_runtime_policy():
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        chat_template="{{ messages }}",
    )

    with pytest.raises(ValueError, match="chat_template cannot be supplied"):
        ensure_request_chat_template_allowed(request, allow_request_chat_template=False)

    ensure_request_chat_template_allowed(request, allow_request_chat_template=True)


def test_kv_cache_truncate_chat_template_respects_runtime_policy():
    request = KVCacheTruncateRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        chat_template="{{ messages }}",
    )

    with pytest.raises(ValueError, match="chat_template cannot be supplied"):
        ensure_request_chat_template_allowed(request, allow_request_chat_template=False)

    ensure_request_chat_template_allowed(request, allow_request_chat_template=True)


def test_resource_governor_rejects_request_chat_template_by_default():
    governor = ResourceGovernor(
        resource_governor_queue=None,
        tokenizer=None,
        model_config=None,
    )
    request = KVCacheTruncateRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        chat_template="{{ messages }}",
    )

    response = asyncio.run(governor._truncate_kv_cache(request))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]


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
    sampling_params: SamplingParams, tokenizer, generation_config=None
) -> SamplingParams:
    llm = _TestLLM()
    llm._tokenizer = tokenizer
    llm._hf_model_config = None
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


def test_check_arguments_rejects_guided_decoding_without_backend() -> None:
    llm = _TestLLM(guided_decoding_backend=None)
    sampling_params = SamplingParams(
        guided_decoding=GuidedDecodingParams(json={"type": "object"}),
    )

    with pytest.raises(ValueError, match="guided_decoding_backend"):
        llm._check_arguments(
            prompt_len=1,
            sampling_params=sampling_params,
            is_gen_only=False,
        )


@pytest.mark.parametrize(
    "guided_decoding",
    [
        pytest.param(GuidedDecodingParams(json={}), id="empty-json-schema"),
        pytest.param(GuidedDecodingParams(json_object=True), id="json-object"),
        pytest.param(GuidedDecodingParams(regex=r"\d+"), id="regex"),
        pytest.param(GuidedDecodingParams(grammar='root ::= "ok"'), id="grammar"),
        pytest.param(
            GuidedDecodingParams(structural_tag='{"type": "structural_tag"}'),
            id="structural-tag",
        ),
    ],
)
def test_check_arguments_rejects_each_active_guide_without_backend(
    guided_decoding: GuidedDecodingParams,
) -> None:
    llm = _TestLLM(guided_decoding_backend=None)
    sampling_params = SamplingParams(guided_decoding=guided_decoding)

    with pytest.raises(ValueError, match="guided_decoding_backend"):
        llm._check_arguments(
            prompt_len=1,
            sampling_params=sampling_params,
            is_gen_only=False,
        )


def test_check_arguments_accepts_noop_guided_decoding_without_backend() -> None:
    llm = _TestLLM(guided_decoding_backend=None)
    sampling_params = SamplingParams(guided_decoding=GuidedDecodingParams())

    llm._check_arguments(
        prompt_len=1,
        sampling_params=sampling_params,
        is_gen_only=False,
    )


def test_check_arguments_accepts_request_without_guided_decoding() -> None:
    llm = _TestLLM(guided_decoding_backend=None)

    llm._check_arguments(
        prompt_len=1,
        sampling_params=SamplingParams(),
        is_gen_only=False,
    )


@pytest.mark.parametrize("backend", ["xgrammar", "llguidance"])
def test_check_arguments_accepts_guided_decoding_with_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    llm = _TestLLM(guided_decoding_backend=backend)
    sampling_params = SamplingParams(
        guided_decoding=GuidedDecodingParams(json={"type": "object"}),
    )
    monkeypatch.setattr(
        SamplingParams,
        "_get_guided_decoding_params",
        lambda self: pytest.fail("_get_guided_decoding_params should be skipped with a backend"),
    )

    llm._check_arguments(
        prompt_len=1,
        sampling_params=sampling_params,
        is_gen_only=False,
    )


class _RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[SamplingParams] = []
        self.scheduling_params: list[Any] = []

    def is_shutdown(self) -> bool:
        return False

    def shutdown(self) -> None:
        pass

    def generate_async(
        self,
        prompt_token_ids: list[int],
        *,
        sampling_params: SamplingParams,
        streaming: bool = False,
        **kwargs: Any,
    ) -> GenerationResult:
        self.calls.append(sampling_params)
        self.scheduling_params.append(kwargs.get("scheduling_params"))
        req = GenerationRequest(prompt_token_ids, sampling_params, streaming=streaming)
        req.set_id(len(self.calls))
        result = GenerationResult(req)
        result._done = True
        return result


class _ExecutorStubLLM(BaseLLM):
    """Real BaseLLM initialized via BaseLLM.__init__, stubbing only model/executor build."""

    def __init__(
        self,
        *,
        tokenizer: Any = None,
        input_processor: Any = None,
        **args_overrides: Any,
    ) -> None:
        self._stub_executor = _RecordingExecutor()
        self._stub_tokenizer = tokenizer
        self._stub_input_processor = input_processor
        super().__init__(
            model="dummy",
            backend="pytorch",
            skip_tokenizer_init=True,
            **args_overrides,
        )

    def _build_model(self) -> None:
        self._tokenizer = self._stub_tokenizer
        if self._stub_input_processor is not None:
            self.input_processor = self._stub_input_processor
        else:
            self.input_processor = lambda inputs, sp: (
                inputs["prompt_token_ids"]
                if isinstance(inputs, dict) and "prompt_token_ids" in inputs
                else [1, 2, 3],
                None,
            )
        self._executor = self._stub_executor


def test_generate_async_rejects_guided_decoding_without_backend_before_executor() -> None:
    sampling_params = SamplingParams(
        end_id=2,
        guided_decoding=GuidedDecodingParams(json={"type": "object"}),
    )
    with _ExecutorStubLLM(guided_decoding_backend=None) as llm:
        with pytest.raises(ValueError, match="guided_decoding_backend"):
            llm.generate_async(
                PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
                sampling_params=sampling_params,
            )
        assert llm._stub_executor.calls == []


def test_generate_async_preserves_positional_scheduling_params_and_rejects_guided_decoding() -> (
    None
):
    scheduling = SchedulingParams(attention_dp_rank=1)
    preprocessed = PreprocessedInputs(prompt_token_ids=[1, 2, 3])
    with _ExecutorStubLLM(guided_decoding_backend=None) as llm:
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
        assert len(llm._stub_executor.calls) == 1
        assert llm._stub_executor.scheduling_params == [scheduling]

        with pytest.raises(ValueError, match="guided_decoding_backend"):
            llm.generate_async(
                preprocessed,
                SamplingParams(
                    end_id=2,
                    guided_decoding=GuidedDecodingParams(json={"type": "object"}),
                ),
                None,
                None,
                False,
                None,
                None,
                None,
                None,
                scheduling,
            )
        assert len(llm._stub_executor.calls) == 1


def _make_stub_tokenizer() -> SimpleNamespace:
    tokenizer = SimpleNamespace(
        vocab_size=1024,
        name_or_path=None,
        eos_token_id=2,
        pad_token_id=0,
        encode=lambda *a, **k: [1, 2, 3],
    )
    tokenizer.tokenizer = tokenizer
    return tokenizer


def _make_http_generate_async_client(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tool_parser: str | None = None,
    use_harmony: bool = False,
    input_processor: Any = None,
    on_chat_response: Any = None,
) -> tuple[TestClient, _ExecutorStubLLM]:
    model = "test-model"
    usage = UsageInfo(prompt_tokens=3, completion_tokens=4, total_tokens=7)
    answer = '{"answer": "ok"}'

    async def render(**kwargs: Any) -> str:
        del kwargs
        return "rendered prompt"

    monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render)
    completion = CompletionResponse(
        model=model,
        choices=[CompletionResponseChoice(index=0, text=answer, finish_reason="stop")],
        usage=usage,
    )
    monkeypatch.setattr(
        openai_server_module, "completion_response_post_processor", lambda *args: completion
    )
    responses_body = SimpleNamespace(
        prompt_token_ids=None, model_dump=lambda **kwargs: {"object": "response"}
    )
    monkeypatch.setattr(
        openai_server_module,
        "responses_api_create_response",
        AsyncMock(return_value=responses_body),
    )

    tokenizer = _make_stub_tokenizer()
    llm = _ExecutorStubLLM(
        guided_decoding_backend=None,
        tokenizer=tokenizer,
        input_processor=input_processor,
    )
    server = make_stub_openai_server(
        tmp_path,
        model,
        SimpleNamespace(model_type="llama", vocab_size=1024),
        llm.generate_async,
        tokenizer=tokenizer,
    )
    server.tool_parser = tool_parser
    server.await_disconnected = AsyncMock()
    server._extract_metrics = AsyncMock()
    chat_reply = ChatCompletionResponse(
        model=model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=answer),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )

    async def _chat_response(*args: Any, **kwargs: Any) -> ChatCompletionResponse:
        del args, kwargs
        if on_chat_response is not None:
            await on_chat_response()
        return chat_reply

    server._create_chat_response = AsyncMock(side_effect=_chat_response)
    app = FastAPI()
    if use_harmony:
        server.use_harmony = True
        server.harmony_adapter = SimpleNamespace(get_stop_tokens=lambda: [7])
        monkeypatch.setattr(
            openai_server_module,
            "tokenize_harmony_chat_request",
            lambda *args, **kwargs: [1, 2, 3],
        )
        app.add_api_route("/v1/chat/completions", server.chat_harmony, methods=["POST"])
    else:
        app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
        app.add_api_route("/v1/completions", server.openai_completion, methods=["POST"])
        app.add_api_route("/v1/responses", server.openai_responses, methods=["POST"])
        app.add_api_route("/v1/messages", server.anthropic_messages, methods=["POST"])
    return TestClient(app), llm


@pytest.mark.parametrize(
    "route, path, payload, use_harmony",
    [
        pytest.param(
            "chat",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": {"type": "object"}},
                },
            },
            False,
            id="chat",
        ),
        pytest.param(
            "completions",
            "/v1/completions",
            {
                "model": "test-model",
                "prompt": [1, 2, 3],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": {"type": "object"}},
                },
            },
            False,
            id="completions",
        ),
        pytest.param(
            "responses",
            "/v1/responses",
            {
                "model": "test-model",
                "input": "hi",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "out",
                        "schema": {"type": "object"},
                    }
                },
            },
            False,
            id="responses",
        ),
        pytest.param(
            "messages",
            "/v1/messages",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
            },
            False,
            id="messages",
        ),
        pytest.param(
            "harmony_chat",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": {"type": "object"}},
                },
            },
            True,
            id="harmony-chat",
        ),
    ],
)
def test_openai_routes_accept_output_format_without_guided_decoding_backend(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    path: str,
    payload: dict[str, Any],
    use_harmony: bool,
) -> None:
    client, llm = _make_http_generate_async_client(tmp_path, monkeypatch, use_harmony=use_harmony)
    with llm:
        response = client.post(path, json=payload)

        assert response.status_code == 200, response.text
        assert len(llm._stub_executor.calls) == 1
        guided = llm._stub_executor.calls[0].guided_decoding
        assert guided is not None
        if route == "harmony_chat":
            assert guided.structural_tag is not None
        else:
            assert guided.json == {"type": "object"}


def test_http_submission_does_not_exempt_independent_direct_call(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_errors: list[Exception] = []
    task_errors: list[Exception] = []
    child_tasks: list[asyncio.Task[None]] = []

    with _ExecutorStubLLM(guided_decoding_backend=None) as direct_llm:

        def _submit_direct() -> Exception | None:
            try:
                direct_llm.generate_async(
                    PreprocessedInputs(prompt_token_ids=[1, 2, 3]),
                    sampling_params=SamplingParams(
                        end_id=2,
                        guided_decoding=GuidedDecodingParams(json={"type": "object"}),
                    ),
                )
            except Exception as exc:
                return exc
            return None

        async def _child_direct_call() -> None:
            err = _submit_direct()
            if err is not None:
                task_errors.append(err)

        def _input_processor_spawning_direct_calls(inputs: Any, sp: SamplingParams):
            del inputs, sp
            err = _submit_direct()
            if err is not None:
                sync_errors.append(err)
            child_tasks.append(asyncio.get_running_loop().create_task(_child_direct_call()))
            return [1, 2, 3], None

        async def _await_children() -> None:
            if child_tasks:
                await asyncio.gather(*child_tasks)

        client, http_llm = _make_http_generate_async_client(
            tmp_path,
            monkeypatch,
            input_processor=_input_processor_spawning_direct_calls,
            on_chat_response=_await_children,
        )
        with http_llm:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "out", "schema": {"type": "object"}},
                    },
                },
            )

            assert response.status_code == 200, response.text
            assert len(http_llm._stub_executor.calls) == 1
            assert len(sync_errors) == 1
            assert isinstance(sync_errors[0], ValueError)
            assert "guided_decoding_backend" in str(sync_errors[0])
            assert len(task_errors) == 1
            assert isinstance(task_errors[0], ValueError)
            assert "guided_decoding_backend" in str(task_errors[0])
            assert direct_llm._stub_executor.calls == []


@pytest.mark.parametrize(
    "tool_parser, expect_tag, expect_warning",
    [
        pytest.param("qwen3", True, False, id="qwen3-structural-tag"),
        pytest.param("qwen3_coder", False, True, id="qwen3-coder-unsupported-warning"),
    ],
)
def test_openai_chat_preserves_strict_tool_handling_without_guided_decoding_backend(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    tool_parser: str,
    expect_tag: bool,
    expect_warning: bool,
) -> None:
    log_mock = Mock()
    monkeypatch.setattr(logger, "log", log_mock)
    client, llm = _make_http_generate_async_client(tmp_path, monkeypatch, tool_parser=tool_parser)
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "strict": True,
                    "parameters": {"type": "object"},
                },
            }
        ],
    }

    with llm:
        response = client.post("/v1/chat/completions", json=payload)

        assert response.status_code == 200, response.text
        assert len(llm._stub_executor.calls) == 1
        if expect_tag:
            assert llm._stub_executor.calls[0].guided_decoding is not None
            assert llm._stub_executor.calls[0].guided_decoding.structural_tag is not None
        else:
            assert llm._stub_executor.calls[0].guided_decoding is None
    warnings = [
        " ".join(str(part) for part in call.args[1:])
        for call in log_mock.call_args_list
        if call.args[0] == logger.WARNING
    ]
    assert any("does not support structural tags" in msg for msg in warnings) is expect_warning
