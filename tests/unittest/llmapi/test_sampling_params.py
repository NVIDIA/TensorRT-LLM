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

import pytest
import torch
from transformers import LlamaConfig

from tensorrt_llm.llmapi.llm import BaseLLM, _read_config_eos_token_id
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.thinking_budget import (
    ThinkingBudgetLogitsProcessor,
    add_thinking_budget_logits_processor,
)
from tensorrt_llm.sampling_params import (
    MAX_TOP_LOGPROBS,
    SAMPLING_PROVENANCE_JSON_SCHEMA,
    SAMPLING_PROVENANCE_SCHEMA_VERSION,
    SamplingParams,
    check_logprobs_limit,
)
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


_PROVENANCE_FIELDS = [
    "beam_search_diversity_rate",
    "early_stopping",
    "frequency_penalty",
    "length_penalty",
    "logprobs_mode",
    "min_p",
    "no_repeat_ngram_size",
    "presence_penalty",
    "prompt_ignore_length",
    "repetition_penalty",
    "seed",
    "temperature",
    "top_k",
    "top_p",
    "top_p_decay",
    "top_p_min",
    "top_p_reset_ids",
]


def _prepare_with_checkpoint_defaults(
    sampling_params: SamplingParams, checkpoint_values: dict
) -> SamplingParams:
    llm = _TestLLM(generation_config="auto")
    llm._tokenizer = _WordTokenizer()
    llm._hf_model_config = None
    llm._config_eos_token_id = None
    llm._generation_config = None
    llm._generation_config_explicit_values = checkpoint_values
    return llm._prepare_sampling_params(sampling_params)


def _origins(snapshot: dict) -> dict:
    return {name: entry["origin"] for name, entry in snapshot["fields"].items()}


def _values(snapshot: dict) -> dict:
    return {name: entry["value"] for name, entry in snapshot["fields"].items()}


def _assert_matches_schema(snapshot: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(snapshot, SAMPLING_PROVENANCE_JSON_SCHEMA)
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_sampling_provenance_schema_contract():
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(SAMPLING_PROVENANCE_JSON_SCHEMA)

    snapshot = SamplingParams().sampling_provenance()

    assert SAMPLING_PROVENANCE_SCHEMA_VERSION == 1
    assert list(snapshot) == ["schema_version", "decoding", "fields"]
    assert snapshot["schema_version"] == SAMPLING_PROVENANCE_SCHEMA_VERSION
    assert list(snapshot["decoding"]) == ["mode", "n", "best_of"]
    assert list(snapshot["fields"]) == _PROVENANCE_FIELDS
    assert SAMPLING_PROVENANCE_JSON_SCHEMA["properties"]["fields"]["required"] == (
        _PROVENANCE_FIELDS
    )
    _assert_matches_schema(snapshot)


def test_sampling_provenance_direct_llm_path():
    params = SamplingParams(temperature=0.2, seed=7, end_id=1)

    prepared = _prepare_with_checkpoint_defaults(
        params,
        {"temperature": 0.7, "top_p": 0.9, "top_k": None, "early_stopping": "never"},
    )
    snapshot = prepared.sampling_provenance()

    assert prepared is params
    origins = _origins(snapshot)
    values = _values(snapshot)
    assert (values["temperature"], origins["temperature"]) == (0.2, "request")
    assert (values["seed"], origins["seed"]) == (7, "request")
    assert (values["top_p"], origins["top_p"]) == (0.9, "checkpoint")
    assert (values["top_k"], origins["top_k"]) == (None, "unset")
    assert (values["early_stopping"], origins["early_stopping"]) == (None, "unset")
    assert (values["logprobs_mode"], origins["logprobs_mode"]) == ("raw", "default")
    assert {name for name, origin in origins.items() if origin not in ("unset", "default")} == {
        "temperature",
        "seed",
        "top_p",
    }
    assert snapshot["decoding"] == {"mode": "sampling", "n": 1, "best_of": 1}
    _assert_matches_schema(snapshot)


def test_sampling_provenance_generation_config_trtllm_mode_reports_no_checkpoint():
    llm = _TestLLM(generation_config="trtllm")
    llm._generation_config_explicit_values = {"top_p": 0.9}
    params = SamplingParams(end_id=1)
    llm._apply_generation_config_sampling_defaults(params)

    assert "checkpoint" not in _origins(params.sampling_provenance())


@pytest.mark.parametrize(
    "params, checkpoint_values, expected",
    [
        (SamplingParams(end_id=1), {}, {"mode": "greedy", "n": 1, "best_of": 1}),
        (
            SamplingParams(end_id=1),
            {"temperature": 0.7},
            {"mode": "sampling", "n": 1, "best_of": 1},
        ),
        (
            SamplingParams(end_id=1, temperature=0.0),
            {"temperature": 0.7},
            {"mode": "greedy", "n": 1, "best_of": 1},
        ),
        (
            SamplingParams(end_id=1, temperature=0.8, n=2, best_of=3),
            {},
            {"mode": "sampling", "n": 2, "best_of": 3},
        ),
        (
            SamplingParams(end_id=1, use_beam_search=True, n=2, best_of=4),
            {"temperature": 0.7},
            {"mode": "beam", "n": 2, "best_of": 4},
        ),
    ],
)
def test_sampling_provenance_reports_resolved_decoding_mode(params, checkpoint_values, expected):
    prepared = _prepare_with_checkpoint_defaults(params, checkpoint_values)

    assert prepared.sampling_provenance()["decoding"] == expected


def test_sampling_provenance_is_read_only():
    params = _prepare_with_checkpoint_defaults(SamplingParams(end_id=1), {"top_p": 0.9})
    before = copy.deepcopy(params)

    first = params.sampling_provenance()
    second = params.sampling_provenance()

    assert first == second
    assert params == before
    assert params._checkpoint_default_values == {"top_p": 0.9}
    first["fields"]["top_p"]["value"] = 0.1
    assert params.top_p == 0.9


def test_sampling_provenance_survives_reuse_copy_and_pickle():
    params = _prepare_with_checkpoint_defaults(SamplingParams(end_id=1), {"top_p": 0.9})
    params = _prepare_with_checkpoint_defaults(params, {"top_p": 0.5})
    assert (params.top_p, _origins(params.sampling_provenance())["top_p"]) == (0.9, "checkpoint")

    for restored in (copy.copy(params), copy.deepcopy(params), pickle.loads(pickle.dumps(params))):
        assert restored.sampling_provenance() == params.sampling_provenance()

    other = copy.copy(params)
    other._apply_generation_config_defaults({"temperature": 0.6})
    assert _origins(other.sampling_provenance())["temperature"] == "checkpoint"
    assert _origins(params.sampling_provenance())["temperature"] == "unset"


def test_sampling_provenance_caller_override_after_defaults_is_request():
    params = _prepare_with_checkpoint_defaults(SamplingParams(end_id=1), {"top_p": 0.9})
    params.top_p = 0.5

    snapshot = params.sampling_provenance()

    assert (snapshot["fields"]["top_p"]["value"], _origins(snapshot)["top_p"]) == (0.5, "request")


_SERVE_REQUEST_FACTORIES = [
    pytest.param(
        lambda **fields: CompletionRequest(model="test", prompt="hi", **fields),
        id="completion",
    ),
    pytest.param(
        lambda **fields: ChatCompletionRequest(
            model="test", messages=[{"role": "user", "content": "hi"}], **fields
        ),
        id="chat",
    ),
    pytest.param(
        lambda **fields: ResponsesRequest(model="test", input="hi", **fields),
        id="responses",
    ),
]


@pytest.mark.parametrize("make_request", _SERVE_REQUEST_FACTORIES)
def test_sampling_provenance_serving_path_omitted_fields(make_request):
    params = make_request().to_sampling_params()

    snapshot = _prepare_with_checkpoint_defaults(params, {"top_p": 0.9}).sampling_provenance()

    assert snapshot["fields"]["temperature"] == {"value": 1.0, "origin": "default"}
    assert snapshot["fields"]["top_p"] == {"value": 0.9, "origin": "checkpoint"}
    assert "request" not in _origins(snapshot).values()
    _assert_matches_schema(snapshot)


@pytest.mark.parametrize("make_request", _SERVE_REQUEST_FACTORIES)
def test_sampling_provenance_serving_path_explicit_value_equal_to_default(make_request):
    params = make_request(temperature=1.0).to_sampling_params()

    snapshot = _prepare_with_checkpoint_defaults(params, {"temperature": 0.7}).sampling_provenance()

    assert snapshot["fields"]["temperature"] == {"value": 1.0, "origin": "request"}
    _assert_matches_schema(snapshot)


@pytest.mark.parametrize("make_request", _SERVE_REQUEST_FACTORIES)
@pytest.mark.parametrize(
    "checkpoint_values, expected",
    [
        ({"temperature": 0.7}, {"value": 0.7, "origin": "checkpoint"}),
        ({}, {"value": 1.0, "origin": "default"}),
    ],
)
def test_sampling_provenance_serving_path_explicit_null_is_not_a_request(
    make_request, checkpoint_values, expected
):
    params = make_request(temperature=None).to_sampling_params()

    snapshot = _prepare_with_checkpoint_defaults(params, checkpoint_values).sampling_provenance()

    assert snapshot["fields"]["temperature"] == expected
