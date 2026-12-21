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
"""Tests for the bad words a reasoning parser declares for its reasoning block."""

from types import SimpleNamespace

import pytest

from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
from tensorrt_llm.llmapi.reasoning.ergo import ErgoReasoningParser
from tensorrt_llm.llmapi.thinking_bad_words import (
    add_thinking_bad_words,
    applies_bad_words_on_device,
)
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


class _Mode:
    """The part of a speculative decoding mode the deployment check reads."""

    def __init__(self, one_engine: bool) -> None:
        self._one_engine = one_engine

    def use_one_engine(self) -> bool:
        return self._one_engine

    def is_sa(self) -> bool:
        return False

    def is_eagle3_one_model(self) -> bool:
        return False


def _spec(one_engine: bool = True, **fields) -> SimpleNamespace:
    return SimpleNamespace(spec_dec_mode=_Mode(one_engine), **fields)


ERGO_WORDS = list(ErgoReasoningParser.thinking_bad_words)


def test_only_declaring_parsers_have_words():
    assert ReasoningParserFactory.thinking_bad_words("ergo") == tuple(ERGO_WORDS)
    assert ReasoningParserFactory.thinking_bad_words("ERGO") == tuple(ERGO_WORDS)
    assert ReasoningParserFactory.thinking_bad_words("deepseek-r1") == ()
    assert ReasoningParserFactory.thinking_bad_words("no-such-parser") == ()


def test_ergo_words_are_anchored_on_the_reasoning_start():
    start, end = ErgoReasoningParser.reasoning_start, ErgoReasoningParser.reasoning_end
    # The opener itself, and the tokens that must not follow the opener the prompt ends with.
    assert ERGO_WORDS[0] == start
    assert start + end in ERGO_WORDS
    assert all(word.startswith(start) for word in ERGO_WORDS)
    assert len(set(ERGO_WORDS)) == len(ERGO_WORDS)


@pytest.mark.parametrize(
    "speculative_config, applies",
    [
        # TorchSampler deployments: no speculative decoding, or a two-model mode.
        (None, False),
        (_spec(one_engine=False), False),
        # A one-model mode: the reason `logit_edits_unsupported_reason` gives decides, and
        # test_one_model_sampling_rejection.py covers each of its reasons.
        (_spec(enable_penalty=False), False),
        (_spec(enable_penalty=True), True),
    ],
)
def test_applies_bad_words_on_device(speculative_config, applies):
    assert applies_bad_words_on_device(speculative_config) is applies


@pytest.mark.parametrize(
    "bad, expected",
    [
        (None, ERGO_WORDS),
        ("foo", ["foo"] + ERGO_WORDS),
        (["foo", "bar"], ["foo", "bar"] + ERGO_WORDS),
        # A word the request already carries is not repeated.
        (["<ctrl1>", "foo"], ["<ctrl1>", "foo"] + ERGO_WORDS[1:]),
    ],
)
def test_words_are_appended_to_the_request(bad, expected):
    on_device = _spec(enable_penalty=True)
    params = SamplingParams(bad=bad)
    add_thinking_bad_words(params, reasoning_parser="ergo", speculative_config=on_device)
    assert params.bad == expected
    # Applying it again changes nothing.
    add_thinking_bad_words(params, reasoning_parser="ergo", speculative_config=on_device)
    assert params.bad == expected


@pytest.mark.parametrize(
    "reasoning_parser, speculative_config",
    [
        (None, _spec(enable_penalty=True)),
        ("deepseek-r1", _spec(enable_penalty=True)),
        # The one-model speculative sampler would reject the request.
        ("ergo", _spec(enable_penalty=False)),
        # TorchSampler would copy the token history on every step.
        ("ergo", None),
        ("ergo", _spec(one_engine=False)),
    ],
)
def test_request_is_left_alone(reasoning_parser, speculative_config):
    for bad in (None, ["foo"]):
        params = SamplingParams(bad=bad)
        add_thinking_bad_words(
            params, reasoning_parser=reasoning_parser, speculative_config=speculative_config
        )
        assert params.bad == bad


class _ErgoPromptTokenizer:
    """Renders every conversation to one prompt that opens the reasoning block."""

    def __init__(self) -> None:
        self.tokenizer = self
        self.vocab_size = 1024
        self.name_or_path = None

    def apply_chat_template(self, *args, **kwargs) -> str:
        return "<rendered><ctrl1>"

    def encode(self, text, **kwargs):
        return [1, 2, 3]


def _bad_words_through_openai_chat(tmp_path, reasoning_parser, speculative_config):
    """The bad words the real `openai_chat` hands the engine for one chat request."""
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tensorrt_llm.serve.openai_protocol import (
        ChatCompletionResponse,
        ChatCompletionResponseChoice,
        ChatMessage,
        UsageInfo,
    )

    from .apps.openai_server_stub import make_stub_openai_server

    seen = []

    def generate_async(**kwargs):
        seen.append(kwargs["sampling_params"])
        return SimpleNamespace(request_id=7, prompt_token_ids=[1, 2, 3])

    server = make_stub_openai_server(
        tmp_path,
        "ergo",
        SimpleNamespace(model_type="ergo", vocab_size=1024),
        generate_async,
        tokenizer=_ErgoPromptTokenizer(),
    )
    # The stub's args are typed as either kind of generator args; only the LLM kind has these.
    setattr(server.generator.args, "reasoning_parser", reasoning_parser)
    setattr(server.generator.args, "speculative_config", speculative_config)
    server.await_disconnected = AsyncMock()
    server._create_chat_response = AsyncMock(
        return_value=ChatCompletionResponse(
            id="chatcmpl-bad-words-test",
            model="ergo",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="hello"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        )
    )
    app = FastAPI()
    app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
    request = {"model": "ergo", "messages": [{"role": "user", "content": "hello"}]}
    response = TestClient(app).post("/v1/chat/completions", json=request)
    assert response.status_code == 200, response.text
    (sampling_params,) = seen
    return sampling_params.bad


def test_openai_chat_adds_the_words_where_the_deployment_applies_them(tmp_path):
    bad = _bad_words_through_openai_chat(tmp_path, "ergo", _spec(enable_penalty=True))
    assert bad == ERGO_WORDS


@pytest.mark.parametrize(
    "reasoning_parser, speculative_config",
    [
        ("ergo", None),
        ("ergo", _spec(enable_penalty=False)),
        ("ergo", _spec(one_engine=False, enable_penalty=True)),
        (None, _spec(enable_penalty=True)),
    ],
    ids=["no speculative decoding", "no enable_penalty", "two models", "no reasoning parser"],
)
def test_openai_chat_leaves_the_request_alone_elsewhere(
    tmp_path, reasoning_parser, speculative_config
):
    assert not _bad_words_through_openai_chat(tmp_path, reasoning_parser, speculative_config)


def _bad_words_through_openai_responses(tmp_path, reasoning_parser, speculative_config):
    """The bad words the real `openai_responses` hands the engine for one request.

    Responses preprocessing is stubbed, because it resolves model and conversation state.
    The engine raises after it records the call.
    """
    import asyncio
    from unittest.mock import AsyncMock, patch

    from tensorrt_llm.serve.openai_protocol import ResponsesRequest

    from .apps.openai_server_stub import make_stub_openai_server

    seen = []

    def generate_async(**kwargs):
        seen.append(kwargs["sampling_params"])
        raise ValueError("captured at the engine boundary")

    server = make_stub_openai_server(
        tmp_path,
        "ergo",
        SimpleNamespace(model_type="ergo", vocab_size=1024),
        generate_async,
        tokenizer=_ErgoPromptTokenizer(),
    )
    setattr(server.generator.args, "reasoning_parser", reasoning_parser)
    setattr(server.generator.args, "speculative_config", speculative_config)
    request = ResponsesRequest(model="ergo", input="hello", max_output_tokens=4)
    with patch(
        "tensorrt_llm.serve.openai_server.responses_api_request_preprocess",
        new=AsyncMock(return_value=([1, 2, 3], SamplingParams(max_tokens=4))),
    ):
        response = asyncio.run(server.openai_responses(request, None))
    assert b"captured at the engine boundary" in response.body, response.body
    (sampling_params,) = seen
    return sampling_params.bad


def test_openai_responses_adds_the_words_where_the_deployment_applies_them(tmp_path):
    bad = _bad_words_through_openai_responses(tmp_path, "ergo", _spec(enable_penalty=True))
    assert bad == ERGO_WORDS


@pytest.mark.parametrize(
    "reasoning_parser, speculative_config",
    [("ergo", None), ("ergo", _spec(enable_penalty=False)), (None, _spec(enable_penalty=True))],
    ids=["no speculative decoding", "no enable_penalty", "no reasoning parser"],
)
def test_openai_responses_leaves_the_request_alone_elsewhere(
    tmp_path, reasoning_parser, speculative_config
):
    assert not _bad_words_through_openai_responses(tmp_path, reasoning_parser, speculative_config)
