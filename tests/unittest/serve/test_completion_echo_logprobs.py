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
"""`echo` with `logprobs` on /v1/completions reports the prompt's logprobs.

As in the OpenAI completions API, the logprobs of an echoed prompt start with
one entry per prompt token (None for the first, which has no context) and go
on with the generated tokens. lm-eval's loglikelihood requests read the
continuation's logprobs from these prompt entries.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_common.serve.app_factory import AggConfig, ServeTestEnv
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedStep

from tensorrt_llm.llmapi.engine_client.result import Logprob
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams
from tensorrt_llm.serve.postprocess_handlers import (
    CompletionPostprocArgs,
    completion_response_post_processor,
    completion_stream_post_processor,
    create_completion_logprobs,
    create_echo_prompt_logprobs,
)

pytestmark = pytest.mark.cpu_only

_TEXT = {
    1: "<s>",
    2: "</s>",
    10: "The",
    11: " sky",
    12: " is",
    13: " cloud",
    20: " blue",
    21: " green",
    # Byte tokens: both decode to U+FFFD.
    30: "\ufffd",
    31: "\ufffd",
}

# "<s>The sky is", as the model sees it.
PROMPT_TOKEN_IDS = [1, 10, 11, 12]
# What the engine returns for prompt_logprobs=1: entry t scores prompt token t + 1, and the
# last entry scores the first generated token.
PROMPT_LOGPROBS = [
    {10: Logprob(logprob=-2.0, rank=1)},
    {13: Logprob(logprob=-1.0, rank=1), 11: Logprob(logprob=-3.0, rank=2)},
    {12: Logprob(logprob=-0.5, rank=1)},
    {20: Logprob(logprob=-0.25, rank=1)},
]
GENERATED_LOGPROBS = [{20: Logprob(logprob=-0.25, rank=1)}]


class _Tokenizer:
    def decode(self, token_ids, **kwargs):
        ids = token_ids if isinstance(token_ids, list) else [token_ids]
        return "".join(_TEXT[t] for t in ids)


def _args(stream=False, n=1):
    request = CompletionRequest(
        model="m", prompt="The sky is", echo=True, logprobs=1, max_tokens=2, stream=stream, n=n
    )
    args = CompletionPostprocArgs.from_request(request)
    args.prompt = request.prompt
    args.prompt_token_ids = PROMPT_TOKEN_IDS
    args.num_prompt_tokens = len(PROMPT_TOKEN_IDS)
    args.tokenizer = _Tokenizer()
    return args


def _rsp(output):
    return SimpleNamespace(
        outputs=[output], context_logits=None, cached_tokens=0, id=1, _done=False
    )


def _stream_logprobs(args, **output_fields):
    output = SimpleNamespace(
        index=0,
        finish_reason=None,
        stop_reason=None,
        prompt_logprobs=PROMPT_LOGPROBS,
        **output_fields,
    )
    (event,) = completion_stream_post_processor(_rsp(output), args)
    return json.loads(event[len("data: ") :])["choices"][0]["logprobs"]


@pytest.mark.parametrize(
    "echo, logprobs, prompt_logprobs", [(True, 1, 1), (True, None, None), (False, 1, None)]
)
def test_echo_with_logprobs_requests_prompt_logprobs(echo, logprobs, prompt_logprobs):
    request = CompletionRequest(model="m", prompt="The sky is", echo=echo, logprobs=logprobs)
    assert request.to_sampling_params(backend="pytorch").prompt_logprobs == prompt_logprobs


@pytest.mark.parametrize(
    "request_type, expected_prompt_logprobs",
    [
        ("context_only", None),
        ("generation_only", None),
        ("context_and_generation", 1),
        # The engine accepts the request type in any case.
        ("CONTEXT_ONLY", None),
        ("Generation_Only", None),
    ],
)
def test_echo_with_logprobs_skips_prompt_logprobs_on_disaggregated_workers(
    request_type, expected_prompt_logprobs
):
    # A generation-only worker runs no prefill, and the handoff to it drops a context-only
    # worker's logprobs, so neither computes them (nor gives up its KV cache reuse for them).
    request = CompletionRequest(
        model="m",
        prompt="The sky is",
        echo=True,
        logprobs=1,
        disaggregated_params=DisaggregatedParams(request_type=request_type),
    )
    with patch.object(logger, "warning_once") as warning_once:
        params = request.to_sampling_params(backend="pytorch")
    assert params.prompt_logprobs == expected_prompt_logprobs
    assert warning_once.call_count == (1 if expected_prompt_logprobs is None else 0)


def test_echo_with_logprobs_skips_prompt_logprobs_on_an_external_engine():
    # The external-engine (trtllm.engine.v1) client rejects a request for prompt logprobs the
    # engine's capabilities do not declare, so echo asks an external engine for none.
    request = CompletionRequest(model="m", prompt="The sky is", echo=True, logprobs=1)
    with patch.object(logger, "warning_once") as warning_once:
        params = request.to_sampling_params(backend="pytorch", external_engine=True)
    assert params.logprobs == 1
    assert params.prompt_logprobs is None
    assert warning_once.call_count == 1


def test_echo_with_logprobs_is_rejected_on_an_encoder_decoder_model():
    # An encoder-decoder model (BART, T5) feeds the prompt to its encoder, which scores no prompt
    # tokens; a response without their logprobs would give a scoring client a log-likelihood of 0.
    request = CompletionRequest(model="m", prompt="The sky is", echo=True, logprobs=1)
    with pytest.raises(ValueError, match="encoder-decoder"):
        request.to_sampling_params(backend="pytorch", encoder_decoder=True)


@pytest.mark.parametrize(
    "fields, external_engine",
    [
        ({"echo": True}, False),
        ({"logprobs": 1}, False),
        # These skip prompt logprobs before the encoder-decoder check.
        (
            {
                "echo": True,
                "logprobs": 1,
                "disaggregated_params": DisaggregatedParams(request_type="generation_only"),
            },
            False,
        ),
        ({"echo": True, "logprobs": 1}, True),
    ],
)
def test_encoder_decoder_models_serve_requests_without_prompt_logprobs(fields, external_engine):
    request = CompletionRequest(model="m", prompt="The sky is", **fields)
    params = request.to_sampling_params(
        backend="pytorch", external_engine=external_engine, encoder_decoder=True
    )
    assert params.prompt_logprobs is None


@pytest.mark.parametrize("higher_first", [True, False])
def test_tokens_that_decode_to_the_same_text_keep_the_highest_logprob(higher_first: bool) -> None:
    # Byte tokens decode to U+FFFD, and SentencePiece tokens can differ only by a dropped
    # leading space. An echoed prompt token comes last among its position's candidates, so a
    # lower-ranked token sharing the top token's text must not replace its value: lm-eval
    # would then count the prompt token as greedy.
    candidates = [(30, Logprob(logprob=-0.5, rank=1)), (11, Logprob(logprob=-1.0, rank=2))]
    actual = (31, Logprob(logprob=-3.0, rank=7))
    entry = dict(candidates + [actual] if higher_first else [actual] + candidates)
    result = create_completion_logprobs([31], _Tokenizer(), [entry])
    assert result.token_logprobs == [-3.0]
    assert result.top_logprobs == [{"\ufffd": -0.5, " sky": -1.0}]


def test_echoed_requests_note_the_internal_context_logits_once():
    # Every echoed completion with logprobs asks for prompt logprobs (lm-eval sends tens of
    # thousands), so the note that context logits are computed for them is logged once.
    params = CompletionRequest(
        model="m", prompt="The sky is", echo=True, logprobs=1
    ).to_sampling_params(backend="pytorch")
    with patch.object(logger, "_appeared_keys", set()), patch.object(logger, "log") as log:
        for _ in range(3):
            params._get_output_config()
    notes = [
        call
        for call in log.call_args_list
        if "internally enabling context logits" in " ".join(map(str, call.args[1:]))
    ]
    assert len(notes) == 1


@pytest.mark.parametrize(
    "backend, gather_generation_logits, expected_prompt_logprobs",
    [
        ("pytorch", False, 1),
        ("trt", True, None),
        (None, True, None),
    ],
)
def test_echo_with_logprobs_requests_prompt_logprobs_only_on_pytorch_backend(
    backend, gather_generation_logits, expected_prompt_logprobs
):
    request = CompletionRequest(model="m", prompt="The sky is", echo=True, logprobs=1)
    params = request.to_sampling_params(
        backend=backend, gather_generation_logits=gather_generation_logits
    )
    assert params.logprobs == 1
    assert params.prompt_logprobs == expected_prompt_logprobs


def test_response_reports_prompt_then_generated_logprobs():
    output = SimpleNamespace(
        index=0,
        text=" blue",
        token_ids=[20],
        logprobs=GENERATED_LOGPROBS,
        prompt_logprobs=PROMPT_LOGPROBS,
        length=1,
        disaggregated_params=None,
        stop_reason=None,
        finish_reason="length",
    )
    choice = completion_response_post_processor(_rsp(output), _args()).choices[0]

    assert choice.text == "The sky is blue"
    assert choice.logprobs.tokens == ["<s>", "The", " sky", " is", " blue"]
    assert choice.logprobs.token_logprobs == [None, -2.0, -3.0, -0.5, -0.25]
    assert choice.logprobs.top_logprobs[:3] == [None, {"The": -2.0}, {" cloud": -1.0, " sky": -3.0}]
    assert choice.logprobs.text_offset == [0, 3, 6, 10, 13]
    # lm-eval sends context + continuation with max_tokens=1 and sums the continuation's entries.
    context_length = 3
    assert sum(choice.logprobs.token_logprobs[context_length:-1]) == -0.5


def test_stream_reports_prompt_logprobs_in_the_first_chunk_only():
    args = _args(stream=True)
    first = _stream_logprobs(
        args,
        text_diff=" blue",
        token_ids_diff=[20],
        logprobs_diff=GENERATED_LOGPROBS,
        _last_text_len=0,
        length=1,
    )
    second = _stream_logprobs(
        args,
        text_diff=" green",
        token_ids_diff=[21],
        logprobs_diff=[{21: Logprob(logprob=-1.5, rank=1)}],
        _last_text_len=5,
        length=2,
    )

    assert first["tokens"] == ["<s>", "The", " sky", " is", " blue"]
    assert first["token_logprobs"] == [None, -2.0, -3.0, -0.5, -0.25]
    assert first["text_offset"] == [0, 3, 6, 10, 13]
    assert second["tokens"] == [" green"]
    assert second["text_offset"] == [18]


def test_stream_offsets_match_the_response_after_a_skipped_special_token():
    # The streamed text leaves out a special token (skip_special_tokens), but the logprobs
    # report its token string, so the next chunk's offsets must count it as the response does.
    end_of_text = {2: Logprob(logprob=-0.75, rank=1)}
    args = _args(stream=True)
    first = _stream_logprobs(
        args,
        text_diff="",
        token_ids_diff=[2],
        logprobs_diff=[end_of_text],
        _last_text_len=0,
        length=1,
    )
    second = _stream_logprobs(
        args,
        text_diff=" blue",
        token_ids_diff=[20],
        logprobs_diff=GENERATED_LOGPROBS,
        _last_text_len=0,
        length=2,
    )
    output = SimpleNamespace(
        index=0,
        text=" blue",
        token_ids=[2, 20],
        logprobs=[end_of_text] + GENERATED_LOGPROBS,
        prompt_logprobs=PROMPT_LOGPROBS,
        length=2,
        disaggregated_params=None,
        stop_reason=None,
        finish_reason="length",
    )
    response = completion_response_post_processor(_rsp(output), _args()).choices[0].logprobs

    assert first["tokens"] + second["tokens"] == response.tokens
    assert first["text_offset"] + second["text_offset"] == response.text_offset
    # " blue" starts after every earlier token string: "<s>The sky is</s>".
    assert second["text_offset"] == [17]


def test_echo_without_prompt_logprobs_starts_generated_offsets_after_the_prompt():
    # When the echoed prompt reports no logprobs (the TensorRT backend, a disaggregated
    # worker), the text still starts with the prompt, and the generated offsets after it.
    output = SimpleNamespace(
        index=0,
        text=" blue green",
        token_ids=[20, 21],
        logprobs=[-0.25, -1.5],
        prompt_logprobs=None,
        length=2,
        disaggregated_params=None,
        stop_reason=None,
        finish_reason="length",
    )
    args = _args()
    args.prompt_token_ids = None
    choice = completion_response_post_processor(_rsp(output), args).choices[0]
    assert choice.text == "The sky is blue green"
    assert choice.logprobs.tokens == [" blue", " green"]
    assert choice.logprobs.text_offset == [10, 15]

    args = _args(stream=True)
    args.prompt_token_ids = None
    first = _stream_logprobs(
        args,
        text_diff=" blue",
        token_ids_diff=[20],
        logprobs_diff=[-0.25],
        _last_text_len=0,
        length=1,
    )
    second = _stream_logprobs(
        args,
        text_diff=" green",
        token_ids_diff=[21],
        logprobs_diff=[-1.5],
        _last_text_len=5,
        length=2,
    )
    assert first["tokens"] + second["tokens"] == [" blue", " green"]
    assert first["text_offset"] + second["text_offset"] == [10, 15]


def _stream_output(index, **fields):
    # One choice's output as a streaming call sees it: what changed since the previous call.
    return SimpleNamespace(
        **{
            "index": index,
            "finish_reason": None,
            "stop_reason": None,
            "text_diff": "",
            "token_ids_diff": [],
            "logprobs_diff": [],
            "prompt_logprobs": [],
            "_last_text_len": 0,
            "length": 0,
            **fields,
        }
    )


def _stream_choices(args, outputs):
    rsp = SimpleNamespace(outputs=outputs, context_logits=None, cached_tokens=0, id=1, _done=False)
    events = completion_stream_post_processor(rsp, args)
    return [json.loads(event[len("data: ") :])["choices"][0] for event in events]


def test_stream_with_n_starts_every_choice_with_the_prompt_logprobs():
    # With n > 1 each choice is its own sequence, and its output gets the prompt logprobs
    # with its own first response. The first call here follows choice 0's first response,
    # so choice 1's output has none until the second call.
    args = _args(stream=True, n=2)
    first = _stream_choices(
        args,
        [
            _stream_output(
                0,
                text_diff=" blue",
                token_ids_diff=[20],
                logprobs_diff=GENERATED_LOGPROBS,
                prompt_logprobs=PROMPT_LOGPROBS,
                length=1,
            ),
            _stream_output(1),
        ],
    )
    second = _stream_choices(
        args,
        [
            _stream_output(0, prompt_logprobs=PROMPT_LOGPROBS, _last_text_len=5, length=1),
            _stream_output(
                1,
                text_diff=" green",
                token_ids_diff=[21],
                logprobs_diff=[{21: Logprob(logprob=-1.5, rank=1)}],
                prompt_logprobs=PROMPT_LOGPROBS,
                length=1,
            ),
        ],
    )

    assert [choice["index"] for choice in first + second] == [0, 1, 0, 1]
    # Each choice's first chunk has the echoed prompt and the prompt's logprobs.
    assert [choice["text"] for choice in first] == ["The sky is blue", "The sky is"]
    assert first[0]["logprobs"]["tokens"] == ["<s>", "The", " sky", " is", " blue"]
    assert first[1]["logprobs"]["tokens"] == ["<s>", "The", " sky", " is"]
    assert first[1]["logprobs"]["token_logprobs"] == [None, -2.0, -3.0, -0.5]
    assert first[1]["logprobs"]["text_offset"] == [0, 3, 6, 10]
    # Later chunks carry only generated tokens; the prompt's entries are not repeated.
    assert second[0]["logprobs"]["tokens"] == []
    assert second[1]["logprobs"]["tokens"] == [" green"]
    assert second[1]["logprobs"]["text_offset"] == [13]


def test_response_with_n_reports_the_prompt_logprobs_for_every_choice():
    # A choice whose output has no prompt logprobs of its own reports the shared prompt's.
    outputs = [
        SimpleNamespace(
            index=index,
            text=text,
            token_ids=[token_id],
            logprobs=[{token_id: Logprob(logprob=logprob, rank=1)}],
            prompt_logprobs=PROMPT_LOGPROBS if index == 0 else [],
            length=1,
            disaggregated_params=None,
            stop_reason=None,
            finish_reason="length",
        )
        for index, (text, token_id, logprob) in enumerate(
            [(" blue", 20, -0.25), (" green", 21, -1.5)]
        )
    ]
    rsp = SimpleNamespace(outputs=outputs, context_logits=None, cached_tokens=0, id=1, _done=False)
    choices = completion_response_post_processor(rsp, _args(n=2)).choices

    assert [choice.logprobs.tokens for choice in choices] == [
        ["<s>", "The", " sky", " is", " blue"],
        ["<s>", "The", " sky", " is", " green"],
    ]
    assert [choice.logprobs.token_logprobs for choice in choices] == [
        [None, -2.0, -3.0, -0.5, -0.25],
        [None, -2.0, -3.0, -0.5, -1.5],
    ]


def test_text_offset_starts_each_token_after_the_previous_one():
    logprobs = create_completion_logprobs([20, 21], _Tokenizer(), [-0.25, -1.5], initial_offset=4)
    assert logprobs.text_offset == [4, 9]


@pytest.mark.parametrize(
    "prompt_ids, prompt_logprobs, expected_tokens, expected_logprobs, expected_offsets",
    [
        ([1], [-0.25], ["<s>"], [None], [0]),
        (
            [1, 10, 11, 12],
            [-2.0, -3.0, -0.5, -0.25],
            ["<s>", "The", " sky", " is"],
            [None, -2.0, -3.0, -0.5],
            [0, 3, 6, 10],
        ),
    ],
)
def test_echo_prompt_logprobs_with_flat_floats_keeps_top_logprobs_empty(
    prompt_ids, prompt_logprobs, expected_tokens, expected_logprobs, expected_offsets
):
    result = create_echo_prompt_logprobs(prompt_ids, _Tokenizer(), prompt_logprobs)
    assert result.tokens == expected_tokens
    assert result.token_logprobs == expected_logprobs
    assert result.text_offset == expected_offsets
    assert result.top_logprobs == []


def test_echo_prompt_logprobs_single_token_with_dicts_reports_none_top_logprob():
    result = create_echo_prompt_logprobs([1], _Tokenizer(), [{20: Logprob(logprob=-0.25, rank=1)}])
    assert result.tokens == ["<s>"]
    assert result.token_logprobs == [None]
    assert result.text_offset == [0]
    assert result.top_logprobs == [None]


def test_echo_prompt_logprobs_single_token_with_empty_logprobs_handles_empty_list():
    result = create_echo_prompt_logprobs([1], _Tokenizer(), [])
    assert result.tokens == ["<s>"]
    assert result.token_logprobs == [None]
    assert result.text_offset == [0]
    assert result.top_logprobs == []


def test_echo_prompt_logprobs_rejects_empty_prompt_and_short_logprobs():
    with pytest.raises(ValueError, match="non-empty"):
        create_echo_prompt_logprobs([], _Tokenizer(), [])

    with pytest.raises(ValueError, match="shorter than scored prompt tokens"):
        create_echo_prompt_logprobs([1, 10, 11], _Tokenizer(), [-2.0])


# threadleak is off for this test: serve_env creates a TestClient portal thread
# and input-processor worker thread inside the test body and closes them in its
# fixture teardown, which runs after pytest-threadleak's call-phase check.
@pytest.mark.threadleak(enabled=False)
def test_the_completion_route_gives_postprocessing_the_prompt_ids(serve_env):
    # The prompt's ids reach postprocessing only through the handler; without them the echoed
    # logprobs would have no prompt entries.
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(
            steps=(
                ScriptedStep(
                    text="ok",
                    token_ids=(7,),
                    logprobs=({7: Logprob(logprob=-0.25, rank=1)},),
                    finish_reason="length",
                ),
            ),
            # "hello hi" is ids 6 and 5: entry t scores prompt token t + 1, the last one the
            # generated token.
            prompt_logprobs=(
                {5: Logprob(logprob=-1.0, rank=1)},
                {7: Logprob(logprob=-0.25, rank=1)},
            ),
        )
    )
    client = serve_env.client(server.app)

    response = client.post(
        "/v1/completions",
        json={
            "model": "fake-model",
            "prompt": "hello hi",
            "echo": True,
            "logprobs": 1,
            "max_tokens": 1,
        },
    )

    assert response.status_code == 200, response.text
    assert server.generator.generate_calls[0].sampling_params.prompt_logprobs == 1
    logprobs = response.json()["choices"][0]["logprobs"]
    assert logprobs["tokens"] == ["hello", "hi", "ok"]
    assert logprobs["token_logprobs"] == [None, -1.0, -0.25]
    assert logprobs["text_offset"] == [0, 5, 7]


@pytest.mark.threadleak(enabled=False)
def test_the_completion_route_rejects_echo_logprobs_on_an_encoder_decoder_model(
    serve_env: ServeTestEnv,
) -> None:
    # The route reads the model's config, and the request fails before it reaches the engine.
    server = serve_env.build_openai_server(AggConfig())
    server.model_config = SimpleNamespace(is_encoder_decoder=True)
    client = serve_env.client(server.app)

    response = client.post(
        "/v1/completions",
        json={
            "model": "fake-model",
            "prompt": "hello hi",
            "echo": True,
            "logprobs": 1,
            "max_tokens": 1,
        },
    )

    assert response.status_code == 400, response.text
    assert "encoder-decoder" in response.text
    generator = server.generator
    assert isinstance(generator, FakeLLM)
    assert generator.generate_calls == []


@pytest.mark.threadleak(enabled=False)
def test_the_completion_route_asks_an_external_engine_for_no_prompt_logprobs(
    serve_env, monkeypatch
):
    # External trtllm.engine.v1 engines (backed by GenerationExecutorGrpcProxy) reject a request
    # for prompt logprobs the engine's capabilities do not declare. The echoed prompt then reports
    # no logprobs, and the generated tokens' offsets start after its text.
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy

    server = serve_env.build_openai_server(AggConfig())
    fake_proxy = object.__new__(GenerationExecutorGrpcProxy)
    monkeypatch.setattr(fake_proxy, "shutdown", lambda: None, raising=False)
    monkeypatch.setattr(server.generator, "_executor", fake_proxy, raising=False)
    server.generator.script(
        ScriptedOutput(
            steps=(
                ScriptedStep(
                    text="ok",
                    token_ids=(7,),
                    logprobs=({7: Logprob(logprob=-0.25, rank=1)},),
                    finish_reason="length",
                ),
            ),
        )
    )
    client = serve_env.client(server.app)

    response = client.post(
        "/v1/completions",
        json={
            "model": "fake-model",
            "prompt": "hello hi",
            "echo": True,
            "logprobs": 1,
            "max_tokens": 1,
        },
    )

    assert response.status_code == 200, response.text
    assert server.generator.generate_calls[0].sampling_params.prompt_logprobs is None
    logprobs = response.json()["choices"][0]["logprobs"]
    assert logprobs["tokens"] == ["ok"]
    assert logprobs["token_logprobs"] == [-0.25]
    assert logprobs["text_offset"] == [8]
