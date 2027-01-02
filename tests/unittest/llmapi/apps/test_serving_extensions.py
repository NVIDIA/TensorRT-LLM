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
"""Contract tests for the per-model serving-extension registry."""

from types import MethodType, SimpleNamespace

import pytest

from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.llmapi.reasoning import (
    REASONING_PARSERS,
    IdentityReasoningParser,
    ReasoningParserFactory,
    register_reasoning_parser,
)
from tensorrt_llm.serve import serving_extensions
from tensorrt_llm.serve.serving_extensions import (
    SERVING_EXTENSIONS,
    ServingExtension,
    apply_model_chat_extensions,
    register_serving_extension,
    required_tool_choice_mode,
    resolve_structured_output_format,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "model_type,expected",
    [
        ("kimi_k3", "template"),
        ("kimi_k31", "prefer_grammar"),
        ("nemotron_h", "grammar"),
        ("nemotron4", "grammar"),
        ("nemotron4_text", "grammar"),
        ("mistral_large_4", "native"),
        ("mistral_5_flash", "native"),
        ("ergo", None),
        ("qwen3", None),
        ("qwen3_next", None),
        ("unknown", None),
        (None, None),
    ],
)
def test_required_tool_choice_mode(model_type, expected):
    assert required_tool_choice_mode(model_type) == expected


@pytest.fixture
def scratch_extension():
    """Register a recording extension under unique keys; unregister after."""
    model_key = "serving-extensions-test-model"
    parser_key = "serving-extensions-test-parser"

    class RecordingExtension(ServingExtension):
        applied_requests: list = []

        def apply_chat_extensions(self, request) -> None:
            self.applied_requests.append(request)

    class RecordingParser(IdentityReasoningParser):
        def structured_output_format(self, content, chat_template_kwargs):
            return {"content": content, "chat_template_kwargs": chat_template_kwargs}

    with (
        SERVING_EXTENSIONS.isolated({model_key: RecordingExtension()}),
        REASONING_PARSERS.isolated(),
    ):
        register_reasoning_parser(parser_key)(RecordingParser)
        yield SimpleNamespace(model_key=model_key, parser_key=parser_key, cls=RecordingExtension)


class TestChatExtensionDispatch:
    def test_registered_model_type_dispatches(self, scratch_extension) -> None:
        request = SimpleNamespace()
        apply_model_chat_extensions(request, scratch_extension.model_key)
        assert scratch_extension.cls.applied_requests == [request]

    @pytest.mark.parametrize("model_type", [None, "unregistered-model"])
    def test_unregistered_model_type_is_a_no_op(self, scratch_extension, model_type) -> None:
        apply_model_chat_extensions(SimpleNamespace(), model_type)
        assert scratch_extension.cls.applied_requests == []


class TestRequiredToolChoiceDispatch:
    def test_registered_extension_defaults_to_unsupported(self, scratch_extension) -> None:
        assert required_tool_choice_mode(scratch_extension.model_key) is None


class TestStructuredOutputDispatch:
    @pytest.mark.parametrize("parser", ["nemotron-v3", "nano-v3"])
    @pytest.mark.parametrize("thinking", [False, True, None])
    def test_nemotron_prefilled_reasoning_boundary(self, parser, thinking):
        import xgrammar

        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_text_config_to_guided_decoding_params,
            _response_format_to_guided_decoding_params,
        )

        kwargs = None if thinking is None else {"enable_thinking": thinking}
        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="regex", regex="answer"),
            structured_output_format=ReasoningParserFactory.structured_output_format(parser),
            chat_template_kwargs=kwargs,
        )
        assert params is not None
        if thinking is False:
            assert params.regex == "answer" and params.structural_tag is None
        else:
            assert params.structural_tag is not None
            tokenizer = xgrammar.TokenizerInfo(
                [bytes([i]) for i in range(256)] + [b"<EOS>"], stop_token_ids=[256]
            )
            grammar = xgrammar.GrammarCompiler(tokenizer).compile_structural_tag(
                params.structural_tag
            )
            matcher = xgrammar.GrammarMatcher(grammar)
            prefix = "" if thinking is True else "<think>"
            assert matcher.accept_string(f"{prefix}thought</think>answer") and matcher.accept_token(
                256
            )
            matcher.reset()
            assert not matcher.accept_string(f"{prefix}thought</think>other")
            if thinking is None:
                resp_params = _response_format_text_config_to_guided_decoding_params(
                    SimpleNamespace(type="json_schema", schema_={"type": "object"}),
                    structured_output_format=ReasoningParserFactory.structured_output_format(
                        parser
                    ),
                )
                assert resp_params is not None and resp_params.structural_tag is not None
                assert '"begin":"<think>"' in resp_params.structural_tag

    @pytest.mark.parametrize("thinking", [False, True, None])
    def test_ergo_constraint_starts_where_the_content_starts(self, thinking):
        """Ergo's prompt opens the reasoning block, or closes it when thinking is off."""
        import xgrammar

        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_to_guided_decoding_params,
        )

        kwargs = None if thinking is None else {"enable_thinking": thinking}
        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="regex", regex="answer"),
            structured_output_format=resolve_structured_output_format(
                use_harmony=False,
                extension=serving_extensions.get_serving_extension("ergo"),
                reasoning_parser="ergo",
            ),
            chat_template_kwargs=kwargs,
        )
        assert params is not None
        if thinking is False:
            # The prompt ends with `<ctrl1><ctrl2>`: the constraint holds from the first token.
            assert params.regex == "answer" and params.structural_tag is None
            return
        assert params.structural_tag is not None
        tokenizer = xgrammar.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b"<EOS>"], stop_token_ids=[256]
        )
        grammar = xgrammar.GrammarCompiler(tokenizer).compile_structural_tag(params.structural_tag)
        matcher = xgrammar.GrammarMatcher(grammar)
        # The prompt ends with `<ctrl1>`, so the output closes the block without opening it.
        assert matcher.accept_string("thought<ctrl2>answer") and matcher.accept_token(256)
        matcher.reset()
        assert not matcher.accept_string("thought<ctrl2>other")
        matcher.reset()
        assert not matcher.accept_string("answer") or not matcher.accept_token(256)

    def test_registered_parser_returns_bound_hook(self, scratch_extension) -> None:
        hook = ReasoningParserFactory.structured_output_format(scratch_extension.parser_key)
        content = {"type": "json_schema", "json_schema": {"type": "object"}}
        kwargs = {"flag": True}
        assert hook(content, kwargs) == {"content": content, "chat_template_kwargs": kwargs}

    def test_no_parser_means_raw_grammar(self) -> None:
        assert (
            resolve_structured_output_format(
                use_harmony=False, extension=ServingExtension(), reasoning_parser=None
            )
            is None
        )

    def test_unknown_parser_is_checked_only_when_building_a_tag(self) -> None:
        hook = ReasoningParserFactory.structured_output_format("unregistered-parser")
        with pytest.raises(ValueError, match="Invalid reasoning parser"):
            hook({}, None)

    def test_base_class_default_means_raw_grammar(self) -> None:
        assert ServingExtension().structured_output_format({}, None) is None

    def test_hook_none_result_falls_back_to_raw_grammar(self) -> None:
        """A registered hook returning None leaves the grammar unwrapped.

        End to end through _response_format_to_guided_decoding_params,
        matching the contract documented on BaseReasoningParser.
        """
        import json

        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_to_guided_decoding_params,
        )

        parser_key = "serving-extensions-none-parser"

        class RawGrammarParser(IdentityReasoningParser):
            wrap = False

            def structured_output_format(self, content, chat_template_kwargs):
                return {"type": "sequence", "elements": [content]} if self.wrap else None

        with REASONING_PARSERS.isolated():
            register_reasoning_parser(parser_key)(RawGrammarParser)
            params = _response_format_to_guided_decoding_params(
                ResponseFormat(type="json_object"),
                structured_output_format=ReasoningParserFactory.structured_output_format(
                    parser_key
                ),
                chat_template_kwargs=None,
            )
            assert params.structural_tag is None
            assert params.json_object is True

            # And a dict result is wrapped into the structural tag.
            RawGrammarParser.wrap = True
            params = _response_format_to_guided_decoding_params(
                ResponseFormat(type="json_object"),
                structured_output_format=ReasoningParserFactory.structured_output_format(
                    parser_key
                ),
                chat_template_kwargs=None,
            )
            assert json.loads(params.structural_tag)["format"]["type"] == "sequence"

    @pytest.mark.parametrize(
        "reasoning_parser,reasoning,rendered_prompt,expect_tag",
        [
            ("kimi_k31", {"effort": "none"}, None, False),
            ("kimi_k31", {"effort": "high"}, None, True),
            ("kimi_k31", None, "<|open|>response<|sep|>", False),
            ("kimi_k31", {"effort": "none"}, "<|open|>think<|sep|>", True),
            ("deepseek_v4", {"effort": "none"}, None, False),
            ("deepseek-r1", {"effort": "none"}, None, True),
        ],
    )
    def test_responses_preprocess_forwards_thinking_kwargs(
        self, monkeypatch, reasoning_parser, reasoning, rendered_prompt, expect_tag
    ) -> None:
        import asyncio
        from unittest.mock import AsyncMock

        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
        from tensorrt_llm.serve import responses_utils
        from tensorrt_llm.serve.openai_protocol import ResponsesRequest

        monkeypatch.setattr(
            responses_utils,
            "_render_input_tokens",
            AsyncMock(return_value=([1, 2, 3], rendered_prompt)),
        )
        request = ResponsesRequest(
            model="test-model",
            input="hi",
            reasoning=reasoning,
            text={"format": {"type": "json_object"}},
        )
        _, sp = asyncio.run(
            responses_utils.request_preprocess(
                request=request,
                prev_response=None,
                conversation_store=SimpleNamespace(),
                enable_store=False,
                use_harmony=False,
                reasoning_parser=reasoning_parser,
            )
        )
        guided = sp.guided_decoding
        assert guided is not None
        assert (guided.structural_tag is not None) is expect_tag
        assert bool(guided.json_object) is (not expect_tag)
        if not expect_tag:
            parser = ReasoningParserFactory.create_reasoning_parser(
                reasoning_parser,
                chat_template_kwargs=responses_utils.reasoning_chat_template_kwargs(request),
            )
            assert parser.parse("{}").content == "{}"


class TestBuiltinExtensions:
    """Built-in extensions resolve through the registry."""

    @pytest.fixture
    def clean_registry(self):
        with SERVING_EXTENSIONS.isolated(fresh=True):
            yield

    def test_kimi_k3_resolves_to_kimi_extension(self, clean_registry) -> None:
        extension = serving_extensions.get_serving_extension("kimi_k3")

        from tensorrt_llm.serve.extensions.kimi_k3 import KimiK3ServingExtension

        assert isinstance(extension, KimiK3ServingExtension)
        hook = ReasoningParserFactory.structured_output_format("kimi_k3")
        assert hook({}, None)["triggers"] == ["<|open|>response<|sep|>"]

    @pytest.mark.parametrize(
        "model_type,expected",
        [
            ("kimi_k3", "template"),
            ("nemotron_h", "grammar"),
            ("mistral_large_4", "native"),
            ("mistral_5_flash", "native"),
        ],
    )
    def test_required_tool_choice_loads_builtins(self, clean_registry, model_type, expected):
        assert required_tool_choice_mode(model_type) == expected

    @pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
    def test_deepseek_v41_resolves_to_its_extension(self, clean_registry, model_type) -> None:
        extension = serving_extensions.get_serving_extension(model_type)

        from tensorrt_llm.serve.extensions.deepseek_v41 import DeepseekV41ServingExtension

        assert isinstance(extension, DeepseekV41ServingExtension)

    def test_gpt_oss_resolves_to_gpt_oss_extension(self, clean_registry) -> None:
        extension = serving_extensions.get_serving_extension("gpt_oss")
        hook = resolve_structured_output_format(
            use_harmony=True, extension=extension, reasoning_parser="qwen3"
        )

        from tensorrt_llm.serve.extensions.gpt_oss import GptOssServingExtension

        assert isinstance(hook, MethodType)
        assert isinstance(hook.__self__, GptOssServingExtension)
        # gpt-oss is also registered by model_type, which owns its Harmony
        # prompt rendering and output mode.
        assert isinstance(extension, GptOssServingExtension)

    def test_kimi_param_policy_applies_via_generic_dispatch(self, monkeypatch) -> None:
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

        monkeypatch.setenv("TRTLLM_KIMI_PARAM_POLICY", "1")
        messages = [{"role": "user", "content": "hi"}]

        request = ChatCompletionRequest(model="m", messages=messages, top_p=1.0)
        apply_model_chat_extensions(request, "kimi_k3")
        assert request.top_p == 0.95

        with pytest.raises(ValueError, match="n is fixed at 1"):
            apply_model_chat_extensions(
                ChatCompletionRequest(model="m", messages=messages, n=2), "kimi_k3"
            )

        # Other model types are untouched by the Kimi policy.
        request = ChatCompletionRequest(model="m", messages=messages, top_p=1.0, n=2)
        apply_model_chat_extensions(request, "llama")
        assert (request.top_p, request.n) == (1.0, 2)

    def test_kimi_chat_kwargs_derived_via_generic_dispatch(self) -> None:
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "enabled", "effort": "high"},
            stream=True,
        )
        apply_model_chat_extensions(request, "kimi_k3")
        assert request.chat_template_kwargs == {"thinking": True, "thinking_effort": "high"}
        assert request.stream_options is not None
        assert request.stream_options.include_usage is True

    def test_mistral_large_4_declares_its_ids_and_template_handling(self, clean_registry) -> None:
        extension = serving_extensions.get_serving_extension("mistral_large_4")
        assert serving_extensions.get_serving_extension("mistral_5_flash") is extension
        assert extension.tool_call_id_type == "mistral"
        assert extension.ignores_server_chat_template is True
        default = serving_extensions.get_serving_extension("unknown")
        assert default.tool_call_id_type is None
        assert default.ignores_server_chat_template is False

    def test_mistral_large_4_forced_tool_call_decoding(self, clean_registry) -> None:
        from tensorrt_llm.sampling_params import GuidedDecodingParams
        from tensorrt_llm.serve.openai_protocol.chat import (
            ChatCompletionNamedToolChoiceParam,
            ChatCompletionRequest,
        )

        extension = serving_extensions.get_serving_extension("mistral_5_flash")
        tool = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
        calls = []

        class _FakeMistralTokenizer:
            def llguidance_tool_grammar(self, tools, choice, parallel_tool_calls):
                calls.append((choice, parallel_tool_calls))
                return "start: /[a-z]+/"

        tok = _FakeMistralTokenizer()
        msg = [{"role": "user", "content": "Weather?"}]
        req_req = ChatCompletionRequest(
            model="m", messages=msg, tools=[tool], tool_choice="required"
        )
        guided = extension.forced_tool_call_decoding(
            req_req, tok, tool_parser="mistral_large_4", guided_decoding_backend="llguidance"
        )
        assert isinstance(guided, GuidedDecodingParams) and guided.grammar == "start: /[a-z]+/"
        assert calls[-1] == ("required", True)

        req_named = ChatCompletionRequest(
            model="m",
            messages=msg,
            tools=[tool],
            tool_choice=ChatCompletionNamedToolChoiceParam(
                type="function", function={"name": "get_weather"}
            ),
        )
        assert isinstance(
            extension.forced_tool_call_decoding(
                req_named, tok, tool_parser="mistral_large_4", guided_decoding_backend="llguidance"
            ),
            GuidedDecodingParams,
        )
        assert calls[-1][1] is False

        for backend in ("xgrammar", None):
            with pytest.raises(ValueError, match="llguidance"):
                extension.forced_tool_call_decoding(
                    req_req, tok, tool_parser="mistral_large_4", guided_decoding_backend=backend
                )

        req_auto = ChatCompletionRequest(model="m", messages=msg, tools=[tool], tool_choice="auto")
        assert (
            extension.forced_tool_call_decoding(
                req_auto, tok, tool_parser="mistral_large_4", guided_decoding_backend="llguidance"
            )
            is None
        )
        assert (
            extension.forced_tool_call_decoding(
                req_req, tok, tool_parser="qwen3", guided_decoding_backend="llguidance"
            )
            is None
        )

    @pytest.mark.parametrize("chat_template_kwargs", [None, {"reasoning_effort": "high"}])
    def test_mistral_large_4_constrains_from_the_first_token(
        self, clean_registry, chat_template_kwargs
    ) -> None:
        """``--reasoning_parser mistral_large_4`` applies raw grammar.

        Its structured outputs take the raw grammar: the parser has no generic reasoning
        delimiters.
        """
        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_to_guided_decoding_params,
        )

        for response_format, field in (
            (ResponseFormat(type="json_object"), "json_object"),
            (
                ResponseFormat(type="json_schema", json_schema={"schema": {"type": "object"}}),
                "json",
            ),
        ):
            params = _response_format_to_guided_decoding_params(
                response_format,
                structured_output_format=ReasoningParserFactory.structured_output_format(
                    "mistral_large_4"
                ),
                chat_template_kwargs=chat_template_kwargs,
            )
            assert params.structural_tag is None
            assert getattr(params, field) in (True, {"type": "object"})

    def test_gpt_oss_structured_output_triggers_on_final_channel(self) -> None:
        import json

        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_to_guided_decoding_params,
        )

        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="json_schema", json_schema={"schema": {"type": "object"}}),
            structured_output_format=serving_extensions.get_serving_extension(
                "gpt_oss"
            ).structured_output_format,
            chat_template_kwargs=None,
        )
        # Key-wise: the structural-tag model adds defaulted fields on dump.
        fmt = json.loads(params.structural_tag)["format"]
        final = "<|start|>assistant<|channel|>final<|message|>"
        assert fmt["type"] == "triggered_tags"
        assert fmt["triggers"] == [final]
        assert len(fmt["tags"]) == 1
        tag = fmt["tags"][0]
        assert tag["begin"] == final
        assert tag["end"] == ""
        assert tag["content"]["type"] == "json_schema"
        assert tag["content"]["json_schema"] == {"type": "object"}
        assert fmt["stop_after_first"] is True

    @pytest.mark.parametrize(
        ("chat_template_kwargs", "expect_tag"),
        [(None, True), ({"thinking": True}, True), ({"thinking": False}, False)],
    )
    def test_kimi_structured_output_follows_thinking_mode(
        self, chat_template_kwargs, expect_tag
    ) -> None:
        import json

        from tensorrt_llm.serve.openai_protocol import (
            ResponseFormat,
            _response_format_to_guided_decoding_params,
        )

        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="json_object"),
            structured_output_format=ReasoningParserFactory.structured_output_format("kimi_k3"),
            chat_template_kwargs=chat_template_kwargs,
        )
        if not expect_tag:
            assert params.structural_tag is None
            assert params.json_object is True
            return
        fmt = json.loads(params.structural_tag)["format"]
        assert fmt["type"] == "triggered_tags"
        assert fmt["triggers"] == ["<|open|>response<|sep|>"]
        assert fmt["tags"][0]["end"] == "<|close|>response<|sep|>"
        assert fmt["stop_after_first"] is True


class TestOpenAIChatIntegration:
    """``openai_chat`` runs the model-type hook, and before rendering.

    The dispatch tests above call ``apply_model_chat_extensions`` directly, so
    they would still pass if ``openai_chat`` dropped the call or moved it past
    ``async_apply_chat_template``. This drives the real handler on a server
    built with ``object.__new__`` (the pattern in
    ``test_openai_chat_disagg_multimodal.py``), with the renderer and engine
    stubbed.
    """

    MODEL_KEY = "serving-extensions-chat-model"
    MARKER = {"serving_extension_ran": True}

    @pytest.fixture
    def ordering_extension(self):
        """Extension that logs its turn and stamps ``chat_template_kwargs``."""
        events: list = []
        marker = self.MARKER

        class OrderingExtension(ServingExtension):
            def apply_chat_extensions(self, request) -> None:
                events.append("extension")
                request.chat_template_kwargs = {
                    **(request.chat_template_kwargs or {}),
                    **marker,
                }

        with SERVING_EXTENSIONS.isolated({self.MODEL_KEY: OrderingExtension()}):
            yield events

    @pytest.fixture
    def chat_client(self, monkeypatch, ordering_extension):
        """``openai_chat`` on a bare app; returns (client, events, rendered)."""
        from unittest.mock import AsyncMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from tensorrt_llm.serve.openai_protocol import (
            ChatCompletionResponse,
            ChatCompletionResponseChoice,
            ChatMessage,
            UsageInfo,
        )
        from tensorrt_llm.serve.openai_server import OpenAIServer
        from tensorrt_llm.serve.render import chat as render_chat_module

        events = ordering_extension
        rendered: dict = {}

        class _StubModelConfig:
            # Class attribute: resolve_top_level_model_type reads the type.
            model_type = TestOpenAIChatIntegration.MODEL_KEY
            vocab_size = 1024

        async def fake_apply_chat_template(**kwargs) -> str:
            events.append("render")
            rendered.update(kwargs)
            return "rendered prompt"

        monkeypatch.setattr(
            render_chat_module, "async_apply_chat_template", fake_apply_chat_template
        )

        def generate_async(*, inputs, **kwargs):
            rendered["generation"] = kwargs
            return SimpleNamespace(request_id=1, prompt_token_ids=[1, 2, 3], finished=True)

        server = object.__new__(OpenAIServer)
        server.model = "test-model"
        server.allow_request_chat_template = False
        server.model_config = _StubModelConfig()
        server.processor = None
        server.tokenizer = SimpleNamespace(
            tokenizer=SimpleNamespace(vocab_size=_StubModelConfig.vocab_size)
        )
        server.chat_template = None
        server.tool_parser = None
        server.tool_call_id_type = "random"
        server.multimodal_server_config = None
        server._input_proc_executor = None
        server.generator = SimpleNamespace(
            args=SimpleNamespace(
                gather_generation_logits=False,
                reasoning_parser=None,
                backend="pytorch",
                guided_decoding_backend=None,
                num_postprocess_workers=0,
            ),
            generate_async=generate_async,
        )
        server.await_disconnected = AsyncMock()
        server._create_chat_response = AsyncMock(
            return_value=ChatCompletionResponse(
                id="chatcmpl-serving-extensions-test",
                model="test-model",
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content="ok"),
                        finish_reason="stop",
                    )
                ],
                usage=UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4),
            )
        )

        rendered["create_chat_response"] = server._create_chat_response

        from tensorrt_llm.serve.api.anthropic.api_router import anthropic_messages
        from tensorrt_llm.serve.api.anthropic.serving import AnthropicMessagesServing
        from tensorrt_llm.serve.exception_handling.register import (
            OPENAI,
            default_error_renderers,
            install_exception_handlers,
        )
        from tensorrt_llm.serve.openai_server import _AggregatedChatBackend

        app = FastAPI()
        app.state.server = server
        install_exception_handlers(app, renderers=default_error_renderers(), default_dialect=OPENAI)
        app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
        app.state.anthropic_serving_messages = AnthropicMessagesServing(
            _AggregatedChatBackend(server)
        )
        app.add_api_route("/v1/messages", anthropic_messages, methods=["POST"])
        return TestClient(app), events, rendered

    def test_extension_runs_before_prompt_rendering(self, chat_client) -> None:
        client, events, rendered = chat_client

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"client_flag": 1},
                "max_tokens": 4,
            },
        )

        assert response.status_code == 200, response.text
        # Removed call -> ["render"]; moved after rendering -> ["render", "extension"].
        assert events == ["extension", "render"]
        # The renderer saw the request the extension mutated, with the
        # client's own kwargs preserved.
        assert rendered["chat_template_kwargs"] == {"client_flag": 1, **self.MARKER}

    def test_required_tool_choice_is_rejected_unless_the_extension_allows_it(
        self, chat_client
    ) -> None:
        client, _events, _rendered = chat_client

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_WEATHER_TOOL],
                "tool_choice": "required",
                "max_tokens": 4,
            },
        )

        assert response.status_code == 400, response.text
        assert "tool_choice='required' is not supported" in response.text

    @pytest.mark.parametrize(
        "tool_parser, backend, tool_choice, strict_val, expect_tag",
        [
            ("kimi_k3", "xgrammar", "auto", None, True),
            ("kimi_k3", "xgrammar", "none", None, False),
            ("kimi_k3", "llguidance", "auto", None, False),
            ("kimi_k3", None, "auto", None, False),
            ("qwen3", "xgrammar", "none", True, False),
        ],
        ids=[
            "kimi-xgrammar-auto",
            "kimi-xgrammar-none",
            "kimi-llguidance-auto",
            "kimi-none-backend-auto",
            "qwen3-strict-none",
        ],
    )
    def test_strict_tool_default_route_wiring(
        self,
        chat_client,
        monkeypatch: pytest.MonkeyPatch,
        tool_parser: str,
        backend: str | None,
        tool_choice: str,
        strict_val: bool | None,
        expect_tag: bool,
    ) -> None:
        """Route-level guard: tool_choice='none' and non-xgrammar backends skip strict tags."""
        client, _events, rendered = chat_client
        server = client.app.state.server
        server.tool_parser = tool_parser
        server.generator.args.guided_decoding_backend = backend
        monkeypatch.setenv("TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR", "1")

        tool = {
            "type": "function",
            "function": dict(_WEATHER_TOOL["function"]),
        }
        if strict_val is not None:
            tool["function"]["strict"] = strict_val

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [tool],
                "tool_choice": tool_choice,
                "max_tokens": 4,
            },
        )
        assert response.status_code == 200, response.text
        guided = rendered["generation"]["sampling_params"].guided_decoding
        if expect_tag:
            assert guided is not None and guided.structural_tag is not None
        else:
            assert guided is None

    def test_extension_hooks_drive_tools_and_the_usage_offset(self, chat_client) -> None:
        client, _events, rendered = chat_client
        asked = []

        @register_serving_extension(model_types=(self.MODEL_KEY,))
        class HookExtension(ServingExtension):
            def allows_required_tool_choice(self) -> bool:
                return True

            def serialize_tool(self, tool) -> dict:
                return {"custom": tool.function.name}

            def prompt_tokens_excluded_from_usage(self, **facts) -> int:
                asked.append(facts)
                return 5

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_WEATHER_TOOL],
                "tool_choice": "required",
                "max_tokens": 4,
            },
        )

        assert response.status_code == 200, response.text
        assert rendered["tools"] == [{"custom": "get_weather"}]
        # _create_chat_response(promise, postproc_params, raw_request, ...)
        postproc_params = rendered["create_chat_response"].call_args.args[1]
        assert postproc_params.postproc_args.num_prompt_tokens_offset == 5
        # The hook is asked how the prompt is rendered, not handed the request.
        assert asked == [
            {"add_generation_prompt": True, "pre_tokenized": False, "request_chat_template": None}
        ]

    def test_a_server_chat_template_leaves_the_usage_unadjusted(self, chat_client) -> None:
        # A server-level template may end differently from the model's own prompt.
        client, _events, rendered = chat_client
        client.app.state.server.chat_template = "{{ messages }}"

        @register_serving_extension(model_types=(self.MODEL_KEY,))
        class HookExtension(ServingExtension):
            def prompt_tokens_excluded_from_usage(self, **facts) -> int:
                return 5

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        )

        assert response.status_code == 200, response.text
        postproc_params = rendered["create_chat_response"].call_args.args[1]
        assert postproc_params.postproc_args.num_prompt_tokens_offset == 0

    @pytest.fixture
    def required_chat_client(self, chat_client, monkeypatch):
        from tensorrt_llm.serve.render import chat as render_chat_module

        client, events, rendered = chat_client
        server = client.app.state.server
        type(server.model_config).model_type = "nemotron_h"
        server.tool_parser = "qwen3_coder"
        server.generator.args.reasoning_parser = "nemotron-v3"
        server.generator.args.guided_decoding_backend = "xgrammar"
        server.generator.args.cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT")

        async def render_prompt(**kwargs):
            thinking = rendered.get("thinking", True)
            return "<|im_start|>assistant\n<think>" + ("\n" if thinking else "</think>")

        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render_prompt)
        return client, server, rendered

    @staticmethod
    def required_body():
        return {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Say hello."}],
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "tool_choice": "required",
            "max_tokens": 64,
        }

    def test_required_template_mode_uses_kimi_extension(self, chat_client, monkeypatch):
        from tensorrt_llm.serve import chat_utils

        # Keep text-only routing independent of multimodal model initialization.
        monkeypatch.setattr(
            chat_utils.MULTIMODAL_PLACEHOLDER_REGISTRY, "get_content_format", lambda _: None
        )
        client, _, rendered = chat_client
        server = client.app.state.server
        type(server.model_config).model_type = "kimi_k3"
        server.tool_parser = "kimi_k3"
        server.generator.args.reasoning_parser = "kimi_k3"
        server.generator.args.guided_decoding_backend = None

        response = client.post("/v1/chat/completions", json=self.required_body())

        assert response.status_code == 200, response.text
        assert rendered["chat_template_kwargs"]["tool_choice"] == "required"
        assert rendered["generation"]["sampling_params"].guided_decoding is None
        postproc = server._create_chat_response.call_args.args[1].postproc_args
        assert postproc.tool_parser_grammar_constrained is False

    def test_required_grammar_admission_uses_extension_hook(self, required_chat_client):
        client, server, rendered = required_chat_client
        model_type = "required-grammar-test-model"
        type(server.model_config).model_type = model_type

        class RequiredGrammarExtension(ServingExtension):
            def required_tool_choice_mode(self):
                return "grammar"

        with SERVING_EXTENSIONS.isolated({model_type: RequiredGrammarExtension()}):
            response = client.post("/v1/chat/completions", json=self.required_body())

        assert response.status_code == 200, response.text
        assert rendered["generation"]["sampling_params"].guided_decoding is not None

    def test_prefer_grammar_uses_the_grammar_when_the_server_can_build_it(
        self, chat_client, monkeypatch
    ):
        from tensorrt_llm.serve.render import chat as render_chat_module

        client, _, rendered = chat_client
        server = client.app.state.server
        model_type = "prefer-grammar-test-model"
        type(server.model_config).model_type = model_type
        server.tool_parser = "qwen3_coder"
        server.generator.args.reasoning_parser = "nemotron-v3"

        async def render_prompt(**kwargs):
            return "<|im_start|>assistant\n<think>\n"

        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render_prompt)

        class PreferGrammarExtension(ServingExtension):
            def required_tool_choice_mode(self):
                return "prefer_grammar"

        enforced = {}
        with SERVING_EXTENSIONS.isolated({model_type: PreferGrammarExtension()}):
            for backend in ("xgrammar", None):
                server.generator.args.guided_decoding_backend = backend
                response = client.post("/v1/chat/completions", json=self.required_body())
                assert response.status_code == 200, response.text
                postproc = server._create_chat_response.call_args.args[1].postproc_args
                enforced[backend] = (
                    rendered["generation"]["sampling_params"].guided_decoding is not None,
                    postproc.tool_parser_grammar_constrained,
                )

            server.generator.args.guided_decoding_backend = "xgrammar"

            async def custom_tail(**kwargs):
                return "user: hello\nassistant:"

            monkeypatch.setattr(render_chat_module, "async_apply_chat_template", custom_tail)
            body = self.required_body()
            response = client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            assert rendered["generation"]["sampling_params"].guided_decoding is None
            body["tools"][0]["function"]["strict"] = True
            response = client.post("/v1/chat/completions", json=body)
            assert response.status_code == 400, response.text

        # With xgrammar a grammar enforces the call. Without it, where the "grammar" mode refuses
        # the request (400), the chat template asks for the call.
        assert enforced == {"xgrammar": (True, True), None: (False, False)}

    @pytest.mark.parametrize("thinking", [False, True])
    @pytest.mark.parametrize("workers", [0, 4])
    def test_required_attaches_mandatory_grammar(self, required_chat_client, thinking, workers):
        import xgrammar

        client, server, rendered = required_chat_client
        rendered["thinking"] = thinking
        server.generator.args.num_postprocess_workers = workers
        body = self.required_body()
        body["chat_template_kwargs"] = {"enable_thinking": not thinking}
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        params = rendered["generation"]["sampling_params"].guided_decoding
        assert params is not None
        compiler = xgrammar.GrammarCompiler(
            xgrammar.TokenizerInfo(
                [bytes([i]) for i in range(256)] + [b"<EOS>"], stop_token_ids=[256]
            )
        )
        compiled = compiler.compile_structural_tag(params.structural_tag)
        matcher = xgrammar.GrammarMatcher(compiled)
        if thinking:
            assert matcher.accept_string("Considering.</think>")
        assert not matcher.accept_token(256)
        assert matcher.accept_string("<tool_call>\n<function=ping>\n</function>\n</tool_call>")
        assert matcher.accept_token(256)
        postproc = server._create_chat_response.call_args.args[1].postproc_args
        assert postproc.chat_template_kwargs["enable_thinking"] is thinking
        assert postproc.tool_parser_grammar_constrained is True

    @pytest.mark.parametrize(
        ("thinking", "token_ids"),
        [(False, {"prompt_token_ids": [1]}), (True, {"prompt_token_ids_b64": "AQAAAA=="})],
    )
    def test_strict_required_tool_grammar_matches_across_handoff(
        self, required_chat_client, thinking, token_ids
    ):
        client, server, rendered = required_chat_client
        rendered["thinking"] = thinking
        body = self.required_body()
        body["tools"][0]["function"]["strict"] = True
        # The context renderer determines the mode even when the request kwargs disagree.
        body["chat_template_kwargs"] = {"enable_thinking": not thinking}
        response = client.post(
            "/v1/chat/completions",
            json={**body, "disaggregated_params": {"request_type": "context_only"}},
        )
        assert response.status_code == 200, response.text
        context_grammar = rendered["generation"]["sampling_params"].guided_decoding.structural_tag
        context_args = server._create_chat_response.call_args.args[1].postproc_args
        assert context_args.tool_parser_grammar_constrained
        resolved = context_args.chat_template_kwargs["thinking"]
        assert resolved is thinking

        response = client.post(
            "/v1/chat/completions",
            json={
                **body,
                **token_ids,
                "disaggregated_params": {
                    "request_type": "generation_only",
                    "resolved_thinking": resolved,
                },
            },
        )
        assert response.status_code == 200, response.text
        assert (
            rendered["generation"]["sampling_params"].guided_decoding.structural_tag
            == context_grammar
        )
        assert server._create_chat_response.call_args.args[
            1
        ].postproc_args.tool_parser_grammar_constrained

    @pytest.mark.parametrize("required_chat_client", ["nemotron_h"], indirect=True)
    def test_nemotron_structured_output_rebuilds_from_resolved_thinking(self, required_chat_client):
        client, server, rendered = required_chat_client
        base = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "response_format": {"type": "json_object"},
            "max_tokens": 64,
        }

        # Prompt ends in <think></think> with no kwargs: aggregated and disagg stay raw JSON.
        rendered["thinking"] = False
        response = client.post("/v1/chat/completions", json=base)
        assert response.status_code == 200, response.text
        guided = rendered["generation"]["sampling_params"].guided_decoding
        assert guided.json_object is True and guided.structural_tag is None

        response = client.post(
            "/v1/chat/completions",
            json={**base, "disaggregated_params": {"request_type": "context_only"}},
        )
        assert response.status_code == 200, response.text
        resolved = server._create_chat_response.call_args.args[
            1
        ].postproc_args.chat_template_kwargs["thinking"]
        assert resolved is False
        response = client.post(
            "/v1/chat/completions",
            json={
                **base,
                "prompt_token_ids": [1],
                "disaggregated_params": {
                    "request_type": "generation_only",
                    "resolved_thinking": resolved,
                },
            },
        )
        assert response.status_code == 200, response.text
        guided = rendered["generation"]["sampling_params"].guided_decoding
        assert guided.json_object is True and guided.structural_tag is None

        # Conflicting enable_thinking=False when prompt opens <think>: rebuilds prefilled wrapper.
        rendered["thinking"] = True
        response = client.post(
            "/v1/chat/completions",
            json={**base, "chat_template_kwargs": {"enable_thinking": False}},
        )
        assert response.status_code == 200, response.text
        guided = rendered["generation"]["sampling_params"].guided_decoding
        assert guided.structural_tag is not None and '"begin":""' in guided.structural_tag

    @pytest.mark.parametrize(
        "change",
        [
            {"tools": []},
            {"prompt_token_ids": [1, 2]},
            {"prompt_token_ids_b64": "AQAAAA=="},
            {"add_generation_prompt": False},
            {"prompt_token_ids": [1], "disaggregated_params": {"request_type": "generation_only"}},
            {
                "prompt_token_ids": [1],
                "disaggregated_params": {"request_type": "context_only", "resolved_thinking": True},
            },
            {"response_format": {"type": "json_object"}},
        ],
    )
    def test_required_rejects_conflicting_requests(self, required_chat_client, change):
        client, server, rendered = required_chat_client
        response = client.post("/v1/chat/completions", json={**self.required_body(), **change})
        assert response.status_code == 400, response.text
        assert "generation" not in rendered

    @pytest.mark.parametrize(
        "model_type,parser,backend",
        [
            ("qwen3", "qwen3_coder", "xgrammar"),
            ("qwen3_moe", "qwen3_coder", "xgrammar"),
            ("qwen3_next", "qwen3_coder", "xgrammar"),
            ("nemotron_h", "qwen3", "xgrammar"),
            ("nemotron_h", None, "xgrammar"),
            ("nemotron_h", "qwen3_coder", None),
            ("nemotron_h", "qwen3_coder", "llguidance"),
        ],
    )
    def test_required_rejects_unsupported_configuration(
        self, required_chat_client, model_type, parser, backend
    ):
        client, server, rendered = required_chat_client
        type(server.model_config).model_type = model_type
        server.tool_parser = parser
        server.generator.args.guided_decoding_backend = backend
        response = client.post("/v1/chat/completions", json=self.required_body())
        assert response.status_code == 400, response.text
        assert "generation" not in rendered

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": "object", "properties": {}, "additionalProperties": True},
            {"type": "object", "properties": {}, "additionalProperties": {}},
            {"type": "object", "required": "x"},
        ],
    )
    def test_required_schema_errors_are_client_errors(self, required_chat_client, schema):
        client, server, rendered = required_chat_client
        body = self.required_body()
        body["tools"][0]["function"]["parameters"] = schema
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 400
        assert "generation" not in rendered
        assert "EBNF" not in response.text
        assert "json_schema_converter" not in response.text

    @pytest.mark.parametrize(
        "reasoning_parser", ["NEMOTRON-V3", "nano-v3", "NANO-V3", "k-exaone", "K-EXAONE"]
    )
    def test_required_uses_parser_capabilities(
        self, required_chat_client, monkeypatch, reasoning_parser
    ):
        from tensorrt_llm.serve.parsers.tool import TOOL_PARSERS
        from tensorrt_llm.serve.parsers.tool.qwen3_coder_parser import Qwen3CoderToolParser
        from tensorrt_llm.serve.render import chat as render_chat_module

        client, server, rendered = required_chat_client
        server.tool_parser = "CUSTOM_XML"
        server.generator.args.reasoning_parser = reasoning_parser

        async def render_prompt(**kwargs):
            return "<assistant></think>\n"

        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render_prompt)
        with TOOL_PARSERS.isolated({"custom_xml": Qwen3CoderToolParser}):
            response = client.post("/v1/chat/completions", json=self.required_body())
        assert response.status_code == 200, response.text
        assert rendered["generation"]["sampling_params"].guided_decoding is not None
        args = server._create_chat_response.call_args.args[1].postproc_args
        assert args.chat_template_kwargs["enable_thinking"] is False

    @pytest.mark.parametrize("reasoning_parser", [None, "deepseek-r1"])
    def test_required_reports_missing_reasoning_capability(
        self, required_chat_client, monkeypatch, reasoning_parser
    ):
        from unittest.mock import AsyncMock

        from tensorrt_llm.serve.render import chat as render_chat_module

        client, server, rendered = required_chat_client
        server.generator.args.reasoning_parser = reasoning_parser
        render_prompt = AsyncMock()
        monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render_prompt)

        response = client.post("/v1/chat/completions", json=self.required_body())

        assert response.status_code == 400, response.text
        assert "need a reasoning parser that resolves its mode" in response.text
        assert "--reasoning_parser nemotron-v3" in response.text
        render_prompt.assert_not_called()
        assert "generation" not in rendered

    def test_required_rejects_unresolved_prompt(self, required_chat_client, monkeypatch):
        from unittest.mock import AsyncMock

        from tensorrt_llm.serve.render import chat as render_chat_module

        client, server, rendered = required_chat_client
        monkeypatch.setattr(
            render_chat_module, "async_apply_chat_template", AsyncMock(return_value="assistant:")
        )
        response = client.post("/v1/chat/completions", json=self.required_body())
        assert response.status_code == 400, response.text
        assert (
            "Cannot resolve required-tool reasoning state from the rendered prompt" in response.text
        )
        assert "--reasoning_parser" not in response.text
        assert "generation" not in rendered

    @pytest.mark.parametrize("reasoning_parser", ["nemotron-v3", "nano-v3", "k-exaone"])
    @pytest.mark.parametrize("thinking", [False, True])
    @pytest.mark.parametrize("tool_choice", [None, "auto"])
    def test_non_required_chat_resolves_mode_from_prompt(
        self, chat_client, monkeypatch, reasoning_parser, thinking, tool_choice
    ):
        from unittest.mock import AsyncMock

        from tensorrt_llm.serve.render import chat as render_chat_module

        client, _, rendered = chat_client
        server = client.app.state.server
        server.generator.args.reasoning_parser = reasoning_parser
        prompt = "<|im_start|>assistant\n<think>" + ("\n" if thinking else "</think>")
        monkeypatch.setattr(
            render_chat_module, "async_apply_chat_template", AsyncMock(return_value=prompt)
        )
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Say hello."}],
            "chat_template_kwargs": {"thinking": not thinking, "enable_thinking": not thinking},
        }
        if tool_choice is not None:
            body.update(tools=self.required_body()["tools"], tool_choice=tool_choice)
            server.tool_parser = "qwen3_coder"

        response = client.post("/v1/chat/completions", json=body)

        assert response.status_code == 200, response.text
        assert rendered["generation"]["sampling_params"].guided_decoding is None
        postproc = server._create_chat_response.call_args.args[1].postproc_args
        assert postproc.chat_template_kwargs["thinking"] is thinking
        assert postproc.chat_template_kwargs["enable_thinking"] is thinking
        assert postproc.tool_parser_grammar_constrained is False

    def test_auto_does_not_attach_required_grammar(self, required_chat_client):
        client, server, rendered = required_chat_client
        response = client.post(
            "/v1/chat/completions", json={**self.required_body(), "tool_choice": "auto"}
        )
        assert response.status_code == 200, response.text
        assert rendered["generation"]["sampling_params"].guided_decoding is None
        postproc = server._create_chat_response.call_args.args[1].postproc_args
        assert postproc.tool_parser_grammar_constrained is False

    @pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/messages"])
    @pytest.mark.parametrize("name", ["basename", "path", "relative", "arbitrary"])
    def test_local_checkpoint_client_names_remain_accepted(
        self, chat_client, tmp_path, endpoint, name
    ):
        client, events, _ = chat_client
        checkpoint = tmp_path / "Qwen3" / "Qwen3-0.6B"
        checkpoint.mkdir(parents=True)
        server = client.app.state.server
        server.model = checkpoint.name
        server.generator.args.model = str(checkpoint)
        names = {
            "basename": checkpoint.name,
            "path": str(checkpoint),
            "relative": "Qwen3/Qwen3-0.6B",
            "arbitrary": "legacy-client-model-name",
        }
        response = client.post(
            endpoint,
            json={
                "model": names[name],
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        )
        assert response.status_code == 200, response.text
        assert events == ["extension", "render"]

    @pytest.mark.parametrize("name", ["org/model", "model", "unknown"])
    def test_hf_launch_keeps_permissive_request_model_names(self, chat_client, name):
        client, _, _ = chat_client
        server = client.app.state.server
        server.model = "org/model"
        server.generator.args.model = "org/model"
        response = client.post(
            "/v1/chat/completions",
            json={"model": name, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200, response.text

    def test_prompt_and_output_budget_is_left_to_the_worker(self, chat_client):
        """Forward combined budgets above the context limit for worker clamping."""
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock

        client, _, _ = chat_client
        server = client.app.state.server
        server.generator.args.max_seq_len = 64
        server.generator.preprocess = Mock(return_value=SimpleNamespace(prompt_token_ids=[1] * 60))
        # The fixture's server is assembled by hand; it routes no conversations.
        server._tokenization_owners = None
        with ThreadPoolExecutor(max_workers=1) as executor:
            server._input_proc_executor = executor
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                },
            )
        server.generator.preprocess.assert_called_once()
        assert response.status_code == 200, response.text

    @pytest.mark.parametrize(
        "choice", ["required", {"type": "function", "function": {"name": "get_weather"}}]
    )
    def test_native_forced_tools_require_llguidance(self, chat_client, choice):
        client, _, _ = chat_client
        server = client.app.state.server
        server.model_config = type(
            "NativeConfig", (), {"model_type": "mistral_large_4", "vocab_size": 1024}
        )()
        server.tool_parser = "mistral_large_4"
        server.generator.args.guided_decoding_backend = "xgrammar"
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": choice,
            },
        )
        assert response.status_code == 400, response.text
        assert "guided_decoding_backend='llguidance'" in response.json()["message"]

    @pytest.mark.parametrize(
        "reasoning_parser,prompt,expect_tag,request_thinking",
        [
            ("kimi_k31", "<|open|>think<|sep|>", True, False),
            ("kimi_k31", "<|open|>response<|sep|>", False, True),
            ("glm47", "<think>", True, False),
            ("glm47", "<think></think>", False, True),
            ("deepseek-r1", "<think>", True, False),
        ],
    )
    def test_response_format_uses_prompt_resolved_thinking(
        self,
        chat_client,
        monkeypatch,
        reasoning_parser,
        prompt,
        expect_tag,
        request_thinking,
    ) -> None:
        from unittest.mock import AsyncMock

        from tensorrt_llm.serve.render import chat as render_chat_module

        client, _, rendered = chat_client
        client.app.state.server.generator.args.reasoning_parser = reasoning_parser
        monkeypatch.setattr(
            render_chat_module, "async_apply_chat_template", AsyncMock(return_value=prompt)
        )
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {
                    "thinking": request_thinking,
                    "enable_thinking": request_thinking,
                },
                "response_format": {"type": "json_object"},
            },
        )
        assert response.status_code == 200, response.text
        guided = rendered["generation"]["sampling_params"].guided_decoding
        assert guided is not None
        assert (guided.structural_tag is not None) is expect_tag
        assert bool(guided.json_object) is (not expect_tag)


def _chat_request(**overrides):
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

    fields = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    fields.update(overrides)
    return ChatCompletionRequest(**fields)


_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
_READ_PARAMETERS = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
}


class TestExtensionHooks:
    """Per-model hooks: defaults match the generic path, built-ins override."""

    def test_unregistered_model_type_gets_the_all_defaults_extension(self) -> None:
        for model_type in ("not-a-registered-model", "", None):
            extension = serving_extensions.get_serving_extension(model_type)
            assert type(extension) is ServingExtension

    def test_registered_model_type_gets_its_extension(self, scratch_extension) -> None:
        extension = serving_extensions.get_serving_extension(scratch_extension.model_key)
        assert isinstance(extension, scratch_extension.cls)

    def test_default_hooks_match_the_generic_path(self) -> None:
        extension = serving_extensions.get_serving_extension(None)
        request = _chat_request(tools=[_WEATHER_TOOL])

        assert extension.render_prompt(request) is None
        assert extension.output_mode() is serving_extensions.OutputMode.TEXT
        assert extension.allows_required_tool_choice() is False
        assert extension.serialize_tool(request.tools[0]) == {
            "type": "function",
            "function": {**_WEATHER_TOOL["function"], "description": None},
        }
        assert extension.dynamic_tools(request.messages) == []
        assert (
            extension.prompt_tokens_excluded_from_usage(
                add_generation_prompt=True, pre_tokenized=False, request_chat_template=None
            )
            == 0
        )

    @pytest.mark.parametrize("model_type", [None, "deepseek_v41", "kimi_k3", "nemotron_h"])
    @pytest.mark.parametrize(
        "function",
        [
            pytest.param(
                {"name": "read", "description": "Read a file.", "parameters": _READ_PARAMETERS},
                id="no_strict",
            ),
            pytest.param(
                {"name": "read", "parameters": _READ_PARAMETERS, "strict": True}, id="strict"
            ),
            pytest.param(
                {"name": "read", "parameters": _READ_PARAMETERS, "strict": False},
                id="strict_false",
            ),
            pytest.param(
                {
                    "name": "find",
                    "parameters": {
                        "type": "object",
                        "properties": {"limit": {"type": ["integer", "null"], "default": None}},
                    },
                },
                id="null_inside_parameters",
            ),
        ],
    )
    def test_a_tool_is_dumped_with_only_the_fields_the_client_set(
        self, model_type, function
    ) -> None:
        """Unset ``strict`` never leaks as ``null``; generic Jinja keeps ``description`` key."""
        tool = {"type": "function", "function": function}
        extension = serving_extensions.get_serving_extension(model_type)
        expected_fn = dict(function)
        if model_type in (None, "nemotron_h") and "description" not in expected_fn:
            expected_fn["description"] = None

        assert extension.serialize_tool(_chat_request(tools=[tool]).tools[0]) == {
            "type": "function",
            "function": expected_fn,
        }

    @pytest.mark.parametrize(
        "model_type, expected_extra",
        [
            pytest.param(None, {"description": None}, id="generic"),
            pytest.param("deepseek_v41", {}, id="deepseek_v41"),
            pytest.param("kimi_k3", {}, id="kimi_k3"),
        ],
    )
    def test_a_null_optional_field_is_left_out_like_an_unset_one(
        self, model_type, expected_extra
    ) -> None:
        sent = {
            "type": "function",
            "function": {
                "name": "read",
                "description": None,
                "parameters": _READ_PARAMETERS,
                "strict": None,
            },
        }
        extension = serving_extensions.get_serving_extension(model_type)

        assert extension.serialize_tool(_chat_request(tools=[sent]).tools[0]) == {
            "type": "function",
            "function": {"name": "read", "parameters": _READ_PARAMETERS, **expected_extra},
        }

    @pytest.mark.parametrize(
        "model_type, dumped_defaults",
        [
            # Chat templates read ``parameters`` / ``description`` by name and fail on Undefined.
            pytest.param(None, {"description": None, "parameters": None}, id="generic"),
            pytest.param("nemotron_h", {"description": None, "parameters": None}, id="nemotron_h"),
            # These checkpoints' own renderers print each tool as JSON, as the client declared it.
            pytest.param("deepseek_v41", {}, id="deepseek_v41"),
            pytest.param("kimi_k3", {}, id="kimi_k3"),
        ],
    )
    @pytest.mark.parametrize("sent", [{}, {"parameters": None}], ids=["unset", "null"])
    def test_a_tool_without_parameters_is_dumped_for_its_renderer(
        self, model_type, dumped_defaults, sent
    ) -> None:
        tool = {"type": "function", "function": {"name": "noop", **sent}}
        extension = serving_extensions.get_serving_extension(model_type)

        assert extension.serialize_tool(_chat_request(tools=[tool]).tools[0]) == {
            "type": "function",
            "function": {"name": "noop", **dumped_defaults},
        }

    def test_load_builtin_extensions_keeps_its_private_alias(self) -> None:
        assert (
            serving_extensions._load_builtin_extensions
            is serving_extensions.load_builtin_extensions
        )

    @pytest.fixture
    def kimi(self):
        return serving_extensions.get_serving_extension("kimi_k3")

    def test_kimi_k3_allows_required_tool_choice(self, kimi) -> None:
        assert kimi.allows_required_tool_choice() is True

    def test_kimi_k3_serializes_tools_without_null_defaults(self, kimi) -> None:
        request = _chat_request(tools=[_WEATHER_TOOL])
        tool = request.tools[0]

        assert kimi.serialize_tool(tool) == tool.model_dump(exclude_none=True)
        # The default dump carries pydantic-injected nulls that K3 must not render.
        assert kimi.serialize_tool(tool) != tool.model_dump()

    def test_kimi_k3_collects_message_level_tools(self, kimi) -> None:
        messages = [{"role": "system", "content": "", "tools": [_WEATHER_TOOL]}]
        assert kimi.dynamic_tools(messages) == [_WEATHER_TOOL]
        assert kimi.dynamic_tools([{"role": "user", "content": "hi"}]) == []

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            pytest.param({}, 3, id="native_template_with_generation_prompt"),
            pytest.param({"add_generation_prompt": False}, 0, id="no_generation_prompt"),
            pytest.param({"pre_tokenized": True}, 0, id="pre_tokenized"),
            pytest.param({"request_chat_template": "{{ messages }}"}, 0, id="request_template"),
        ],
    )
    def test_kimi_k3_excludes_the_generation_channel_opener(
        self, kimi, overrides, expected
    ) -> None:
        facts = {
            "add_generation_prompt": True,
            "pre_tokenized": False,
            "request_chat_template": None,
            **overrides,
        }
        assert kimi.prompt_tokens_excluded_from_usage(**facts) == expected

    def test_gpt_oss_declares_harmony_output(self) -> None:
        extension = serving_extensions.get_serving_extension("gpt_oss")
        assert extension.output_mode() is serving_extensions.OutputMode.HARMONY_TOKENS

    @pytest.fixture
    def deepseek_v41(self):
        return serving_extensions.get_serving_extension("deepseek_v41")

    @staticmethod
    def _namespaced_tool(
        namespace="multi_agent_v1",
        name="spawn_agent",
        description=None,
        namespace_description="Sub-agents.",
    ):
        from tensorrt_llm.serve.openai_protocol import (
            FunctionDefinition,
            NamespacedFunctionToolParam,
        )

        return NamespacedFunctionToolParam(
            function=FunctionDefinition(
                name=f"{namespace}.{name}",
                description=description or namespace_description,
                parameters={"type": "object", "properties": {}},
            ),
            namespace=namespace,
            namespace_description=namespace_description,
            declared_name=name,
            declared_description=description,
        )

    def test_deepseek_v41_dumps_a_tool_without_a_namespace_unchanged(self, deepseek_v41) -> None:
        tool = _chat_request(tools=[_WEATHER_TOOL]).tools[0]

        assert deepseek_v41.serialize_tool(tool) == _WEATHER_TOOL

    def test_other_models_get_a_namespaced_tool_as_a_plain_function(self) -> None:
        from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam

        tool = self._namespaced_tool()
        plain = ChatCompletionToolsParam(function=tool.function)

        assert tool.model_dump() == plain.model_dump()
        for model_type in (None, "kimi_k3", "nemotron_h", "qwen3"):
            extension = serving_extensions.get_serving_extension(model_type)
            assert extension.serialize_tool(tool) == extension.serialize_tool(plain)

    @pytest.mark.parametrize("namespace_description", ["Sub-agents.", None])
    @pytest.mark.parametrize("description", [None, "Spawn one."])
    def test_deepseek_v41_dumps_a_namespaced_tool_in_the_checkpoint_form(
        self, deepseek_v41, description, namespace_description
    ) -> None:
        """The namespace beside the function, as the checkpoint's encoder reads it.

        Only what was declared: no description the tool or its namespace left out.
        """
        tool = self._namespaced_tool(
            description=description, namespace_description=namespace_description
        )
        namespace = {"name": "multi_agent_v1", "description": namespace_description}
        function = {
            "name": "spawn_agent",
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        }

        assert deepseek_v41.serialize_tool(tool) == {
            "type": "function",
            "namespace": {key: value for key, value in namespace.items() if value is not None},
            "function": {key: value for key, value in function.items() if value is not None},
        }

    @pytest.mark.parametrize("namespace, name", [("a::b", "tool"), ("ns", "a::tool")])
    def test_deepseek_v41_keeps_a_name_its_encoder_rejects_flattened(
        self, deepseek_v41, namespace, name
    ) -> None:
        tool = self._namespaced_tool(namespace=namespace, name=name)
        generic = serving_extensions.get_serving_extension(None)

        assert deepseek_v41.serialize_tool(tool) == generic.serialize_tool(tool)

    def test_deepseek_v41_omits_parameters_only_with_its_encoder(self, deepseek_v41) -> None:
        from types import SimpleNamespace

        from tensorrt_llm.tokenizer.deepseek_v41 import DeepseekV41Tokenizer

        parameterless = _chat_request(
            tools=[{"type": "function", "function": {"name": "noop"}}]
        ).tools[0]
        namespaced = self._namespaced_tool()
        generic = serving_extensions.get_serving_extension(None)

        encoder_res = SimpleNamespace(tokenizer=DeepseekV41Tokenizer(SimpleNamespace()))
        hf_res = SimpleNamespace(tokenizer=SimpleNamespace())

        assert deepseek_v41.serialize_tool_with_resources(parameterless, encoder_res) == {
            "type": "function",
            "function": {"name": "noop"},
        }
        assert deepseek_v41.serialize_tool_with_resources(
            namespaced, encoder_res
        ) == deepseek_v41.serialize_tool(namespaced)

        assert deepseek_v41.serialize_tool_with_resources(parameterless, hf_res) == (
            generic.serialize_tool(parameterless)
        )
        assert deepseek_v41.serialize_tool_with_resources(namespaced, hf_res) == {
            "type": "function",
            "namespace": {"name": "multi_agent_v1", "description": "Sub-agents."},
            "function": {
                "name": "spawn_agent",
                "description": None,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        colon_namespaced = self._namespaced_tool(namespace="a::b", name="tool")
        assert deepseek_v41.serialize_tool_with_resources(colon_namespaced, hf_res) == (
            generic.serialize_tool(colon_namespaced)
        )

    def test_deepseek_v41_renders_parameterless_tool_with_hf_chat_template(
        self, deepseek_v41
    ) -> None:
        from tensorrt_llm.serve.render import render_chat

        from .render_helpers import byte_level_tokenizer, resources

        template = (
            "{% for tool in tools %}"
            "{% if tool.namespace is defined %}{{ tool.namespace.name }}:"
            "{{ tool.namespace.description | tojson }}:{% endif %}"
            "{{ tool.function.name }}:"
            "{{ tool.function.description | tojson }}:"
            "{{ tool.function.parameters | tojson }}|{% endfor %}"
        )
        res = resources(
            byte_level_tokenizer(template),
            model_type="deepseek_v41",
            extension=deepseek_v41,
            default_chat_template=template,
        )
        namespaced = self._namespaced_tool(namespace_description=None)
        namespaced.function.parameters = None
        request = _chat_request(tools=[{"type": "function", "function": {"name": "noop"}}])
        request.tools.append(namespaced)

        rendered = render_chat(request, res)

        assert rendered.text == "noop:null:null|multi_agent_v1:null:spawn_agent:null:null|"

    @pytest.mark.parametrize(
        "client_kwargs", [None, {}, {"enable_thinking": True}, {"reasoning_effort": "high"}]
    )
    def test_ergo_renders_a_named_tool_choice_with_the_reasoning_block_closed(
        self, client_kwargs
    ) -> None:
        """The call a named `tool_choice` writes into the prompt follows a closed block."""
        fields = {} if client_kwargs is None else {"chat_template_kwargs": client_kwargs}
        request = _chat_request(
            tools=[_WEATHER_TOOL],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            **fields,
        )
        apply_model_chat_extensions(request, "ergo")
        assert request.chat_template_kwargs == {**(client_kwargs or {}), "enable_thinking": False}

    @pytest.mark.parametrize("tool_choice", [None, "auto", "none"])
    def test_ergo_leaves_the_thinking_of_other_requests_as_sent(self, tool_choice) -> None:
        fields = {} if tool_choice is None else {"tool_choice": tool_choice}
        request = _chat_request(
            tools=[_WEATHER_TOOL], chat_template_kwargs={"enable_thinking": True}, **fields
        )
        apply_model_chat_extensions(request, "ergo")
        assert request.chat_template_kwargs == {"enable_thinking": True}

    _ERGO_NAMED = {"type": "function", "function": {"name": "get_weather"}}

    def _ergo_forced_decoding(self, request, tool_parser="ergo", backend="xgrammar"):
        extension = serving_extensions.get_serving_extension("ergo")
        return extension.forced_tool_call_decoding(
            request, None, tool_parser=tool_parser, guided_decoding_backend=backend
        )

    def test_ergo_constrains_a_named_tool_choice_to_one_whole_call(self) -> None:
        """The grammar holds the frame, so the reply can close it as the model does: `}}`."""
        import xgrammar

        request = _chat_request(tools=[_WEATHER_TOOL], tool_choice=self._ERGO_NAMED)
        params = self._ergo_forced_decoding(request)
        assert params is not None and params.structural_tag is not None
        tokenizer = xgrammar.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b"<EOS>"], stop_token_ids=[256]
        )
        grammar = xgrammar.GrammarCompiler(tokenizer).compile_structural_tag(params.structural_tag)
        matcher = xgrammar.GrammarMatcher(grammar)
        call = '<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>'
        assert matcher.accept_string(call) and matcher.accept_token(256)
        # The reply ends with the frame.
        matcher.reset()
        assert not matcher.accept_string(call + "x")
        # The arguments alone are not the reply, and neither is another tool's call.
        matcher.reset()
        assert not matcher.accept_string('{"city"')
        matcher.reset()
        assert not matcher.accept_string('<ctrl3>{"name":"search_web"')
        # The arguments follow the tool's schema.
        matcher.reset()
        assert not matcher.accept_string('<ctrl3>{"name":"get_weather","arguments":{"city":1')

    def test_ergo_leaves_other_forced_calls_to_the_generic_path(self) -> None:
        named = _chat_request(tools=[_WEATHER_TOOL], tool_choice=self._ERGO_NAMED)
        assert self._ergo_forced_decoding(named, tool_parser="qwen3") is None
        required = _chat_request(tools=[_WEATHER_TOOL], tool_choice="required")
        assert self._ergo_forced_decoding(required) is None

    def test_ergo_refuses_a_named_tool_choice_it_cannot_constrain(self) -> None:
        named = _chat_request(tools=[_WEATHER_TOOL], tool_choice=self._ERGO_NAMED)
        with pytest.raises(ValueError, match="guided_decoding_backend='xgrammar'"):
            self._ergo_forced_decoding(named, backend=None)
        other = {"type": "function", "function": {"name": "search_web"}}
        with pytest.raises(ValueError, match="'search_web' is not declared"):
            self._ergo_forced_decoding(_chat_request(tools=[_WEATHER_TOOL], tool_choice=other))


@pytest.mark.parametrize(
    "arguments,accepted",
    [
        ([("city", "string", "Paris"), ("days", "number", "2")], True),
        (
            [("city", "string", "Paris"), ("days", "number", "2"), ("hourly", "boolean", "true")],
            True,
        ),
        ([("city", "string", "Paris")], False),
        ([("city", "string", "Paris"), ("city", "string", "Lyon"), ("days", "number", "2")], False),
        ([("city", "string", "Paris"), ("days", "string", "two")], False),
        ([("city", "string", "LA"), ("days", "number", "2")], False),
    ],
)
def test_k31_strict_required_arguments(arguments, accepted):
    import xgrammar
    from xgrammar import structural_tag as st

    from tensorrt_llm.serve.extensions.kimi_k31 import _call_tag
    from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam

    schema = {
        "type": "object",
        "$id": "#weather",
        "$defs": {"duration": {"type": "integer"}},
        "properties": {
            "city": {"type": "string", "minLength": 3, "maxLength": 8},
            "days": {"$ref": "#/$defs/duration"},
            "hourly": {"type": "boolean"},
        },
        "required": ["city", "days"],
        "additionalProperties": False,
    }
    tool = ChatCompletionToolsParam.model_validate(
        {"type": "function", "function": {"name": "weather", "parameters": schema, "strict": True}}
    )
    grammar = st.StructuralTag(format=_call_tag(tool))
    compiler = xgrammar.GrammarCompiler(
        xgrammar.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=[256])
    )
    matcher = xgrammar.GrammarMatcher(compiler.compile_structural_tag(grammar))
    body = "".join(
        f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}<|close|>argument<|sep|>'
        for key, kind, value in arguments
    )
    assert (
        matcher.accept_string(
            '<|open|>call tool="weather" index="1"<|sep|>' + body + "<|close|>call<|sep|>"
        )
        == accepted
    )
