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
"""CPU unit tests for remote gRPC disagg gating, SignedHandoff auth, and redaction."""

import ast
import asyncio
import base64
import hashlib
import hmac
import json
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.requests import Request
from test_common.serve.app_factory import AggConfig, DisaggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedRequestOutput

from tensorrt_llm.disaggregated_params import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve import anthropic_adapter, disagg_auth, responses_utils
from tensorrt_llm.serve import openai_protocol as proto
from tensorrt_llm.serve import postprocess_handlers as pph
from tensorrt_llm.serve.anthropic_protocol import AnthropicMessagesRequest
from tensorrt_llm.serve.openai_client import OpenAIHttpClient
from tensorrt_llm.serve.openai_server import OpenAIServer

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
_RAW_HANDOFF = disagg_auth.SIGNED_HANDOFF_OPAQUE_MAGIC + b"\x0a\x0bsecret-handoff-payload\x0c"
_B64_HANDOFF = base64.b64encode(_RAW_HANDOFF).decode("ascii")
_B64_ZMQ = base64.b64encode(b"native-zmq-opaque-state-bytes").decode("ascii")
_USAGE = proto.UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4)


def _dp(
    request_type: str, state: str | None = _B64_HANDOFF, endpoint: str | None = None
) -> proto.DisaggregatedParams:
    return proto.DisaggregatedParams(
        request_type=request_type,
        ctx_request_id=11,
        disagg_request_id=22,
        encoded_opaque_state=state,
        ctx_info_endpoint=endpoint,
    )


def _gen_req(
    encoded_opaque_state: str | None, ctx_info_endpoint: str | None = None
) -> proto.CompletionRequest:
    return proto.CompletionRequest(
        model="test-model",
        prompt="hello",
        stream=False,
        disaggregated_params=_dp("generation_only", encoded_opaque_state, ctx_info_endpoint),
    )


def _chat_rsp(request_type: str) -> proto.ChatCompletionResponse:
    choice = proto.ChatCompletionResponseChoice(
        index=0,
        message=proto.ChatMessage(role="assistant", content="ok"),
        finish_reason="stop",
        disaggregated_params=_dp(request_type),
    )
    return proto.ChatCompletionResponse(model="m", usage=_USAGE, choices=[choice])


def _no_handoff_leak(text: str) -> bool:
    return _B64_HANDOFF not in text and "TRTLLM_SH1" not in text


def _assert_clean_logs(mock_log: MagicMock) -> None:
    assert all(_no_handoff_leak(str(call.args)) for call in mock_log.call_args_list)


def test_serve_disagg_modules_do_not_import_grpc() -> None:
    names = (
        "anthropic_adapter.py",
        "disagg_auth.py",
        "openai_client.py",
        "openai_disagg_server.py",
        "openai_protocol.py",
        "openai_server.py",
        "postprocess_handlers.py",
        "responses_utils.py",
    )
    for name in names:
        rel_path = f"tensorrt_llm/serve/{name}"
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                targets = [base, *(f"{base}.{a.name}" if base else a.name for a in node.names)]
            for mod in targets:
                assert mod != "grpc" and not mod.startswith("grpc."), rel_path
                assert not mod.startswith("tensorrt_llm.llmapi.engine_client.grpc"), rel_path


def test_signed_handoff_magic_and_auth_enforcement() -> None:
    magic = disagg_auth.SIGNED_HANDOFF_OPAQUE_MAGIC
    assert magic == b"\x00TRTLLM_SH1\x00"
    exact_magic = base64.b64encode(magic).decode("ascii")
    mid_eq = (
        f"{_B64_HANDOFF[0]}={_B64_HANDOFF[1:]}",
        f"{_B64_HANDOFF[:4]}={_B64_HANDOFF[4:]}",
        f"{_B64_HANDOFF[:4]}=={_B64_HANDOFF[4:]}",
        f"{_B64_HANDOFF[:8]}\n{_B64_HANDOFF[8:]}",
    )
    pos_cases = (_B64_HANDOFF, exact_magic, f"\n{_B64_HANDOFF}", f"==={_B64_HANDOFF}", *mid_eq)
    assert all(disagg_auth.is_signed_handoff_opaque_state(v) is True for v in pos_cases)
    neg_cases: tuple[object, ...] = (
        None,
        "",
        "b3BhcXVl",
        _B64_ZMQ,
        f"AA=={_B64_HANDOFF}",
        "bad!@#",
        exact_magic[:15],
        f"\xff{_B64_HANDOFF}",
        123,
        _RAW_HANDOFF,
        ["a"],
    )
    assert all(disagg_auth.is_signed_handoff_opaque_state(v) is False for v in neg_cases)

    req = _gen_req(_B64_HANDOFF)
    headers = disagg_auth.build_internal_disagg_auth_headers("secret-key", req)
    payload = json.dumps(
        {"ctx_info_endpoint": None, "encoded_opaque_state": _B64_HANDOFF},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected = hmac.new(b"secret-key", payload, hashlib.sha256).hexdigest()
    assert headers == {disagg_auth.INTERNAL_DISAGG_AUTH_HEADER: f"sha256={expected}"}
    disagg_auth.validate_internal_disagg_request("secret-key", req, headers)
    tampered = _gen_req(base64.b64encode(magic + b"bad").decode("ascii"))
    for bad_req, bad_hdrs in ((req, {}), (tampered, headers)):
        with pytest.raises(ValueError, match="Invalid internal"):
            disagg_auth.validate_internal_disagg_request("secret-key", bad_req, bad_hdrs)

    endpoint_req = _gen_req(None, "tcp://10.0.0.1:5000")
    for missing_key in (None, ""):
        for state in (_B64_HANDOFF, f"\n{_B64_HANDOFF}", f"==={_B64_HANDOFF}", *mid_eq):
            bad_req = _gen_req(state)
            for fn in (
                lambda r=bad_req: disagg_auth.build_internal_disagg_auth_headers(missing_key, r),
                lambda r=bad_req: disagg_auth.validate_internal_disagg_request(missing_key, r, {}),
            ):
                with pytest.raises(ValueError, match="internal_request_auth_key"):
                    fn()
        for non_magic in (_gen_req(_B64_ZMQ), endpoint_req):
            with pytest.warns(FutureWarning, match="internal_request_auth_key"):
                assert disagg_auth.build_internal_disagg_auth_headers(missing_key, non_magic) == {}
            with pytest.warns(FutureWarning, match="internal_request_auth_key"):
                disagg_auth.validate_internal_disagg_request(missing_key, non_magic, {})
            for fn in (
                lambda r=non_magic: disagg_auth.build_internal_disagg_auth_headers(
                    missing_key, r, require_key=True
                ),
                lambda r=non_magic: disagg_auth.validate_internal_disagg_request(
                    missing_key, r, {}, require_key=True
                ),
            ):
                with pytest.raises(ValueError, match="internal_request_auth_key"):
                    fn()


def test_has_cache_transceiver_config_remote_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases: tuple[tuple[object, str | None, bool], ...] = (
        ("NIXL", None, True),
        (" UCX ", None, True),
        ("", "NIXL", False),
        ("   ", "NIXL", False),
        (None, "NIXL", False),
        (123, None, False),
        (MagicMock(), None, False),
    )
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        no_cfg = SimpleNamespace(cache_transceiver_config=None)
        for gen_be, exec_be, expected in cases:
            gen1 = SimpleNamespace(
                args=no_cfg,
                disagg_transfer_backend=gen_be,
                _executor=SimpleNamespace(disagg_transfer_backend=exec_be),
            )
            monkeypatch.setattr(server, "generator", gen1, raising=False)
            assert server._has_cache_transceiver_config() is expected
        gen2 = SimpleNamespace(
            args=no_cfg, _executor=SimpleNamespace(disagg_transfer_backend="NIXL")
        )
        monkeypatch.setattr(server, "generator", gen2, raising=False)
        assert server._has_cache_transceiver_config() is True


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions"])
def test_remote_grpc_routes_and_responses_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        gen_llm = server.generator
        assert isinstance(gen_llm, FakeLLM) and gen_llm._executor is not None
        monkeypatch.setattr(gen_llm, "disagg_transfer_backend", "NIXL", raising=False)
        monkeypatch.setattr(gen_llm._executor, "is_external_grpc_engine", True, raising=False)
        server._internal_disagg_auth_key = "secret"
        orig = gen_llm.generate_async

        def _wrapped(
            inputs: object, sampling_params: SamplingParams | None = None, **kwargs: object
        ) -> ScriptedRequestOutput:
            promise = orig(inputs, sampling_params=sampling_params, **kwargs)
            dp = kwargs.get("disaggregated_params")
            if isinstance(dp, LlmDisaggregatedParams):
                out_dp = LlmDisaggregatedParams(
                    request_type=dp.request_type,
                    ctx_request_id=dp.ctx_request_id or 11,
                    disagg_request_id=dp.disagg_request_id or 22,
                    opaque_state=_RAW_HANDOFF,
                )
                for out in promise._outputs:
                    out.disaggregated_params = out_dp
            return promise

        monkeypatch.setattr(gen_llm, "generate_async", _wrapped)
        client = env.client(server.app)
        is_chat = route == "/v1/chat/completions"
        base: dict[str, object] = (
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
            if is_chat
            else {"model": "test-model", "prompt": "hi"}
        )
        ctx_body = {
            **base,
            "disaggregated_params": {"request_type": "context_only", "disagg_request_id": 22},
        }
        ctx = client.post(route, json=ctx_body)
        assert ctx.status_code == 200
        assert (
            ctx.json()["choices"][0]["disaggregated_params"]["encoded_opaque_state"] == _B64_HANDOFF
        )
        gen_params = _dp("generation_only").model_dump(exclude_none=True)
        gen_body = {**base, "disaggregated_params": gen_params}
        req_cls = proto.ChatCompletionRequest if is_chat else proto.CompletionRequest
        hdrs = disagg_auth.build_internal_disagg_auth_headers("secret", req_cls(**gen_body))
        gen = client.post(route, json=gen_body, headers=hdrs)
        assert gen.status_code == 200 and _B64_HANDOFF not in gen.text
        assert gen.json()["choices"][0]["disaggregated_params"]["encoded_opaque_state"] is None

        resp_r = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "hi",
                "store": False,
                "disaggregated_params": gen_params,
            },
            headers=hdrs,
        )
        assert resp_r.status_code == 400 and "disaggregated_params is not supported" in resp_r.text
        assert (
            _B64_HANDOFF not in resp_r.text and client.post(route, json=gen_body).status_code == 400
        )
        server._internal_disagg_auth_key = None
        no_key = client.post(route, json=gen_body, headers=hdrs)
        assert no_key.status_code == 400 and "internal_request_auth_key" in no_key.text
        assert _B64_HANDOFF not in no_key.text
        ep_dp = {"request_type": "generation_only", "ctx_info_endpoint": "tcp://10.0.0.1:5000"}
        for extra_dp in (
            ep_dp,
            {"request_type": "generation_only", "encoded_opaque_state": _B64_ZMQ},
        ):
            strict_r = client.post(route, json={**base, "disaggregated_params": extra_dp})
            assert strict_r.status_code == 400 and "internal_request_auth_key" in strict_r.text
        monkeypatch.setattr(gen_llm._executor, "is_external_grpc_engine", False, raising=False)
        strict_be = client.post(route, json={**base, "disaggregated_params": ep_dp})
        assert strict_be.status_code == 400 and "internal_request_auth_key" in strict_be.text
        monkeypatch.setattr(gen_llm._executor, "is_external_grpc_engine", True, raising=False)
        server._internal_disagg_auth_key = "secret"
        monkeypatch.setattr(gen_llm, "disagg_transfer_backend", "", raising=False)
        no_be = client.post(route, json=ctx_body)
        assert no_be.status_code == 400 and "cache_transceiver_config" in no_be.text


def test_postprocess_handlers_redact_non_context_opaque_state() -> None:
    c_args = pph.ChatPostprocArgs(role="assistant", model="m", num_prompt_tokens=3)
    p_args = pph.CompletionPostprocArgs(model="m", num_prompt_tokens=3)
    h_args = pph.ChatCompletionPostprocArgs(
        model="m", tools=None, tool_choice=None, num_prompt_tokens=3
    )
    for request_type in ("context_only", "generation_only", "context_and_generation"):
        out_dp = LlmDisaggregatedParams(
            request_type=request_type,
            ctx_request_id=11,
            disagg_request_id=22,
            opaque_state=_RAW_HANDOFF,
        )
        out_obj = SimpleNamespace(
            text="ok",
            token_ids=[7],
            index=0,
            context_logits=None,
            stop_reason=None,
            finish_reason="stop",
            length=1,
            disaggregated_params=out_dp,
        )
        rsp = SimpleNamespace(outputs=[out_obj], context_logits=None, cached_tokens=0)
        with patch.object(
            pph, "handle_non_streaming_response", return_value=_chat_rsp(request_type)
        ):
            outputs = (
                pph.chat_response_post_processor(rsp, c_args),
                pph.completion_response_post_processor(rsp, p_args),
                pph.chat_harmony_post_processor(rsp, h_args),
            )
        expected = _B64_HANDOFF if request_type == "context_only" else None
        for out_resp in outputs:
            dp = out_resp.choices[0].disaggregated_params
            assert (
                dp is not None
                and dp.disagg_request_id == 22
                and dp.encoded_opaque_state == expected
            )


def test_openai_server_redacts_errors_validation_and_stream_errors(tmp_path: Path) -> None:
    proto_dp = _dp("generation_only")
    llm_dp = LlmDisaggregatedParams(request_type="generation_only", opaque_state=_RAW_HANDOFF)
    assert all(
        _no_handoff_leak(s) for s in (repr(proto_dp), str(proto_dp), repr(llm_dp), str(llm_dp))
    )
    assert "secret-handoff-payload" not in repr(llm_dp)
    assert disagg_auth.sanitize_opaque_state_text("boom") == "boom"
    secret_samples = (
        f"encoded_opaque_state='{_B64_ZMQ}'",
        f"raw={_RAW_HANDOFF!r}",
        _B64_HANDOFF,
        r'{"err": "\\x00TRTLLM_SH1\\x00secret"}',
        r'{"err": "\u0000TRTLLM_SH1\u0000secret"}',
    )
    assert all(disagg_auth.sanitize_opaque_state_text(s) == "[REDACTED]" for s in secret_samples)

    t0 = time.perf_counter()
    assert disagg_auth.sanitize_opaque_state_text('"TRTLLM_SH1' + r"\"" * 10000) == "[REDACTED]"
    assert (time.perf_counter() - t0) < 0.2

    msg = f"fail encoded_opaque_state='{_B64_ZMQ}' raw={_RAW_HANDOFF!r} {_B64_HANDOFF}"
    err_body = bytes(OpenAIServer.create_error_response(msg).body).decode("utf-8")
    assert _B64_ZMQ not in err_body and _no_handoff_leak(err_body)

    class _NestedValidationError(Exception):
        def errors(self) -> list[dict[str, object]]:
            return [
                {
                    "type": "value_error",
                    "loc": ("body", "disaggregated_params"),
                    "msg": f"bad {_B64_HANDOFF}",
                    "input": {
                        "encoded_opaque_state": ["RAW_SECRET_LIST"],
                        "nested": [{"opaque_state": _B64_ZMQ}],
                    },
                    "ctx": {"error": ValueError(f"ctx {_B64_HANDOFF}")},
                }
            ]

    redacted_val = disagg_auth.redact_validation_error(_NestedValidationError("raw"))
    assert "RAW_SECRET_LIST" not in redacted_val and _B64_ZMQ not in redacted_val
    assert _no_handoff_leak(redacted_val) and "disaggregated_params" in redacted_val

    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        client = env.client(server.app)
        bad_dp = {
            **_dp("generation_only").model_dump(exclude_none=True),
            "multimodal_positions": [0],
        }
        val = client.post(
            "/v1/completions",
            json={"model": "test-model", "prompt": "hi", "disaggregated_params": bad_dp},
        )
        assert val.status_code == 400 and _B64_HANDOFF not in val.text
        assert isinstance(server.generator, FakeLLM)
        err = RuntimeError(f"stream fail {_B64_HANDOFF} {_RAW_HANDOFF!r}")
        server.generator.script(ScriptedOutput(steps=(), raise_after_steps=err))
        with patch("tensorrt_llm.serve.openai_server.logger.error") as mock_log:
            sr = client.post(
                "/v1/completions", json={"model": "test-model", "prompt": "hi", "stream": True}
            )
        assert sr.status_code == 200 and "[REDACTED]" in sr.text and _no_handoff_leak(sr.text)
        _assert_clean_logs(mock_log)


@pytest.mark.asyncio
async def test_openai_disagg_server_redacts_responses_streams_and_errors(tmp_path: Path) -> None:
    scope = {
        "type": "http",
        "headers": [],
        "state": {"server_arrival_time": 1.0, "perf_metrics_records": []},
    }
    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig())
        leaky = _dp("context_only")
        chat_rsp = _chat_rsp("context_only")
        cmpl_rsp = proto.CompletionResponse(
            model="m",
            usage=_USAGE,
            choices=[
                proto.CompletionResponseChoice(
                    index=0, text="hi", finish_reason="stop", disaggregated_params=leaky
                )
            ],
        )
        resp_rsp = proto.ResponsesResponse.model_construct(
            id="resp_1", model="m", disaggregated_params=leaky
        )
        req_chat = proto.ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
        for rsp in (chat_rsp, cmpl_rsp, resp_rsp):
            http_rsp = server._serialize_response(req_chat, rsp)
            assert isinstance(http_rsp, JSONResponse)
            assert _B64_HANDOFF not in bytes(http_rsp.body).decode("utf-8")
        chat_dp = chat_rsp.choices[0].disaggregated_params
        assert chat_dp is not None and chat_dp.encoded_opaque_state == _B64_HANDOFF

        normal_delta = json.dumps(
            {"choices": [{"delta": {"content": "Set opaque_state='foo' here."}}]}
        )
        closed: list[bool] = []

        async def _normal_stream() -> AsyncGenerator[bytes, None]:
            try:
                yield f"data: {normal_delta}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            finally:
                closed.append(True)

        async def _never_disconnect() -> dict[str, str]:
            await asyncio.Future()
            return {"type": "http.disconnect"}

        wrapper = server._wrap_entry_point(
            AsyncMock(return_value=_normal_stream()), proto.CompletionRequest
        )
        stream_http = await wrapper(
            proto.CompletionRequest(model="m", prompt="hi", stream=True),
            Request(scope, receive=_never_disconnect),
        )
        assert isinstance(stream_http, StreamingResponse)
        chunks = [c async for c in stream_http.body_iterator]
        assert closed == [True]
        first = chunks[0].decode("utf-8") if isinstance(chunks[0], bytes) else chunks[0]
        assert (
            json.loads(first.removeprefix("data: ").strip())["choices"][0]["delta"]["content"]
            == "Set opaque_state='foo' here."
        )

        with patch("tensorrt_llm.serve.openai_disagg_server.logger.error") as mock_log:
            with pytest.raises(HTTPException) as exc_500:
                server._handle_exception(RuntimeError(f"fail {_B64_HANDOFF} {_RAW_HANDOFF!r}"))
            assert exc_500.value.status_code == 500 and _no_handoff_leak(str(exc_500.value.detail))
            up_msg = f'Bad Request: {{"error": {{"message": "bad {_B64_HANDOFF}"}}}}'
            with pytest.raises(HTTPException) as exc_up:
                server._handle_exception(
                    aiohttp.ClientResponseError(MagicMock(), (), status=400, message=up_msg)
                )
            assert exc_up.value.status_code == 400 and _no_handoff_leak(str(exc_up.value.detail))
            nested = {
                "error": "bad",
                "encoded_opaque_state": _B64_HANDOFF,
                "nested": [f"raw {_RAW_HANDOFF!r}"],
            }
            with pytest.raises(HTTPException) as exc_nested:
                server._handle_exception(HTTPException(status_code=400, detail=nested))
            assert exc_nested.value.status_code == 400
            assert exc_nested.value.detail == {
                "error": "bad",
                "encoded_opaque_state": "[REDACTED]",
                "nested": ["[REDACTED]"],
            }
            with pytest.raises(HTTPException) as exc_ok:
                server._handle_exception(RuntimeError("boom"))
            assert exc_ok.value.detail == "Internal server error boom"
        _assert_clean_logs(mock_log)

        anth_req = AnthropicMessagesRequest(
            model="m", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        val_err = ValidationError.from_exception_data(
            "ChatCompletionRequest",
            [
                {
                    "type": "value_error",
                    "loc": ("disaggregated_params",),
                    "input": {"encoded_opaque_state": _B64_HANDOFF},
                    "ctx": {"error": ValueError("invalid")},
                }
            ],
        )
        with patch(
            "tensorrt_llm.serve.openai_disagg_server.convert_anthropic_request", side_effect=val_err
        ):
            anth_rsp = await server.anthropic_messages(
                anth_req, Request(scope, receive=_never_disconnect)
            )
        assert anth_rsp.status_code == 400 and _no_handoff_leak(
            bytes(anth_rsp.body).decode("utf-8")
        )


@pytest.mark.asyncio
async def test_upstream_loggers_sanitize_opaque_state() -> None:
    secret_err = RequestError(f"engine failed {_B64_HANDOFF} {_RAW_HANDOFF!r}")

    async def _failing_responses() -> AsyncGenerator[bytes, None]:
        yield b"event: response.created\ndata: {}\n\n"
        raise secret_err

    seen_details: list[str] = []

    def _terminal_events(cause: str, detail: str, events_sent: int) -> list[bytes]:
        seen_details.append(detail)
        return responses_utils.stream_error_event(cause, detail, events_sent)

    with patch("tensorrt_llm.serve.responses_utils.logger.error") as mock_resp_log:
        guarded = responses_utils.guard_responses_stream(_failing_responses(), _terminal_events)
        with pytest.raises(RequestError):
            _ = [item async for item in guarded]
    assert len(seen_details) == 1 and _no_handoff_leak(seen_details[0])
    _assert_clean_logs(mock_resp_log)

    async def _failing_openai_stream() -> AsyncGenerator[bytes, None]:
        raise RuntimeError(f"upstream stream {_B64_HANDOFF} {_RAW_HANDOFF!r}")
        yield b""  # pragma: no cover

    with patch("tensorrt_llm.serve.anthropic_adapter.logger.error") as mock_anth_log:
        frames = [
            f
            async for f in anthropic_adapter.reframe_openai_stream(
                _failing_openai_stream(), model="m", request_id=1
            )
        ]
    assert frames and all(_no_handoff_leak(str(f)) for f in frames)
    _assert_clean_logs(mock_anth_log)

    client = OpenAIHttpClient(
        router=MagicMock(), role=ServerRole.GENERATION, max_retries=0, session=MagicMock()
    )
    client_err = aiohttp.ClientResponseError(
        MagicMock(),
        (),
        status=400,
        message=f"Bad Request: encoded_opaque_state={_B64_HANDOFF} {_RAW_HANDOFF!r}",
    )
    mock_cm = MagicMock(
        __aenter__=AsyncMock(side_effect=client_err), __aexit__=AsyncMock(return_value=False)
    )
    with (
        patch.object(client, "_post", return_value=mock_cm),
        patch("tensorrt_llm.serve.openai_client.logger.error") as mock_cli_log,
        pytest.raises(aiohttp.ClientResponseError),
    ):
        async for _ in client._post_with_retry(
            "gen:9001", "http://gen:9001/v1/completions", _gen_req(_B64_HANDOFF)
        ):
            pass
    assert mock_cli_log.called
    _assert_clean_logs(mock_cli_log)
