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

import asyncio
import base64
import hashlib
import hmac
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError, field_serializer
from starlette.requests import Request
from test_common.serve.app_factory import AggConfig, DisaggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedRequestOutput
from test_common.serve.layering import Contract, build_import_graph, check_contracts

from tensorrt_llm.disaggregated_params import DisaggregatedParams as LlmDisaggregatedParams
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve import disagg_auth, responses_utils
from tensorrt_llm.serve import openai_protocol as proto
from tensorrt_llm.serve import postprocess_handlers as pph
from tensorrt_llm.serve.api.anthropic import adapter as anthropic_adapter
from tensorrt_llm.serve.api.anthropic.protocol import AnthropicMessagesRequest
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


def _gen_req(state: str | None, endpoint: str | None = None) -> proto.CompletionRequest:
    dp = _dp("generation_only", state, endpoint)
    return proto.CompletionRequest(
        model="test-model", prompt="hi", stream=False, disaggregated_params=dp
    )


def _chat_rsp(request_type: str) -> proto.ChatCompletionResponse:
    msg = proto.ChatMessage(role="assistant", content="ok")
    ch = proto.ChatCompletionResponseChoice(
        index=0, message=msg, finish_reason="stop", disaggregated_params=_dp(request_type)
    )
    return proto.ChatCompletionResponse(model="m", usage=_USAGE, choices=[ch])


def _no_handoff_leak(text: str) -> bool:
    return _B64_HANDOFF not in text and "TRTLLM_SH1" not in text


def _assert_clean_logs(mock_log: MagicMock) -> None:
    assert all(_no_handoff_leak(str(call.args)) for call in mock_log.call_args_list)


def test_serve_disagg_modules_do_not_import_grpc() -> None:
    edges = build_import_graph(REPO_ROOT / "tensorrt_llm/serve", "tensorrt_llm.serve")
    assert edges
    problems = check_contracts(
        edges,
        (
            Contract(
                name="serve modules do not import grpc",
                importers=("tensorrt_llm.serve",),
                forbidden=(
                    "grpc",
                    "tensorrt_llm.llmapi.engine_client.grpc",
                    "tensorrt_llm.llmapi.engine_client.grpc_proxy",
                ),
                allowed=frozenset({("tensorrt_llm.serve.cluster_storage", "grpc", "")}),
                include_type_checking=True,
            ),
        ),
    )
    assert not problems, "\n".join(problems)


def test_signed_handoff_magic_and_auth_enforcement() -> None:
    is_sh = disagg_auth.is_signed_handoff_opaque_state
    build_hdrs = disagg_auth.build_internal_disagg_auth_headers
    val_req = disagg_auth.validate_internal_disagg_request
    magic = disagg_auth.SIGNED_HANDOFF_OPAQUE_MAGIC
    assert magic == b"\x00TRTLLM_SH1\x00"
    exact = base64.b64encode(magic).decode("ascii")
    mid_eq = (
        f"{_B64_HANDOFF[0]}={_B64_HANDOFF[1:]}",
        f"{_B64_HANDOFF[:4]}={_B64_HANDOFF[4:]}",
        f"{_B64_HANDOFF[:4]}=={_B64_HANDOFF[4:]}",
        f"{_B64_HANDOFF[:8]}\n{_B64_HANDOFF[8:]}",
    )
    pos = (_B64_HANDOFF, exact, f"\n{_B64_HANDOFF}", f"==={_B64_HANDOFF}", *mid_eq)
    assert all(is_sh(v) is True for v in pos)
    neg: tuple[object, ...] = (
        None,
        "",
        "b3BhcXVl",
        _B64_ZMQ,
        f"AA=={_B64_HANDOFF}",
        "bad!@#",
        exact[:15],
        f"\xff{_B64_HANDOFF}",
        123,
        _RAW_HANDOFF,
        ["a"],
    )
    assert all(is_sh(v) is False for v in neg)

    req = _gen_req(_B64_HANDOFF)
    headers = build_hdrs("secret-key", req)
    payload = json.dumps(
        {"ctx_info_endpoint": None, "encoded_opaque_state": _B64_HANDOFF},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected = hmac.new(b"secret-key", payload, hashlib.sha256).hexdigest()
    assert headers == {disagg_auth.INTERNAL_DISAGG_AUTH_HEADER: f"sha256={expected}"}
    val_req("secret-key", req, headers)
    tampered = _gen_req(base64.b64encode(magic + b"bad").decode("ascii"))
    for bad_req, bad_hdrs in ((req, {}), (tampered, headers)):
        with pytest.raises(ValueError, match="Invalid internal"):
            val_req("secret-key", bad_req, bad_hdrs)

    ep_req = _gen_req(None, "tcp://10.0.0.1:5000")
    for missing_key in (None, ""):
        for state in (_B64_HANDOFF, f"\n{_B64_HANDOFF}", f"==={_B64_HANDOFF}", *mid_eq):
            bad = _gen_req(state)
            with pytest.raises(ValueError, match="internal_request_auth_key"):
                build_hdrs(missing_key, bad)
            with pytest.raises(ValueError, match="internal_request_auth_key"):
                val_req(missing_key, bad, {})
        for non_magic in (_gen_req(_B64_ZMQ), ep_req):
            with pytest.warns(FutureWarning, match="internal_request_auth_key"):
                assert build_hdrs(missing_key, non_magic) == {}
            with pytest.warns(FutureWarning, match="internal_request_auth_key"):
                val_req(missing_key, non_magic, {})
            with pytest.raises(ValueError, match="internal_request_auth_key"):
                build_hdrs(missing_key, non_magic, require_key=True)
            with pytest.raises(ValueError, match="internal_request_auth_key"):
                val_req(missing_key, non_magic, {}, require_key=True)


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
            ex = SimpleNamespace(disagg_transfer_backend=exec_be)
            gen1 = SimpleNamespace(args=no_cfg, disagg_transfer_backend=gen_be, _executor=ex)
            monkeypatch.setattr(server, "generator", gen1, raising=False)
            assert server._has_cache_transceiver_config() is expected
        ex_nixl = SimpleNamespace(disagg_transfer_backend="NIXL")
        monkeypatch.setattr(
            server, "generator", SimpleNamespace(args=no_cfg, _executor=ex_nixl), raising=False
        )
        assert server._has_cache_transceiver_config() is True


def _configure_handoff_fake_llm(
    server: OpenAIServer, monkeypatch: pytest.MonkeyPatch, *, external_grpc: bool
) -> FakeLLM:
    gen_llm = server.generator
    assert isinstance(gen_llm, FakeLLM) and gen_llm._executor is not None
    monkeypatch.setattr(gen_llm, "disagg_transfer_backend", "NIXL", raising=False)
    monkeypatch.setattr(gen_llm._executor, "is_external_grpc_engine", external_grpc, raising=False)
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
    return gen_llm


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions"])
def test_remote_grpc_routes_and_responses_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        gen_llm = _configure_handoff_fake_llm(server, monkeypatch, external_grpc=True)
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
        monkeypatch.setattr(
            gen_llm.args, "cache_transceiver_config", {"backend": "DEFAULT"}, raising=False
        )
        with pytest.warns(FutureWarning):
            native_ok = client.post(
                route,
                json={
                    **base,
                    "disaggregated_params": {
                        "request_type": "generation_only",
                        "encoded_opaque_state": _B64_ZMQ,
                    },
                },
            )
        assert native_ok.status_code == 200
        monkeypatch.setattr(gen_llm.args, "cache_transceiver_config", None, raising=False)
        monkeypatch.setattr(gen_llm._executor, "is_external_grpc_engine", True, raising=False)
        server._internal_disagg_auth_key = "secret"
        monkeypatch.setattr(gen_llm, "disagg_transfer_backend", "", raising=False)
        no_be = client.post(route, json=ctx_body)
        assert no_be.status_code == 400 and "cache_transceiver_config" in no_be.text


def test_responses_post_and_stored_get_redact_opaque_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        _configure_handoff_fake_llm(server, monkeypatch, external_grpc=False)
        client = env.client(server.app)

        ctx_r = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "hi",
                "store": True,
                "disaggregated_params": {"request_type": "context_only", "disagg_request_id": 22},
            },
        )
        assert ctx_r.status_code == 200
        ctx_json = ctx_r.json()
        assert ctx_json["disaggregated_params"]["encoded_opaque_state"] == _B64_HANDOFF
        ctx_get = client.get(f"/v1/responses/{ctx_json['id']}")
        assert ctx_get.status_code == 200 and _no_handoff_leak(ctx_get.text)
        assert ctx_get.json()["disaggregated_params"]["encoded_opaque_state"] is None

        gen_params = _dp("generation_only").model_dump(exclude_none=True)
        gen_body: dict[str, object] = {
            "model": "test-model",
            "input": "hi",
            "store": True,
            "disaggregated_params": gen_params,
        }
        hdrs = disagg_auth.build_internal_disagg_auth_headers(
            "secret", proto.ResponsesRequest(**gen_body)
        )
        gen_r = client.post("/v1/responses", json=gen_body, headers=hdrs)
        assert gen_r.status_code == 200 and _no_handoff_leak(gen_r.text)
        gen_json = gen_r.json()
        assert "disaggregated_params" not in gen_json
        gen_get = client.get(f"/v1/responses/{gen_json['id']}")
        assert gen_get.status_code == 200 and _no_handoff_leak(gen_get.text)
        assert "disaggregated_params" not in gen_get.json()

        leaky_gen_resp = proto.ResponsesResponse.model_construct(
            id="resp_gen_leaky", model="test-model", disaggregated_params=_dp("generation_only")
        )
        with patch(
            "tensorrt_llm.serve.openai_server.responses_api_create_response",
            new=AsyncMock(return_value=leaky_gen_resp),
        ):
            gen_leaky = client.post("/v1/responses", json=gen_body, headers=hdrs)
        assert gen_leaky.status_code == 200 and _no_handoff_leak(gen_leaky.text)
        assert gen_leaky.json()["disaggregated_params"]["encoded_opaque_state"] is None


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
        r_req = proto.ResponsesRequest(
            model="m", input="hi", store=False, disaggregated_params=_dp(request_type)
        )
        r_args = pph.ResponsesAPIPostprocArgs(
            model="m",
            request=r_req,
            sampling_params=SamplingParams(),
            num_prompt_tokens=3,
            use_harmony=False,
        )
        resp_stub = proto.ResponsesResponse.model_construct(
            id="resp_pp", model="m", disaggregated_params=_dp(request_type)
        )
        with patch.object(pph, "responses_api_create_response_non_store", return_value=resp_stub):
            resp_out = pph.responses_api_post_processor(rsp, r_args)
        assert resp_out.disaggregated_params is not None
        assert resp_out.disaggregated_params.encoded_opaque_state == expected


def test_openai_server_redacts_errors_validation_and_stream_errors(tmp_path: Path) -> None:
    san = disagg_auth.sanitize_opaque_state_text
    proto_dp = _dp("generation_only")
    llm_dp = LlmDisaggregatedParams(request_type="generation_only", opaque_state=_RAW_HANDOFF)
    assert all(
        _no_handoff_leak(s) for s in (repr(proto_dp), str(proto_dp), repr(llm_dp), str(llm_dp))
    )
    assert "secret-handoff-payload" not in repr(llm_dp) and san("boom") == "boom"
    for sample in (
        f"encoded_opaque_state='{_B64_ZMQ}'",
        f"raw={_RAW_HANDOFF!r}",
        _B64_HANDOFF,
        r'{"err": "\\x00TRTLLM_SH1\\x00secret"}',
        r'{"err": "\u0000TRTLLM_SH1\u0000secret"}',
    ):
        assert san(sample) == "[REDACTED]"

    assert san('"TRTLLM_SH1' + r"\"" * 10000) == "[REDACTED]"
    msg = f"fail encoded_opaque_state='{_B64_ZMQ}' raw={_RAW_HANDOFF!r} {_B64_HANDOFF}"
    err_body = bytes(OpenAIServer.create_error_response(msg).body).decode("utf-8")
    assert _B64_ZMQ not in err_body and _no_handoff_leak(err_body)

    class _NestedErr(Exception):
        def errors(self) -> list[object]:
            inp = {
                "encoded_opaque_state": ["RAW_SECRET_LIST"],
                "nested": [{"opaque_state": _B64_ZMQ}],
                _B64_HANDOFF: "key-secret",
            }
            ctx = {"error": UnicodeDecodeError("utf-8", _RAW_HANDOFF, 0, 1, "bad utf-8")}
            return [
                {
                    "type": "value_error",
                    "loc": ("body", "disaggregated_params", "encoded_opaque_state"),
                    "msg": f"bad {_B64_HANDOFF}",
                    "input": inp,
                    "ctx": ctx,
                },
                {
                    "type": "extra_forbidden",
                    "loc": ("body", _B64_HANDOFF),
                    "msg": "Extra inputs are not permitted",
                    "input": SimpleNamespace(secret=_B64_HANDOFF),
                },
                {
                    "type": "value_error",
                    "loc": ("body", "disaggregated_params"),
                    "msg": "bad model",
                    "input": _dp("generation_only"),
                },
                f"non-mapping {_B64_HANDOFF}",
                UnicodeDecodeError("utf-8", _RAW_HANDOFF, 0, 1, "bad utf-8"),
            ]

    redacted_val = disagg_auth.redact_validation_error(_NestedErr("raw"))
    assert "RAW_SECRET_LIST" not in redacted_val and _B64_ZMQ not in redacted_val
    assert "key-secret" not in redacted_val and "bad utf-8" not in redacted_val
    assert _no_handoff_leak(redacted_val) and "disaggregated_params" in redacted_val
    assert (
        "encoded_opaque_state" in redacted_val and "Extra inputs are not permitted" in redacted_val
    )

    class _ExplodingModel(BaseModel):
        encoded_opaque_state: str = _B64_HANDOFF

        @field_serializer("encoded_opaque_state")
        def _fail(self, _value: str) -> str:
            raise RuntimeError("boom")

    released_mv = memoryview(bytearray(_RAW_HANDOFF))
    released_mv.release()
    cyclic: list[object] = []
    cyclic.extend([cyclic, cyclic])
    detail_containers = disagg_auth.redact_opaque_state_detail(
        {
            _B64_HANDOFF: "val",
            "bytes_key": {b"encoded_opaque_state": _B64_ZMQ},
            "nested": [{"opaque_state": _B64_ZMQ, "ok": 1}],
            "set_val": {_B64_HANDOFF, "ok"},
            "fset_val": frozenset({_B64_HANDOFF, "ok"}),
            "mv_val": memoryview(_RAW_HANDOFF),
            "released_mv": released_mv,
            "model_val": _dp("generation_only"),
            "bad_model": _ExplodingModel(),
            "exc_val": UnicodeDecodeError("utf-8", _RAW_HANDOFF, 0, 1, "bad"),
            "obj_val": SimpleNamespace(secret=_B64_HANDOFF),
            "cyclic": cyclic,
            "encoded_opaque_state": _B64_HANDOFF,
        }
    )
    assert isinstance(detail_containers, dict) and _no_handoff_leak(str(detail_containers))
    assert _B64_ZMQ not in str(detail_containers)
    assert detail_containers["[REDACTED]"] == "val"
    assert detail_containers["bytes_key"] == {"[REDACTED]": "[REDACTED]"}
    assert detail_containers["nested"] == [{"opaque_state": "[REDACTED]", "ok": 1}]
    assert detail_containers["set_val"] == "[REDACTED]"
    assert detail_containers["fset_val"] == "[REDACTED]"
    assert detail_containers["mv_val"] == "[REDACTED]"
    assert detail_containers["released_mv"] == "[REDACTED]"
    assert isinstance(detail_containers["model_val"], dict)
    assert detail_containers["model_val"]["encoded_opaque_state"] == "[REDACTED]"
    assert detail_containers["bad_model"] == "[REDACTED]"
    assert detail_containers["exc_val"] == "[REDACTED]"
    assert detail_containers["obj_val"] == "[REDACTED]"
    assert detail_containers["encoded_opaque_state"] == "[REDACTED]"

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
        cmpl_ch = proto.CompletionResponseChoice(
            index=0, text="hi", finish_reason="stop", disaggregated_params=leaky
        )
        cmpl_rsp = proto.CompletionResponse(model="m", usage=_USAGE, choices=[cmpl_ch])
        resp_rsp = proto.ResponsesResponse.model_construct(
            id="resp_1", model="m", disaggregated_params=leaky
        )
        req_chat = proto.ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
        for rsp in (chat_rsp, cmpl_rsp, resp_rsp):
            http_rsp = server._serialize_response(req_chat, rsp)
            assert isinstance(http_rsp, JSONResponse) and _B64_HANDOFF not in bytes(
                http_rsp.body
            ).decode("utf-8")
        chat_dp = chat_rsp.choices[0].disaggregated_params
        assert chat_dp is not None and chat_dp.encoded_opaque_state == _B64_HANDOFF

        normal_text = "Set opaque_state='foo' here."
        normal_delta = json.dumps({"choices": [{"delta": {"content": normal_text}}]})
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
        first = (
            bytes(chunks[0]).decode("utf-8")
            if isinstance(chunks[0], (bytes, memoryview))
            else chunks[0]
        )
        assert (
            json.loads(first.removeprefix("data: ").strip())["choices"][0]["delta"]["content"]
            == normal_text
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
            exp_nested = {
                "error": "bad",
                "encoded_opaque_state": "[REDACTED]",
                "nested": ["[REDACTED]"],
            }
            assert exc_nested.value.status_code == 400 and exc_nested.value.detail == exp_nested
            with pytest.raises(HTTPException) as exc_ok:
                server._handle_exception(RuntimeError("boom"))
            assert exc_ok.value.detail == "Internal server error boom"
        _assert_clean_logs(mock_log)

        anth_req = AnthropicMessagesRequest(
            model="m", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        val_item = {
            "type": "value_error",
            "loc": ("disaggregated_params",),
            "input": {"encoded_opaque_state": _B64_HANDOFF},
            "ctx": {"error": ValueError("invalid")},
        }
        val_err = ValidationError.from_exception_data("ChatCompletionRequest", [val_item])
        with patch(
            "tensorrt_llm.serve.api.anthropic.serving.convert_anthropic_request",
            side_effect=val_err,
        ):
            anth_rsp = await server.anthropic_messages(
                anth_req, Request(scope, receive=_never_disconnect)
            )
        assert anth_rsp.status_code == 400 and _no_handoff_leak(
            bytes(anth_rsp.body).decode("utf-8")
        )

        disagg_client = env.client(server.app, lifespan=False)
        with patch("tensorrt_llm.serve.openai_disagg_server.logger.warning") as mock_warn:
            extra_r = disagg_client.post(
                "/v1/completions",
                json={
                    "model": "m",
                    "prompt": "hi",
                    "disaggregated_params": {
                        "request_type": "generation_only",
                        _B64_HANDOFF: "forbidden",
                    },
                },
            )
        assert extra_r.status_code == 400 and _no_handoff_leak(extra_r.text)
        assert mock_warn.called
        _assert_clean_logs(mock_warn)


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

    with patch("tensorrt_llm.serve.api.anthropic.adapter.logger.error") as mock_anth_log:
        frames = [
            f
            async for f in anthropic_adapter.reframe_openai_stream(
                _failing_openai_stream(), model="m", request_id=1
            )
        ]
    assert frames and all(_no_handoff_leak(str(f)) for f in frames)
    _assert_clean_logs(mock_anth_log)

    with patch("tensorrt_llm.serve.openai_client.ClientMetricsCollector"):
        client = OpenAIHttpClient(
            router=MagicMock(),
            role=ServerRole.GENERATION,
            max_retries=0,
            session=MagicMock(),
            internal_disagg_auth_key="secret",
        )
    err_msg = f"Bad Request: encoded_opaque_state={_B64_HANDOFF} {_RAW_HANDOFF!r}"
    client_err = aiohttp.ClientResponseError(MagicMock(), (), status=400, message=err_msg)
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


@pytest.mark.asyncio
async def test_anthropic_serving_redacts_backend_errors() -> None:
    from tensorrt_llm.serve._base.errors import InvalidRequestError
    from tensorrt_llm.serve._base.request_context import RequestContext
    from tensorrt_llm.serve.api.anthropic.serving import AnthropicMessagesServing

    secret_err = InvalidRequestError(f"backend fail {_B64_HANDOFF} {_RAW_HANDOFF!r}")
    backend = MagicMock()
    backend.create_chat_completion = AsyncMock(side_effect=secret_err)
    backend.error_message.side_effect = lambda err: err.message
    serving = AnthropicMessagesServing(backend)
    req = AnthropicMessagesRequest(
        model="m", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
    )

    rsp = await serving.create_message(req, RequestContext.internal({}))
    assert rsp.status_code == 400 and _no_handoff_leak(bytes(rsp.body).decode("utf-8"))

    status, payload = await serving.run_batched_message(req)
    assert status == "errored" and _no_handoff_leak(str(payload["message"]))
