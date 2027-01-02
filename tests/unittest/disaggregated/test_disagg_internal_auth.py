# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.conversation_id import SUBAGENT_AFFINITY_HEADER
from tensorrt_llm.serve.disagg_auth import (
    INTERNAL_DISAGG_AUTH_HEADER,
    SUBAGENT_AFFINITY_AUTH_HEADER,
    build_internal_disagg_auth_headers,
    build_subagent_affinity_headers,
    get_internal_disagg_auth_fields,
    request_requires_internal_disagg_auth,
    validate_internal_disagg_request,
    validate_subagent_affinity,
)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ConversationParams,
    DisaggregatedParams,
)
from tensorrt_llm.serve.openai_server import OpenAIServer

pytestmark = pytest.mark.cpu_only


def _make_request(
    *, encoded_opaque_state: str | None = None, ctx_info_endpoint: str | None = None
) -> CompletionRequest:
    return CompletionRequest(
        model="test-model",
        prompt="hello",
        stream=False,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            ctx_request_id=1,
            disagg_request_id=2,
            encoded_opaque_state=encoded_opaque_state,
            ctx_info_endpoint=ctx_info_endpoint,
        ),
    )


def _with_raw_ctx_info_endpoint(
    request: CompletionRequest, ctx_info_endpoint: object
) -> CompletionRequest:
    request.disaggregated_params = request.disaggregated_params.model_copy(
        update={"ctx_info_endpoint": ctx_info_endpoint}
    )
    return request


def test_unprotected_request_does_not_require_internal_auth():
    request = _make_request()

    assert not request_requires_internal_disagg_auth(request)
    payload = request.model_dump()["disaggregated_params"]
    assert {
        "multimodal_input",
        "multimodal_prompt_length",
        "mrope_position_ids_handle",
        "mrope_position_deltas_handle",
    }.isdisjoint(payload)
    assert build_internal_disagg_auth_headers(None, request) == {}
    validate_internal_disagg_request(None, request, {})


def test_protected_fields_come_from_protocol_metadata():
    assert set(get_internal_disagg_auth_fields()) == {
        "ctx_info_endpoint",
        "encoded_opaque_state",
        "multimodal_input",
        "multimodal_prompt_length",
        "mrope_position_ids_handle",
        "mrope_position_deltas_handle",
    }


@pytest.mark.parametrize(
    "completion_request",
    [
        _make_request(encoded_opaque_state="b3BhcXVl"),
        _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000"),
        _make_request(
            encoded_opaque_state="b3BhcXVl",
            ctx_info_endpoint="tcp://10.0.0.1:5000",
        ),
    ],
)
def test_protected_fields_allow_missing_internal_auth_key_with_warning(
    completion_request,
):
    assert request_requires_internal_disagg_auth(completion_request)

    warning_message = (
        "In a future release the requirement to use internal_request_auth_key will be enforced"
    )
    with pytest.warns(FutureWarning, match=warning_message):
        assert build_internal_disagg_auth_headers(None, completion_request) == {}
    with pytest.warns(FutureWarning, match=warning_message):
        validate_internal_disagg_request(None, completion_request, {})


@pytest.mark.parametrize(
    "completion_request",
    [
        _make_request(encoded_opaque_state="b3BhcXVl"),
        _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000"),
        _make_request(
            encoded_opaque_state="b3BhcXVl",
            ctx_info_endpoint="tcp://10.0.0.1:5000",
        ),
    ],
)
def test_protected_fields_accept_valid_internal_auth_header(completion_request):
    headers = build_internal_disagg_auth_headers("secret", completion_request)

    assert headers[INTERNAL_DISAGG_AUTH_HEADER].startswith("sha256=")
    validate_internal_disagg_request("secret", completion_request, headers)


def test_protected_fields_accept_valid_header_after_wire_roundtrip():
    request = _make_request(
        encoded_opaque_state="b3BhcXVl",
        ctx_info_endpoint="tcp://10.0.0.1:5000",
    )
    request.conversation_params = ConversationParams(conversation_id="conversation-1")
    headers = build_internal_disagg_auth_headers("secret", request)

    wire_request = CompletionRequest.model_validate_json(
        request.model_dump_json(exclude_unset=True)
    )

    validate_internal_disagg_request("secret", wire_request, headers)


def test_ctx_info_endpoint_list_sender_matches_validated_string_receiver():
    request = _with_raw_ctx_info_endpoint(
        _make_request(encoded_opaque_state="b3BhcXVl"),
        ["tcp://10.0.0.1:5000"],
    )
    headers = build_internal_disagg_auth_headers("secret", request)

    wire_request = _make_request(
        encoded_opaque_state="b3BhcXVl",
        ctx_info_endpoint="tcp://10.0.0.1:5000",
    )

    validate_internal_disagg_request("secret", wire_request, headers)


def test_conversation_params_do_not_invalidate_internal_auth_header():
    request = _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000")
    headers = build_internal_disagg_auth_headers("secret", request)
    request.conversation_params = ConversationParams(conversation_id="conversation-1")

    validate_internal_disagg_request("secret", request, headers)


def test_opaque_state_rejects_tampered_payload():
    request = _make_request(encoded_opaque_state="b3BhcXVl")
    headers = build_internal_disagg_auth_headers("secret", request)
    request.disaggregated_params.encoded_opaque_state = "dGFtcGVyZWQ="

    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", request, headers)


def test_text_only_handoff_is_signed() -> None:
    request = _make_request()
    params = request.disaggregated_params
    assert params is not None
    params.multimodal_positions = []
    params.multimodal_lengths = []
    assert request_requires_internal_disagg_auth(request)
    headers = build_internal_disagg_auth_headers("secret", request)
    validate_internal_disagg_request("secret", request, headers)

    endpoint = "tcp://10.0.0.1:5000"
    headers = build_internal_disagg_auth_headers(
        "secret", _make_request(ctx_info_endpoint=endpoint)
    )
    params.ctx_info_endpoint = endpoint
    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", request, headers)


def test_multimodal_handoff_is_signed() -> None:
    import torch

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm.inputs.multimodal import MultimodalInput

    request = _make_request()
    ids = torch.tensor([0, 1, 1, 2]).expand(3, 1, 4)
    delta = torch.tensor([[-1]], dtype=torch.int32)
    request.disaggregated_params = DisaggregatedParams.model_validate(
        {
            "request_type": "generation_only",
            "encoded_opaque_state": "AQ==",
            "ctx_info_endpoint": "tcp://10.0.0.1:5000",
            "multimodal_input": MultimodalInput([[1] * 8], [1], [2]),
            "multimodal_prompt_length": 4,
            "mrope_position_ids_handle": SharedTensorContainer.from_tensor_bytes(
                ids
            ).dump_to_dict(),
            "mrope_position_deltas_handle": SharedTensorContainer.from_tensor_bytes(
                delta
            ).dump_to_dict(),
        }
    )
    with pytest.warns(FutureWarning):
        assert build_internal_disagg_auth_headers(None, request) == {}
    headers = build_internal_disagg_auth_headers("secret", request)
    wire = CompletionRequest.model_validate_json(request.model_dump_json(exclude_unset=True))
    with pytest.warns(FutureWarning):
        validate_internal_disagg_request(None, wire, {})
    validate_internal_disagg_request("secret", wire, headers)
    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", wire, {})
    params = wire.disaggregated_params
    assert params is not None and params.multimodal_input is not None
    for field in get_internal_disagg_auth_fields():
        changed = wire.model_copy(deep=True)
        assert changed.disaggregated_params is not None
        assert getattr(changed.disaggregated_params, field) is not None
        setattr(changed.disaggregated_params, field, None)
        with pytest.raises(ValueError, match="Invalid internal"):
            validate_internal_disagg_request("secret", changed, headers)
    for handle in (params.mrope_position_ids_handle, params.mrope_position_deltas_handle):
        assert handle is not None
        original = handle.data
        handle.data = "AAAAAA=="
        with pytest.raises(ValueError, match="Invalid internal"):
            validate_internal_disagg_request("secret", wire, headers)
        handle.data = original
    assert params.multimodal_prompt_length == 4
    params.multimodal_prompt_length = 5
    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", wire, headers)
    params.multimodal_prompt_length = 4
    params.multimodal_input.multimodal_hashes[0][0] = 2
    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", wire, headers)


def test_ctx_info_endpoint_rejects_tampered_payload():
    request = _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000")
    headers = build_internal_disagg_auth_headers("secret", request)
    request.disaggregated_params.ctx_info_endpoint = "tcp://10.0.0.2:5000"

    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", request, headers)


def test_protected_fields_reject_non_ascii_auth_header():
    request = _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000")
    headers = {INTERNAL_DISAGG_AUTH_HEADER: "\xff"}

    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", request, headers)


def test_protected_fields_reject_missing_auth_header():
    request = _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000")

    with pytest.raises(ValueError, match="Invalid internal"):
        validate_internal_disagg_request("secret", request, {})


def test_worker_rejects_protected_fields_without_cache_transceiver_config():
    request = _make_request(ctx_info_endpoint="tcp://10.0.0.1:5000")
    server = object.__new__(OpenAIServer)
    server.generator = type(
        "Generator",
        (),
        {
            "args": type(
                "Args",
                (),
                {
                    "cache_transceiver_config": None,
                },
            )(),
        },
    )()
    server._internal_disagg_auth_key = "secret"

    with pytest.raises(ValueError, match="Protected disaggregated request fields"):
        server._validate_internal_disagg_request(request, raw_request=None)


def _make_affinity_request(
    role: ServerRole, completion: bool = False
) -> ChatCompletionRequest | CompletionRequest:
    body = (
        {"prompt": [1, 2, 3]}
        if completion
        else {"messages": [{"role": "user", "content": "hello"}]}
    )
    return (CompletionRequest if completion else ChatCompletionRequest)(
        model="test-model",
        **body,
        conversation_params=ConversationParams(
            conversation_id="child", subagent_affinity_id="parent"
        ),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only" if role == ServerRole.CONTEXT else "generation_only",
            disagg_request_id=42,
        ),
    )


@pytest.mark.parametrize("completion", [False, True], ids=["chat", "completion"])
@pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
@pytest.mark.parametrize("configured_role", [False, True])
def test_worker_affinity_survives_wire_roundtrip(
    role: ServerRole, configured_role: bool, completion: bool
) -> None:
    request = _make_affinity_request(role, completion)
    headers = build_subagent_affinity_headers("secret", request, role)
    wire_request = type(request).model_validate_json(request.model_dump_json(exclude_unset=True))
    assert wire_request.conversation_params.subagent_affinity_id is None
    server = object.__new__(OpenAIServer)
    server.server_role = role if configured_role else None
    server._internal_disagg_auth_key = "secret"

    scheduling = server._get_scheduling_params(wire_request, SimpleNamespace(headers=headers))

    assert scheduling.subagent_affinity_id == "parent"
    assert wire_request.conversation_params.conversation_id == "child"


def test_completion_handler_passes_affinity_to_generate(tmp_path) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT, completion=True)
    headers = build_subagent_affinity_headers("secret", request, ServerRole.CONTEXT)
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(
            AggConfig(role=ServerRole.CONTEXT, model_name="test-model")
        )
        server._internal_disagg_auth_key = "secret"
        response = env.client(server.app).post(
            "/v1/completions",
            content=request.model_dump_json(exclude_unset=True),
            headers={"content-type": "application/json", **headers},
        )
        assert response.status_code == 200, response.text
        assert isinstance(server.generator, FakeLLM)
        (call,) = server.generator.generate_calls
        assert call.kwargs["scheduling_params"].subagent_affinity_id == "parent"


@pytest.mark.parametrize("key", [None, "secret"])
def test_aggregated_worker_ignores_affinity_header(key: str | None) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    headers = build_subagent_affinity_headers("secret", request, ServerRole.CONTEXT)
    request.disaggregated_params = None
    server = object.__new__(OpenAIServer)
    server.server_role = None
    server._internal_disagg_auth_key = key

    scheduling = server._get_scheduling_params(request, SimpleNamespace(headers=headers))

    assert scheduling.subagent_affinity_id is None
    assert request.conversation_params.conversation_id == "child"


@pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
@pytest.mark.parametrize("key", [None, "secret"])
@pytest.mark.parametrize("configured_role", [False, True])
def test_worker_rejects_unsigned_affinity(
    role: ServerRole, key: str | None, configured_role: bool
) -> None:
    request = _make_affinity_request(role)
    with pytest.raises(ValueError, match="auth"):
        validate_subagent_affinity(
            key, request, role if configured_role else None, {SUBAGENT_AFFINITY_HEADER: "parent"}
        )


@pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
def test_inferred_role_rejects_tampered_affinity(role: ServerRole) -> None:
    request = _make_affinity_request(role)
    headers = build_subagent_affinity_headers("secret", request, role)
    headers[SUBAGENT_AFFINITY_HEADER] = "other-parent"
    with pytest.raises(ValueError, match="Invalid internal subagent"):
        validate_subagent_affinity("secret", request, None, headers)


@pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
def test_configured_worker_role_takes_precedence(role: ServerRole) -> None:
    request = _make_affinity_request(role)
    headers = build_subagent_affinity_headers("secret", request, role)
    other_role = ServerRole.GENERATION if role == ServerRole.CONTEXT else ServerRole.CONTEXT
    with pytest.raises(ValueError, match="Invalid internal subagent"):
        validate_subagent_affinity("secret", request, other_role, headers)


@pytest.mark.parametrize(
    "role",
    [
        ServerRole.MM_ENCODER,
        ServerRole.VISUAL_GEN,
        ServerRole.EMBEDDING,
        ServerRole.RERANK,
    ],
)
def test_explicit_non_worker_role_does_not_infer_affinity(role: ServerRole) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    headers = build_subagent_affinity_headers("secret", request, ServerRole.CONTEXT)
    assert validate_subagent_affinity("secret", request, role, headers) is None


def test_generation_role_accepts_signed_conditional_bypass() -> None:
    request = _make_affinity_request(ServerRole.GENERATION)
    request.disaggregated_params = None
    headers = build_subagent_affinity_headers("secret", request, ServerRole.GENERATION)
    assert validate_subagent_affinity("secret", request, ServerRole.GENERATION, headers) == "parent"
    assert validate_subagent_affinity("secret", request, None, headers) is None


@pytest.mark.parametrize("request_type", ["context_and_generation", "unknown"])
def test_role_inference_ignores_non_worker_request_types(request_type: str) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    request.disaggregated_params.request_type = request_type
    assert (
        validate_subagent_affinity(None, request, None, {SUBAGENT_AFFINITY_HEADER: "parent"})
        is None
    )


@pytest.mark.parametrize("affinity_id", [" parent ", "\tparent\t"])
def test_affinity_normalized_before_signing(affinity_id: str) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    request.conversation_params.subagent_affinity_id = affinity_id
    headers = build_subagent_affinity_headers("secret", request, ServerRole.CONTEXT)
    assert headers[SUBAGENT_AFFINITY_HEADER] == "parent"
    assert validate_subagent_affinity("secret", request, None, headers) == "parent"


@pytest.mark.parametrize("affinity_id", ["", " \t "])
def test_blank_affinity_not_forwarded(affinity_id: str) -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    request.conversation_params.subagent_affinity_id = affinity_id
    assert build_subagent_affinity_headers(None, request, ServerRole.CONTEXT) == {}


@pytest.mark.parametrize(
    "tamper", ["parent", "child", "role", "model", "request_type", "request_id", "signature", "key"]
)
def test_affinity_signature_rejects_tampering(tamper: str) -> None:
    role = ServerRole.CONTEXT
    request = _make_affinity_request(role)
    headers = build_subagent_affinity_headers("secret", request, role)
    key = "secret"
    if tamper == "parent":
        headers[SUBAGENT_AFFINITY_HEADER] = "other-parent"
    elif tamper == "child":
        request.conversation_params.conversation_id = "other-child"
    elif tamper == "role":
        role = ServerRole.GENERATION
    elif tamper == "model":
        request.model = "other-model"
    elif tamper == "request_type":
        request.disaggregated_params.request_type = "generation_only"
    elif tamper == "request_id":
        request.disaggregated_params.disagg_request_id = 43
    elif tamper == "signature":
        headers[SUBAGENT_AFFINITY_AUTH_HEADER] = "\xff"
    elif tamper == "key":
        key = "wrong-secret"

    with pytest.raises(ValueError, match="Invalid internal subagent"):
        validate_subagent_affinity(key, request, role, headers)


def test_affinity_auth_requires_key_only_when_forwarding_affinity() -> None:
    request = _make_affinity_request(ServerRole.CONTEXT)
    with pytest.raises(ValueError, match="internal_request_auth_key"):
        build_subagent_affinity_headers(None, request, ServerRole.CONTEXT)
    request.conversation_params.subagent_affinity_id = None
    assert build_subagent_affinity_headers(None, request, ServerRole.CONTEXT) == {}
    assert validate_subagent_affinity(None, request, ServerRole.CONTEXT, {}) is None


def test_affinity_signature_does_not_change_legacy_transfer_signature() -> None:
    request = _make_request(encoded_opaque_state="b3BhcXVl")
    legacy_headers = build_internal_disagg_auth_headers("secret", request)
    request.conversation_params = ConversationParams(
        conversation_id="child", subagent_affinity_id="parent"
    )
    headers = legacy_headers | build_subagent_affinity_headers(
        "secret", request, ServerRole.GENERATION
    )
    wire_request = CompletionRequest.model_validate_json(
        request.model_dump_json(exclude_unset=True)
    )
    validate_internal_disagg_request("secret", wire_request, headers)
    assert build_internal_disagg_auth_headers("secret", request) == legacy_headers
    assert (
        validate_subagent_affinity("secret", wire_request, ServerRole.GENERATION, headers)
        == "parent"
    )


def _route_payload(route: str, *, stream: bool, disaggregated_params: dict | None) -> dict:
    if route == "/v1/chat/completions":
        body: dict = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
        }
    elif route == "/v1/completions":
        body = {
            "model": "test-model",
            "prompt": "hello",
            "stream": stream,
        }
    elif route == "/v1/responses":
        body = {
            "model": "test-model",
            "input": "hello",
            "store": False,
            "stream": stream,
        }
    else:
        raise AssertionError(f"unexpected route: {route}")
    if disaggregated_params is not None:
        body["disaggregated_params"] = disaggregated_params
    return body


def _echo_disagg_params(server: OpenAIServer) -> None:
    orig_generate_async = server.generator.generate_async

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        promise = orig_generate_async(*args, **kwargs)
        disaggregated_params = kwargs.get("disaggregated_params")
        if disaggregated_params is not None:
            for output in promise._outputs:
                output.disaggregated_params = disaggregated_params
        return promise

    server.generator.generate_async = wrapped


@pytest.mark.parametrize(
    ("route", "stream", "request_type"),
    [
        ("/v1/chat/completions", False, "generation_only"),
        ("/v1/chat/completions", False, "context_only"),
        ("/v1/chat/completions", True, "generation_only"),
        ("/v1/chat/completions", False, "GENERATION_ONLY"),
        ("/v1/completions", False, "generation_only"),
        ("/v1/completions", False, "context_only"),
        ("/v1/responses", False, "generation_only"),
        ("/v1/responses", False, "context_only"),
    ],
)
def test_routes_reject_disaggregated_request_types_without_cache_transceiver_config(
    tmp_path: Path,
    route: str,
    stream: bool,
    request_type: str,
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        _echo_disagg_params(server)
        client = env.client(server.app)

        response = client.post(
            route,
            json=_route_payload(
                route,
                stream=stream,
                disaggregated_params={"request_type": request_type},
            ),
        )
        assert response.status_code == 400, response.text
        assert "cache_transceiver_config" in response.text
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls == []


@pytest.mark.parametrize(
    ("route", "disaggregated_params"),
    [
        ("/v1/chat/completions", None),
        ("/v1/chat/completions", {"request_type": "context_and_generation"}),
        ("/v1/chat/completions", {"request_type": "CONTEXT_AND_GENERATION"}),
        ("/v1/completions", {"request_type": "context_and_generation"}),
        ("/v1/responses", {"request_type": "context_and_generation"}),
    ],
    ids=[
        "chat-none",
        "chat-context_and_generation",
        "chat-CONTEXT_AND_GENERATION",
        "completions-context_and_generation",
        "responses-context_and_generation",
    ],
)
def test_routes_allow_aggregated_requests_without_cache_transceiver_config(
    tmp_path: Path, route: str, disaggregated_params: dict | None
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(model_name="test-model"))
        _echo_disagg_params(server)
        client = env.client(server.app)

        response = client.post(
            route,
            json=_route_payload(
                route,
                stream=False,
                disaggregated_params=disaggregated_params,
            ),
        )
        assert response.status_code == 200, response.text
        assert isinstance(server.generator, FakeLLM)
        assert len(server.generator.generate_calls) == 1


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions", "/v1/responses"])
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
def test_routes_accept_disaggregated_request_types_with_cache_transceiver_config(
    tmp_path: Path, route: str, request_type: str
) -> None:
    role = ServerRole.CONTEXT if request_type == "context_only" else ServerRole.GENERATION
    params: dict = {"request_type": request_type, "disagg_request_id": 2}
    if request_type == "generation_only":
        params["ctx_request_id"] = 1
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(role=role, model_name="test-model"))
        _echo_disagg_params(server)
        client = env.client(server.app)

        assert server._has_cache_transceiver_config()
        response = client.post(
            route,
            json=_route_payload(route, stream=False, disaggregated_params=params),
        )
        assert response.status_code == 200, response.text
        assert isinstance(server.generator, FakeLLM)
        (call,) = server.generator.generate_calls
        disagg = call.kwargs["disaggregated_params"]
        assert disagg.request_type == request_type
        if request_type == "generation_only":
            ctx_params = disagg.get_context_phase_params()
            assert ctx_params.req_id == 2
