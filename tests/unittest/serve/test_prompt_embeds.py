# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prompt_embeds`` on /v1/completions and as a chat content part (CPU, fake generator)."""

import base64
import dataclasses
import gc
import io
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_common.llm_data import llm_models_root
from test_common.serve.app_factory import AggConfig, ServeTestEnv, isolated_serve_env
from test_common.serve.fakes import FakeLLM

import tensorrt_llm.serve.prompt_embeds as prompt_embeds_module
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
from tensorrt_llm.inputs.registry import DefaultInputProcessor
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.serve.chat_utils import MM_EMBEDS_MAX_BYTES_ENV, parse_chat_messages_coroutines
from tensorrt_llm.serve.openai_protocol import ResponsesRequest
from tensorrt_llm.serve.openai_server import OpenAIServer
from tensorrt_llm.serve.prompt_embeds import (
    DISABLED_MESSAGE,
    PROMPT_EMBEDS_MAX_BYTES_ENV,
    ChatPromptEmbedsPart,
    decode_prompt_embeds,
    model_hidden_size,
)
from tensorrt_llm.serve.render.chat import render_chat
from tensorrt_llm.serve.render.prompt_embeds import resource_continuation, splice_chat_prompt_embeds
from tensorrt_llm.serve.render.prompt_types import UnsupportedRenderError
from tensorrt_llm.serve.render.resources import RenderResources

# The server's input-processing pool thread outlives a test by design.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

# Divisible by the default attention head count, so the fake config loads.
HIDDEN = 64


def _b64(tensor: torch.Tensor) -> str:
    """Encode a tensor the way clients send prompt_embeds."""
    buf = io.BytesIO()
    torch.save(tensor, buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _part(tensor: torch.Tensor) -> dict[str, Any]:
    """A chat content part carrying ``tensor``."""
    return {"type": "prompt_embeds", "prompt_embeds": {"data": _b64(tensor)}}


@pytest.fixture
def serve_env(tmp_path: Path) -> Iterator[ServeTestEnv]:
    """An isolated serve environment."""
    with isolated_serve_env(tmp_path) as env:
        yield env


def _client(
    env: ServeTestEnv, enabled: bool = True, *, env_vars: tuple = ()
) -> tuple[OpenAIServer, TestClient]:
    """Return (server, client) for a fake LLM server."""
    server = env.build_openai_server(
        AggConfig(enable_prompt_embeds=enabled, hidden_size=HIDDEN, env=env_vars)
    )
    return server, env.client(server.app, lifespan=False)


def _generator(server: OpenAIServer) -> FakeLLM:
    generator = server.generator
    assert isinstance(generator, FakeLLM)
    return generator


def _completion(client: TestClient, **body: Any) -> httpx.Response:
    """POST /v1/completions."""
    return client.post("/v1/completions", json={"model": "fake-model", "max_tokens": 1, **body})


def _chat(client: TestClient, messages: list[dict[str, Any]], **body: Any) -> httpx.Response:
    """POST /v1/chat/completions."""
    return client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "max_tokens": 1, "messages": messages, **body},
    )


def test_completion_rejected_when_disabled(serve_env: ServeTestEnv) -> None:
    """Without --enable_prompt_embeds the server refuses tensor payloads."""
    server, client = _client(serve_env, enabled=False)
    with client:
        response = _completion(client, prompt_embeds=_b64(torch.zeros(3, HIDDEN)))
    assert response.status_code == 400
    assert DISABLED_MESSAGE in response.json()["message"]
    assert _generator(server).generate_calls == []


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_completion_single_payload(serve_env: ServeTestEnv, dtype: torch.dtype) -> None:
    """One payload becomes one whole-prompt embeddings request."""
    rows = torch.randn(3, HIDDEN).to(dtype)
    server, client = _client(serve_env)
    with client:
        response = _completion(client, prompt_embeds=_b64(rows))
    assert response.status_code == 200, response.text
    (call,) = _generator(server).generate_calls
    # The server hands generate_async a validated snapshot it built off the loop.
    assert call.inputs["prompt_token_ids"] == [0, 0, 0]
    snapshot = call.inputs["prompt_embeds"]
    assert isinstance(snapshot, PromptEmbeds)
    assert snapshot.embeds.dtype == dtype
    assert torch.equal(snapshot.embeds, rows)
    assert snapshot.positions.tolist() == [0, 1, 2]
    assert response.json()["usage"]["prompt_tokens"] == 3


def test_completion_payloads_then_text_prompts(serve_env: ServeTestEnv) -> None:
    """Embedding prompts are served before text prompts, in order."""
    first, second = torch.randn(2, HIDDEN), torch.randn(4, HIDDEN)
    server, client = _client(serve_env)
    with client:
        response = _completion(client, prompt_embeds=[_b64(first), _b64(second)], prompt="hi")
    assert response.status_code == 200, response.text
    calls = _generator(server).generate_calls
    assert len(calls) == 3
    assert torch.equal(calls[0].inputs["prompt_embeds"].embeds, first)
    assert torch.equal(calls[1].inputs["prompt_embeds"].embeds, second)
    assert "prompt_embeds" not in calls[2].inputs
    assert [c["index"] for c in response.json()["choices"]] == [0, 1, 2]


@pytest.mark.parametrize(
    ("tensor", "match"),
    [
        (torch.zeros(3, HIDDEN + 1), f"the model expects {HIDDEN}"),
        (torch.zeros(3, HIDDEN, 1), "prompt_embeds[0] must have shape"),
        (torch.zeros(0, HIDDEN), "prompt_embeds[0] has no rows"),
    ],
)
def test_completion_bad_tensor(serve_env: ServeTestEnv, tensor: torch.Tensor, match: str) -> None:
    """Shape, rows and width are checked before the request is submitted."""
    server, client = _client(serve_env)
    with client:
        assert model_hidden_size(server.model_config) == HIDDEN
        response = _completion(client, prompt_embeds=_b64(tensor))
    assert response.status_code == 400
    assert match in response.json()["message"]
    assert _generator(server).generate_calls == []


def test_zero_width_payload_refused_without_hidden_size() -> None:
    """Empty storage does not bound the rows, so a zero width is refused even when the width is unknown."""
    with pytest.raises(ValueError, match="has no columns"):
        decode_prompt_embeds([_b64(torch.zeros(10**6, 0))], max_bytes=1 << 20)


def test_completion_malformed_payload(serve_env: ServeTestEnv) -> None:
    """A payload that is not base64 torch.save is a client error."""
    server, client = _client(serve_env)
    with client:
        response = _completion(client, prompt_embeds="not base64!")
    assert response.status_code == 400
    assert "not valid base64" in response.json()["message"]
    assert _generator(server).generate_calls == []


def test_completion_request_byte_limit(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Payloads of one request share the byte limit; too much base64 decodes none."""
    monkeypatch.setenv(PROMPT_EMBEDS_MAX_BYTES_ENV, "10000")
    payload = _b64(torch.zeros(16, HIDDEN))  # ~5 KB each
    decodes = []
    decode = prompt_embeds_module.load_base64_tensor_sized

    def counting_decode(*args: Any, **kwargs: Any) -> Any:
        decodes.append(args)
        return decode(*args, **kwargs)

    monkeypatch.setattr(prompt_embeds_module, "load_base64_tensor_sized", counting_decode)
    server, client = _client(serve_env)
    with client:
        assert _completion(client, prompt_embeds=payload).status_code == 200
        response = _completion(client, prompt_embeds=[payload, payload, payload])
    assert response.status_code == 400
    assert "limit" in response.json()["message"]
    assert len(_generator(server).generate_calls) == 1
    assert len(decodes) == 1
    # At the base64 cutoff for two payloads decoding starts; one past it, none does.
    # The base64 of 10000 bytes plus one extra payload's 2 padding bytes is
    # 13336 characters; add 352 possible line breaks and those 2.
    cutoff = 13690
    for extra, starts in ((0, True), (1, False)):
        decodes.clear()
        first = "A" * (cutoff // 2)
        with pytest.raises(ValueError):
            decode_prompt_embeds([first, "A" * (cutoff - len(first) + extra)], max_bytes=10000)
        assert bool(decodes) == starts


def test_completion_byte_limit_counts_whole_storage(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small view saved with a large storage is charged for all of it."""
    limit = 1_000_000
    monkeypatch.setenv(PROMPT_EMBEDS_MAX_BYTES_ENV, str(limit))
    # 505,000 stored bytes each: two fit the encoded-length check (which allows
    # for line breaks) but not the storage budget.
    view = torch.zeros(126_250)[: 2 * HIDDEN].view(2, HIDDEN)
    buf = io.BytesIO()
    torch.save(view, buf)
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    encoded_limit = 4 * ((limit + 2) // 3)
    assert 2 * len(payload) <= encoded_limit + encoded_limit // 38 + 4
    assert 2 * view.untyped_storage().nbytes() > limit
    server, client = _client(serve_env)
    with client:
        assert _completion(client, prompt_embeds=payload).status_code == 200
        response = _completion(client, prompt_embeds=[payload, payload])
    assert response.status_code == 400
    assert len(_generator(server).generate_calls) == 1


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "wrapped"])
def test_completion_byte_limit_counts_whole_archive(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    """Each payload's whole decoded archive, not only its storage, is charged."""
    # An archive of 1 mod 3 bytes: two such payloads, each with its own
    # padding and MIME line breaks, still fit a limit of their decoded size.
    payload = next(
        p
        for p in (_b64(torch.zeros(rows, HIDDEN)) for rows in range(16, 32))
        if len(base64.b64decode(p)) % 3 == 1
    )
    archive = len(base64.b64decode(payload))
    if wrapped:
        payload = base64.encodebytes(base64.b64decode(payload)).decode("ascii")
        payload = payload.replace("\n", "\r\n")
    assert archive > torch.zeros(16, HIDDEN).untyped_storage().nbytes()
    for limit, status in ((2 * archive - 1, 400), (2 * archive, 200)):
        # The limit is read when the server starts.
        monkeypatch.setenv(PROMPT_EMBEDS_MAX_BYTES_ENV, str(limit))
        server, client = _client(serve_env)
        with client:
            assert _completion(client, prompt_embeds=[payload, payload]).status_code == status
        assert len(_generator(server).generate_calls) == (2 if status == 200 else 0)


@pytest.mark.parametrize(
    ("env", "value"),
    [(PROMPT_EMBEDS_MAX_BYTES_ENV, v) for v in ("256MiB", "", "0", "-1", str(2**64))]
    + [(MM_EMBEDS_MAX_BYTES_ENV, "256MiB")],
)
def test_bad_byte_limit_fails_startup(serve_env: ServeTestEnv, env: str, value: str) -> None:
    """A bad embeddings byte limit stops the server at startup."""
    assert prompt_embeds_module.byte_limit_from_env(str(sys.maxsize), env, 1) == sys.maxsize
    with pytest.raises(ValueError, match=env):
        prompt_embeds_module.byte_limit_from_env(str(sys.maxsize + 1), env, 1)
    with pytest.raises(ValueError, match=env):
        _client(serve_env, env_vars=((env, value),))
    if env == PROMPT_EMBEDS_MAX_BYTES_ENV:
        # The variable is not read when prompt_embeds are disabled.
        _client(serve_env, enabled=False)
    else:
        with pytest.raises(ValueError, match=env):
            _client(serve_env, enabled=False)


@pytest.mark.parametrize("source", ["env", "config"])
def test_mm_byte_limit_is_read_at_startup(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """The multimodal embeddings limit set at startup holds for the server's life."""
    for bad in (0, -1, True, 1.0, "1", sys.maxsize + 1):
        with pytest.raises(ValueError, match="embeds_max_bytes"):
            MultimodalServerConfig(embeds_max_bytes=bad)
    for good in (1, sys.maxsize):
        assert MultimodalServerConfig(embeds_max_bytes=good).embeds_max_bytes == good
    # A model's media defaults sit under the server's options, on the server's copy.
    monkeypatch.setattr(
        "tensorrt_llm.serve.openai_server.BaseMultimodalInputProcessor", DefaultInputProcessor
    )
    monkeypatch.setattr(
        DefaultInputProcessor,
        "get_preferred_media_io_kwargs",
        lambda self: {"video": {"num_frames": 8, "fps": 2}},
        raising=False,
    )
    # The environment variable, when set, wins over the configured limit.
    configured = 8 << 20 if source == "env" else 100000
    shared = MultimodalServerConfig(
        embeds_max_bytes=configured, media_io_kwargs={"video": {"num_frames": 4}}
    )
    config = AggConfig(hidden_size=HIDDEN, governor_queue=True, multimodal_server_config=shared)
    if source == "env":
        config = dataclasses.replace(config, env=((MM_EMBEDS_MAX_BYTES_ENV, "100000"),))
    server = serve_env.build_openai_server(config)
    client = serve_env.client(server.app, lifespan=False)
    # The governor takes the limit alone, not the media decode options.
    governor_config = server.resource_governor.multimodal_server_config
    assert governor_config.embeds_max_bytes == 100000
    assert governor_config.media_io_kwargs is None
    assert server.multimodal_server_config.media_io_kwargs == {"video": {"num_frames": 4, "fps": 2}}
    # Neither a later environment nor another server built from the same
    # config changes this server's limit.
    serve_env.build_openai_server(
        dataclasses.replace(config, env=((MM_EMBEDS_MAX_BYTES_ENV, str(2**30)),))
    )
    part = {"type": "image_embeds", "image_embeds": {"data": _b64(torch.zeros(512, HIDDEN))}}
    with client:
        response = _chat(client, [{"role": "user", "content": [part]}])
    assert response.status_code == 400
    assert "100000-byte limit" in response.text
    assert not _generator(server).generate_calls
    assert shared.embeds_max_bytes == configured
    assert shared.media_io_kwargs == {"video": {"num_frames": 4}}


@pytest.mark.parametrize("prompt", ["", None])
def test_completion_empty_prompt_beside_payload(
    serve_env: ServeTestEnv, prompt: Optional[str]
) -> None:
    """An empty prompt next to prompt_embeds is no prompt, not a second one."""
    server, client = _client(serve_env)
    with client:
        response = _completion(client, prompt_embeds=_b64(torch.zeros(2, HIDDEN)), prompt=prompt)
    assert response.status_code == 200, response.text
    assert len(_generator(server).generate_calls) == 1
    assert len(response.json()["choices"]) == 1


def test_completion_line_wrapped_payload_near_limit(
    serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Line breaks in a payload do not count toward the request byte limit."""
    payload = _b64(torch.zeros(16, HIDDEN))
    limit = len(base64.b64decode(payload))
    wrapped = "\r\n".join(payload[i : i + 76] for i in range(0, len(payload), 76))
    assert len(wrapped) > 4 * ((limit + 2) // 3)
    monkeypatch.setenv(PROMPT_EMBEDS_MAX_BYTES_ENV, str(limit))
    server, client = _client(serve_env)
    with client:
        assert _completion(client, prompt_embeds=wrapped).status_code == 200
    assert len(_generator(server).generate_calls) == 1


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({}, "Either 'prompt' or 'prompt_embeds'"),
        ({"prompt_embeds": []}, "'prompt_embeds' must not be empty"),
        ({"echo": True}, "echo"),
        ({"truncate_prompt_tokens": 2}, "truncate_prompt_tokens"),
    ],
)
def test_completion_request_validation(
    serve_env: ServeTestEnv, body: dict[str, Any], match: str
) -> None:
    """Missing prompts and options that need prompt text are rejected."""
    if match in ("echo", "truncate_prompt_tokens"):
        body = {"prompt_embeds": _b64(torch.zeros(2, HIDDEN)), **body}
    server, client = _client(serve_env)
    with client:
        response = _completion(client, **body)
    assert response.status_code == 400
    assert match in response.text
    assert _generator(server).generate_calls == []


def test_responses_request_refuses_prompt_embeds() -> None:
    """/v1/responses refuses prompt_embeds rather than dropping it as an unknown field."""
    with pytest.raises(ValidationError, match="prompt_embeds"):
        ResponsesRequest(model="m", input="hello", prompt_embeds="AAAA")


def test_chat_rejected_when_disabled(serve_env: ServeTestEnv) -> None:
    """Chat parts need --enable_prompt_embeds too."""
    server, client = _client(serve_env, enabled=False)
    with client:
        response = _chat(client, [{"role": "user", "content": [_part(torch.zeros(2, HIDDEN))]}])
    assert response.status_code == 400
    assert DISABLED_MESSAGE in response.json()["message"]
    assert _generator(server).generate_calls == []


def test_chat_request_byte_limit(serve_env: ServeTestEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parts of one chat request share the configured byte limit."""
    monkeypatch.setenv(PROMPT_EMBEDS_MAX_BYTES_ENV, "10000")
    part = _part(torch.zeros(16, HIDDEN))  # ~5 KB each
    server, client = _client(serve_env)
    with client:
        assert _chat(client, [{"role": "user", "content": [part]}]).status_code == 200
        response = _chat(client, [{"role": "user", "content": [part, part, part]}])
    assert response.status_code == 400
    assert "limit" in response.json()["message"]
    assert len(_generator(server).generate_calls) == 1


def test_chat_part_placement(serve_env: ServeTestEnv) -> None:
    """Each part becomes a run of masked placeholder positions where it renders."""
    first, second = torch.randn(2, HIDDEN), torch.randn(3, HIDDEN)
    server, client = _client(serve_env)
    messages = [
        {"role": "system", "content": [_part(first)]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                _part(second),
                {"type": "text", "text": "ok"},
            ],
        },
    ]
    with client:
        response = _chat(client, messages)
    assert response.status_code == 200, response.text
    (call,) = _generator(server).generate_calls
    inputs = call.inputs
    assert set(inputs) == {"prompt_token_ids", "prompt_embeds"}

    def enc(text: str) -> list[int]:
        return server.tokenizer.encode(text, add_special_tokens=False)

    # The fake template renders <|role|>content per message; text parts join with "\n".
    expected_ids = (
        enc("<|system|>") + [0] * 2 + enc("<|user|>hi\n") + [0] * 3 + enc("\nok<|assistant|>")
    )
    expected_mask = [False] * len(enc("<|system|>")) + [True] * 2
    expected_mask += [False] * len(enc("<|user|>hi\n")) + [True] * 3
    expected_mask += [False] * len(enc("\nok<|assistant|>"))
    assert inputs["prompt_token_ids"] == expected_ids
    expected_positions = [i for i, masked in enumerate(expected_mask) if masked]
    assert inputs["prompt_embeds"].positions.tolist() == expected_positions
    assert torch.equal(inputs["prompt_embeds"].embeds, torch.cat([first, second]))
    assert _generator(server).preprocess_calls == []


@pytest.mark.parametrize(
    ("extra", "content_extra", "match"),
    [
        ({"prompt_token_ids": [1, 2]}, [], "prompt_token_ids"),
        ({"truncate_prompt_tokens": 4}, [], "truncate_prompt_tokens"),
        ({"echo": True}, [], "echo"),
        ({"mm_processor_kwargs": {"fps": 1}}, [], "mm_processor_kwargs"),
    ],
)
def test_chat_unsupported_combinations(
    serve_env: ServeTestEnv, extra: dict[str, Any], content_extra: list[Any], match: str
) -> None:
    """Combinations whose positions the server cannot map are rejected."""
    server, client = _client(serve_env)
    content = [_part(torch.zeros(2, HIDDEN))] + content_extra
    with client:
        response = _chat(client, [{"role": "user", "content": content}], **extra)
    assert response.status_code == 400
    assert match in response.json()["message"]
    assert _generator(server).generate_calls == []


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("request_type", ["context_only", "generation_only"])
@pytest.mark.parametrize("route", ["completion", "chat"])
def test_disaggregated_request_rejected(
    serve_env: ServeTestEnv, route: str, request_type: str, enabled: bool
) -> None:
    """A disaggregated worker refuses prompt_embeds on either route, with or without the flag.

    Disaggregated workers are launched without the flag, so the request type is checked first.
    """
    server, client = _client(serve_env, enabled=enabled)
    _generator(server).args.cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT")
    rows = torch.zeros(2, HIDDEN)
    params = {"disaggregated_params": {"request_type": request_type}}
    with client:
        if route == "completion":
            response = _completion(client, prompt_embeds=_b64(rows), **params)
        else:
            response = _chat(client, [{"role": "user", "content": [_part(rows)]}], **params)
    assert response.status_code == 400
    assert "not supported with disaggregated serving" in response.json()["message"]
    assert _generator(server).generate_calls == []


_IMAGE = {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/a.png"}}
_EMPTY_PART = {"type": "prompt_embeds", "data": ""}


@pytest.mark.parametrize(
    ("contents", "match"),
    [
        ([[_part(torch.zeros(2, HIDDEN)), _IMAGE]], "multimodal"),
        ([[_IMAGE, _EMPTY_PART]], "needs data"),
        ([[_IMAGE], [_EMPTY_PART]], "needs data"),
    ],
    ids=["part_beside_image", "bad_part_after_image", "bad_part_in_later_message"],
)
def test_chat_part_with_image_rejected(
    serve_env: ServeTestEnv, contents: list[list[dict[str, Any]]], match: str
) -> None:
    """A refused part closes the parked image loads (this URL is never fetched)."""
    server = serve_env.build_openai_server(
        AggConfig(model_type="qwen2_vl", enable_prompt_embeds=True, hidden_size=HIDDEN)
    )
    messages = [{"role": "user", "content": content} for content in contents]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with serve_env.client(server.app, lifespan=False) as client:
            response = _chat(client, messages)
        gc.collect()
    assert response.status_code == 400
    assert match in response.json()["message"]
    assert _generator(server).generate_calls == []
    assert not [w for w in caught if "never awaited" in str(w.message)]


def test_chat_part_without_data(serve_env: ServeTestEnv) -> None:
    """A part must carry prompt_embeds.data."""
    server, client = _client(serve_env)
    with client:
        response = _chat(
            client, [{"role": "user", "content": [{"type": "prompt_embeds", "prompt_embeds": {}}]}]
        )
    assert response.status_code == 400
    assert "needs data (or prompt_embeds.data)" in response.json()["message"]
    assert _generator(server).generate_calls == []


class _OtherInputProcessor:
    """An input processor that is not the default text one, as VLMs register."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer


def test_chat_part_refused_for_non_default_input_processor(serve_env: ServeTestEnv) -> None:
    """Parts are refused before decoding on models that do not prompt through the text tokenizer."""
    server, client = _client(serve_env)
    _generator(server).input_processor = _OtherInputProcessor(server.tokenizer)
    with client:
        # Not a valid payload: decoding it would fail with a different message.
        part = {"type": "prompt_embeds", "data": "not base64!"}
        response = _chat(client, [{"role": "user", "content": [part]}])
    assert response.status_code == 400
    message = response.json()["message"]
    assert "_OtherInputProcessor" in message
    assert "/v1/completions" in message
    assert _generator(server).generate_calls == []


def test_chat_flat_part(serve_env: ServeTestEnv) -> None:
    """The flat part shape vLLM uses carries the payload under data."""
    rows = torch.randn(2, HIDDEN)
    server, client = _client(serve_env)
    with client:
        response = _chat(
            client, [{"role": "user", "content": [{"type": "prompt_embeds", "data": _b64(rows)}]}]
        )
        both = _chat(client, [{"role": "user", "content": [{**_part(rows), "data": None}]}])
    assert response.status_code == 200, response.text
    (call,) = _generator(server).generate_calls
    assert torch.equal(call.inputs["prompt_embeds"].embeds, rows)
    assert both.status_code == 400
    assert "not both" in both.json()["message"]


def test_render_chat_refuses_parts(serve_env: ServeTestEnv) -> None:
    """Callers outside the chat route cannot render prompt_embeds parts."""
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

    server, client = _client(serve_env)
    with client:
        request = ChatCompletionRequest(
            model="fake-model",
            messages=[{"role": "user", "content": [_part(torch.zeros(2, HIDDEN))]}],
        )
        with pytest.raises(UnsupportedRenderError, match="prompt_embeds"):
            render_chat(request, RenderResources.from_server(server))
        # The prompt_token_ids fast path refuses them too, as inference does.
        request = ChatCompletionRequest(
            model="fake-model",
            messages=[{"role": "user", "content": [_part(torch.zeros(2, HIDDEN))]}],
            prompt_token_ids=[1, 2],
        )
        with pytest.raises(UnsupportedRenderError, match="prompt_embeds"):
            render_chat(request, RenderResources.from_server(server))


def test_parts_need_opt_in() -> None:
    """Parsers other than the chat route's (Responses, governor) refuse the part."""
    messages = [{"role": "user", "content": [_part(torch.zeros(2, HIDDEN))]}]
    with pytest.raises(ValueError, match="only accepted"):
        parse_chat_messages_coroutines(messages, None, model_type_override="llama")


def test_harmony_refuses_parts(serve_env: ServeTestEnv) -> None:
    """Harmony models render messages themselves, so the chat route and renderer refuse parts."""
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

    server = serve_env.build_openai_server(
        AggConfig(model_type="gpt_oss", enable_prompt_embeds=True)
    )
    messages = [{"role": "user", "content": [_part(torch.zeros(2, 4))]}]
    with serve_env.client(server.app, lifespan=False) as client:
        response = _chat(client, messages)
        assert response.status_code == 400
        assert "harmony" in response.json()["message"]
        with pytest.raises(UnsupportedRenderError, match="prompt_embeds"):
            render_chat(
                ChatCompletionRequest(model="fake-model", messages=messages),
                RenderResources.from_server(server),
            )
    assert _generator(server).generate_calls == []


@pytest.mark.parametrize("encoding", ["utf-8", "escaped", "utf-16"])
def test_harmony_refuses_parts_in_tool_messages(serve_env: ServeTestEnv, encoding: str) -> None:
    """A tool message with tool_call_id validates its content lazily; it is still refused.

    ``escaped`` spells the part type with a JSON unicode escape; ``utf-16``
    sends the JSON in UTF-16, which JSON parsing also accepts.
    """
    server = serve_env.build_openai_server(
        AggConfig(model_type="gpt_oss", enable_prompt_embeds=True)
    )
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [_part(torch.zeros(2, 4))]},
    ]
    body = json.dumps({"model": "fake-model", "max_tokens": 1, "messages": messages})
    if encoding == "escaped":
        body = body.replace('"prompt_embeds"', '"prompt_\\u0065mbeds"')
        assert '"prompt_embeds"' not in body
    body = body.encode("utf-16" if encoding == "utf-16" else "utf-8")
    with serve_env.client(server.app, lifespan=False) as client:
        response = client.post(
            "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
        )
    assert response.status_code == 400
    assert "prompt_embeds" in response.json()["message"]
    assert _generator(server).generate_calls == []


def test_chat_part_in_tool_message(serve_env: ServeTestEnv) -> None:
    """A tool message with tool_call_id validates lazily; its part is still accepted."""
    server, client = _client(serve_env)
    rows = torch.ones(2, HIDDEN)
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": [_part(rows)]},
    ]
    with client:
        response = _chat(client, messages)
    assert response.status_code == 200, response.text
    (call,) = _generator(server).generate_calls
    assert torch.equal(call.inputs["prompt_embeds"].embeds, rows)
    assert len(call.inputs["prompt_embeds"].positions) == 2


def _sentencepiece_tokenizer() -> Any:
    """TinyLlama's SentencePiece tokenizer, or skip when the model is absent."""
    from transformers import AutoTokenizer

    root = llm_models_root()
    path = None if root is None else root / "llama-models-v2" / "TinyLlama-1.1B-Chat-v1.0"
    if path is None or not path.exists():
        pytest.skip("TinyLlama tokenizer not available")
    return AutoTokenizer.from_pretrained(str(path))


@pytest.mark.parametrize("offsets", [True, False])
def test_splice_text_after_part_reads_as_continuation(offsets: bool) -> None:
    """SentencePiece would add a leading-space token to text after a part; it must not.

    Without ``offsets`` the tokenizer offers only ``encode``, as a slow one does.
    """
    hf = _sentencepiece_tokenizer()
    res = SimpleNamespace(
        tokenizer=hf if offsets else SimpleNamespace(is_fast=False, encode=hf.encode)
    )

    def tokenize(text: str, add_special_tokens: bool) -> list[int]:
        return hf.encode(text, add_special_tokens=add_special_tokens)

    part = ChatPromptEmbedsPart(marker="<M>", data="")
    out = splice_chat_prompt_embeds(
        "A<M>\nok</s> fine",
        [part],
        [torch.zeros(1, 4)],
        tokenize,
        False,
        resource_continuation(res),
    )
    # The ids the text would have had with one token in the part's place.
    in_context = hf.encode("AX\nok</s> fine", add_special_tokens=False)
    head = hf.encode("A", add_special_tokens=False)
    assert out["prompt_token_ids"] == head + [0] + in_context[len(head) + 1 :]
    assert in_context[len(head)] == hf.convert_tokens_to_ids("X")
    # Tokenized on its own, the tail starts with an extra space token.
    assert hf.encode("\nok</s> fine", add_special_tokens=False) != in_context[len(head) + 1 :]


def _identity_tokenize(text: str, add_special_tokens: bool) -> list[int]:
    """One id per character; 99 stands for a BOS token."""
    return ([99] if add_special_tokens else []) + [ord(c) for c in text]


def _bos_eos_tokenize(text: str, add_special_tokens: bool) -> list[int]:
    """One id per character; 99 and 98 stand for BOS and EOS."""
    ids = [ord(c) for c in text]
    return [99] + ids + [98] if add_special_tokens else ids


def _identity_continuation(text: str) -> list[int]:
    """One id per character, as text reads mid-prompt."""
    return [ord(c) for c in text]


def test_splice_places_parts_in_rendered_order() -> None:
    """Parts the template renders out of request order take their own rows."""
    parts = [ChatPromptEmbedsPart("<A>", ""), ChatPromptEmbedsPart("<B>", "")]
    rows = [torch.full((1, 4), 1.0), torch.full((2, 4), 2.0)]
    out = splice_chat_prompt_embeds(
        "x<B>y<A>", parts, rows, _identity_tokenize, False, _identity_continuation
    )
    assert out["prompt_token_ids"] == [ord("x"), 0, 0, ord("y"), 0]
    assert out["prompt_embeds_mask"] == [False, True, True, False, True]
    assert torch.equal(out["prompt_embeds"], torch.cat([rows[1], rows[0]]))


def test_splice_wraps_whole_prompt_in_special_tokens() -> None:
    """EOS goes after the last segment, not after the first."""
    part = ChatPromptEmbedsPart(marker="<M>", data="")
    out = splice_chat_prompt_embeds(
        "a<M>b", [part], [torch.zeros(1, 4)], _bos_eos_tokenize, True, _identity_continuation
    )
    assert out["prompt_token_ids"] == [99, ord("a"), 0, ord("b"), 98]
    assert out["prompt_embeds_mask"] == [False, False, True, False, False]


def test_splice_special_tokens_only_on_first_segment() -> None:
    """BOS is added once, before the first segment, even when it is empty."""
    part = ChatPromptEmbedsPart(marker="<M>", data="")
    out = splice_chat_prompt_embeds(
        "<M>ab", [part], [torch.zeros(2, 4)], _identity_tokenize, True, _identity_continuation
    )
    assert out["prompt_token_ids"] == [99, 0, 0, ord("a"), ord("b")]
    assert out["prompt_embeds_mask"] == [False, True, True, False, False]


@pytest.mark.parametrize(
    ("text", "match"),
    [("no marker here", "dropped"), ("<M>x<M>", "repeated")],
)
def test_splice_marker_must_render_once(text: str, match: str) -> None:
    """A template that drops or repeats a part's message is an error."""
    part = ChatPromptEmbedsPart(marker="<M>", data="")
    with pytest.raises(ValueError, match=match):
        splice_chat_prompt_embeds(
            text, [part], [torch.zeros(1, 4)], _identity_tokenize, False, _identity_continuation
        )


def test_splice_rejects_mixed_dtypes() -> None:
    """All parts of one request share a dtype."""
    parts = [ChatPromptEmbedsPart("<A>", ""), ChatPromptEmbedsPart("<B>", "")]
    rows = [torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.float16)]
    with pytest.raises(ValueError, match="dtype"):
        splice_chat_prompt_embeds(
            "<A><B>", parts, rows, _identity_tokenize, False, _identity_continuation
        )


class _MergingTokenizer:
    """Tokenizer stand-in: one id per character, except ``merges`` pairs become one id.

    ``is_fast`` selects the path under test: offset mapping, or the probe's own ids.
    """

    def __init__(self, merges: set, is_fast: bool) -> None:
        self.merges = merges
        self.is_fast = is_fast

    def _tokens(self, text: str) -> list[tuple]:
        tokens, i = [], 0
        while i < len(text):
            step = 2 if text[i : i + 2] in self.merges else 1
            tokens.append((1000 * (step - 1) + ord(text[i]), (i, i + step)))
            i += step
        return tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [token for token, _ in self._tokens(text)]

    def __call__(
        self, text: str, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> dict[str, list]:
        tokens = self._tokens(text)
        return {"input_ids": [t for t, _ in tokens], "offset_mapping": [o for _, o in tokens]}


@pytest.mark.parametrize("is_fast", [True, False], ids=["offsets", "probe_ids"])
def test_continuation_tries_the_next_probe(is_fast: bool) -> None:
    """A probe that merges into the text is skipped; a later one keeps the text's own ids."""
    res = SimpleNamespace(tokenizer=_MergingTokenizer({"ax"}, is_fast))
    assert resource_continuation(res)("xy") == [ord("x"), ord("y")]


@pytest.mark.parametrize("is_fast", [True, False], ids=["offsets", "probe_ids"])
def test_continuation_gives_up_when_every_probe_merges(is_fast: bool) -> None:
    """Text after a part that no probe can precede is refused, not tokenized on its own."""
    res = SimpleNamespace(tokenizer=_MergingTokenizer({"ax", ".x", ",x"}, is_fast))
    with pytest.raises(UnsupportedRenderError, match="continuation"):
        resource_continuation(res)("xy")
