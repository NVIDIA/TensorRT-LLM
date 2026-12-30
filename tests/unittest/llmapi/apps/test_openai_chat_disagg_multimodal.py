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
"""What media reaches the engine on a relayed disagg chat request.

The router gives the generation worker the context worker's
``prompt_token_ids`` and relays the original ``messages`` unchanged, image
parts included. Those ids already have the placeholders expanded, so the media
must neither reach the engine again nor be fetched again.

The engine is stubbed, so what these tests read is the prompt dict as it leaves
``openai_chat``.
"""

import asyncio
import base64
import inspect
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tensorrt_llm.inputs import media_io
from tensorrt_llm.inputs.media_budget import _MediaPolicy
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.serve.exception_handling.register import (
    OPENAI,
    default_error_renderers,
    install_exception_handlers,
)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
)

from .openai_server_stub import make_stub_openai_server

# No GPU, engine or sockets: this runs in the CPU-Generic CI stage, which
# selects with `-m cpu_only`.
pytestmark = pytest.mark.cpu_only

MODEL = "test-vlm"

# Stands in for what the context worker returns. The placeholders are already
# expanded in these ids; their values do not matter, only that they arrive.
RELAYED_TOKEN_IDS = [7, 11, 13, 17, 19]


class _StubModelConfig:
    """Enough of an HF config to pick the multimodal placeholder strategy.

    ``model_type`` has to be a class attribute: `resolve_top_level_model_type`
    reads it off the type, not the instance.
    """

    model_type = "qwen3_vl"
    vocab_size = 1024


def _image_url_part() -> dict:
    """One image as a `data:` URL, decoded in-process by the image media IO."""
    with io.BytesIO() as buf:
        Image.new("RGB", (8, 8), (0, 128, 255)).save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


def _image_embeds_part() -> dict:
    """One precomputed embedding, in the form an encoder server hands back."""
    with io.BytesIO() as buf:
        torch.save(torch.zeros(4, 8), buf)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_embeds", "image_embeds": {"data": encoded}}


def _video_embeds_part() -> dict:
    """One precomputed video embedding with its grid and frame timestamps."""
    with io.BytesIO() as buf:
        torch.save(torch.zeros(4, 8), buf)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "type": "video_embeds",
        "video_embeds": {
            "data": encoded,
            "video_grid_thw": [1, 4, 4],
            "video_timestamps": [0.0],
        },
    }


def _unreadable_image_part() -> dict:
    """An image reference that raises if anything tries to load it."""
    return {
        "type": "image_url",
        "image_url": {"url": "/nonexistent/only-the-context-worker-had-this.png"},
    }


MEDIA_PARTS = {
    "image_url": (_image_url_part, "multi_modal_data"),
    "image_embeds": (_image_embeds_part, "multi_modal_embeddings"),
    "video_embeds": (_video_embeds_part, "multi_modal_embeddings"),
}


def _chat_body(media_kind: str, disaggregated_params: dict | None) -> dict:
    """A relayed chat request: media still on the messages, ids alongside."""
    make_part, _ = MEDIA_PARTS[media_kind]
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image."},
                    make_part(),
                ],
            }
        ],
        "prompt_token_ids": RELAYED_TOKEN_IDS,
        "max_tokens": 4,
    }
    if disaggregated_params is not None:
        body["disaggregated_params"] = disaggregated_params
    return body


def _stub_response() -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-disagg-mm-test",
        model=MODEL,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content="ok"),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=len(RELAYED_TOKEN_IDS),
            completion_tokens=1,
            total_tokens=len(RELAYED_TOKEN_IDS) + 1,
        ),
    )


@pytest.fixture
def route_client(tmp_path):
    """`openai_chat` on a bare app, with everything past prompt-building cut.

    The engine is a stub behind the real server constructor, so the handler
    runs for real and the engine never does.
    """
    captured = {}

    def generate_async(*, inputs, **kwargs):
        captured["inputs"] = inputs
        return SimpleNamespace(request_id=1, prompt_token_ids=RELAYED_TOKEN_IDS, finished=True)

    server = make_stub_openai_server(tmp_path, MODEL, _StubModelConfig(), generate_async)
    assert isinstance(server.generator, SimpleNamespace)
    server.generator.args.cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT")
    server.await_disconnected = AsyncMock()
    server._create_chat_response = AsyncMock(return_value=_stub_response())

    app = FastAPI()
    app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
    return TestClient(app), captured


def _post(route_client, media_kind: str, disaggregated_params: dict | None):
    client, captured = route_client
    response = client.post(
        "/v1/chat/completions", json=_chat_body(media_kind, disaggregated_params)
    )
    assert response.status_code == 200, response.text
    prompt = captured["inputs"]
    assert prompt["prompt_token_ids"] == RELAYED_TOKEN_IDS
    return prompt


@pytest.mark.parametrize("media_kind", sorted(MEDIA_PARTS))
def test_generation_only_drops_relayed_media(route_client, media_kind):
    """The generation worker gets the ids and none of the media.

    Both keys, not just one: `LLM._preprocess` takes its generation-only
    branch only when neither is attached.
    """
    prompt = _post(route_client, media_kind, {"request_type": "generation_only"})

    assert "multi_modal_data" not in prompt
    assert "multi_modal_embeddings" not in prompt
    assert "mm_item_order" not in prompt


def test_generation_only_never_loads_relayed_media(route_client):
    """The media is not loaded at all, rather than loaded and then dropped.

    The reference belongs to the context worker and may be unreachable from
    here -- a node-local path, or a URL that was single-use or has expired. A
    reference that raises on load stands in for all three.
    """
    client, captured = route_client
    body = _chat_body("image_url", {"request_type": "generation_only"})
    body["messages"][0]["content"][1] = _unreadable_image_part()

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    assert "multi_modal_data" not in captured["inputs"]


@pytest.mark.parametrize("media_kind", sorted(MEDIA_PARTS))
def test_context_only_keeps_media(route_client, media_kind):
    """The context worker is the one that expands, so it keeps its media."""
    _, prompt_key = MEDIA_PARTS[media_kind]
    prompt = _post(route_client, media_kind, {"request_type": "context_only"})

    assert prompt[prompt_key]


@pytest.mark.parametrize("media_kind", sorted(MEDIA_PARTS))
def test_aggregated_request_keeps_media(route_client, media_kind):
    """Pre-tokenized without disagg is an ordinary request: media stays.

    This is the control on the guard's key. It fires on the request type, not
    on the presence of `prompt_token_ids`, which aggregated clients also send.
    """
    _, prompt_key = MEDIA_PARTS[media_kind]
    prompt = _post(route_client, media_kind, None)

    assert prompt[prompt_key]


class _MistralNativeModelConfig(_StubModelConfig):
    """A model whose chat renderer needs the loaded media."""

    model_type = "mistral_common"


@pytest.mark.parametrize(
    "route, model_config, make_parts, prompt_token_ids, error",
    [
        pytest.param(
            "/v1/chat/completions",
            _StubModelConfig,
            [_image_url_part, _image_embeds_part],
            RELAYED_TOKEN_IDS,
            "at the same time is not supported",
            id="mixed",
        ),
        pytest.param(
            "/v1/responses",
            _StubModelConfig,
            [_image_url_part, _image_embeds_part],
            None,
            "at the same time is not supported",
            id="responses-mixed",
        ),
        pytest.param(
            "/v1/chat/completions",
            _MistralNativeModelConfig,
            [_image_embeds_part],
            None,
            "renders its prompt from the loaded media",
            id="rendered-from-media",
        ),
    ],
)
def test_refused_media_is_rejected_before_any_is_loaded(
    tmp_path: Path,
    route: str,
    model_config: type,
    make_parts: list,
    prompt_token_ids: list[int] | None,
    error: str,
) -> None:
    """A request a route refuses for its media loads and decodes none of it."""
    generate_async = Mock()
    server = make_stub_openai_server(tmp_path, MODEL, model_config(), generate_async)
    app = FastAPI()
    install_exception_handlers(app, renderers=default_error_renderers(), default_dialect=OPENAI)
    app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
    app.add_api_route("/v1/responses", server.openai_responses, methods=["POST"])
    content = [{"type": "text", "text": "Describe the image."}]
    message = {"role": "user", "content": content + [make() for make in make_parts]}
    if route == "/v1/responses":
        # This route looks up the chat template before it renders and loads the media.
        server.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        body = {"model": MODEL, "input": [message]}
    else:
        body = {"model": MODEL, "messages": [message], "max_tokens": 4}
    if prompt_token_ids is not None:
        body["prompt_token_ids"] = prompt_token_ids

    loads, started = [], []

    def park_load(media_io: object, url: str) -> object:
        async def load() -> None:
            started.append(url)

        loads.append(load())
        return loads[-1]

    with (
        patch("tensorrt_llm.serve.chat_utils._load_request_media", park_load),
        patch("tensorrt_llm.serve.chat_utils.async_load_base64_tensor_sized") as decode,
    ):
        response = TestClient(app).post(route, json=body)

    assert response.status_code == 400, response.text
    assert error in response.text
    # Each parked load was closed before it started.
    assert not started
    assert all(inspect.getcoroutinestate(load) == inspect.CORO_CLOSED for load in loads)
    decode.assert_not_awaited()
    generate_async.assert_not_called()


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
def test_http_media_limits_span_messages(tmp_path, route) -> None:
    generate = Mock(return_value=SimpleNamespace(request_id=1, prompt_token_ids=[1], finished=True))
    server = make_stub_openai_server(tmp_path, MODEL, _StubModelConfig(), generate)
    server.chat_template = "{{ messages }}"
    server.await_disconnected = AsyncMock()
    server._create_chat_response = AsyncMock(return_value=_stub_response())
    app = FastAPI()
    install_exception_handlers(app, renderers=default_error_renderers(), default_dialect=OPENAI)
    app.add_api_route("/v1/chat/completions", server.openai_chat, methods=["POST"])
    app.add_api_route("/v1/responses", server.openai_responses, methods=["POST"])
    message = {"role": "user", "content": [_image_url_part()]}
    body = {"model": MODEL, "messages": [message, message], "prompt_token_ids": RELAYED_TOKEN_IDS}
    if route == "/v1/responses":
        body = {"model": MODEL, "input": [message, message]}
    client = TestClient(app)
    for count, size, error, part in [
        (1, 384, "at most 1 media", _image_url_part),
        (2, 383, "383 bytes", _image_url_part),
        (2, 131071, "131071-byte limit", _image_embeds_part),
    ]:
        message["content"] = [part()]
        server._media_policy = _MediaPolicy(count, size)
        with patch("tensorrt_llm.serve.render.chat.async_apply_chat_template", return_value="test"):
            response = client.post(route, json=body)
        assert response.status_code == 400 and error in response.text, response.text
        generate.assert_not_called()

    def check_peak(loader, data):
        loader._decoded_memory_reserver(769, 384)
        pytest.fail("The load exceeds the request peak")

    message["content"] = [_image_url_part()]
    server._media_policy = _MediaPolicy(2, 384)
    with (
        patch.object(media_io.ImageMediaIO, "load_bytes", check_peak),
        patch("tensorrt_llm.serve.render.chat.async_apply_chat_template", return_value="test"),
    ):
        response = client.post(route, json=body)
    assert response.status_code == 400 and "768 bytes" in response.text
    generate.assert_not_called()
    if route == "/v1/chat/completions":
        assert client.post(route, json=body).status_code == 200
        generate.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_http_requests_load_independently(monkeypatch, fail: bool) -> None:
    from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines

    budgets = []
    ready = asyncio.Event()
    finish = asyncio.Event()

    async def load(loader, url):
        budget = loader._decoded_memory_reserver.__self__
        budget.reserve(6, 3).commit(3)
        budgets.append(budget)
        if len(budgets) == 5:
            ready.set()
        await finish.wait()
        if fail:
            raise ValueError("failed load")
        return "done"

    monkeypatch.setattr(media_io.ImageMediaIO, "async_load", load)
    messages = [{"role": "user", "content": [_image_url_part()]}]
    tasks = [
        asyncio.create_task(parse_chat_messages_coroutines(messages, _StubModelConfig())[1])
        for _ in range(5)
    ]
    try:
        await asyncio.wait_for(ready.wait(), 5)
        if not fail:
            for task in tasks:
                task.cancel()
    finally:
        finish.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(
        isinstance(error, ValueError if fail else asyncio.CancelledError) for error in results
    )
    assert len(set(budgets)) == 5
    assert all(b._used == b._reserved_retained == b._retained == 0 for b in budgets)


@pytest.mark.asyncio
async def test_http_downloads_all_urls_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines

    ready = asyncio.Event()
    started = set()
    image = base64.b64decode(_image_url_part()["image_url"]["url"].split(",")[1])

    async def download(self: media_io.ImageMediaIO, url: str) -> bytes:
        started.add(url)
        if len(started) == 16:
            ready.set()
        await ready.wait()
        return image

    monkeypatch.setattr(media_io.ImageMediaIO, "_download", download)
    parts = [
        {"type": "image_url", "image_url": {"url": f"https://example.com/{i}.png"}}
        for i in range(16)
    ]
    messages = [{"role": "user", "content": parts}]
    _, loads, _, _ = parse_chat_messages_coroutines(messages, _StubModelConfig())
    data, _ = await asyncio.wait_for(loads, 5)
    assert data is not None and len(data["image"]) == 16


@pytest.mark.asyncio
async def test_truncation_accepts_mixed_media_within_budget() -> None:
    from tensorrt_llm.serve.openai_protocol import KVCacheTruncateRequest
    from tensorrt_llm.serve.resource_governor import ResourceGovernor

    size = 8 * 8 * 3 + 65536
    governor = ResourceGovernor(
        resource_governor_queue=Mock(),
        tokenizer=Mock(),
        model_config=_StubModelConfig(),
        input_processor=None,
        _media_policy=_MediaPolicy(max_decoded_media_bytes=size),
    )
    parts = [_image_url_part(), _image_embeds_part()]

    async def convert() -> list[int]:
        return await governor._convert_messages(
            [{"role": "user", "content": parts}], None, True, None, None, None
        )

    with patch("tensorrt_llm.serve.render.chat.async_apply_chat_template", return_value=[1]):
        assert await convert() == [1]
        governor._media_policy = _MediaPolicy(max_decoded_media_bytes=size - 1)
        with pytest.raises(ValueError, match="decoded media exceeds"):
            await convert()

        governor._media_policy = _MediaPolicy()
        image = _image_url_part()
        request = KVCacheTruncateRequest(
            model=MODEL,
            messages=[{"role": "user", "content": [image] * 40}],
            messages_to_retain=[{"role": "user", "content": [image] * 25}],
        )
        assert (await governor._truncate_kv_cache(request)).status_code == 200
        request.messages = [{"role": "user", "content": [image] * 65}]
        response = await governor._truncate_kv_cache(request)
        assert response.status_code == 400 and b"got 65" in response.body
