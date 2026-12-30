# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multimodal encoder route and the exports in the encoder's result.

The result carries the embeddings and the MRoPE positions as exported handles, which only
a consumer that opens them, or ``release_dict``, consumes. The route answers with the
embedding handles alone. The exports here are CPU tensors: each lives in a ``/dev/shm``
file until its handles are consumed.
"""

import asyncio
import base64
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from fastapi import Request
from test_common.serve.app_factory import AggConfig, ServeTestEnv

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest

pytestmark = pytest.mark.cpu_only


def _export(tensor: torch.Tensor) -> tuple[dict, Path]:
    handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
    path = Path("/dev/shm") / base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
    return handle, path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "count, failure",
    [
        (1, None),
        (2, None),
        (1, "missing_handles"),
        (2, "send_error"),
        (2, "disconnected"),
        (2, "metrics"),
        (2, "cancel"),
        (2, "cancel_error"),
    ],
)
async def test_encoder_export_delivery(
    serve_env: ServeTestEnv, count: int, failure: str | None
) -> None:
    server = serve_env.build_openai_server(AggConfig(role=ServerRole.MM_ENCODER))
    server.model = "test-model"
    server.allow_request_chat_template = False
    server.model_config = SimpleNamespace(model_type="qwen3_vl")
    server.multimodal_server_config = None
    server.enable_store = False
    server.conversation_store = None
    server.use_harmony = False
    server.tokenizer = None
    server.processor = None
    server.chat_template = None
    server.tool_parser = None
    server.metrics_collector = None
    server.await_disconnected = AsyncMock()
    server._extract_metrics = AsyncMock()
    if failure == "metrics":
        server._extract_metrics.side_effect = RuntimeError("metrics failed")

    tensors = (torch.full((2, 1024), float(i)) for i in range(count))
    if failure == "missing_handles":
        embeddings, files = (), ()
    else:
        embeddings, files = zip(*map(_export, tensors), strict=True)
    position_ids, position_ids_file = _export(torch.zeros(3, 1024))
    position_deltas, position_deltas_file = _export(torch.zeros(1024))
    promise = SimpleNamespace(
        request_id="1",
        aresult=AsyncMock(),
        disaggregated_params=DisaggregatedParams(
            multimodal_embedding_handles=list(embeddings) or None,
            mrope_position_ids_handle=position_ids,
            mrope_position_deltas_handle=position_deltas,
        ),
    )
    server.generator = SimpleNamespace(generate_async=lambda **kwargs: promise)
    images = [
        {"type": "image_url", "image_url": {"url": f"https://example.com/{i}.png"}}
        for i in range(count)
    ]
    request = ChatCompletionRequest(
        model=server.model,
        messages=[{"role": "user", "content": images}],
        prompt_token_ids=[7, 8],
    )
    gc.collect()
    assert all(path.exists() for path in (*files, position_ids_file, position_deltas_file))

    has_client = count == 2 and failure in (None, "disconnected")
    raw_request = Request(
        {
            "type": "http",
            "headers": [],
            "state": {
                "no_client_connection": not has_client,
                "perf_metrics_records": [],
            },
        }
    )
    if has_client:
        raw_request.is_disconnected = AsyncMock(return_value=failure == "disconnected")

    with patch("tensorrt_llm.serve.chat_utils._load_request_media", return_value=object()):
        if failure in ("cancel", "cancel_error"):
            started = asyncio.Event()
            aborted = asyncio.Event()
            params = promise.disaggregated_params
            promise.disaggregated_params = None

            async def finish_after_abort() -> None:
                started.set()
                await aborted.wait()
                promise.disaggregated_params = params
                if failure == "cancel_error":
                    raise RuntimeError("encoder stopped")

            promise.aresult.side_effect = finish_after_abort
            promise.abort = Mock(side_effect=aborted.set)
            task = asyncio.create_task(server.openai_mm_encoder(request, raw_request))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            promise.abort.assert_called_once_with()
            assert task.cancelled()
            assert not any(
                path.exists() for path in (*files, position_ids_file, position_deltas_file)
            )
            return

        response = await server.openai_mm_encoder(request, raw_request)
    gc.collect()

    assert not position_ids_file.exists()
    assert not position_deltas_file.exists()
    if failure == "missing_handles":
        assert response.status_code == 500
        error = json.loads(bytes(response.body))
        assert error["message"] == "Multimodal embedding handle missing in response"
        return

    if failure == "metrics":
        promise.aresult.assert_awaited_once()
        server._extract_metrics.assert_awaited_once_with(promise, raw_request)
        assert response.status_code == 400
        assert not any(path.exists() for path in files)
        return

    assert response.status_code == 200
    if failure == "disconnected":
        send = AsyncMock()
        await response({"type": "http"}, AsyncMock(), send)
        send.assert_not_called()
        assert not any(path.exists() for path in files)
        return

    if failure == "send_error":
        send = AsyncMock(side_effect=[None, ConnectionError()])
        with pytest.raises(ConnectionError):
            await response({"type": "http"}, AsyncMock(), send)
        assert not any(path.exists() for path in files)
        return

    send = AsyncMock()
    await response({"type": "http"}, AsyncMock(), send)
    send.assert_awaited_with({"type": "http.response.body", "body": response.body})
    delivered = json.loads(response.body)["choices"][0]["mm_embedding_handle"]
    assert delivered == (embeddings[0] if count == 1 else list(embeddings))
    handles = [delivered] if count == 1 else delivered
    for i, handle in enumerate(handles):
        expected = torch.full((2, 1024), float(i))
        assert torch.equal(SharedTensorContainer.from_dict(handle).get_local_view(), expected)
    assert not any(path.exists() for path in files)


@pytest.mark.asyncio
async def test_the_route_rejects_embeddings_before_loading_any_media(
    serve_env: ServeTestEnv,
) -> None:
    server = serve_env.build_openai_server(AggConfig(role=ServerRole.MM_ENCODER))
    server.model = "test-model"
    server.allow_request_chat_template = False
    server.model_config = SimpleNamespace(model_type="qwen3_vl")
    server.multimodal_server_config = None
    server.generator = SimpleNamespace(generate_async=Mock())
    image_url = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    image_embeds = {"type": "image_embeds", "image_embeds": {"data": "AAAA"}}
    request = ChatCompletionRequest(
        model=server.model,
        messages=[{"role": "user", "content": [image_url, image_embeds]}],
        prompt_token_ids=[7, 8],
    )

    with (
        patch("tensorrt_llm.serve.chat_utils._load_request_media") as load,
        patch("tensorrt_llm.serve.chat_utils.async_load_base64_tensor_sized") as decode,
    ):
        response = await server.openai_mm_encoder(
            request,
            Request(
                {
                    "type": "http",
                    "headers": [],
                    "state": {"no_client_connection": True, "perf_metrics_records": []},
                }
            ),
        )

    assert response.status_code == 400
    assert "Cannot use multimodal embeddings as input" in bytes(response.body).decode()
    load.assert_not_awaited()
    decode.assert_not_awaited()
    server.generator.generate_async.assert_not_called()
