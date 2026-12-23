# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import List, Tuple

import openai
import pytest

from ..model_paths import get_model_path
from .openai_server import RemoteOpenAIServer

pytestmark = pytest.mark.threadleak(enabled=False)


@pytest.fixture(
    scope="module",
    params=[
        ("Qwen3/Qwen3-0.6B", "pytorch", False),
        ("Qwen3/Qwen3-0.6B", "pytorch", True),
    ],
    ids=lambda p: f"{p[0]}-{p[1]}-{'with' if p[2] else 'no'}_beam_search")
def model_name_and_backend_and_beam_search(request):
    return request.param


@pytest.fixture(scope="module")
def model_name(model_name_and_backend_and_beam_search) -> str:
    return model_name_and_backend_and_beam_search[0]


@pytest.fixture(scope="module")
def backend(model_name_and_backend_and_beam_search) -> str:
    return model_name_and_backend_and_beam_search[1]


@pytest.fixture(scope="module")
def enable_beam_search(model_name_and_backend_and_beam_search) -> bool:
    return model_name_and_backend_and_beam_search[2]


@pytest.fixture(scope="module")
def max_beam_width(enable_beam_search):
    return 2 if enable_beam_search else 1


@pytest.fixture(scope="module")
def server(model_name: str, backend: str, enable_beam_search: bool,
           max_beam_width: int):
    model_path = get_model_path(model_name)
    args = ["--backend", f"{backend}"]
    args.extend(["--max_beam_width", str(max_beam_width)])
    args.extend(["--max_batch_size", "2", "--max_seq_len", "1024"])
    args.extend(["--reasoning_parser", "qwen3"])
    with RemoteOpenAIServer(model_path, args) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def client(server: RemoteOpenAIServer) -> openai.OpenAI:
    return server.get_client()


def test_reasoning_parser(client: openai.OpenAI, model_name: str,
                          enable_beam_search: bool, max_beam_width: int):
    # The PyTorch backend fixes the beam width at startup, so each server runs
    # the request type that matches its beam width.
    messages = [{"role": "user", "content": "hi"}]
    extra_body = dict(use_beam_search=True) if enable_beam_search else None
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_completion_tokens=1000,
        temperature=0.0,
        n=max_beam_width,
        extra_body=extra_body,
    )

    assert len(resp.choices) == max_beam_width
    for resp_choice in resp.choices:
        assert len(resp_choice.message.content) > 0
        assert len(resp_choice.message.reasoning_content) > 0


@pytest.fixture(scope="module")
def async_client(server: RemoteOpenAIServer) -> openai.AsyncOpenAI:
    return server.get_async_client()


async def process_stream(
        stream: openai.AsyncStream) -> Tuple[List[str], List[str]]:
    content_chunks: List[str] = []
    reasoning_content_chunks: List[str] = []
    async for chunk in stream:
        assert len(chunk.choices) == 1
        choice = chunk.choices[0]
        delta = choice.delta.dict()
        content = delta.get("content", None)
        reasoning_content = delta.get("reasoning_content", None)
        if content:
            content_chunks.append(content)
        if reasoning_content:
            reasoning_content_chunks.append(reasoning_content)
    return (content_chunks, reasoning_content_chunks)


@pytest.mark.asyncio(loop_scope="module")
async def test_reasoning_parser_streaming(async_client: openai.AsyncOpenAI,
                                          model_name: str,
                                          enable_beam_search: bool):
    # The PyTorch backend fixes the beam width at startup, and this streaming
    # request does not use beam search.
    if enable_beam_search:
        pytest.skip("Beam search is not supported in this test case.")

    messages = [{"role": "user", "content": "hi"}]
    stream = await async_client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_completion_tokens=1000,
        temperature=0.0,
        stream=True,
    )

    content_chunks, reasoning_content_chunks = await process_stream(
        stream=stream)
    assert len(content_chunks) > 0
    assert len(reasoning_content_chunks) > 0

    stream = await async_client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_completion_tokens=2,
        temperature=0.0,
        stream=True,
    )

    content_chunks, reasoning_content_chunks = await process_stream(
        stream=stream)
    assert len(content_chunks) == 0
    if model_name.startswith("Qwen3"):
        # First token would be <think>
        assert len(reasoning_content_chunks) == 1
    else:
        # <think> is in chat template
        assert len(reasoning_content_chunks) == 2
