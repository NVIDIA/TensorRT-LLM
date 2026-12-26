# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio

import openai
import pytest
import requests

from tensorrt_llm.version import __version__ as VERSION

from ..model_paths import get_model_path
from .openai_server import RemoteOpenAIServer
from .utils import APP_TEST_CUDA_GRAPH_CONFIG


@pytest.fixture(scope="module",
                params=[("pytorch", False), ("pytorch", True)],
                ids=lambda p: f"{p[0]}-{'with' if p[1] else 'no'}_beam_search")
def backend_and_beam_search(request):
    return request.param


@pytest.fixture(scope="module")
def backend(backend_and_beam_search):
    return backend_and_beam_search[0]


@pytest.fixture(scope="module")
def enable_beam_search(backend_and_beam_search):
    return backend_and_beam_search[1]


@pytest.fixture(scope="module")
def model_name(backend):
    return "Qwen3/Qwen3-0.6B-Base"


@pytest.fixture(scope="module", params=["8"])
def max_batch_size(request):
    return request.param


@pytest.fixture(scope="module")
def max_beam_width(enable_beam_search):
    return 4 if enable_beam_search else 1


# Note: In the model Qwen3-0.6B-Base, "max_position_embeddings" is 32768,
# so the inferred max_seq_len is 32768.
@pytest.fixture(scope="module", params=["32768"])
def max_seq_len(request):
    return request.param


@pytest.fixture(scope="module")
def server(model_name: str, backend: str, max_batch_size: str, max_seq_len: str,
           enable_beam_search: bool, max_beam_width: int):
    model_path = get_model_path(model_name)
    args = ["--backend", f"{backend}"]
    if enable_beam_search:
        args.extend(["--max_beam_width", str(max_beam_width)])
    if max_batch_size is not None:
        args.extend(["--max_batch_size", max_batch_size])
    if max_seq_len is not None:
        args.extend(["--max_seq_len", max_seq_len])
    extra_config = {"cuda_graph_config": APP_TEST_CUDA_GRAPH_CONFIG}
    with RemoteOpenAIServer(model_path, args,
                            extra_config=extra_config) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def client(server: RemoteOpenAIServer):
    return server.get_client()


def test_version(server: RemoteOpenAIServer):
    version_url = server.url_for("version")
    response = requests.get(version_url)
    assert response.status_code == 200
    assert response.json()["version"] == VERSION


def test_health(server: RemoteOpenAIServer):
    health_url = server.url_for("health")
    response = requests.get(health_url)
    assert response.status_code == 200


def test_health_generate(server: RemoteOpenAIServer):
    health_generate_url = server.url_for("health_generate")
    response = requests.get(health_generate_url)
    assert response.status_code == 200


def test_model(client: openai.OpenAI, model_name: str):
    model = client.models.list().data[0]
    assert model.id == model_name.split('/')[-1]


def test_model_metadata(server: RemoteOpenAIServer):
    response = requests.get(server.url_for("v1", "models"))
    assert response.status_code == 200
    assert response.json()["data"][0]["metadata"] == {
        "speculative_config": None
    }


def test_tokenize(server: RemoteOpenAIServer):
    tokenize_url = server.url_for("_internal", "tokenize")

    # prompt path: encode raw text directly.
    prompt_resp = requests.post(tokenize_url, json={"prompt": "Hello, world!"})
    assert prompt_resp.status_code == 200
    prompt_body = prompt_resp.json()
    assert prompt_body["count"] == len(prompt_body["tokens"]) > 0

    # prompt is required; an empty body fails request-model validation. The
    # server's RequestValidationError handler renders that as 400 (not the
    # FastAPI default 422) to match the shared {"error": ...} envelope.
    assert requests.post(tokenize_url, json={}).status_code == 400


# reference: https://github.com/vllm-project/vllm/blob/44f990515b124272f87954fc763d90697d8aa1db/tests/entrypoints/openai/test_basic.py#L123
@pytest.mark.asyncio(loop_scope="module")
async def test_request_cancellation(server: RemoteOpenAIServer, model_name: str,
                                    enable_beam_search: bool, backend: str,
                                    max_beam_width: int) -> None:
    beam_search_args = {}
    if enable_beam_search:
        beam_search_args = dict(
            use_beam_search=True,
            n=1,
            best_of=max_beam_width,
        )

    # Send heavy generation load with short timeouts, then verify the server
    # cancels those requests and serves a follow-up request quickly.
    chat_input = [{"role": "user", "content": "Write a long story"}]

    # Warmup
    client = server.get_async_client()
    response = await client.chat.completions.create(messages=chat_input,
                                                    model=model_name,
                                                    max_tokens=16,
                                                    extra_body=beam_search_args)
    assert len(response.choices) == 1

    client = server.get_async_client(timeout=0.5, max_retries=3)
    tasks = []
    for _ in range(100):
        task = asyncio.create_task(
            client.chat.completions.create(
                messages=chat_input,
                model=model_name,
                max_tokens=10000,
                extra_body={
                    "min_tokens": 10000,
                    **beam_search_args,
                },
            ))
        tasks.append(task)

    done, pending = await asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED)

    # Make sure all requests were sent to the server and timed out
    # (We don't want to hide other errors like 400s that would invalidate this
    # test)
    assert len(pending) == 0
    for d in done:
        with pytest.raises(openai.APITimeoutError):
            d.result()

    # If the server had not cancelled all the other requests, then it would not
    # be able to respond to this one within the timeout
    client = server.get_async_client(timeout=5)
    response = await client.chat.completions.create(messages=chat_input,
                                                    model=model_name,
                                                    max_tokens=10,
                                                    extra_body=beam_search_args)

    assert len(response.choices) == 1
