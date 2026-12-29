# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the trtllm-serve post-processing hook.

Launches a real ``trtllm-serve`` with ``--post_processor_hook`` pointing at one of
the sample hooks in ``_postproc_hook_samples`` and asserts the client-visible
effect (rewrite / suppress / terminate) across the chat and completions
endpoints, streaming and non-streaming, covering both worker-pool modes
(in-proxy detok and worker-process detok, with terminate exercised on both).

The hooks are stateless and deterministic so assertions hold regardless of the
model's (non-deterministic) output:
  - UppercaseHook: every chunk is upper-cased  -> output == output.upper()
  - SuppressHook:  every chunk is withheld     -> output == ""
  - TerminateHook: first chunk terminates       -> output == "", stops early
"""

import os

import openai
import pytest

from ..model_paths import get_model_path
from .openai_server import RemoteOpenAIServer

pytestmark = pytest.mark.threadleak(enabled=False)

# Dotted import paths into the sample-hook module shipped alongside this test.
_HOOKS = {
    "uppercase": "_postproc_hook_samples.UppercaseHook",
    "suppress": "_postproc_hook_samples.SuppressHook",
    "terminate": "_postproc_hook_samples.TerminateHook",
}


# Representative (hook, num_postprocess_workers) pairs covering every hook
# behavior and both worker-pool modes, with terminate checked on both cancel paths.
_SERVER_SCENARIOS = [
    pytest.param(("uppercase", 0), id="uppercase-disable_processpool"),
    pytest.param(("suppress", 2), id="suppress-enable_processpool"),
    pytest.param(("terminate", 0), id="terminate-disable_processpool"),
    pytest.param(("terminate", 2), id="terminate-enable_processpool"),
]


@pytest.fixture(scope="module")
def model_name() -> str:
    return "Qwen3/Qwen3-0.6B"


@pytest.fixture(scope="module", params=_SERVER_SCENARIOS)
def hook_and_workers(request: pytest.FixtureRequest) -> tuple[str, int]:
    return request.param


@pytest.fixture(scope="module")
def hook(hook_and_workers: tuple[str, int]) -> str:
    return hook_and_workers[0]


@pytest.fixture(scope="module")
def num_postprocess_workers(hook_and_workers: tuple[str, int]) -> int:
    return hook_and_workers[1]


@pytest.fixture(scope="module")
def server(model_name: str, num_postprocess_workers: int, hook: str):
    model_path = get_model_path(model_name)
    args = [
        "--backend",
        "pytorch",
        # co-exist with other servers
        "--kv_cache_free_gpu_memory_fraction",
        "0.2",
        "--max_batch_size",
        "16",
        "--max_num_tokens",
        "1024",
        "--max_seq_len",
        "1024",
        "--num_postprocess_workers",
        f"{num_postprocess_workers}",
        "--post_processor_hook",
        _HOOKS[hook],
    ]
    extra_config = {"cuda_graph_config": {"batch_sizes": [1, 2, 4]}}
    # Make the sample-hook module importable by the server (and its postproc
    # worker) subprocesses.
    apps_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = apps_dir + os.pathsep + env.get("PYTHONPATH", "")
    with RemoteOpenAIServer(model_path, args, env=env, extra_config=extra_config) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def client(server: RemoteOpenAIServer):
    return server.get_client()


@pytest.fixture(scope="module")
def async_client(server: RemoteOpenAIServer):
    return server.get_async_client()


def _assert_text_matches_hook(hook: str, text: str):
    if hook == "uppercase":
        assert text == text.upper(), f"expected upper-cased text, got {text!r}"
    elif hook == "suppress":
        assert text == "", f"expected suppressed (empty) text, got {text!r}"
    elif hook == "terminate":
        assert text == "", f"expected terminated (empty) text, got {text!r}"
    else:
        raise AssertionError(f"unknown hook {hook}")


def test_completions_non_streaming(client: openai.OpenAI, model_name: str, hook: str):
    completion = client.completions.create(
        model=model_name,
        prompt="Hello, my name is",
        max_tokens=16,
        temperature=0.0,
    )
    text = completion.choices[0].text
    _assert_text_matches_hook(hook, text)
    if hook == "terminate":
        assert completion.choices[0].finish_reason == "stop"


def test_completions_detokenize_false_does_not_bypass_hook(
    client: openai.OpenAI, model_name: str, hook: str
):
    """A server-side hook is a guardrail and must run even when the client sets
    ``detokenize=false`` — that flag controls only the returned channel, not
    whether the hook executes."""
    completion = client.completions.create(
        model=model_name,
        prompt="Hello, my name is",
        max_tokens=16,
        temperature=0.0,
        extra_body={"detokenize": False},
    )
    choice = completion.choices[0]
    if hook == "terminate":
        # The terminate hook fires on the first chunk regardless of the text
        # channel, so the request stops early instead of running to max_tokens.
        # If detokenize=false bypassed the hook, this would be "length".
        assert choice.finish_reason == "stop"
        # The withheld content must not leak through the token-id channel that
        # detokenize=false returns.
        assert not choice.model_dump()["token_ids"]
    elif hook == "suppress":
        # detokenize=false returns token_ids; suppress must withhold them too.
        assert not choice.model_dump()["token_ids"]


@pytest.mark.asyncio(loop_scope="module")
async def test_completions_streaming(async_client: openai.AsyncOpenAI, model_name: str, hook: str):
    stream = await async_client.completions.create(
        model=model_name,
        prompt="Hello, my name is",
        max_tokens=16,
        temperature=0.0,
        stream=True,
    )
    text = ""
    finish_reason = None
    async for chunk in stream:
        token = chunk.choices[0].text
        if token:
            text += token
        if chunk.choices[0].finish_reason is not None:
            finish_reason = chunk.choices[0].finish_reason
    _assert_text_matches_hook(hook, text)
    if hook == "terminate":
        # The hook (not an empty generation) must have stopped the stream.
        assert finish_reason == "stop", (
            f"expected finish_reason 'stop' from terminate, got {finish_reason!r}"
        )


def test_chat_non_streaming(client: openai.OpenAI, model_name: str, hook: str):
    chat = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": "Hello, tell me a short story."}],
        max_tokens=16,
        temperature=0.0,
    )
    content = chat.choices[0].message.content or ""
    _assert_text_matches_hook(hook, content)
    if hook == "terminate":
        assert chat.choices[0].finish_reason == "stop"


@pytest.mark.asyncio(loop_scope="module")
async def test_chat_streaming(async_client: openai.AsyncOpenAI, model_name: str, hook: str):
    stream = await async_client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": "Hello, tell me a short story."}],
        max_tokens=16,
        temperature=0.0,
        stream=True,
    )
    content = ""
    finish_reason = None
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            content += delta
        if chunk.choices[0].finish_reason is not None:
            finish_reason = chunk.choices[0].finish_reason
    _assert_text_matches_hook(hook, content)
    if hook == "terminate":
        # The hook (not an empty generation) must have stopped the stream.
        assert finish_reason == "stop", (
            f"expected finish_reason 'stop' from terminate, got {finish_reason!r}"
        )
