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

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.runtime.kv_cache_hash import KV_CACHE_HASH_ALGO_V1, KV_CACHE_HASH_ALGO_V2
from tensorrt_llm.serve.openai_server import OpenAIServer, _restore_context_prompt

pytestmark = pytest.mark.cpu_only


def _make_server(*, max_batch_size=None, kv_cache_config=None, cache_transceiver_config=None):
    server = object.__new__(OpenAIServer)
    server.generator = SimpleNamespace(
        disaggregated_params=None,
        args=SimpleNamespace(
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            cache_transceiver_config=cache_transceiver_config,
        ),
    )
    return server


@pytest.mark.asyncio
async def test_context_worker_verifies_routed_ids_on_each_attempt():
    import msgspec

    from tensorrt_llm.serve.openai_client import _encode_request_body
    from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams

    server = _make_server()
    fingerprint = {
        "digest": "full",
        "text_digest": "text",
        "compared": {"tokenizer": {"complete": True}, "input_processor": "default"},
    }
    server._render_fingerprint = fingerprint
    info = json.loads((await server.get_server_info()).body)
    assert info["supports_prompt_fallback"] is True
    params = DisaggregatedParams(request_type="context_only", prompt_fallback=("hello", "text"))
    request = CompletionRequest(model="m", prompt=[11, 12], disaggregated_params=params)
    body = _encode_request_body(request)
    for local, expected in [
        (fingerprint, [11, 12]),
        (dict(fingerprint, text_digest="changed"), "hello"),
        (dict(fingerprint, compared={"tokenizer": {"complete": False}}), "hello"),
        (None, "hello"),
    ]:
        attempt = CompletionRequest.model_validate(msgspec.msgpack.decode(body))
        _restore_context_prompt(attempt, local)
        assert attempt.prompt == expected

    params.request_type = "generation_only"
    _restore_context_prompt(request, None)
    assert request.prompt == [11, 12]
    assert "prompt_fallback" not in DisaggregatedParams(request_type="context_only").model_dump()


@pytest.mark.asyncio
async def test_server_info_includes_effective_kv_cache_hash_algo():
    server = _make_server(kv_cache_config=KvCacheConfig())

    response = await server.get_server_info()
    content = json.loads(response.body)
    assert content["kv_cache_hash_algo"] == KV_CACHE_HASH_ALGO_V1

    server.generator.args.kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)
    response = await server.get_server_info()
    content = json.loads(response.body)
    assert content["kv_cache_hash_algo"] == KV_CACHE_HASH_ALGO_V1

    server.generator.args.kv_cache_config = KvCacheConfig(
        use_kv_cache_manager_v2=True, kv_cache_event_hash_algo=KV_CACHE_HASH_ALGO_V2
    )
    response = await server.get_server_info()
    content = json.loads(response.body)
    assert content["kv_cache_hash_algo"] == KV_CACHE_HASH_ALGO_V2


@pytest.mark.asyncio
async def test_server_info_includes_max_batch_size_for_router_normalization():
    server = _make_server(max_batch_size=256, kv_cache_config=KvCacheConfig())

    response = await server.get_server_info()
    content = json.loads(response.body)
    assert content["max_batch_size"] == 256


@pytest.mark.asyncio
async def test_server_info_omits_max_batch_size_when_none():
    server = _make_server(max_batch_size=None, kv_cache_config=KvCacheConfig())

    response = await server.get_server_info()
    content = json.loads(response.body)
    assert "max_batch_size" not in content


@pytest.mark.asyncio
async def test_server_info_includes_tokens_per_block_from_kv_cache_config():
    server = _make_server(kv_cache_config=KvCacheConfig(tokens_per_block=64))

    response = await server.get_server_info()
    content = json.loads(response.body)
    assert content["tokens_per_block"] == 64


@pytest.mark.asyncio
async def test_server_info_prefers_live_tokens_per_block():
    server = _make_server(kv_cache_config=KvCacheConfig(tokens_per_block=32))
    server.generator.get_kv_cache_capacity = Mock(return_value={"tokensPerBlock": 64})

    response = await server.get_server_info()

    content = json.loads(response.body)
    assert content["tokens_per_block"] == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [{}, RuntimeError("encode only")])
async def test_server_info_preserves_configured_tokens_per_block_on_live_lookup_failure(capacity):
    server = _make_server(kv_cache_config=KvCacheConfig(tokens_per_block=32))
    if isinstance(capacity, Exception):
        server.generator.get_kv_cache_capacity = Mock(side_effect=capacity)
    else:
        server.generator.get_kv_cache_capacity = Mock(return_value=capacity)

    response = await server.get_server_info()

    content = json.loads(response.body)
    assert content["tokens_per_block"] == 32


@pytest.mark.cpu_only
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transceiver", "expected"),
    [
        (None, "absent"),
        (CacheTransceiverConfig(), 60000),
        (CacheTransceiverConfig(transceiver_runtime="CPP", kv_transfer_timeout_ms=None), None),
    ],
    ids=["no_transceiver", "default", "null"],
)
async def test_server_info_reports_a_null_kv_transfer_timeout(transceiver, expected):
    """A null timeout is reported as null, so a pooled router can tell it from not reported."""
    server = _make_server(cache_transceiver_config=transceiver)

    content = json.loads((await server.get_server_info()).body)

    if expected == "absent":
        assert "kv_transfer_timeout_ms" not in content
    else:
        assert content["kv_transfer_timeout_ms"] == expected
