# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import copy
import inspect
import os
import random
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import aiohttp
import msgpack
import numpy as np
import pytest
from llmapi.apps.render_helpers import use_harmony_vocab
from utils.llm_data import llm_datasets_root, llm_models_root

from tensorrt_llm.llmapi.disagg_utils import RouterConfig, ServerRole
from tensorrt_llm.runtime.kv_cache_hash import (hash_v1_block_key,
                                                truncate_sha256_hash_to_int64)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    KVCacheEventManager, ReuseScope, sequence_to_blockchain_keys)
# yapf: disable
from tensorrt_llm.serve.openai_protocol import (ChatCompletionRequest,
                                                ChatCompletionToolsParam,
                                                CompletionRequest,
                                                ConversationParams,
                                                DisaggregatedParams,
                                                FunctionDefinition,
                                                ResponsesRequest)
from tensorrt_llm.serve.responses_utils import request_preprocess
from tensorrt_llm.serve.router import (CONVERSATION_CONTENT_STRIDE,
                                       COORDINATOR_SELECT_MAX_ATTEMPTS,
                                       KV_CACHE_HASH_ALGO_V1,
                                       KV_CACHE_HASH_ALGO_V2,
                                       KV_CACHE_HASH_ALGO_V2_SHA256_64,
                                       ROUTING_CONTENT_REQUIRED, BlockHashMixin,
                                       ConversationRouter,
                                       CoordinatorDelegatingRouter,
                                       KvCacheAwareRouter,
                                       KvCacheAwareServerState,
                                       LoadBalancingRouter, RoundRobinRouter,
                                       ServerPreparationPending,
                                       block_key_hasher, create_router,
                                       responses_request_text)

# yapf: enable

pytestmark = pytest.mark.cpu_only


def _kv_state(router: KvCacheAwareRouter,
              server: str) -> KvCacheAwareServerState:
    state = router._server_state[server]
    assert isinstance(state, KvCacheAwareServerState)
    return state


def test_native_block_key_hasher_matches_python_v1():
    """Native C++ BlockKeyHasher must be bit-exact with hash_v1_block_key.

    Covers single blocks and the chained per-block pattern used by
    BlockHashMixin._compute_block_hashes.
    """
    random.seed(0)
    for _ in range(500):
        n = random.choice([1, 2, 31, 32, 33, 64, 97])
        toks = [random.randint(0, 300000) for _ in range(n)]
        parent = random.choice([None, 0, random.randint(1, 2**64 - 1)])
        ref = hash_v1_block_key(toks,
                                parent_hash=0 if parent is None else parent)
        assert block_key_hasher(toks, parent) == ref

    # chained per-block (the real _compute_block_hashes pattern)
    toks = [random.randint(0, 300000) for _ in range(2000)]
    parent = None
    for t in range(0, len(toks) - 1, 32):
        t_end = min(t + 32, len(toks) - 1)
        h = block_key_hasher(toks[t:t_end], parent)
        assert h == hash_v1_block_key(
            toks[t:t_end], parent_hash=0 if parent is None else parent)
        parent = h


def _make_mock_aiohttp_session(return_value=None):
    """Create a mock aiohttp.ClientSession whose .post() returns canned JSON."""
    if return_value is None:
        return_value = []
    mock_response = mock.AsyncMock()
    mock_response.json = mock.AsyncMock(return_value=return_value)
    mock_ctx = mock.AsyncMock()
    mock_ctx.__aenter__ = mock.AsyncMock(return_value=mock_response)
    mock_ctx.__aexit__ = mock.AsyncMock(return_value=False)
    mock_session = mock.MagicMock(spec=aiohttp.ClientSession)
    mock_session.post = mock.MagicMock(return_value=mock_ctx)
    mock_session.get = mock.MagicMock(return_value=mock_ctx)
    mock_session.close = mock.AsyncMock()
    return mock_session


@pytest.mark.asyncio
async def test_coordinator_finish_retry_is_bounded():
    local_router = RoundRobinRouter(server_role=None, servers=["server1"])
    router = CoordinatorDelegatingRouter("http://coordinator", local_router,
                                         "generation")

    def _response(status, body):
        response = mock.AsyncMock()
        response.status = status
        response.read = mock.AsyncMock(
            return_value=msgpack.packb(body, use_bin_type=True))
        context = mock.AsyncMock()
        context.__aenter__ = mock.AsyncMock(return_value=response)
        context.__aexit__ = mock.AsyncMock(return_value=False)
        return context

    session = mock.MagicMock()
    session.post = mock.MagicMock(side_effect=[
        _response(503, {"error": "temporarily unavailable"}),
        _response(503, {"error": "temporarily unavailable"}),
        _response(503, {"error": "temporarily unavailable"}),
    ])
    session.close = mock.AsyncMock()
    router._session = session

    with mock.patch("tensorrt_llm.serve.router.asyncio.sleep",
                    new_callable=mock.AsyncMock) as sleep:
        await router._finish_async(123, True)

    assert session.post.call_count == 3
    assert sleep.await_count == 2
    assert all(call.kwargs["timeout"] == 5
               for call in session.post.call_args_list)


def _msgpack_response(status, body):
    """A mocked ``session.post(...)`` ctx manager over a msgpack body."""
    response = mock.AsyncMock()
    response.status = status
    response.read = mock.AsyncMock(
        return_value=msgpack.packb(body, use_bin_type=True))
    context = mock.AsyncMock()
    context.__aenter__ = mock.AsyncMock(return_value=response)
    context.__aexit__ = mock.AsyncMock(return_value=False)
    return context


def _delegating_router(
        content_required: bool = False) -> CoordinatorDelegatingRouter:
    """Build a delegated stateful router with an optional content-key roundtrip."""
    # Only stateful routers implement the coordinator's routing-key contract.
    router_type = ConversationRouter if content_required else LoadBalancingRouter
    local_router = router_type(server_role=None, servers=["server1"])
    return CoordinatorDelegatingRouter(
        "http://coordinator", local_router,
        "context" if content_required else "generation")


@pytest.mark.asyncio
async def test_coordinator_select_retries_transport_error():
    """A connection the coordinator closed first must not become a 500.

    Reusing a pooled connection the peer already closed fails instantly with
    BrokenPipeError/ConnectionResetError. /select is idempotent per req_id, so
    the blip is retried instead of failing a live request.
    """
    router = _delegating_router()

    session = mock.MagicMock()
    session.post = mock.MagicMock(side_effect=[
        aiohttp.ClientOSError(32, "Broken pipe"),
        _msgpack_response(200, {
            "server": "server1",
            "info": {}
        }),
    ])
    session.close = mock.AsyncMock()
    router._session = session

    with mock.patch("tensorrt_llm.serve.router.asyncio.sleep",
                    new_callable=mock.AsyncMock) as sleep:
        body = await router._post_select({"role": "generation"})

    assert body["server"] == "server1"
    assert session.post.call_count == 2
    assert sleep.await_count == 1


@pytest.mark.asyncio
async def test_coordinator_select_retry_is_bounded():
    router = _delegating_router()

    session = mock.MagicMock()
    session.post = mock.MagicMock(
        side_effect=aiohttp.ClientOSError(32, "Broken pipe"))
    session.close = mock.AsyncMock()
    router._session = session

    with mock.patch("tensorrt_llm.serve.router.asyncio.sleep",
                    new_callable=mock.AsyncMock):
        with pytest.raises(aiohttp.ClientOSError):
            await router._post_select({"role": "generation"})

    assert session.post.call_count == COORDINATOR_SELECT_MAX_ATTEMPTS


@pytest.mark.asyncio
async def test_coordinator_select_does_not_retry_error_status():
    """A placement failure is real -- retrying it would only hide the cause."""
    router = _delegating_router()

    session = mock.MagicMock()
    session.post = mock.MagicMock(
        side_effect=[_msgpack_response(503, {"error": "no servers"})])
    session.close = mock.AsyncMock()
    router._session = session

    with pytest.raises(ValueError, match="coordinator /select returned 503"):
        await router._post_select({"role": "generation"})

    assert session.post.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("selection_error",
                         [None, asyncio.TimeoutError, ValueError])
@pytest.mark.parametrize("content_required", [False, True])
async def test_cancelled_selection_finishes_once_after_settlement(
        selection_error: type[Exception] | None,
        content_required: bool) -> None:
    """Repeated cancellation cannot orphan selection or replace its routing ID."""
    router = _delegating_router(content_required)
    entered, release = asyncio.Event(), asyncio.Event()
    selection_tasks = []

    async def select(payload: dict) -> dict:
        if content_required and not isinstance(payload["routing_key"], dict):
            return {"server": None, "info": {ROUTING_CONTENT_REQUIRED: True}}
        selection_tasks.append(asyncio.current_task())
        entered.set()
        await release.wait()
        if selection_error is not None:
            raise selection_error("selection failed during cleanup")
        return {"server": "server1", "info": {}}

    router._post_select = mock.AsyncMock(side_effect=select)
    router.finish_request = mock.AsyncMock()
    request = CompletionRequest(
        model="m",
        prompt="hi",
        conversation_params=ConversationParams(conversation_id="conv-a"),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only"
            if content_required else "generation_only",
            disagg_request_id=123,
            ctx_request_id=123))
    pending = asyncio.create_task(router.get_next_server(request))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        pending.cancel("original cancellation")
        await asyncio.sleep(0)
        pending.cancel("second cancellation")
        await asyncio.sleep(0)
        assert not pending.done()
        assert not selection_tasks[0].done()
        router.finish_request.assert_not_awaited()
        # Cleanup must use the ID sent to /select, not mutable request state.
        request.disaggregated_params.ctx_request_id = 456
        request.disaggregated_params.disagg_request_id = 456
        release.set()
        done, _ = await asyncio.wait([pending], timeout=1)
        assert pending in done
        with pytest.raises(asyncio.CancelledError,
                           match="original cancellation"):
            await pending
        assert selection_tasks[0].done()
        assert not selection_tasks[0].cancelled()
        assert router._post_select.await_count == (2 if content_required else 1)
        router.finish_request.assert_awaited_once_with(request,
                                                       success=False,
                                                       req_id=123)
    finally:
        release.set()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_on_completion", [False, True])
@pytest.mark.parametrize("content_required", [False, True])
async def test_coordinator_selection_hands_off_or_cleans_up(
        cancel_on_completion: bool, content_required: bool) -> None:
    """Cancellation at completion releases placement; success hands it off."""
    router = _delegating_router(content_required)
    router.finish_request = mock.AsyncMock()

    async def select(payload: dict) -> dict:
        if content_required and not isinstance(payload["routing_key"], dict):
            return {"server": None, "info": {ROUTING_CONTENT_REQUIRED: True}}
        if cancel_on_completion:
            pending.cancel("cancel at completion")
        return {"server": "server1", "info": {}}

    router._post_select = mock.AsyncMock(side_effect=select)
    request = CompletionRequest(
        model="m",
        prompt="hi",
        conversation_params=ConversationParams(conversation_id="conv-a"))
    pending = asyncio.create_task(router.get_next_server(request, req_id=123))
    try:
        done, _ = await asyncio.wait([pending], timeout=1)
        assert pending in done
        assert router._post_select.await_count == (2 if content_required else 1)
        if cancel_on_completion:
            with pytest.raises(asyncio.CancelledError,
                               match="cancel at completion"):
                await pending
            router.finish_request.assert_awaited_once_with(request,
                                                           success=False,
                                                           req_id=123)
        else:
            assert await pending == ("server1", {})
            router.finish_request.assert_not_awaited()
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_coordinator_renew_posts_existing_request_id():
    router = _delegating_router()
    session = mock.MagicMock()
    session.post = mock.MagicMock(return_value=_msgpack_response(200, {}))
    session.close = mock.AsyncMock()
    router._session = session
    request = CompletionRequest(
        model="m",
        prompt="hi",
        disaggregated_params=DisaggregatedParams(request_type="generation_only",
                                                 ctx_request_id=123),
    )

    await router.renew_request(request)

    assert msgpack.unpackb(session.post.call_args.kwargs["data"],
                           raw=False) == {
                               "role": "generation",
                               "req_id": 123,
                           }


@pytest.mark.asyncio
async def test_coordinator_finish_queue_is_bounded():
    local_router = RoundRobinRouter(server_role=None, servers=["server1"])
    router = CoordinatorDelegatingRouter("http://coordinator", local_router,
                                         "generation")
    router._finish_queue = asyncio.Queue(maxsize=1)
    router._ensure_finish_workers = mock.Mock()

    request = mock.Mock()
    await router.finish_request(request, req_id=1)
    await router.finish_request(request, req_id=2)

    assert router._finish_queue.qsize() == 1
    assert router._dropped_finishes == 1


@pytest.mark.asyncio
async def test_mirror_servers_replaces_the_list_without_preparing():
    router = LoadBalancingRouter(server_role=None, servers=["a:1", "b:2"])
    router._fetch_server_info = mock.AsyncMock(
        side_effect=lambda server, timeout: {"name": server})
    await router.prepare_servers()

    new_list = ["b:2", "c:3"]
    await router.mirror_servers(new_list)

    assert router.servers == ["b:2", "c:3"]
    # The router must copy the list, not alias the caller's: mutating the
    # argument after the call must not leak into the router.
    assert router.servers is not new_list
    new_list.append("d:4")
    assert router.servers == ["b:2", "c:3"]
    assert router.prepared_servers == {"b:2"}
    # Server info of departed servers is dropped; survivors keep theirs.
    assert router._server_info == {"b:2": {"name": "b:2"}}
    fetched = [
        call.args[0] for call in router._fetch_server_info.await_args_list
    ]
    assert sorted(fetched) == ["a:1", "b:2"], \
        "mirror_servers must not prepare servers; the coordinator prepares them"
    # _on_servers_updated ran: the load-balancing state follows the new list.
    assert set(router._server_state) == {"b:2", "c:3"}


@pytest.mark.asyncio
async def test_mirror_servers_runs_the_update_callback_under_the_lock():
    router = LoadBalancingRouter(server_role=None, servers=["a:1"])
    locked_during_update = []

    def record_lock_state(old_servers, new_servers):
        locked_during_update.append(router._lock.locked())

    with mock.patch.object(router,
                           "_on_servers_updated",
                           side_effect=record_lock_state):
        await router.mirror_servers(["b:2"])

    assert locked_during_update == [True], \
        "mirror_servers must hold the router lock while it updates the list"


@pytest.mark.asyncio
async def test_mirror_servers_with_the_same_list_changes_nothing():
    router = LoadBalancingRouter(server_role=None, servers=["a:1", "b:2"])
    router._fetch_server_info = mock.AsyncMock(return_value={})
    await router.prepare_servers()
    prepared_before = router.prepared_servers

    with mock.patch.object(router, "_on_servers_updated") as on_updated:
        await router.mirror_servers(["a:1", "b:2"])

    on_updated.assert_not_called()
    assert router.prepared_servers == prepared_before


@pytest.mark.asyncio
async def test_delegating_router_sync_servers_uses_the_public_method():
    local = RoundRobinRouter(server_role=None, servers=["server1"])
    local.mirror_servers = mock.AsyncMock()
    router = CoordinatorDelegatingRouter("http://coordinator", local,
                                         "generation")

    await router.sync_servers(["x:1"])

    local.mirror_servers.assert_awaited_once_with(["x:1"])


@pytest.mark.asyncio
async def test_delegating_router_mirror_servers_reaches_the_wrapped_router():
    local = RoundRobinRouter(server_role=None, servers=["server1"])
    local.mirror_servers = mock.AsyncMock()
    router = CoordinatorDelegatingRouter("http://coordinator", local,
                                         "generation")

    await router.mirror_servers(["x:1"])

    local.mirror_servers.assert_awaited_once_with(["x:1"])
    # The wrapper must not grow a server list of its own.
    assert "_servers" not in vars(router)


def test_delegating_router_does_not_reach_into_the_wrapped_router():
    assert "._local._" not in inspect.getsource(CoordinatorDelegatingRouter), (
        "CoordinatorDelegatingRouter must use the wrapped router's public "
        "methods; add a public method on Router instead of reading or "
        "writing self._local._<private>")


@pytest.fixture(autouse=True)
def mock_aiohttp_session(request):
    """Auto-mock aiohttp.ClientSession so poll_events doesn't make real HTTP calls."""
    mock_session = _make_mock_aiohttp_session()
    with mock.patch('tensorrt_llm.serve.router.aiohttp.ClientSession',
                    return_value=mock_session):
        yield mock_session


# Mock class for metadata server
class MockMetadataServer:
    """Mock metadata server for testing router interactions"""

    def __init__(self):
        self.servers = {}
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            return self.servers.get(key)

    def put(self, key, value):
        with self.lock:
            self.servers[key] = value
            return True

    def remove(self, key):
        with self.lock:
            if key in self.servers:
                del self.servers[key]
                return True
            return False

    def add_server(self, key, url):
        with self.lock:
            self.servers[key] = url
            return True

    def keys(self, prefix=""):
        with self.lock:
            return [k for k in self.servers.keys() if k.startswith(prefix)]


@pytest.fixture
def servers():
    return ["server1", "server2", "server3"]


def get_prompt_lengths():
    return [100, 500, 10, 400, 2000, 100]


@pytest.fixture
def context_requests():

    prompt_lengths = get_prompt_lengths()
    # Create multiple CompletionRequest objects with different prompts
    return [
        CompletionRequest(model="TinyLlama",
                          prompt=["the " * length],
                          disaggregated_params=DisaggregatedParams(
                              request_type="context_only",
                              first_gen_tokens=[1000],
                              ctx_request_id=str(index),
                              encoded_opaque_state=None,
                              draft_tokens=None))
        for index, length in enumerate(prompt_lengths)
    ]


@pytest.fixture
def chat_context_requests():

    prompt_lengths = get_prompt_lengths()
    # Create multiple ChatCompletionRequest objects with different prompts
    return [
        ChatCompletionRequest(messages=[{
            "role": "user",
            "content": "the " * length
        }],
                              model="TinyLlama",
                              disaggregated_params=DisaggregatedParams(
                                  request_type="context_only",
                                  first_gen_tokens=[1000],
                                  ctx_request_id=str(index),
                                  encoded_opaque_state=None,
                                  draft_tokens=None))
        for index, length in enumerate(prompt_lengths)
    ]


@pytest.fixture
def gen_requests():

    prompt_lengths = get_prompt_lengths()
    # Create multiple ChatCompletionRequest objects with different prompts
    return [
        CompletionRequest(model="TinyLlama",
                          prompt=["the " * length],
                          disaggregated_params=DisaggregatedParams(
                              request_type="generation_only",
                              first_gen_tokens=[1000],
                              ctx_request_id=str(index),
                              encoded_opaque_state=None,
                              draft_tokens=None))
        for index, length in enumerate(prompt_lengths)
    ]


@pytest.fixture
def chat_gen_requests():

    prompt_lengths = get_prompt_lengths()

    # Create multiple ChatCompletionRequest objects with different prompts
    return [
        ChatCompletionRequest(messages=[{
            "role": "user",
            "content": "the " * length
        }],
                              model="TinyLlama",
                              disaggregated_params=DisaggregatedParams(
                                  request_type="generation_only",
                                  first_gen_tokens=[1000],
                                  ctx_request_id=str(index),
                                  encoded_opaque_state=None,
                                  draft_tokens=None))
        for index, length in enumerate(prompt_lengths)
    ]


@pytest.mark.asyncio
async def test_round_robin_router(servers, context_requests):
    router = RoundRobinRouter(server_role=None, servers=servers)
    server_sequence = [(await router.get_next_server(req))[0]
                       for req in context_requests]
    assert server_sequence == [
        "server1", "server2", "server3", "server1", "server2", "server3"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("requests_fixture", [
    "context_requests", "chat_context_requests", "gen_requests",
    "chat_gen_requests"
])
async def test_request_balancing_router(servers, requests_fixture, request):
    router = LoadBalancingRouter(server_role=None,
                                 servers=servers,
                                 use_tokens=False)
    requests = request.getfixturevalue(requests_fixture)

    # First 3 requests: all servers start at 0 load, each gets a unique server
    assigned = {}
    for i in range(3):
        server, _ = await router.get_next_server(requests[i])
        assigned[i] = server
    assert len(set(assigned.values())) == 3, "All 3 servers should be used"

    # Finish 3rd request — its server drops to 0 (uniquely least loaded)
    await router.finish_request(requests[2])
    server, _ = await router.get_next_server(requests[3])
    assert server == assigned[2]

    # Finish 2nd request — its server drops to 0 (uniquely least loaded)
    await router.finish_request(requests[1])
    server, _ = await router.get_next_server(requests[4])
    assert server == assigned[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("requests_fixture", ["context_requests"])
async def test_tokens_balancing_router(servers, requests_fixture, request):
    router = LoadBalancingRouter(server_role=None,
                                 servers=servers,
                                 use_tokens=True)
    requests = request.getfixturevalue(requests_fixture)

    # prompt_lengths = [100, 500, 10, 400, 2000, 100]
    server_sequence = [(await router.get_next_server(req))[0]
                       for req in requests]

    # Steps 0-1: tied loads → implementation-defined assignment.
    # Step 2+: unique least-loaded → deterministic relative to steps 0-1.
    s0, s1, s2 = server_sequence[0], server_sequence[1], server_sequence[2]
    assert len({s0, s1, s2}) == 3, "All 3 servers should be used"

    # After step 2: s0=100, s1=500, s2=10
    # Step 3: s2 uniquely least (10 < 100 < 500)
    assert server_sequence[3] == s2

    # After step 3: s0=100, s1=500, s2=410
    # Step 4: s0 uniquely least (100 < 410 < 500)
    assert server_sequence[4] == s0

    # After step 4: s0=2100, s1=500, s2=410
    # Step 5: s2 uniquely least (410 < 500 < 2100)
    assert server_sequence[5] == s2

    # Finish 5th request (2000 tokens on s0)
    await router.finish_request(requests[4])
    server, _ = await router.get_next_server(requests[4])

    # After finish: s0=100, s1=500, s2=510 → s0 uniquely least
    assert server == s0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requests_fixture",
    ["chat_context_requests", "gen_requests", "chat_gen_requests"])
async def test_gen_tokens_balancing_router(servers, requests_fixture, request):
    router = LoadBalancingRouter(server_role=None,
                                 servers=servers,
                                 use_tokens=True)
    requests = request.getfixturevalue(requests_fixture)

    # Should throw an error if trying to use tokens load balancing with gen-only requests or chat completion requests
    with pytest.raises(ValueError):
        await router.get_next_server(requests[0])


def test_v2_sha256_block_hashes_match_kv_cache_manager_v2(servers):
    tokens_per_block = 4
    token_lists = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=tokens_per_block)

    block_hashes = router._compute_block_hashes(token_lists,
                                                hash_algo=KV_CACHE_HASH_ALGO_V2)
    expected_block_hashes = [
        block_key.hex()
        for token_block, block_key in sequence_to_blockchain_keys(
            tokens_per_block, ReuseScope(), token_lists[0][:-1]) if token_block
    ]

    assert block_hashes == [expected_block_hashes]


def test_v2_sha256_64_block_hashes_match_truncated_kv_cache_manager_v2(servers):
    tokens_per_block = 4
    token_lists = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=tokens_per_block)

    block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64)
    expected_block_hashes = [
        truncate_sha256_hash_to_int64(block_key)
        for token_block, block_key in sequence_to_blockchain_keys(
            tokens_per_block, ReuseScope(), token_lists[0][:-1]) if token_block
    ]

    assert block_hashes == [expected_block_hashes]
    assert all(isinstance(block_hash, int) for block_hash in block_hashes[0])


@pytest.mark.parametrize("cache_salt", ["", "tenant-a", "租户", "a\0b"])
def test_cache_aware_router_block_hashes_include_cache_salt(
        servers, cache_salt):
    tokens_per_block = 4
    cache_salt_id = KVCacheEventManager._hash_cache_salt(cache_salt)
    token_lists = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=tokens_per_block)

    salted_v1_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V1, cache_salt=cache_salt)
    expected_v1_block_hashes = []
    parent_hash = None
    for t in range(0, len(token_lists[0]) - 1, tokens_per_block):
        t_end = min(t + tokens_per_block, len(token_lists[0]) - 1)
        parent_hash = hash_v1_block_key(
            token_lists[0][t:t_end],
            parent_hash=0 if parent_hash is None else parent_hash,
            cache_salt_id=cache_salt_id)
        expected_v1_block_hashes.append(parent_hash)

    salted_v2_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2, cache_salt=cache_salt)
    reuse_scope = ReuseScope(salt=cache_salt)
    expected_v2_block_hashes = [
        block_key.hex()
        for token_block, block_key in sequence_to_blockchain_keys(
            tokens_per_block, reuse_scope, token_lists[0][:-1]) if token_block
    ]

    salted_v2_64_block_hashes = router._compute_block_hashes(
        token_lists,
        hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64,
        cache_salt=cache_salt)
    expected_v2_64_block_hashes = [
        truncate_sha256_hash_to_int64(block_key)
        for token_block, block_key in sequence_to_blockchain_keys(
            tokens_per_block, reuse_scope, token_lists[0][:-1]) if token_block
    ]

    assert salted_v1_block_hashes == [expected_v1_block_hashes]
    assert salted_v2_block_hashes == [expected_v2_block_hashes]
    assert salted_v2_64_block_hashes == [expected_v2_64_block_hashes]
    assert salted_v1_block_hashes != router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert salted_v2_block_hashes != router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2)
    assert salted_v2_64_block_hashes != router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64)


@pytest.mark.asyncio
async def test_kv_cache_aware_server_state_uses_hash_algo():
    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                tokens_per_block=tokens_per_block)
    v1_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V1)
    v2_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2)
    v2_64_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64)
    state = KvCacheAwareServerState("server1",
                                    tokens_per_block=tokens_per_block)

    state.update_with_events([{
        "event_id": 0,
        "hash_algo": KV_CACHE_HASH_ALGO_V2,
        "data": {
            "type":
            "stored",
            "parent_hash":
            None,
            "blocks": [{
                "block_hash": block_hash
            } for block_hash in v2_block_hashes[0]],
        },
    }])

    assert state.hash_algo == KV_CACHE_HASH_ALGO_V2
    assert await state.matched_tokens(v2_block_hashes,
                                      hash_algo=KV_CACHE_HASH_ALGO_V2) == 8
    assert await state.matched_tokens(v1_block_hashes,
                                      hash_algo=KV_CACHE_HASH_ALGO_V1) == 0
    state.add_blocks(["manual-v2-block"])
    assert state.hash_algo == KV_CACHE_HASH_ALGO_V2
    assert await state.matched_tokens([["manual-v2-block"]],
                                      hash_algo=KV_CACHE_HASH_ALGO_V2) == 4
    assert await state.matched_tokens([["manual-v2-block"]],
                                      hash_algo=KV_CACHE_HASH_ALGO_V1) == 0
    state.remove_blocks(["manual-v2-block"])
    assert await state.matched_tokens([["manual-v2-block"]],
                                      hash_algo=KV_CACHE_HASH_ALGO_V2) == 0

    state.update_with_events([{
        "event_id": 1,
        "hash_algo": KV_CACHE_HASH_ALGO_V2_SHA256_64,
        "data": {
            "type":
            "stored",
            "parent_hash":
            None,
            "blocks": [{
                "block_hash": block_hash
            } for block_hash in v2_64_block_hashes[0]],
        },
    }])

    assert state.hash_algo == KV_CACHE_HASH_ALGO_V2_SHA256_64
    assert await state.matched_tokens(
        v2_64_block_hashes, hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64) == 8


@pytest.mark.asyncio
async def test_kv_cache_aware_router_routes_to_v2_server(servers):
    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block)
    v2_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2)
    v2_server = servers[1]
    _kv_state(router, v2_server).update_with_events([{
        "event_id": 0,
        "hash_algo": KV_CACHE_HASH_ALGO_V2,
        "data": {
            "type":
            "stored",
            "parent_hash":
            None,
            "blocks": [{
                "block_hash": block_hash
            } for block_hash in v2_block_hashes[0]],
        },
    }])

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)
    await router.finish_request(request)

    assert server == v2_server
    assert info["hash_algo"] == KV_CACHE_HASH_ALGO_V2
    assert info["block_hashes"] == v2_block_hashes
    assert info["matches"] == [0, 8, 0]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_routes_with_cache_salt(servers):

    class SaltedRequest:
        model = "TinyLlama"
        cache_salt = "tenant-a"

        def __init__(self, prompt):
            self.prompt = prompt

    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block)
    for server in servers:
        router._server_info[server] = {
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2
        }

    salted_block_hashes = router._compute_block_hashes(
        token_lists,
        hash_algo=KV_CACHE_HASH_ALGO_V2,
        cache_salt=SaltedRequest.cache_salt)
    unsalted_block_hashes = router._compute_block_hashes(
        token_lists, hash_algo=KV_CACHE_HASH_ALGO_V2)
    salted_server = servers[1]
    _kv_state(router, salted_server).update_with_events([{
        "event_id": 0,
        "hash_algo": KV_CACHE_HASH_ALGO_V2,
        "data": {
            "type":
            "stored",
            "parent_hash":
            None,
            "blocks": [{
                "block_hash": block_hash
            } for block_hash in salted_block_hashes[0]],
        },
    }])

    request = SaltedRequest(prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)
    await router.finish_request(request)

    assert salted_block_hashes != unsalted_block_hashes
    assert server == salted_server
    assert info["hash_algo"] == KV_CACHE_HASH_ALGO_V2
    assert info["block_hashes"] == salted_block_hashes
    assert info["matches"] == [0, 8, 0]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_uses_server_info_hash_algo(servers):
    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=[servers[0]],
                                tokens_per_block=tokens_per_block)
    # _prepare_server seeds server state from the handshake; simulate it here.
    router._server_info[servers[0]] = {
        "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2
    }
    _kv_state(router, servers[0]).set_hash_algo(KV_CACHE_HASH_ALGO_V2)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)
    await router.finish_request(request)

    assert server == servers[0]
    assert info["hash_algo"] == KV_CACHE_HASH_ALGO_V2
    assert _kv_state(router, servers[0]).hash_algo == KV_CACHE_HASH_ALGO_V2


@pytest.mark.asyncio
async def test_kv_cache_aware_router_finish_request_polls_events(servers):

    class MockPostResponse:

        def __init__(self, events):
            self._events = events

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            pass

        async def json(self):
            return self._events

    class MockSession:

        def __init__(self, events):
            self._events = events
            self.post_url = None

        def post(self, url):
            self.post_url = url
            return MockPostResponse(self._events)

    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=[servers[0]],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block)
    block_hashes = router._compute_block_hashes(token_lists,
                                                hash_algo=KV_CACHE_HASH_ALGO_V1)
    events = [{
        "event_id": 0,
        "hash_algo": KV_CACHE_HASH_ALGO_V1,
        "data": {
            "type":
            "stored",
            "parent_hash":
            None,
            "blocks": [{
                "block_hash": block_hash
            } for block_hash in block_hashes[0]],
        },
    }]
    session = MockSession(events)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    await router.get_next_server(request)
    await router.finish_request(request, session)
    # Poll runs in a background task; await it before asserting.
    await _kv_state(router, servers[0])._poll_task

    assert session.post_url == f"http://{servers[0]}/kv_cache_events"
    assert await _kv_state(router, servers[0]).matched_tokens(
        block_hashes, hash_algo=KV_CACHE_HASH_ALGO_V1) == 8


@pytest.mark.asyncio
async def test_kv_cache_aware_router_finish_request_decrements_on_poll_error(
        servers):

    class FailingSession:

        def post(self, url):
            raise RuntimeError(f"failed to post to {url}")

    tokens_per_block = 4
    token_lists = [[1000, 1001, 1002, 1003, 1004]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=[servers[0]],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    await router.get_next_server(request)
    assert _kv_state(router, servers[0]).num_active_requests() == 1

    await router.finish_request(request, FailingSession())

    assert _kv_state(router, servers[0]).num_active_requests() == 0
    assert id(request) not in router._req_routing_table


def test_kv_cache_aware_server_state_add_blocks_set_update_fast_path():
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    state.set_hash_algo(KV_CACHE_HASH_ALGO_V1)

    state.add_blocks([1, 2, 3], hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {1, 2, 3}

    state.add_blocks((h for h in [4, 5]), hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {1, 2, 3, 4, 5}

    state.add_blocks([1, 1, 2], hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {1, 2, 3, 4, 5}

    state.add_blocks([], hash_algo=KV_CACHE_HASH_ALGO_V1)
    state.add_blocks(iter([]), hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {1, 2, 3, 4, 5}


@pytest.mark.asyncio
async def test_kv_cache_aware_server_state_schedule_poll_coalesces():
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    ready = asyncio.Event()

    async def slow_poll(session=None):
        await ready.wait()

    with mock.patch.object(state, "poll_and_update", side_effect=slow_poll):
        state.schedule_poll_and_update(session=None)
        first_task = state._poll_task
        state.schedule_poll_and_update(session=None)
        assert state._poll_task is first_task
        ready.set()
        await first_task


@pytest.mark.asyncio
async def test_kv_cache_aware_server_state_schedule_poll_relaunches_after_done(
):
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    calls = 0

    async def fake_poll(session=None):
        nonlocal calls
        calls += 1

    with mock.patch.object(state, "poll_and_update", side_effect=fake_poll):
        state.schedule_poll_and_update(session=None)
        await state._poll_task
        first_task = state._poll_task
        state.schedule_poll_and_update(session=None)
        await state._poll_task
        assert state._poll_task is not first_task

    assert calls == 2


@pytest.mark.asyncio
async def test_kv_cache_aware_server_state_schedule_poll_rearms_pending():
    # A poll requested while one is in flight must re-run once more so the last
    # finish_request can never strand its events behind a coalesced poll.
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_poll(session=None):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    with mock.patch.object(state, "poll_and_update", side_effect=slow_poll):
        state.schedule_poll_and_update(session=None)
        await started.wait()  # first poll is now actually in flight
        started.clear()
        # Second request arrives while the first poll is still blocked.
        state.schedule_poll_and_update(session=None)
        release.set()
        await state._poll_task

    assert calls == 2


@pytest.mark.asyncio
async def test_kv_cache_aware_server_state_cancel_poll_task():
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    started = asyncio.Event()

    async def blocking_poll(session=None):
        started.set()
        await asyncio.Event().wait()

    with mock.patch.object(state, "poll_and_update", side_effect=blocking_poll):
        state.schedule_poll_and_update(session=None)
        await started.wait()
        await state.cancel_poll_task()

    assert state._poll_task is None
    assert state._poll_pending is False


@pytest.mark.asyncio
@pytest.mark.parametrize("race",
                         ["removed_before_encoding", "replaced_while_scoring"])
async def test_protected_kv_placement_loses_admission(
        monkeypatch: pytest.MonkeyPatch, race: str) -> None:
    """Revoking admission mid-selection does not place or charge the request."""
    router = KvCacheAwareRouter(ServerRole.CONTEXT,
                                tokens_per_block=4,
                                require_context_cancellation=True)
    server = "ctx:8000"
    request = CompletionRequest(model="m", prompt=[1, 2, 3, 4])
    monkeypatch.setattr(
        router, "_fetch_server_info",
        mock.AsyncMock(
            return_value={
                "supports_logical_context_cancellation": True,
                "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V1,
                "tokens_per_block": 4,
            }))
    try:
        assert await router.add_server(server, registration_id="old")
        old = router._server_state[server]
        assert isinstance(old, KvCacheAwareServerState)
        with monkeypatch.context() as patch:
            if race == "removed_before_encoding":
                loop = asyncio.get_running_loop()
                cache_salt = router._get_request_cache_salt

                def retire_before_hash_lookup(
                        req: CompletionRequest) -> str | None:
                    asyncio.run_coroutine_threadsafe(
                        router.remove_server(server), loop).result(5)
                    return cache_salt(req)

                patch.setattr(router, "_get_request_cache_salt",
                              retire_before_hash_lookup)
            else:

                async def replace_before_charge(_hashes: list,
                                                _algo: str) -> int:
                    assert await router.add_server(server,
                                                   registration_id="new")
                    return 0

                patch.setattr(old, "matched_tokens", replace_before_charge)
            with pytest.raises(ServerPreparationPending):
                await router.get_next_server(request)
        assert not router._req_routing_table and not router._request_load_state
        assert not router._pending_routed_blocks
        assert old.num_active_requests() == 0
        if race == "removed_before_encoding":
            assert await router.add_server(server, registration_id="new")
        assert router._server_state[server] is not old
        with pytest.raises(ValueError, match="after excluding"):
            await router.get_next_server(request, exclude_server=server)
        assert (await router.get_next_server(request))[0] == server
        await router.finish_request(request, success=False)
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_kv_cache_aware_remove_stops_only_departed_poll(
        mock_aiohttp_session: aiohttp.ClientSession) -> None:
    """Removal cancels a real poll task without awaiting it under the router lock."""
    router = KvCacheAwareRouter(server_role=None,
                                servers=["removed", "retained"],
                                tokens_per_block=32)
    removed = router._server_state["removed"]
    retained = router._server_state["retained"]
    entered_removed, entered_retained = asyncio.Event(), asyncio.Event()
    release, cancelled = asyncio.Event(), asyncio.Event()
    tasks = []

    async def removed_events(
            _session: aiohttp.ClientSession) -> list[dict[str, object]]:
        """Hold the real poll and acquire the router lock during its cancellation."""
        entered_removed.set()
        try:
            await release.wait()
            return [{"type": "stored", "blocks": [{"block_hash": 10}]}]
        finally:
            # Awaiting this task while holding the router lock would deadlock.
            async with router._lock:
                cancelled.set()

    async def retained_events(
            _session: aiohttp.ClientSession) -> list[dict[str, object]]:
        """Keep the retained worker's poll pending until the test releases it."""
        entered_retained.set()
        await release.wait()
        return [{"type": "stored", "blocks": [{"block_hash": 20}]}]

    try:
        with mock.patch.object(removed, "poll_events", side_effect=removed_events) as removed_poll, \
                mock.patch.object(retained, "poll_events", side_effect=retained_events):
            removed.schedule_poll_and_update(mock_aiohttp_session)
            retained.schedule_poll_and_update(mock_aiohttp_session)
            tasks = [removed._poll_task, retained._poll_task]
            await asyncio.wait_for(asyncio.gather(entered_removed.wait(),
                                                  entered_retained.wait()),
                                   timeout=1)
            # An already coalesced refresh must not restart the departed poll.
            removed.schedule_poll_and_update(mock_aiohttp_session)
            await asyncio.wait_for(router.remove_server("removed"), timeout=1)
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            done, _ = await asyncio.wait({tasks[0]}, timeout=1)
            assert tasks[0] in done
            assert tasks[0].cancelled()
            assert removed._poll_pending is False
            assert router._server_state == {"retained": retained}
            assert retained._poll_task is tasks[1]
            assert not tasks[1].done()
            release.set()
            await asyncio.wait_for(tasks[1], timeout=1)
            assert removed_poll.await_count == 1
            assert removed._block_table(KV_CACHE_HASH_ALGO_V1) == set()
            assert retained._block_table(KV_CACHE_HASH_ALGO_V1) == {20}
    finally:
        release.set()
        await removed.cancel_poll_task()
        await router.close()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_kv_cache_aware_server_state_remove_blocks_silent_on_missing():
    state = KvCacheAwareServerState("server-x", tokens_per_block=4)
    state.add_blocks([10, 20, 30], hash_algo=KV_CACHE_HASH_ALGO_V1)

    state.remove_blocks([20, 99, 100], hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {10, 30}

    state.remove_blocks([777, 888], hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {10, 30}

    state.remove_blocks((h for h in [10]), hash_algo=KV_CACHE_HASH_ALGO_V1)
    assert state._block_table(KV_CACHE_HASH_ALGO_V1) == {30}


@pytest.mark.asyncio
async def test_kv_cache_aware_router_applies_blocks_after_successful_finish(
        servers):
    tokens_per_block = 4
    token_lists = [[2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block,
                                track_routed_blocks=True)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)
    flat_expected = [h for hl in info["block_hashes"] for h in hl]
    hash_algo = info["hash_algo"]

    assert await _kv_state(router,
                           server).matched_tokens(info["block_hashes"],
                                                  hash_algo=hash_algo) == 0

    await router.finish_request(request)

    assert _kv_state(router,
                     server)._block_table(hash_algo).issuperset(flat_expected)
    assert await _kv_state(router,
                           server).matched_tokens(info["block_hashes"],
                                                  hash_algo=hash_algo) == 8


@pytest.mark.asyncio
async def test_kv_cache_aware_router_routed_blocks_disabled_skips_pending(
        servers):
    tokens_per_block = 4
    token_lists = [[3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block,
                                track_routed_blocks=False)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)

    await router.finish_request(request)

    assert await _kv_state(router, server).matched_tokens(
        info["block_hashes"], hash_algo=info["hash_algo"]) == 0


@pytest.mark.asyncio
async def test_kv_cache_aware_router_discards_routed_blocks_on_failure(servers):
    tokens_per_block = 4
    token_lists = [[4000, 4001, 4002, 4003, 4004, 4005, 4006, 4007, 4008]]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=tokens_per_block,
                                track_routed_blocks=True)

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    server, info = await router.get_next_server(request)
    assert await _kv_state(router, server).matched_tokens(
        info["block_hashes"], hash_algo=info["hash_algo"]) == 0

    await router.finish_request(request, success=False)

    assert await _kv_state(router, server).matched_tokens(
        info["block_hashes"], hash_algo=info["hash_algo"]) == 0


@pytest.mark.asyncio
async def test_kv_cache_aware_router_load_cap_excludes_overloaded(servers):
    tokens_per_block = 4
    token_lists = [[5000] * 16]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=10,
                                tokens_per_block=tokens_per_block,
                                load_cap=0.8)
    router._server_state[servers[0]]._num_active_requests = 9
    router._server_state[servers[1]]._num_active_requests = 9
    router._server_state[servers[2]]._num_active_requests = 1

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    chosen, _ = await router.get_next_server(request)
    assert chosen == servers[2]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_load_cap_fallback_when_all_overloaded(
        servers):
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=10,
                                tokens_per_block=4,
                                load_cap=0.5)
    router._server_state[servers[0]]._num_active_requests = 8
    router._server_state[servers[1]]._num_active_requests = 6
    router._server_state[servers[2]]._num_active_requests = 9

    request = CompletionRequest(model="TinyLlama", prompt=[[100] * 16])
    chosen, _ = await router.get_next_server(request)
    assert chosen == servers[1]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_load_weight_scales_load_penalty(servers):
    tokens_per_block = 4
    token_lists = [[6000] * 16]
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=10,
                                tokens_per_block=tokens_per_block,
                                load_weight=5.0,
                                load_cap=1.0)
    block_hashes = router._compute_block_hashes(token_lists)
    _kv_state(router,
              servers[0]).add_blocks([h for hl in block_hashes for h in hl])
    router._server_state[servers[0]]._num_active_requests = 7
    router._server_state[servers[1]]._num_active_requests = 1
    router._server_state[servers[2]]._num_active_requests = 1

    request = CompletionRequest(model="TinyLlama",
                                prompt=copy.deepcopy(token_lists))
    chosen, _ = await router.get_next_server(request)
    assert chosen != servers[0]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_warns_on_tpb_mismatch_divisible(
):
    # router=32, worker=64: 64 % 32 == 0 → warning only, server stays ready
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 64, "kv_cache_hash_algo": "v1_block_key"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    assert "server-a" in router._prepared_ready_servers
    assert router._server_info["server-a"]["tokens_per_block"] == 64


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_raises_on_tpb_not_divisible(
):
    # router=32, worker=48: 48 % 32 != 0 → RuntimeError, server removed
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 48, "kv_cache_hash_algo": "v1_block_key"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        with pytest.raises(RuntimeError, match="not divisible"):
            await router._prepare_server("server-a")

    assert "server-a" not in router._prepared_ready_servers
    assert "server-a" not in router._server_info


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_keeps_on_tpb_match():
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 32, "kv_cache_hash_algo": "v1_block_key"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    assert "server-a" in router._prepared_ready_servers
    assert router._server_info["server-a"]["tokens_per_block"] == 32


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_keeps_when_worker_omits_tpb(
):
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"kv_cache_hash_algo": "v1_block_key"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    assert "server-a" in router._prepared_ready_servers


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_adopts_worker_tpb_when_unset(
):
    router = KvCacheAwareRouter(server_role=None, servers=["server-a"])
    assert router._tpb_auto is True
    assert router._tokens_per_block == 32

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 128, "kv_cache_hash_algo": "v1_block_key"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    assert "server-a" in router._prepared_ready_servers
    assert router._tokens_per_block == 128
    assert router._tpb_auto is False


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_tpb", [32, 64, 128])
async def test_kv_cache_aware_router_auto_tpb_equals_worker(worker_tpb):
    router = KvCacheAwareRouter(server_role=None, servers=["server-a"])

    async def fake_fetch(server, timeout):
        return {
            "tokens_per_block": worker_tpb,
            "kv_cache_hash_algo": "v1_block_key"
        }

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    assert router._tokens_per_block == worker_tpb
    assert "server-a" in router._prepared_ready_servers


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_warns_on_missing_algo():
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 32}

    with mock.patch("tensorrt_llm.serve.router.logger") as mock_logger:
        with mock.patch.object(router,
                               "_fetch_server_info",
                               side_effect=fake_fetch):
            await router._prepare_server("server-a")

    assert "server-a" in router._prepared_ready_servers
    assert any("did not expose kv_cache_hash_algo" in str(call.args[0])
               for call in mock_logger.warning.call_args_list)
    assert router._get_server_hash_algo("server-a") == KV_CACHE_HASH_ALGO_V1


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_raises_on_unknown_algo():
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {"tokens_per_block": 32, "kv_cache_hash_algo": "bogus_algo"}

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        with pytest.raises(RuntimeError, match="Unknown kv_cache_hash_algo"):
            await router._prepare_server("server-a")

    assert "server-a" not in router._prepared_ready_servers
    assert "server-a" not in router._server_info


@pytest.mark.asyncio
async def test_kv_cache_aware_router_prepare_server_persists_algo_for_lock_free_read(
):
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server-a"],
                                tokens_per_block=32)

    async def fake_fetch(server, timeout):
        return {
            "tokens_per_block": 32,
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2,
        }

    with mock.patch.object(router, "_fetch_server_info",
                           side_effect=fake_fetch):
        await router._prepare_server("server-a")

    # Per-request read is now sync; no lock/await on the hot path.
    assert router._get_server_hash_algo("server-a") == KV_CACHE_HASH_ALGO_V2
    assert _kv_state(router, "server-a").hash_algo == KV_CACHE_HASH_ALGO_V2


@pytest.mark.asyncio
async def test_kv_cache_aware_router(servers, mock_aiohttp_session):
    # create tokenized requests to skip tokenization
    # req0: [1000]*100, req1: [1000]*50+[1001]*150, req2: [1002]*300
    requests = [
        CompletionRequest(model="TinyLlama", prompt=[[1000] * 100]),
        CompletionRequest(model="TinyLlama",
                          prompt=[[1000] * 50 + [1001] * 150]),
        CompletionRequest(model="TinyLlama", prompt=[[1002] * 300]),
    ]

    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32,
                                track_routed_blocks=False)
    results = [await router.get_next_server(req) for req in requests]
    assigned_servers, infos = zip(*results)
    # Initial routing (empty caches): all 3 should get distinct servers
    assert len(set(assigned_servers)) == 3

    # Track which server cached which request
    server_of = {i: assigned_servers[i] for i in range(3)}
    all_servers = list(router._server_state.keys())

    def matches_by_server(info):
        """Map server → matched token count from positional matches list."""
        return dict(zip(all_servers, info["matches"]))

    # manually updates since no real server is involved
    for request in requests:
        await router.finish_request(request)
    for server, info in results:
        assert "block_hashes" in info and isinstance(info["block_hashes"], list)
        assert len(info["block_hashes"]) == 1 and isinstance(
            info["block_hashes"][0], list)
        _kv_state(router, server).add_blocks(info["block_hashes"][0])
    # req0 and req1 have a common prefix block: partial match
    assert infos[0]["block_hashes"][0][0] == infos[1]["block_hashes"][0][0]

    # no workloads, route by kv cache hits
    # reversed: [req2, req1, req0] — each should route to its cached server
    results = [await router.get_next_server(req) for req in reversed(requests)]
    hit_servers, hit_infos = zip(*results)
    assert hit_servers == (server_of[2], server_of[1], server_of[0])

    # matched partial block will be counted as a whole block
    # req2 ([1002]*300): only matches server_of[2] → 320 tokens
    m0 = matches_by_server(hit_infos[0])
    assert m0[server_of[2]] == 320
    assert m0[server_of[0]] == 0
    assert m0[server_of[1]] == 0
    # req1 ([1000]*50+[1001]*150): full match server_of[1] → 224, partial server_of[0] → 32
    m1 = matches_by_server(hit_infos[1])
    assert m1[server_of[1]] == 224
    assert m1[server_of[0]] == 32
    assert m1[server_of[2]] == 0
    # req0 ([1000]*100): full match server_of[0] → 128, partial server_of[1] → 32
    m2 = matches_by_server(hit_infos[2])
    assert m2[server_of[0]] == 128
    assert m2[server_of[1]] == 32
    assert m2[server_of[2]] == 0
    for request in requests:
        await router.finish_request(request)

    # block-wise (32/block) hit rate: server_of[0]=96/512, server_of[1]=32/512, server_of[2]=0/512
    another_request = CompletionRequest(model="TinyLlama",
                                        prompt=[[1000] * 500])
    dup_requests = [copy.copy(another_request) for _ in range(20)]
    another_results = [
        await router.get_next_server(req) for req in dup_requests
    ]
    dup_servers, dup_infos = zip(*another_results)
    # due to workload balancing, not all requests are sent to the same server
    # distribution follows cache hit rate
    counts = {s: 0 for s in dup_servers}
    for s in dup_servers:
        counts[s] += 1
    assert counts[server_of[0]] > counts[server_of[1]] > counts[
        server_of[2]] > 0
    dup_m = matches_by_server(dup_infos[0])
    assert dup_m[server_of[0]] == 96
    assert dup_m[server_of[1]] == 32
    assert dup_m[server_of[2]] == 0
    for req in dup_requests:
        await router.finish_request(req)

    # test router after block eviction on servers that cached req0 and req1
    # results[0] = (server_of[2], ...), results[1:] are server_of[1] and server_of[0]
    for server, info in results[1:]:
        assert server in [server_of[0], server_of[1]]
        events = [{"type": "removed", "block_hashes": info["block_hashes"][0]}]
        _kv_state(router, server).update_with_events(events)

    # Only server_of[2] still has cached blocks (req2)
    results = [await router.get_next_server(req) for req in reversed(requests)]
    final_servers, _ = zip(*results)
    # req2 routes to server_of[2] (full cache hit); others spread elsewhere
    assert final_servers[0] == server_of[2]
    assert len(set(final_servers)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("api_type", ["completion", "chat"])
async def test_kv_cache_aware_router_multi_turn_conversation(
        api_type, mock_aiohttp_session):
    """Test that consecutive turns of a multi-turn conversation route to the same server due to KV cache prefix hits.

    Verifies that consecutive turns route to the same server.
    Simulates two concurrent sessions inspired by
    agentic_data/dataset_sample2000.jsonl session sess-fca58a1f44cd:
      Turn 0: 68 hash_ids (system prompt + first user input)
      Turn 1:  9 hash_ids (second user input, accumulated with turn 0)
      Turn 2:  6 hash_ids (third user input, accumulated with turn 1)

    Scaled down to 10, 3, 2 blocks for test manageability.  Each hash_id
    maps to a deterministic block of tokens (mirroring aiperf's
    HashIdRandomGenerator).  The router should prefer the server that
    already caches the conversation's prefix.
    """
    server_list = ["server1", "server2", "server3"]
    tokens_per_block = 32

    router = KvCacheAwareRouter(
        server_role=None,
        servers=server_list,
        use_tokens=False,
        max_batch_size=64,
        tokens_per_block=tokens_per_block,
    )

    # -- helpers ----------------------------------------------------------
    def hash_id_to_block(hash_id: int) -> list[int]:
        """Deterministic token block per hash_id (mirrors aiperf corpus sampling)."""
        return [(hash_id * 7 + i) % 50000 for i in range(tokens_per_block)]

    def build_tokens(hash_ids: list[int]) -> list[int]:
        tokens = []
        for hid in hash_ids:
            tokens.extend(hash_id_to_block(hid))
        # Append one extra token so the last full block is included in hashing.
        # (KvCacheManager excludes the very last token from block keys.)
        tokens.append(0)
        return tokens

    def make_request(token_ids: list[int]):
        """Create a CompletionRequest or ChatCompletionRequest with pre-tokenized IDs."""
        if api_type == "completion":
            return CompletionRequest(model="TinyLlama", prompt=[token_ids])
        else:
            # Use prompt_token_ids to skip tokenizer (no real model needed)
            return ChatCompletionRequest(
                model="TinyLlama",
                messages=[{
                    "role": "user",
                    "content": "dummy"
                }],
                prompt_token_ids=token_ids,
            )

    # -- dataset-inspired hash_ids per turn (new blocks only) -------------
    # Session A (the conversation under test)
    sess_a_turn0_hids = list(range(10))  # 10 blocks
    sess_a_turn1_hids = list(range(100, 103))  # 3 new blocks
    sess_a_turn2_hids = list(range(200, 202))  # 2 new blocks

    # Session B (competing traffic on a different server)
    sess_b_turn0_hids = list(range(500, 510))  # 10 completely different blocks

    # -- build accumulated token sequences --------------------------------
    # Turn 0: just the first turn's tokens
    sess_a_turn0_tokens = build_tokens(sess_a_turn0_hids)

    # Turn 1 accumulated: turn 0 tokens + simulated assistant reply + new user tokens
    sess_a_turn1_tokens = build_tokens(sess_a_turn0_hids + [9990, 9991] +
                                       sess_a_turn1_hids)
    # (hash_ids 9990/9991 stand in for the assistant-reply blocks)

    # Turn 2 accumulated: extends turn 1 further
    sess_a_turn2_tokens = build_tokens(sess_a_turn0_hids + [9990, 9991] +
                                       sess_a_turn1_hids + [9992, 9993] +
                                       sess_a_turn2_hids)

    sess_b_tokens = build_tokens(sess_b_turn0_hids)

    # -- Round 1: initial routing (empty caches) --------------------------
    # Route both sessions concurrently so load-balancing spreads them to
    # different servers (with equal KV cache misses, ties are broken by load).
    req_a0 = make_request(sess_a_turn0_tokens)
    server_a, info_a0 = await router.get_next_server(req_a0)
    # Do NOT finish req_a0 yet — keep its load active so session B avoids server_a

    req_b0 = make_request(sess_b_tokens)
    server_b, info_b0 = await router.get_next_server(req_b0)

    # Now finish both and populate caches
    await router.finish_request(req_a0)
    await router.finish_request(req_b0)
    _kv_state(router, server_a).add_blocks(info_a0["block_hashes"][0])
    _kv_state(router, server_b).add_blocks(info_b0["block_hashes"][0])

    # Sanity: two sessions should land on different servers
    assert server_a != server_b, "Disjoint sessions should land on different servers"

    # Verify block hashes are disjoint between sessions
    blocks_a = set(info_a0["block_hashes"][0])
    blocks_b = set(info_b0["block_hashes"][0])
    assert blocks_a.isdisjoint(
        blocks_b), "Different sessions must not share block hashes"

    # -- Round 2: turn 1 of session A (prefix extends turn 0) ------------
    req_a1 = make_request(sess_a_turn1_tokens)
    server_a1, info_a1 = await router.get_next_server(req_a1)
    await router.finish_request(req_a1)

    assert server_a1 == server_a, (
        f"Turn 1 must route to the same server as turn 0 ({server_a}) "
        f"due to KV cache prefix hit, but got {server_a1}. "
        f"Matches: {info_a1['matches']}")

    # The match count on server_a must equal the prefix overlap
    server_a_idx = list(router._server_state.keys()).index(server_a)
    expected_prefix_match = len(sess_a_turn0_hids) * tokens_per_block
    assert info_a1["matches"][server_a_idx] == expected_prefix_match, (
        f"Expected {expected_prefix_match} matched tokens on server_a, "
        f"got {info_a1['matches'][server_a_idx]}")

    # Update server_a cache with new blocks from turn 1
    _kv_state(router, server_a).add_blocks(info_a1["block_hashes"][0])

    # -- Round 3: turn 2 of session A (prefix extends turn 1) ------------
    req_a2 = make_request(sess_a_turn2_tokens)
    server_a2, info_a2 = await router.get_next_server(req_a2)
    await router.finish_request(req_a2)

    assert server_a2 == server_a, (
        f"Turn 2 must route to the same server as turns 0-1 ({server_a}) "
        f"due to KV cache prefix hit, but got {server_a2}. "
        f"Matches: {info_a2['matches']}")

    # Turn 2 should match all of turn 0 + turn 1 prefix blocks
    expected_full_match = (
        len(sess_a_turn0_hids) + 2 +
        len(sess_a_turn1_hids)  # turn0 + reply + turn1
    ) * tokens_per_block
    assert info_a2["matches"][server_a_idx] == expected_full_match, (
        f"Expected {expected_full_match} matched tokens on turn 2, "
        f"got {info_a2['matches'][server_a_idx]}")

    # -- Verify session B still routes to its own server ------------------
    req_b1 = make_request(sess_b_tokens)
    server_b1, info_b1 = await router.get_next_server(req_b1)
    await router.finish_request(req_b1)

    assert server_b1 == server_b, (
        f"Session B should route to its original server ({server_b}), "
        f"but got {server_b1}")


def test_create_router(servers):
    default_router = create_router(None, servers)
    assert isinstance(default_router, RoundRobinRouter)

    round_robin_router = create_router(RouterConfig(type="round_robin"),
                                       servers)
    assert isinstance(round_robin_router, RoundRobinRouter)

    router_config = RouterConfig(type="load_balancing",
                                 args={"use_tokens": False})
    requests_load_balancing_router = create_router(router_config, servers)
    assert isinstance(requests_load_balancing_router, LoadBalancingRouter)
    assert not requests_load_balancing_router._use_tokens

    router_config.args["use_tokens"] = True
    tokens_load_balancing_router = create_router(router_config, servers)
    assert isinstance(tokens_load_balancing_router, LoadBalancingRouter)
    assert tokens_load_balancing_router._use_tokens

    router_config.type = "kv_cache_aware"
    kv_cache_aware_router = create_router(router_config, servers)
    assert isinstance(kv_cache_aware_router, KvCacheAwareRouter)

    with pytest.raises(ValueError):
        create_router(RouterConfig(type="unsupported_router"), servers)


@pytest.fixture
def mock_metadata_server():
    return MockMetadataServer()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_class", [RoundRobinRouter, LoadBalancingRouter, KvCacheAwareRouter])
async def test_fetch_live_servers_context(mock_metadata_server, router_class):
    # Create router with mock metadata server
    router = router_class(server_role="context",
                          metadata_server=mock_metadata_server)

    # Initial check - should be no servers
    with pytest.raises(ValueError):
        servers = await router.fetch_live_servers()

    # Add a server
    server_key = "trtllm/server1"
    server_url = "http://localhost:8001"
    mock_metadata_server.add_server(server_key, {"url": server_url})

    # Fetch servers again
    servers = await router.fetch_live_servers()
    assert len(servers) == 1, "Should have one server after adding and waiting"
    assert server_key in servers, "Server key should be present"
    assert servers[
        server_key] == server_url, "Server URL should match what was added"

    # Add another server
    server_key2 = "trtllm/server2"
    server_url2 = "http://localhost:8002"
    mock_metadata_server.add_server(server_key2, {"url": server_url2})

    # Fetch servers again
    servers = await router.fetch_live_servers()
    assert len(
        servers
    ) == 2, "Should have two servers after adding second one and waiting"
    assert server_key in servers, "First server should still be present"
    assert server_key2 in servers, "Second server should be present"

    # Remove a server
    mock_metadata_server.remove(server_key)

    # Fetch servers again
    servers = await router.fetch_live_servers()
    assert len(
        servers) == 1, "Should have one server after removing one and waiting"
    assert server_key2 in servers, "Second server should still be present"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_class", [RoundRobinRouter, LoadBalancingRouter, KvCacheAwareRouter])
async def test_server_health_check(mock_metadata_server, router_class):
    router = router_class(server_role="context",
                          metadata_server=mock_metadata_server)

    # Add two servers
    server_key1 = "trtllm/server1"
    server_url1 = "http://localhost:8001"
    mock_metadata_server.add_server(server_key1, {"url": server_url1})

    server_key2 = "trtllm/server2"
    server_url2 = "http://localhost:8002"
    mock_metadata_server.add_server(server_key2, {"url": server_url2})

    # Mock the is_server_healthy method to simulate one server being down
    with mock.patch.object(router, '_check_server_health') as mock_is_healthy:
        # Only the second server is "healthy"
        mock_is_healthy.side_effect = lambda url, silent=False: url == server_url2

        # Fetch servers with health check
        servers = await router.fetch_live_servers()
        live_servers = await router.check_servers_health(servers)
        assert len(live_servers) == 1, "Should have one healthy server"
        assert server_url2 in live_servers, "Second server should still be present"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_class", [RoundRobinRouter, LoadBalancingRouter, KvCacheAwareRouter])
async def test_get_next_server_exclude_server(router_class):
    servers = ["server1", "server2", "server3"]
    router = router_class(server_role="context", servers=servers)
    exclude_server2 = {server: 0 for server in servers}
    exclude_server3 = {server: 0 for server in servers}
    for _ in range(0, 10):
        server, _ = await router.get_next_server(CompletionRequest(
            model="TinyLlama", prompt=[[10] * 10]),
                                                 exclude_server="server2")
        exclude_server2[server] += 1
        server, _ = await router.get_next_server(CompletionRequest(
            model="TinyLlama", prompt=[[10] * 10]),
                                                 exclude_server="server3")
        exclude_server3[server] += 1
    if router_class == KvCacheAwareRouter:
        # KvCacheAwareRouter is not load-balanced
        assert exclude_server2["server2"] == 0
        assert exclude_server3["server3"] == 0
    else:
        assert exclude_server2["server1"] > 0 and exclude_server2[
            "server2"] == 0 and exclude_server2["server3"] > 0, exclude_server2
        assert exclude_server3["server1"] > 0 and exclude_server3[
            "server2"] > 0 and exclude_server3["server3"] == 0, exclude_server3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "router_class", [RoundRobinRouter, LoadBalancingRouter, KvCacheAwareRouter])
async def test_get_next_server_exclude_server_insufficient(router_class):
    servers = ["server1"]
    router = router_class(server_role="context",
                          servers=servers,
                          use_tokens=False)
    with pytest.raises(Exception):
        await router.get_next_server(CompletionRequest(model="TinyLlama",
                                                       prompt=[[10] * 10]),
                                     exclude_server=servers[0])


# ── ConversationRouter tests ──


def _make_request(conversation_id=None, prompt="the " * 100):
    params = DisaggregatedParams(request_type="context_only")
    conversation_params = None
    if conversation_id is not None:
        conversation_params = ConversationParams(
            conversation_id=conversation_id)
    return CompletionRequest(model="TinyLlama",
                             prompt=[prompt],
                             disaggregated_params=params,
                             conversation_params=conversation_params)


@pytest.mark.asyncio
async def test_conversation_router_session_affinity_and_fallbacks():
    """Session affinity, exclude-server override, and server-removal reroute."""
    servers = ["server1", "server2", "server3"]
    router = ConversationRouter(server_role=None, servers=servers)

    # Affinity: same conversation_id → same server
    req = _make_request(conversation_id="sess-A")
    first, _ = await router.get_next_server(req)
    await router.finish_request(req)
    for _ in range(3):
        req = _make_request(conversation_id="sess-A")
        s, _ = await router.get_next_server(req)
        assert s == first
        await router.finish_request(req)

    # Exclude: affinity overridden when mapped server is excluded
    req = _make_request(conversation_id="sess-A")
    s, _ = await router.get_next_server(req, exclude_server=first)
    assert s != first
    await router.finish_request(req)

    # Server removal: session re-routes to surviving server
    req = _make_request(conversation_id="sess-B")
    orig, _ = await router.get_next_server(req)
    await router.finish_request(req)
    await router.remove_server(orig)
    req = _make_request(conversation_id="sess-B")
    s, _ = await router.get_next_server(req)
    assert s != orig and s in router.servers
    await router.finish_request(req)


@pytest.mark.asyncio
async def test_conversation_router_load_balancing():
    """New sessions with distinct prompts are load-balanced across servers."""
    servers = ["server1", "server2", "server3"]
    router = ConversationRouter(server_role=None, servers=servers)

    assigned, reqs = [], []
    for i in range(3):
        req = _make_request(prompt=f"unique topic {i} " * 50)
        s, _ = await router.get_next_server(req)
        assigned.append(s)
        reqs.append(req)
    assert sorted(assigned) == sorted(servers)
    for req in reqs:
        await router.finish_request(req)

    # Session affinity survives interleaved non-session requests
    req_x = _make_request(conversation_id="sess-X", prompt="topic X")
    sx, _ = await router.get_next_server(req_x)
    await router.finish_request(req_x)
    req_x2 = _make_request(conversation_id="sess-X", prompt="topic X turn 2")
    s, _ = await router.get_next_server(req_x2)
    assert s == sx
    await router.finish_request(req_x2)


@pytest.mark.asyncio
async def test_conversation_router_prefix_and_token_id_paths():
    """Implicit prefix matching (text and token-ID paths) and hash_skip_count."""
    servers = ["server1", "server2", "server3"]
    base = "x" * 2000

    # Text prefix matching: multi-turn without conversation_id
    router = ConversationRouter(server_role=None, servers=servers)
    req1 = _make_request(prompt=base)
    s1, _ = await router.get_next_server(req1)
    await router.finish_request(req1)
    for ext in ["y" * 50, "y" * 50 + "z" * 50]:
        req = _make_request(prompt=base + ext)
        s, _ = await router.get_next_server(req)
        assert s == s1, "Extended prompt should prefix-match turn 1"
        await router.finish_request(req)

    # Token-ID path: CompletionRequest with list[list[int]]
    router2 = ConversationRouter(server_role=None, servers=servers)
    base_ids = [1000] * 2000
    dp = DisaggregatedParams(request_type="context_only")
    req_t1 = CompletionRequest(model="TinyLlama",
                               prompt=[base_ids + [0]],
                               disaggregated_params=dp)
    st1, _ = await router2.get_next_server(req_t1)
    await router2.finish_request(req_t1)

    req_t2 = CompletionRequest(model="TinyLlama",
                               prompt=[base_ids + [2000] * 50 + [0]],
                               disaggregated_params=dp)
    st2, _ = await router2.get_next_server(req_t2)
    assert st2 == st1, "Token-ID prefix should match"
    await router2.finish_request(req_t2)

    # ChatCompletionRequest with prompt_token_ids
    req_t3 = ChatCompletionRequest(model="TinyLlama",
                                   messages=[{
                                       "role": "user",
                                       "content": "dummy"
                                   }],
                                   prompt_token_ids=base_ids + [2000] * 50 +
                                   [3000] * 50 + [0],
                                   disaggregated_params=dp)
    st3, _ = await router2.get_next_server(req_t3)
    assert st3 == st1, "ChatCompletion token-ID path should match"
    await router2.finish_request(req_t3)


@pytest.mark.asyncio
async def test_conversation_router_hash_skip_count():
    """hash_skip_count strips shared system-prompt prefix.

    With tokens_per_block=128 (chars, via code-point path):
    - sys_prompt "S"*2000 → ~15 blocks, unique "A"*500 → ~4 blocks
    - Total ~19 blocks, shared ratio ~15/19 ≈ 0.79 > 0.75 threshold
    Without skip the shared prefix triggers a false implicit match.
    With skip (hash_skip_count=400 → strips 400*5=2000 chars), the
    shared prefix is removed and the remaining content differs.
    """
    servers = ["server1", "server2", "server3"]
    sys_prompt = "S" * 2000

    # Without skip: shared prefix causes false match
    r1 = ConversationRouter(server_role=None, servers=servers)
    req_a = _make_request(prompt=sys_prompt + "A" * 500)
    sa, _ = await r1.get_next_server(req_a)
    await r1.finish_request(req_a)
    req_b = _make_request(prompt=sys_prompt + "B" * 500)
    sb, _ = await r1.get_next_server(req_b)
    await r1.finish_request(req_b)
    assert sb == sa, "Without skip, shared prefix causes false match"

    # With skip: different content after prefix → no match
    r2 = ConversationRouter(server_role=None,
                            servers=servers,
                            hash_skip_count=400)
    req_a2 = _make_request(prompt=sys_prompt + "A" * 500)
    sa2, _ = await r2.get_next_server(req_a2)
    # Keep in-flight so LB prefers a different server
    req_b2 = _make_request(prompt=sys_prompt + "B" * 500)
    sb2, _ = await r2.get_next_server(req_b2)
    await r2.finish_request(req_a2)
    await r2.finish_request(req_b2)
    assert sb2 != sa2, "With skip, different content should not match"


# ── ConversationRouter: placement of new conversation_ids by content ──

# 16-token hash blocks; a new conversation follows a match of >= 16 blocks.
_NEW_CONV_ARGS = dict(tokens_per_block=16, new_conversation_min_match_blocks=16)
_SHARED_PREFIX = list(range(1000, 1256))  # 16 blocks of 16 tokens


def _conv_token_request(conversation_id, tokens):
    return CompletionRequest(
        model="TinyLlama",
        prompt=list(tokens),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        conversation_params=ConversationParams(conversation_id=conversation_id))


def _count_hashing(router):
    calls = []
    original = router._conversation_content_hashes

    def counting(request):
        calls.append(request.conversation_params.conversation_id)
        return original(request)

    router._conversation_content_hashes = counting
    return calls


@pytest.mark.asyncio
async def test_conversation_router_new_conversation_follows_matching_prefix():
    """A new conversation_id follows the longest matching conversation.

    It joins that conversation's server even when the server is the busiest.
    """
    servers = ["server1", "server2", "server3"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)

    sibling_a = _conv_token_request("t::sa:a", _SHARED_PREFIX + [1] * 40)
    server_a, _ = await router.get_next_server(sibling_a)

    # Unrelated conversation: least-loaded, i.e. not the busy server_a.
    other = _conv_token_request("t2", list(range(5000, 5300)))
    server_other, _ = await router.get_next_server(other)
    assert server_other != server_a

    # Sibling sharing 16 blocks: follows server_a although it is loaded.
    sibling_b = _conv_token_request("t::sa:b", _SHARED_PREFIX + [2] * 40)
    server_b, _ = await router.get_next_server(sibling_b)
    assert server_b == server_a

    # A shorter shared prefix (8 blocks < 16) falls back to least-loaded.
    short = _conv_token_request("t::sa:c", _SHARED_PREFIX[:128] + [3] * 200)
    server_short, _ = await router.get_next_server(short)
    assert server_short not in (server_a, server_other)

    # An excluded match server is skipped.
    sibling_d = _conv_token_request("t::sa:d", _SHARED_PREFIX + [4] * 40)
    server_d, _ = await router.get_next_server(sibling_d,
                                               exclude_server=server_a)
    assert server_d != server_a

    for request in (sibling_a, other, sibling_b, short, sibling_d):
        await router.finish_request(request)


@pytest.mark.asyncio
async def test_conversation_router_shared_preamble_does_not_pin_new_conversations(
):
    """A preamble that every conversation shares spreads them over servers.

    The first follower of a single conversation still joins it; once the
    preamble is shared by more than a 1/N share of the remembered
    conversations, new conversations go to the least-loaded server.
    """
    servers = ["server1", "server2", "server3", "server4"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)
    requests = [
        _conv_token_request(f"conv-{index}", _SHARED_PREFIX + [index + 1] * 200)
        for index in range(16)
    ]
    placed = [(await router.get_next_server(request))[0]
              for request in requests]
    assert placed[1] == placed[0]
    counts = {server: placed.count(server) for server in servers}
    assert max(counts.values()) <= 5, counts
    assert min(counts.values()) >= 3, counts
    for request in requests:
        await router.finish_request(request)


@pytest.mark.asyncio
async def test_conversation_router_follows_conversation_specific_prefix():
    """A prefix that belongs to one conversation family is followed.

    All conversations share a system prompt, which does not pin them, but a
    new conversation_id that extends the content of exactly one earlier
    conversation follows it, and so does a second sibling while the family
    stays within a 1/N share of the remembered conversations.
    """
    servers = ["server1", "server2", "server3", "server4"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)
    roots = [
        _conv_token_request(f"root-{index}",
                            _SHARED_PREFIX + [index + 1] * 256 + [0] * 40)
        for index in range(8)
    ]
    root_servers = [(await router.get_next_server(request))[0]
                    for request in roots]
    assert len(set(root_servers)) == len(servers)

    family_prefix = _SHARED_PREFIX + [4] * 256
    sibling_1 = _conv_token_request("root-3::sub-1",
                                    family_prefix + [100] * 256)
    sibling_2 = _conv_token_request("root-3::sub-2",
                                    family_prefix + [200] * 256)
    assert (await router.get_next_server(sibling_1))[0] == root_servers[3]
    assert (await router.get_next_server(sibling_2))[0] == root_servers[3]
    for request in roots + [sibling_1, sibling_2]:
        await router.finish_request(request)


@pytest.mark.asyncio
async def test_conversation_router_hashes_only_new_conversations():
    servers = ["server1", "server2"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)
    calls = _count_hashing(router)

    first = _conv_token_request("conv-a", _SHARED_PREFIX + [1] * 8)
    server, _ = await router.get_next_server(first)
    await router.finish_request(first)
    assert calls == ["conv-a"]
    for turn in range(3):
        request = _conv_token_request("conv-a",
                                      _SHARED_PREFIX + [1] * (16 + turn))
        assert (await router.get_next_server(request))[0] == server
        await router.finish_request(request)
    assert calls == ["conv-a"], "known conversation_ids must not be hashed"

    # Disabled: explicit conversation_ids are never hashed.
    disabled = ConversationRouter(server_role=None,
                                  servers=servers,
                                  new_conversation_min_match_blocks=0)
    disabled_calls = _count_hashing(disabled)
    for conv_id in ("conv-a", "conv-b"):
        request = _conv_token_request(conv_id, _SHARED_PREFIX)
        await disabled.get_next_server(request)
        await disabled.finish_request(request)
    assert disabled_calls == []
    assert not disabled._conv_content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_args", "shared_blocks", "follows"),
    [
        ({
            "new_conversation_min_match_blocks": 24
        }, 16, False),
        ({
            "new_conversation_min_match_blocks": 24
        }, 24, True),
        # The default threshold is 32 blocks.
        ({}, 24, False),
        ({}, 32, True),
    ],
    ids=["custom-below", "custom-met", "default-below", "default-met"])
async def test_conversation_router_new_conversation_min_match_blocks(
        router_args, shared_blocks, follows):
    """A new conversation_id follows a prefix match that meets the threshold.

    A shorter match falls back to the least-loaded server.
    """
    router = create_router(
        RouterConfig(type="conversation",
                     args={
                         "tokens_per_block": 16,
                         **router_args
                     }), ["server1", "server2"])
    prefix = list(range(1000, 1000 + 16 * shared_blocks))
    first = _conv_token_request("t::sa:a", prefix + [1] * 40)
    server_a, _ = await router.get_next_server(first)

    # server_a is busier, so a fallback picks the other server.
    sibling = _conv_token_request("t::sa:b", prefix + [2] * 40)
    server_b, _ = await router.get_next_server(sibling)
    assert (server_b == server_a) is follows


def test_conversation_router_rejects_a_negative_min_match():
    with pytest.raises(ValueError):
        ConversationRouter(server_role=None,
                           servers=["s"],
                           new_conversation_min_match_blocks=-1)


def _conv_text_request(conversation_id, text):
    return CompletionRequest(
        model="TinyLlama",
        prompt=text,
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
        conversation_params=ConversationParams(conversation_id=conversation_id))


def _common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def test_conversation_content_keys_chain_over_the_prefix():
    """Each content key covers the whole prefix up to its chunk."""
    # tokens_per_block=4: one key per 32 code points.
    router = ConversationRouter(server_role=None,
                                servers=["s"],
                                tokens_per_block=4)
    base = "".join(chr(0x41 + i % 26) for i in range(100))
    keys = router._conversation_content_hashes(_conv_text_request("a", base))
    assert len(keys) == 3
    longer = router._conversation_content_hashes(
        _conv_text_request("b", base + "z" * 64))
    assert len(longer) == 5 and longer[:3] == keys
    changed = router._conversation_content_hashes(
        _conv_text_request("c", "#" + base[1:]))
    assert all(x != y for x, y in zip(changed, keys))


def test_conversation_content_keys_are_stable():
    """Workers and the coordinator of a two-step setup compare these keys."""
    router = ConversationRouter(server_role=None,
                                servers=["s"],
                                tokens_per_block=4)
    text = "".join(chr(0x61 + i % 26) for i in range(64))
    text_keys = router._conversation_content_hashes(
        _conv_text_request("a", text))
    assert text_keys == [0x6036382F7AB6B531, 0x1F704CBF233854E5]
    token_keys = router._conversation_content_hashes(
        _conv_token_request("b", list(range(64))))
    assert token_keys == [0x88A907F253DA0B03, 0xC684840ED9185A7A]


def test_conversation_content_keys_follow_the_hashed_input():
    """Token ids when the request carries them; hash_skip_count is applied."""
    tokens = list(range(1000, 1100))
    router = ConversationRouter(server_role=None,
                                servers=["s"],
                                tokens_per_block=4)
    skipping = ConversationRouter(server_role=None,
                                  servers=["s"],
                                  tokens_per_block=4,
                                  hash_skip_count=4)
    keys = router._conversation_content_hashes(
        _conv_token_request("a", tokens[4:]))
    assert len(keys) == 3
    assert skipping._conversation_content_hashes(
        _conv_token_request("b", tokens)) == keys
    text = "".join(chr(0x41 + i % 26) for i in range(120))
    skip = 4 * ConversationRouter.CHAR_PER_TOKEN
    assert skipping._conversation_content_hashes(_conv_text_request(
        "c", text)) == router._conversation_content_hashes(
            _conv_text_request("d", text[skip:]))


def test_conversation_content_keys_match_as_deep_as_block_hashes():
    """A pair shares as many content keys as strided block hashes."""
    rng = random.Random(7)
    stride = CONVERSATION_CONTENT_STRIDE
    router = ConversationRouter(server_role=None,
                                servers=["s"],
                                tokens_per_block=4)
    for _ in range(50):
        prefix = [rng.randrange(1, 50000) for _ in range(rng.randrange(0, 600))]
        tail = [rng.randrange(1, 50000) for _ in range(200)]
        a = _conv_token_request("a", prefix + tail)
        b = _conv_token_request("b", prefix + [tail[0] + 1] + tail[1:])
        old = _common_prefix_len(
            router._request_to_block_hashes(a)[stride - 1::stride],
            router._request_to_block_hashes(b)[stride - 1::stride],
        )
        new = _common_prefix_len(router._conversation_content_hashes(a),
                                 router._conversation_content_hashes(b))
        assert new == old


@pytest.mark.asyncio
async def test_conversation_router_content_memory_is_bounded(monkeypatch):
    monkeypatch.setattr(
        "tensorrt_llm.serve.router."
        "CONVERSATION_CONTENT_CACHE_SIZE", 2)
    servers = ["server1", "server2"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)
    for index in range(3):
        request = _conv_token_request(f"conv-{index}",
                                      [index] * 128 + _SHARED_PREFIX)
        await router.get_next_server(request)
        await router.finish_request(request)
    assert list(router._conv_content) == ["conv-1", "conv-2"]
    assert len(router._conv_content_trie._root.children) == 2

    # Removing a server forgets the content of its conversations.
    server_1 = router._session_table["conv-1"][0]
    await router.remove_server(server_1)
    assert "conv-1" not in router._conv_content
    assert (len(router._conv_content_trie._root.children) == len(
        router._conv_content))


@pytest.mark.asyncio
async def test_conversation_router_by_key_requests_content_for_new_ids():
    """Coordinator path: new conversation_ids are placed by content.

    A new conversation_id is placed only once the worker sends its content;
    known ids are routed by id alone.
    """
    servers = ["server1", "server2", "server3"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_NEW_CONV_ARGS)
    sibling_a = _conv_token_request("t::sa:a", _SHARED_PREFIX + [1] * 40)
    sibling_b = _conv_token_request("t::sa:b", _SHARED_PREFIX + [2] * 40)

    key = router.routing_key(sibling_a)
    assert key == "t::sa:a"
    server, info, req_id = await router.get_next_server_by_key(key, req_id=1)
    assert server is None and req_id == 1
    assert info == {ROUTING_CONTENT_REQUIRED: True}
    assert sum(router._server_content_load.values()) == 0
    assert "t::sa:a" not in router._session_table

    server_a, _, _ = await router.get_next_server_by_key(
        router.content_routing_key(sibling_a), req_id=1)
    assert server_a in servers
    # Known id: placed from the id alone.
    again, _, _ = await router.get_next_server_by_key("t::sa:a", req_id=2)
    assert again == server_a

    content_key = router.content_routing_key(sibling_b)
    assert content_key["conversation_id"] == "t::sa:b"
    server_b, _, _ = await router.get_next_server_by_key(content_key, req_id=3)
    assert server_b == server_a

    # Disabled: the id alone always places.
    disabled = ConversationRouter(server_role=None,
                                  servers=servers,
                                  new_conversation_min_match_blocks=0)
    server, _, _ = await disabled.get_next_server_by_key("t::sa:a", req_id=4)
    assert server in servers


@pytest.mark.asyncio
async def test_coordinator_delegating_router_repeats_select_with_content():
    local_router = ConversationRouter(server_role=None,
                                      servers=["server1"],
                                      **_NEW_CONV_ARGS)
    router = CoordinatorDelegatingRouter("http://coordinator", local_router,
                                         "context")
    session = mock.MagicMock()
    session.post = mock.MagicMock(side_effect=[
        _msgpack_response(200, {
            "server": None,
            "info": {
                ROUTING_CONTENT_REQUIRED: True
            },
            "req_id": 5
        }),
        _msgpack_response(200, {
            "server": "server1",
            "info": {},
            "req_id": 5
        }),
    ])
    session.close = mock.AsyncMock()
    router._session = session

    request = _conv_token_request("conv-a", _SHARED_PREFIX)
    server, _ = await router.get_next_server(request, req_id=5)

    assert server == "server1"
    keys = [
        msgpack.unpackb(call.kwargs["data"], raw=False)["routing_key"]
        for call in session.post.call_args_list
    ]
    assert keys == ["conv-a", local_router.content_routing_key(request)]


@pytest.mark.asyncio
async def test_kv_cache_aware_router_polls_kv_cache_events(
        servers, mock_aiohttp_session):
    """finish_request must POST /kv_cache_events and apply returned events."""
    # Reconfigure the mock session to return a stored-block event.
    stored_event = [{"type": "stored", "blocks": [{"block_hash": 99999}]}]
    mock_response = mock.AsyncMock()
    mock_response.json = mock.AsyncMock(return_value=stored_event)
    mock_ctx = mock.AsyncMock()
    mock_ctx.__aenter__ = mock.AsyncMock(return_value=mock_response)
    mock_ctx.__aexit__ = mock.AsyncMock(return_value=False)
    mock_aiohttp_session.post = mock.MagicMock(return_value=mock_ctx)

    router = KvCacheAwareRouter(
        server_role=None,
        servers=servers,
        use_tokens=False,
        max_batch_size=32,
        tokens_per_block=32,
    )

    request = CompletionRequest(model="TinyLlama", prompt=[[1000] * 100])
    server, _ = await router.get_next_server(request)

    mock_aiohttp_session.post.reset_mock()
    await router.finish_request(request)
    # poll_and_update runs as a background task; yield to let it complete
    await asyncio.sleep(0)

    # /kv_cache_events was queried on the correct server
    mock_aiohttp_session.post.assert_called_once_with("http://" + server +
                                                      "/kv_cache_events")

    # Returned events were applied to the server state
    assert 99999 in _kv_state(router, server)._kv_cache_block_table


def test_create_router_conversation():
    router = create_router(RouterConfig(type="conversation"),
                           ["server1", "server2"])
    assert isinstance(router, ConversationRouter)


def test_block_hash_mixin_routes_through_transformers_tokenizer():
    """``BlockHashMixin._get_tokenizer`` must call ``TransformersTokenizer.from_pretrained``.

    Routing through ``TransformersTokenizer`` is what lets block-hash KV-cache
    routing inherit the post-load fixes (``maybe_fix_byte_level_tokenizer`` for
    DeepSeek-V3 Metaspace, ``_fallback_to_fast_tokenizer`` for DeepSeek-V3.2
    on transformers >= 5.x). Without this routing, ``trtllm-serve`` would
    tokenize prompts differently from the rest of TRT-LLM when computing
    block hashes for cache hits. The request's model is client-controlled, so
    it must not enable remote tokenizer code unless an operator configured a
    fixed tokenizer directory. The router loads through ``load_hf_tokenizer``,
    the loader a worker uses, so its tokenizer options (and rendering
    fingerprint) are the worker's.
    """

    class _Probe(BlockHashMixin):
        pass

    probe = _Probe()
    probe._init_block_hashing()

    inner = mock.MagicMock()
    wrapper = mock.MagicMock(tokenizer=inner)
    with mock.patch(
            "tensorrt_llm.tokenizer.TransformersTokenizer.from_pretrained",
            return_value=wrapper) as routed:
        out = probe._get_tokenizer("dummy/model")

    routed.assert_called_once()
    assert routed.call_args.args == ("dummy/model", )
    assert routed.call_args.kwargs["trust_remote_code"] is False
    # The worker's loader options, which the fingerprint's tokenizer identity includes.
    assert routed.call_args.kwargs["legacy"] is False
    # The cached tokenizer must be the raw HF tokenizer used by _tokenize,
    # not the TransformersTokenizer wrapper.
    assert out is inner
    assert probe._tokenizers["dummy/model"] is inner

    fixed_probe = _Probe()
    fixed_probe._init_block_hashing(tokenizer_dir="/trusted/tokenizer")

    fixed_inner = mock.MagicMock()
    fixed_wrapper = mock.MagicMock(tokenizer=fixed_inner)
    with mock.patch(
            "tensorrt_llm.tokenizer.TransformersTokenizer.from_pretrained",
            return_value=fixed_wrapper) as routed:
        fixed_out = fixed_probe._get_tokenizer("dummy/model")

    routed.assert_called_once()
    assert routed.call_args.args == ("/trusted/tokenizer", )
    assert routed.call_args.kwargs["trust_remote_code"] is True
    assert fixed_out is fixed_inner
    assert fixed_probe._tokenizers["dummy/model"] is fixed_inner


@pytest.mark.asyncio
async def test_finish_request_forwards_explicit_session(servers):
    """A caller-provided session is forwarded to the kv-cache-events poll.

    finish_request(..., session=) threads the session through to
    KvCacheAwareServerState.poll_and_update (disagg router session fix), which
    must use the provided session for the kv_cache_events poll rather than its
    own self._session.
    """
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32)
    request = CompletionRequest(model="TinyLlama", prompt=[[1000] * 100])
    await router.get_next_server(request)

    # Build the explicit session inline WITHOUT spec=aiohttp.ClientSession: the
    # autouse fixture has already patched aiohttp.ClientSession to a MagicMock, so
    # _make_mock_aiohttp_session's spec= would raise "Cannot spec a Mock object".
    mock_response = mock.AsyncMock()
    mock_response.json = mock.AsyncMock(return_value=[])
    mock_ctx = mock.AsyncMock()
    mock_ctx.__aenter__ = mock.AsyncMock(return_value=mock_response)
    mock_ctx.__aexit__ = mock.AsyncMock(return_value=False)
    explicit_session = mock.MagicMock()
    explicit_session.post = mock.MagicMock(return_value=mock_ctx)

    await router.finish_request(request, session=explicit_session)
    await asyncio.sleep(0)

    # The explicitly provided session is the one used to poll kv-cache events.
    explicit_session.post.assert_called_once()
    call = explicit_session.post.call_args
    posted_url = call.args[0] if call.args else call.kwargs.get("url", "")
    assert "kv_cache_events" in posted_url


# ---------------------------------------------------------------------------
# _tokenize: tools + chat_template_kwargs forwarding (PR #13232)
# ---------------------------------------------------------------------------


def _get_weather_tool() -> ChatCompletionToolsParam:
    """Build a sample tool definition matching the OpenAI schema."""
    return ChatCompletionToolsParam(function=FunctionDefinition(
        name="get_current_weather",
        description="Get the current weather for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name"
                }
            },
            "required": ["city"],
        },
    ))


def _mock_tokenizer(token_ids=None):
    """Return a mock tokenizer with a recorded apply_chat_template.

    ``apply_chat_template`` records its kwargs and returns the supplied
    token id list.
    """
    tok = mock.MagicMock()
    tok.apply_chat_template.return_value = token_ids or [1, 2, 3, 4, 5]
    return tok


def test_router_model_type_uses_checkpoint_config(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "gpt_oss"}',
                                          encoding="utf-8")
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                model_path=str(tmp_path))

    assert router._get_model_type() == "gpt_oss"


@pytest.mark.asyncio
async def test_gpt_oss_router_tokens_match_chat_harmony_server_input(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """KV-cache routing must hash the same Harmony tokens used by the server."""
    use_harmony_vocab(monkeypatch)
    from tensorrt_llm.serve.chat_tokenization import \
        tokenize_harmony_chat_request
    from tensorrt_llm.serve.harmony_adapter import get_harmony_adapter
    from tensorrt_llm.serve.openai_server import OpenAIServer

    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32,
                                model_path="/models/gpt-oss-checkpoint")
    router_tokenizer = _mock_tokenizer(token_ids=[900, 901, 902])
    harmony_adapter = get_harmony_adapter()
    promise = mock.MagicMock()
    promise.prompt_token_ids = []

    request = ChatCompletionRequest(
        model="my-model",
        messages=[{
            "role": "developer",
            "content": "Use tools when useful."
        }, {
            "role": "user",
            "content": "weather in Paris?"
        }],
        tools=[_get_weather_tool()],
        tool_choice="auto",
        reasoning_effort="medium",
        stream=True,
        max_completion_tokens=1,
    )
    router_request = copy.deepcopy(request)
    server_request = copy.deepcopy(request)
    harmony_tokens = tokenize_harmony_chat_request(copy.deepcopy(request))

    server = OpenAIServer.__new__(OpenAIServer)
    server.allow_request_chat_template = False
    server.await_disconnected = mock.AsyncMock()
    server.generator = SimpleNamespace(
        args=SimpleNamespace(num_postprocess_workers=0),
        generate_async=mock.MagicMock(return_value=promise),
    )
    server.harmony_adapter = harmony_adapter
    server.model_config = SimpleNamespace(vocab_size=1000)
    server.tokenizer = SimpleNamespace(tokenizer=SimpleNamespace(
        vocab_size=1000))

    with mock.patch.object(router,
                           "_get_tokenizer",
                           return_value=router_tokenizer), mock.patch(
                               "tensorrt_llm.serve.router_utils."
                               "resolve_model_type_from_config",
                               return_value="gpt_oss") as resolve_model_type:
        # Tokens are forwarded only to workers that report the router's
        # rendering fingerprint.
        router._server_info = {
            "server1": {
                "render_fingerprint":
                router._render_resources(request.model).fingerprint()
            }
        }
        router_token_ids = router._tokenize(router_request)[0]
        await server.chat_harmony(server_request, raw_request=None)

    server_token_ids = server.generator.generate_async.call_args.kwargs[
        "inputs"]
    assert router_token_ids == server_token_ids
    assert router_request.prompt_token_ids == harmony_tokens
    assert server_token_ids == harmony_tokens
    resolve_model_type.assert_called_once_with("/models/gpt-oss-checkpoint")
    router_tokenizer.apply_chat_template.assert_not_called()


def test_gpt_oss_router_respects_disable_harmony_adapter(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Router follows the same DISABLE_HARMONY_ADAPTER gate as the server."""
    monkeypatch.setenv("DISABLE_HARMONY_ADAPTER", "1")
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32,
                                model_path="/models/gpt-oss-checkpoint")
    router_tokenizer = _mock_tokenizer(token_ids=[900, 901, 902])
    harmony_adapter = mock.MagicMock()

    request = ChatCompletionRequest(
        model="openai/gpt-oss-20b",
        messages=[{
            "role": "user",
            "content": "weather in Paris?"
        }],
        tools=[_get_weather_tool()],
    )

    with mock.patch.object(
            router, "_get_tokenizer",
            return_value=router_tokenizer), mock.patch(
                "tensorrt_llm.serve.harmony_adapter."
                "get_harmony_adapter",
                return_value=harmony_adapter), mock.patch(
                    "tensorrt_llm.serve.router_utils."
                    "resolve_model_type_from_config",
                    side_effect=AssertionError(
                        "disabled Harmony must not load model config")):
        assert router._tokenize(request) == [[900, 901, 902]]

    harmony_adapter.openai_to_harmony_tokens.assert_not_called()
    router_tokenizer.apply_chat_template.assert_called_once()


@pytest.mark.asyncio
async def test_chat_harmony_preserves_original_tool_conversion_error() -> None:
    """Harmony diagnostics must not rerun the conversion that already failed."""
    from tensorrt_llm.serve.openai_server import OpenAIServer

    original_error = RuntimeError("original tool conversion failure")
    diagnostic_error = RuntimeError("diagnostic tool conversion failure")

    class FailingTool:

        def __init__(self) -> None:
            self.calls = 0

        def model_dump(self) -> dict[str, object]:
            self.calls += 1
            if self.calls == 1:
                raise original_error
            raise diagnostic_error

    failing_tool = FailingTool()
    request = ChatCompletionRequest(
        model="my-model",
        messages=[{
            "role": "user",
            "content": "weather in Paris?"
        }],
    )
    object.__setattr__(request, "tools", [failing_tool])

    server = OpenAIServer.__new__(OpenAIServer)
    server.allow_request_chat_template = False
    server.harmony_adapter = mock.MagicMock()
    server.create_error_response = mock.MagicMock(
        return_value=str(original_error))

    response = await server.chat_harmony(request, raw_request=None)

    assert response == str(original_error)
    assert failing_tool.calls == 1
    server.create_error_response.assert_called_once_with(
        message=str(original_error), err_type="internal_error")


@pytest.mark.parametrize("router_class",
                         [KvCacheAwareRouter, ConversationRouter])
def test_tokenize_forwards_tools_and_chat_template_kwargs(router_class):
    """Regression test for PR #13232.

    ``BlockHashMixin._tokenize`` must forward the request's ``tools`` (as a
    list of dicts) and ``chat_template_kwargs`` to
    ``tokenizer.apply_chat_template``. Without this, custom tokenizers that
    render tool schemas into the prompt (e.g. DeepSeek-V3.2) produce
    truncated token ids, breaking cache-aware routing decisions and the
    ``prompt_token_ids`` handed to the worker downstream.
    """
    router = router_class(server_role=None,
                          servers=["server1"],
                          use_tokens=False,
                          max_batch_size=32,
                          tokens_per_block=32)

    tok = _mock_tokenizer()
    documents = [{"title": "Paris", "text": "Paris is in France."}]
    chat_template = (
        "{% if thinking %}<think>{% endif %}"
        "{% for message in messages %}{{ message.content }}{% endfor %}")
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        req = ChatCompletionRequest(
            model="TinyLlama",
            messages=[{
                "role": "user",
                "content": "what's the weather in Paris?"
            }],
            tools=[_get_weather_tool()],
            documents=documents,
            chat_template=chat_template,
            chat_template_kwargs={"thinking": True},
        )
        router._tokenize(req)

    tok.apply_chat_template.assert_called_once()
    kwargs = tok.apply_chat_template.call_args.kwargs
    # tools must be forwarded as a list of dicts (model_dump), not the
    # Pydantic objects themselves.
    assert isinstance(kwargs["tools"], list) and len(kwargs["tools"]) == 1
    tool_dict = kwargs["tools"][0]
    assert isinstance(tool_dict, dict)
    assert tool_dict["type"] == "function"
    assert tool_dict["function"]["name"] == "get_current_weather"
    assert "parameters" in tool_dict["function"]
    # chat_template_kwargs must be forwarded as **kwargs (not nested).
    assert kwargs.get("thinking") is True
    assert kwargs["documents"] == documents
    assert kwargs["chat_template"] == chat_template


@pytest.mark.parametrize("router_class",
                         [KvCacheAwareRouter, ConversationRouter])
def test_tokenize_rejects_kwargs_the_template_never_reads(router_class):
    router = router_class(server_role=None,
                          servers=["server1"],
                          use_tokens=False,
                          max_batch_size=32,
                          tokens_per_block=32)
    tok = _mock_tokenizer()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{
            "role": "user",
            "content": "hello"
        }],
        chat_template="{{ messages[0].content }}",
        chat_template_kwargs={"disable_reasoning": True},
    )
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        with pytest.raises(ValueError, match="disable_reasoning"):
            router._tokenize(request)
    tok.apply_chat_template.assert_not_called()


@pytest.mark.parametrize("router_class",
                         [KvCacheAwareRouter, ConversationRouter])
def test_tokenize_without_tools_passes_none(router_class):
    """Bare chat request: no tools, no chat_template_kwargs.

    ``apply_chat_template`` still runs but receives ``tools=None`` and no
    extra keyword arguments.
    """
    router = router_class(server_role=None,
                          servers=["server1"],
                          use_tokens=False,
                          max_batch_size=32,
                          tokens_per_block=32)

    tok = _mock_tokenizer()
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        req = ChatCompletionRequest(model="TinyLlama",
                                    messages=[{
                                        "role": "user",
                                        "content": "hello"
                                    }])
        router._tokenize(req)

    tok.apply_chat_template.assert_called_once()
    kwargs = tok.apply_chat_template.call_args.kwargs
    assert kwargs["tools"] is None
    assert "thinking" not in kwargs
    # messages and add_generation_prompt must still flow through unchanged.
    assert kwargs["tokenize"] is False


def test_tokenize_preserves_empty_tools_list():
    """Preserve empty tools list distinct from ``None``.

    ``tools=[]`` is semantically distinct from ``tools=None``; preserve it
    so the router's call matches what the worker's own
    ``apply_chat_template`` would pass (see ``serve/openai_server.py``
    tool_dicts assignment).
    """
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32)

    tok = _mock_tokenizer()
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        req = ChatCompletionRequest(model="TinyLlama",
                                    messages=[{
                                        "role": "user",
                                        "content": "hi"
                                    }],
                                    tools=[])
        router._tokenize(req)

    kwargs = tok.apply_chat_template.call_args.kwargs
    assert kwargs["tools"] == []


def test_tokenize_skipped_when_prompt_token_ids_already_set():
    """Skip tokenization when ``prompt_token_ids`` is already populated.

    When the caller pre-tokenizes (``prompt_token_ids`` set), the router
    must not invoke ``apply_chat_template`` at all — the cached token ids
    are returned as-is.
    """
    router = KvCacheAwareRouter(server_role=None,
                                servers=["server1"],
                                use_tokens=False,
                                max_batch_size=32,
                                tokens_per_block=32)

    tok = _mock_tokenizer()
    with mock.patch.object(router, "_get_tokenizer",
                           return_value=tok) as get_tok:
        req = ChatCompletionRequest(
            model="TinyLlama",
            messages=[{
                "role": "user",
                "content": "irrelevant"
            }],
            tools=[_get_weather_tool()],
            chat_template_kwargs={"thinking": True},
            prompt_token_ids=[10, 20, 30],
        )
        out = router._tokenize(req)

    assert out == [[10, 20, 30]]
    get_tok.assert_not_called()
    tok.apply_chat_template.assert_not_called()


class _PrefixCacheFakeTokenizer:

    _SPECIAL = {"<bos>": 1, "<sys>": 2, "<user>": 3, "<asst>": 4, "<eot>": 5}

    # A stable serialization of the encoding, so the rendering fingerprint can
    # identify this tokenizer (one without it is never trusted for write-back).
    backend_tokenizer = SimpleNamespace(
        to_str=lambda: '{"fake": "prefix-cache"}')

    def apply_chat_template(self,
                            messages,
                            add_generation_prompt=False,
                            tokenize=False,
                            return_dict=False,
                            tools=None,
                            **kwargs):
        tag = {"system": "<sys>", "user": "<user>", "assistant": "<asst>"}
        parts = ["<bos>"]
        for m in messages:
            role = m["role"] if isinstance(m, dict) else m.role
            content = m["content"] if isinstance(m, dict) else m.content
            parts.append(tag.get(role, "<user>") + str(content) + "<eot>")
        if add_generation_prompt:
            parts.append("<asst>")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        n = len(text)
        while i < n:
            special = None
            for token, tid in self._SPECIAL.items():
                if text.startswith(token, i):
                    special = (token, tid)
                    break
            if special is not None:
                ids.append(special[1])
                i += len(special[0])
                continue
            j = i
            while j < n and not any(
                    text.startswith(token, j) for token in self._SPECIAL):
                j += 1
            run = text[i:j]
            ids.append(9000 + len(run))
            ids.extend(ord(c) for c in run)
            i = j
        return ids


def _grow_conversation():
    convo = [{
        "role": "system",
        "content": "SYS " * 40
    }, {
        "role": "user",
        "content": "hello " * 20
    }]
    yield [dict(m) for m in convo]
    for turn in range(4):
        convo.append({"role": "assistant", "content": f"resp{turn} " * 30})
        convo.append({"role": "user", "content": f"q{turn} " * 12})
        yield [dict(m) for m in convo]


def test_prefix_cache_tokenize_matches_full_encode(servers):
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4)
    tok = _PrefixCacheFakeTokenizer()
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        # Tokens are forwarded only when every active worker reports the
        # router's rendering fingerprint.
        fingerprint = router._render_resources("mock").fingerprint()
        router._server_info = {
            server: {
                "render_fingerprint": fingerprint
            }
            for server in servers
        }
        for convo in _grow_conversation():
            req = ChatCompletionRequest(model="mock", messages=convo)
            rendered = tok.apply_chat_template(
                convo,
                add_generation_prompt=req.add_generation_prompt,
                tokenize=False)
            reference = tok.encode(rendered, add_special_tokens=False)
            result = router._tokenize(req)[0]
            assert result == reference
            assert req.prompt_token_ids == reference


def test_prefix_cache_tokenize_uses_canonical_encoding(servers):
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4)
    tok = _PrefixCacheFakeTokenizer()
    encoded_lengths = []
    real_encode = tok.encode

    def _recording_encode(text, add_special_tokens=False):
        encoded_lengths.append(len(text))
        return real_encode(text, add_special_tokens=add_special_tokens)

    tok.encode = _recording_encode
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        for convo in _grow_conversation():
            encoded_lengths.clear()
            req = ChatCompletionRequest(model="mock", messages=convo)
            rendered = tok.apply_chat_template(
                convo,
                add_generation_prompt=req.add_generation_prompt,
                tokenize=False)
            router._tokenize(req)
            assert encoded_lengths
            assert encoded_lengths == [len(rendered)]


def test_prefix_cache_tokenize_falls_back_on_divergent_prefix(servers):
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4)
    tok = _PrefixCacheFakeTokenizer()
    convo_a = [{
        "role": "system",
        "content": "A " * 30
    }, {
        "role": "user",
        "content": "alpha"
    }]
    convo_b = [{
        "role": "system",
        "content": "B " * 30
    }, {
        "role": "user",
        "content": "beta"
    }]
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        for convo in (convo_a, convo_b, convo_a):
            req = ChatCompletionRequest(model="mock",
                                        messages=[dict(m) for m in convo])
            rendered = tok.apply_chat_template(
                [dict(m) for m in convo],
                add_generation_prompt=req.add_generation_prompt,
                tokenize=False)
            reference = tok.encode(rendered, add_special_tokens=False)
            assert router._tokenize(req)[0] == reference


@pytest.mark.asyncio
async def test_conversation_affinity_pins_across_load(servers):
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                load_weight=1.0)
    tok = mock.MagicMock()
    tok.apply_chat_template.return_value = [1, 2, 3, 4, 5, 6, 7, 8]
    convo = [{
        "role": "system",
        "content": "S"
    }, {
        "role": "user",
        "content": "u1"
    }]
    with mock.patch.object(router, "_get_tokenizer", return_value=tok):
        req1 = ChatCompletionRequest(model="m",
                                     messages=[dict(m) for m in convo])
        home, _ = await router.get_next_server(req1)
        # Saturate the home server so a fresh request would avoid it.
        for _ in range(64):
            await router._server_state[home].increment_load(
                ChatCompletionRequest(model="m",
                                      messages=[{
                                          "role": "user",
                                          "content": "x"
                                      }]))
        # Same conversation (same first-2-message content) -> pinned to home
        # even though the score now favours the idle servers.
        req2 = ChatCompletionRequest(model="m",
                                     messages=[dict(m) for m in convo] +
                                     [{
                                         "role": "assistant",
                                         "content": "a1"
                                     }, {
                                         "role": "user",
                                         "content": "u2"
                                     }])
        assert (await router.get_next_server(req2))[0] == home
        # A different conversation is free to avoid the saturated home.
        req3 = ChatCompletionRequest(model="m",
                                     messages=[{
                                         "role": "system",
                                         "content": "OTHER"
                                     }, {
                                         "role": "user",
                                         "content": "v1"
                                     }])
        assert (await router.get_next_server(req3))[0] != home


# Frozen expectations for the V2 routing hash. Derived from the format itself -- a
# SHA-256 chain seeded with the reuse-scope digest, each block folding in its token ids
# as 4-byte little-endian -- not by recording what the implementation currently emits.
# The router hashes token_list[:-1] and drops the root, so a 10-token prompt at
# tokens_per_block=4 yields blocks of 4, 4 and 1.
_V2_GOLDEN_BOUNDARY_EXACT = [
    "e432228522a304ab556d66e6e40979ad05575f28b19b554264dd3c6277aaf073",
    "78c7ad438ce9372cfaedc888ad7a907162dd57ea7ab540fd3ad0c3c7c97d9c06",
]
_V2_GOLDEN_PARTIAL_TAIL = [
    "e432228522a304ab556d66e6e40979ad05575f28b19b554264dd3c6277aaf073",
    "756b1d258c63ccc0cbd6284ab33b043c81175086163f9d2821f5764079efb75c",
    "2c2a73c72b0bccbf74a5d46d131499ca726b1d2a650836cb548a10fb3c8acf2e",
]
_V2_GOLDEN_SALTED = [
    "a4d74f1c7ca3c3fb866d0fb1751a3e4431cc384c95dbe6539b858939667f311c",
    "dc54b040e0ffc44a80522d97de70e1c399ceaf3d9d48fca3f2acae3de49e15d6",
    "05267ddc7c6829554466d192b19827fa7be6a1db807a60d89cb6a6978dabed11",
]


@pytest.mark.parametrize(
    "tokens,cache_salt,expected",
    [
        ([1, 2, 3, 4, 5, 6, 7, 8], None, _V2_GOLDEN_BOUNDARY_EXACT),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], None, _V2_GOLDEN_PARTIAL_TAIL),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "4242", _V2_GOLDEN_SALTED),
    ],
    ids=["boundary_exact", "partial_tail", "salted"],
)
def test_v2_block_hashes_match_frozen_wire_values(servers, tokens, cache_salt,
                                                  expected):
    """Pin the V2 routing hash to fixed values, not to whatever the engine computes.

    The other V2 cases here build their expectation with the same
    sequence_to_blockchain_keys the router calls, so they check the wiring -- the root
    skip and the final-token exclusion -- but move with the hash if its format ever
    changes. Routing compares these against hashes the engine produced, so the format is
    a cross-language wire contract: freeze it here so a change has to be deliberate.
    """
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4)

    block_hashes = router._compute_block_hashes([tokens],
                                                hash_algo=KV_CACHE_HASH_ALGO_V2,
                                                cache_salt=cache_salt)

    assert block_hashes == [expected]


def test_v2_sha256_64_block_hashes_are_big_endian_prefix_of_frozen_values(
        servers):
    """The 64-bit variant is the first 8 bytes of the same key, read big-endian."""
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4)

    block_hashes = router._compute_block_hashes(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
        hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64)

    expected = [
        int.from_bytes(bytes.fromhex(key)[:8], "big")
        for key in _V2_GOLDEN_PARTIAL_TAIL
    ]
    assert block_hashes == [expected]


# ── ResponsesRequest routing ──


def _message(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_harmony", [False, True])
async def test_kv_cache_aware_router_routes_responses_turns(
        servers, use_harmony, monkeypatch):
    """A later turn of a Responses conversation follows its cached prefix."""
    if use_harmony:
        # Load the Harmony vocab from the datasets root instead of downloading it.
        cache_dir = os.path.join(llm_datasets_root(), "tiktoken_vocab")
        monkeypatch.setenv("TIKTOKEN_RS_CACHE_DIR", cache_dir)
        monkeypatch.setenv("TIKTOKEN_ENCODINGS_BASE", cache_dir)
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=use_harmony)
    history = [_message("user", "plan a trip " * 10)]
    turn1 = ResponsesRequest(model="m", instructions="Be brief.", input=history)
    turn2 = ResponsesRequest(
        model="m",
        instructions="Be brief.",
        input=history +
        [_message("assistant", "day one"),
         _message("user", "add food")])
    with mock.patch.object(router,
                           "_get_tokenizer",
                           return_value=_PrefixCacheFakeTokenizer()):
        home, _ = await router.get_next_server(turn1)
        await router.finish_request(turn1)
        server, info = await router.get_next_server(turn2)
    assert server == home and info["match_length"] > 0
    # Routing ids are not stored on the request: the context worker renders
    # the prompt itself.
    assert turn1.prompt_token_ids is None
    if use_harmony:
        worker_ids, _ = await request_preprocess(turn2,
                                                 None,
                                                 None,
                                                 enable_store=False,
                                                 use_harmony=True)
        assert router._tokenize(turn2) == [worker_ids]


@pytest.mark.asyncio
async def test_responses_routing_tokens_match_the_worker_for_a_developer_message(
        servers):
    """Qwen3's chat template has no developer role; both sides render it as system."""
    from transformers import AutoConfig

    from tensorrt_llm.tokenizer import tokenizer_factory

    model_dir = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                tokenizer_dir=model_dir,
                                use_harmony=False)
    request = ResponsesRequest(model="m",
                               input=[
                                   _message("developer", "Answer in French."),
                                   _message("user", "plan a trip")
                               ])
    worker_ids, _ = await request_preprocess(
        request,
        None,
        None,
        enable_store=False,
        use_harmony=False,
        tokenizer=tokenizer_factory(model_dir),
        model_config=AutoConfig.from_pretrained(model_dir))
    assert router._tokenize(request) == [worker_ids]


# A byte-level tokenizer (one token per byte, so the rendered prompt decodes
# back exactly) whose template shows the `probe` chat-template kwarg, tool
# names, and the call each tool result binds to.
_ROUTER_PROBE_TEMPLATE = (
    "{% if probe is defined %}<probe:{{ probe }}>{% endif %}"
    "{% if tools %}{% for t in tools %}<tool:{{ t['function']['name'] }}>{% endfor %}{% endif %}"
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}"
    "{% if m['tool_call_id'] %}<result:{{ m['tool_call_id'] }}>{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def _byte_level_probe_tokenizer() -> Any:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {
        token: index
        for index, token in enumerate(
            sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    vocab["</s>"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                     use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend,
                                   eos_token="</s>",
                                   chat_template=_ROUTER_PROBE_TEMPLATE)


@pytest.fixture
def responses_extension_model() -> Any:
    """A scratch model type whose extension implements the Responses hooks.

    The request hook derives a chat-template kwarg from ``reasoning.effort``,
    renames tools via ``request.tools`` and ``serialize_tool``, and rejects a
    temperature above 1 (ValueError) or top_p == 0.0 (KeyError); the history
    hook joins the segments of a split tool result, appends a note, and
    rejects a conversation whose system message is
    ``_REJECTED_BY_THE_HISTORY_HOOK``.
    """
    from tensorrt_llm.serve import serving_extensions
    from tensorrt_llm.serve.serving_extensions import (
        ServingExtension, register_serving_extension)

    model_type = "router-test-responses-extension"

    class _ResponsesExtension(ServingExtension):

        def apply_chat_extensions(self, request: Any) -> None:
            # The chat hook derives differently (as kimi_k3's does); a worker
            # never runs it on a Responses request, so neither may the router.
            request.chat_template_kwargs = {"probe": "chat-hook"}

        def apply_responses_extensions(self, request: ResponsesRequest) -> None:
            if request.temperature is not None and request.temperature > 1.0:
                raise ValueError("temperature must be within [0, 1]")
            if request.top_p is not None and request.top_p == 0.0:
                raise KeyError("top_p cannot be zero")
            effort = (request.reasoning.effort
                      if request.reasoning is not None else None)
            if effort is not None:
                setattr(request, "chat_template_kwargs", {"probe": effort})
                setattr(request, "injected_chat_template_kwargs", ["probe"])
            if request.tools:
                rewritten = []
                for tool in request.tools:
                    if getattr(tool, "name", None) == "exec":
                        rewritten.append(
                            tool.model_copy(update={"name": "exec_rewritten"}))
                    else:
                        rewritten.append(tool)
                request.tools = rewritten

        def serialize_tool(self, tool: Any) -> dict[str, Any]:
            dumped = tool.model_dump()
            fn = dumped.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                dumped["function"] = {**fn, "name": f"ser_{fn['name']}"}
            return dumped

        def prepare_responses_history(
                self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if _message("system", _REJECTED_BY_THE_HISTORY_HOOK) in messages:
                raise ValueError("the history hook rejects this conversation")
            prepared: list[dict[str, Any]] = []
            seen: dict[Any, int] = {}
            for message in messages:
                call_id = message.get("tool_call_id")
                if message.get("role") == "tool" and call_id in seen:
                    first = prepared[seen[call_id]]
                    prepared[seen[call_id]] = {
                        **first, "content":
                        f"{first['content']}\n{message['content']}"
                    }
                    continue
                if message.get("role") == "tool":
                    seen[call_id] = len(prepared)
                prepared.append(message)
            return [*prepared, _message("user", "note from the extension")]

    with serving_extensions.SERVING_EXTENSIONS.isolated():
        register_serving_extension(
            model_types=(model_type, ))(_ResponsesExtension)
        yield model_type


_REJECTED_BY_THE_HISTORY_HOOK = "Reject this conversation."


def _responses_request_with_a_split_result(instructions: str = "Be brief.",
                                           leading_input: tuple[dict[str, Any],
                                                                ...] = (),
                                           **fields: Any) -> ResponsesRequest:
    return ResponsesRequest(model="m",
                            instructions=instructions,
                            input=[
                                *leading_input,
                                _message("user", "run it"),
                                {
                                    "type": "function_call",
                                    "call_id": "a",
                                    "name": "exec",
                                    "arguments": "{}"
                                },
                                {
                                    "type": "function_call_output",
                                    "call_id": "a",
                                    "output": "A1"
                                },
                                {
                                    "type": "function_call_output",
                                    "call_id": "a",
                                    "output": "A2"
                                },
                            ],
                            tools=[{
                                "type": "function",
                                "name": "exec",
                                "parameters": {
                                    "type": "object"
                                }
                            }],
                            **fields)


async def _worker_prompt_ids(request: ResponsesRequest, hf_tokenizer: Any,
                             model_type: str) -> list[int]:
    from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer

    worker_ids, _ = await request_preprocess(
        request,
        None,
        None,
        enable_store=False,
        use_harmony=False,
        tokenizer=TransformersTokenizer(hf_tokenizer),
        model_config=type("Config", (), {"model_type": model_type})())
    return worker_ids


@pytest.mark.asyncio
async def test_responses_routing_tokens_follow_the_workers_extension(
        servers: list[str], responses_extension_model: str) -> None:
    """The router runs the model's Responses hooks as the worker does, on a copy."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = _responses_request_with_a_split_result(
        reasoning={"effort": "high"})
    as_sent = request.model_dump()

    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=responses_extension_model):
        router_ids = router._tokenize(request)

    # The hooks ran on a copy: the request the worker receives is as sent.
    assert request.model_dump() == as_sent
    assert not hasattr(request, "chat_template_kwargs")
    # The worker prepares its own copy of the request in place.
    worker_ids = await _worker_prompt_ids(request.model_copy(deep=True),
                                          hf_tokenizer,
                                          responses_extension_model)
    assert router_ids == [worker_ids]
    prompt = hf_tokenizer.decode(router_ids[0])
    assert prompt.startswith("<probe:high>") and "chat-hook" not in prompt
    assert "<tool:ser_exec_rewritten>" in prompt
    assert "<|tool|>A1\nA2<result:a>" in prompt and "note from the extension" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("rejection,exc_type", [
    (dict(temperature=1.5), ValueError),
    (dict(top_p=0.0), KeyError),
    (dict(leading_input=(_message("system", _REJECTED_BY_THE_HISTORY_HOOK), )),
     ValueError),
],
                         ids=[
                             "request hook", "non-ValueError hook",
                             "history hook"
                         ])
async def test_responses_routing_falls_back_to_the_request_as_sent_when_rejected(
        servers: list[str], responses_extension_model: str,
        rejection: dict[str, Any], exc_type: type[Exception]) -> None:
    """A request a Responses hook rejects is routed on the generic conversion; the worker answers it."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = _responses_request_with_a_split_result(
        reasoning={"effort": "high"}, **rejection)

    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=responses_extension_model):
        router_ids = router._tokenize(request)

    with pytest.raises(exc_type):
        await _worker_prompt_ids(request.model_copy(deep=True), hf_tokenizer,
                                 responses_extension_model)
    as_sent_ids = await _worker_prompt_ids(
        request, hf_tokenizer, "router-test-model-without-extension")
    assert router_ids == [as_sent_ids]
    prompt = hf_tokenizer.decode(router_ids[0])
    assert "<probe:" not in prompt and "note from the extension" not in prompt
    assert "<tool:exec>" in prompt
    assert "<|tool|>A1<result:a><|tool|>A2<result:a>" in prompt


def test_responses_routing_skips_model_copy_without_custom_hooks(
        servers: list[str]) -> None:
    """Routing skips deep-copying the Responses request when no Responses hook is overridden."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = _responses_request_with_a_split_result()
    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value="router-test-model-without-extension"), \
            mock.patch.object(ResponsesRequest, "model_copy",
                              side_effect=AssertionError("unexpected copy")):
        router_ids = router._tokenize(request)

    assert "<tool:exec>" in hf_tokenizer.decode(router_ids[0])


def test_responses_routing_warns_once_on_mismatched_worker_fingerprint(
        servers: list[str]) -> None:
    """Responses routing warns once per reason when worker render fingerprints diverge."""
    from tensorrt_llm.serve import router_utils

    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    router.set_published_render_fingerprints({s: None for s in servers})
    chat_req = ChatCompletionRequest(model="m",
                                     messages=[{
                                         "role": "user",
                                         "content": "hello"
                                     }])
    request = ResponsesRequest(model="m", input="hello")

    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value="router-test-model-without-extension"), \
            mock.patch.object(router_utils.logger, "warning") as warn:
        # An earlier chat warning for the same mismatch must not suppress Responses.
        router._tokenize(chat_req)
        assert warn.call_count == 1
        router._tokenize(request)
        router._tokenize(request)

    assert warn.call_count == 2
    assert "estimated prompt ids" in warn.call_args.args[0]


@pytest.mark.asyncio
async def test_responses_routing_matches_worker_on_include_template_filtering(
        servers: list[str], responses_extension_model: str) -> None:
    """Router passes template_source when deriving kwargs so include-template filtering matches worker."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    hf_tokenizer.chat_template = (
        "{% if false %}{% include 'unused' %}{% endif %}"
        "{{ probe | default('unset') }}|"
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    )
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(model="m",
                               input="hi",
                               reasoning={"effort": "high"})
    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=responses_extension_model):
        router_ids = router._tokenize(request)
    worker_ids = await _worker_prompt_ids(request.model_copy(deep=True),
                                          hf_tokenizer,
                                          responses_extension_model)
    assert router_ids == [worker_ids]
    assert hf_tokenizer.decode(router_ids[0]).startswith("unset|")


def test_responses_routing_rejected_hook_with_media_does_not_reenter_extension(
        servers: list[str], responses_extension_model: str) -> None:
    """When a rejected hook falls back to media text length, serialize_tool stays generic."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(
        model="m",
        temperature=1.5,
        tools=[{
            "type": "function",
            "name": "exec",
            "parameters": {
                "type": "object"
            },
        }],
        input=[{
            "type":
            "message",
            "role":
            "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "describe this"
                },
                {
                    "type": "input_image",
                    "image_url": "https://example.com/cat.png"
                },
            ],
        }],
    )
    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=responses_extension_model):
        router_ids = router._tokenize(request)

    prompt = hf_tokenizer.decode(router_ids[0])
    assert "<tool:exec>" in prompt and "ser_exec" not in prompt


@pytest.mark.asyncio
async def test_responses_routing_matches_worker_on_deferred_tools(
        servers: list[str]) -> None:
    """Router preserves native deferred tool declarations when the template reads deferred_render_mode."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    hf_tokenizer.chat_template = (
        "{% set deferred_render_mode = deferred_render_mode | default('native') %}"
        "{% for t in tools %}[{{ t['function']['name'] }}:defer={{ t['function'].get('defer_loading', 'none') }}]{% endfor %}"
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    )
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(
        model="m",
        input="hi",
        tools=[{
            "type": "function",
            "name": "deferred_exec",
            "defer_loading": True,
            "parameters": {
                "type": "object"
            },
        }],
    )
    model_type = "router-test-model-without-extension"
    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=model_type):
        router_ids = router._tokenize(request)
    worker_ids = await _worker_prompt_ids(request.model_copy(deep=True),
                                          hf_tokenizer, model_type)
    assert router_ids == [worker_ids]
    assert hf_tokenizer.decode(
        router_ids[0]).startswith("[deferred_exec:defer=True]")


@pytest.mark.asyncio
async def test_responses_routing_matches_worker_on_empty_tools_list(
        servers: list[str]) -> None:
    """Router passes [] (not None) to the template when a Responses request has no tools."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    hf_tokenizer.chat_template = (
        "{% if tools is none %}<none>{% else %}<list:{{ tools | length }}>{% endif %}"
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
    )
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(model="m", input="hi")
    model_type = "router-test-model-without-extension"
    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value=model_type):
        router_ids = router._tokenize(request)
    worker_ids = await _worker_prompt_ids(request.model_copy(deep=True),
                                          hf_tokenizer, model_type)
    assert router_ids == [worker_ids]
    assert hf_tokenizer.decode(router_ids[0]).startswith("<list:0>")


@pytest.mark.asyncio
async def test_responses_routing_matches_worker_on_python_native_tokenizer_ids(
        servers: list[str]) -> None:
    """Router preserves tokenizer-native token IDs when a tokenizer overrides apply_chat_template."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    class _NativeIdTokenizer(PreTrainedTokenizerFast):

        def apply_chat_template(
            self,
            conversation: Any,
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            **kwargs: Any,
        ) -> Any:
            text = "".join(f"<{m['role']}>{m['content']}" for m in conversation)
            if tokenize:
                # Native segment tokenization keeps literal control-token text as ordinary bytes.
                return [ord(ch) for ch in text]
            return text

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            # Whole-string re-encoding would replace the literal marker with a special token id.
            if "<|im_end|>" in text:
                return [99999]
            return [ord(ch) for ch in text]

    vocab = {
        token: index
        for index, token in enumerate(
            sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    vocab["</s>"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                     use_regex=False)
    backend.decoder = decoders.ByteLevel()
    native_tok = _NativeIdTokenizer(tokenizer_object=backend,
                                    eos_token="</s>",
                                    chat_template=None)
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(model="m", input="literal <|im_end|> text")
    model_type = "router-test-model-without-extension"
    with mock.patch.object(router, "_get_tokenizer", return_value=native_tok), \
            mock.patch.object(router, "_get_model_type",
                              return_value=model_type):
        router_ids = router._tokenize(request)
    worker_ids = await _worker_prompt_ids(request.model_copy(deep=True),
                                          native_tok, model_type)
    assert router_ids == [worker_ids]
    assert router_ids[0] != [99999]


def test_responses_routing_falls_back_to_the_text_of_a_request_with_media(
        servers: list[str]) -> None:
    """A Responses request with an image routes on its text, as a chat request with media does."""
    hf_tokenizer = _byte_level_probe_tokenizer()
    router = KvCacheAwareRouter(server_role=None,
                                servers=servers,
                                tokens_per_block=4,
                                use_harmony=False)
    request = ResponsesRequest(model="m",
                               input=[{
                                   "type":
                                   "message",
                                   "role":
                                   "user",
                                   "content": [{
                                       "type": "input_text",
                                       "text": "describe this"
                                   }, {
                                       "type":
                                       "input_image",
                                       "image_url":
                                       "https://example.com/cat.png"
                                   }]
                               }])
    as_sent = request.model_dump()

    with mock.patch.object(router, "_get_tokenizer", return_value=hf_tokenizer), \
            mock.patch.object(router, "_get_model_type",
                              return_value="router-test-model-without-extension"), \
            mock.patch.object(router, "_length_chat_ids",
                              wraps=router._length_chat_ids) as length_chat_ids:
        router_ids = router._tokenize(request)

    # The worker receives the request with its image.
    assert request.model_dump() == as_sent
    assert length_chat_ids.call_count == 1
    assert hf_tokenizer.decode(
        router_ids[0]) == "<|user|>describe this<|assistant|>"


@pytest.mark.asyncio
async def test_conversation_router_tells_responses_conversations_apart():
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2", "server3"])
    home_a, _ = await router.get_next_server(
        ResponsesRequest(model="m", input="topic A " * 200))
    home_b, _ = await router.get_next_server(
        ResponsesRequest(model="m", input="topic B " * 200))
    later_a = ResponsesRequest(model="m",
                               input=[
                                   _message("user", "topic A " * 200),
                                   _message("assistant", "done"),
                                   _message("user", "again")
                               ])
    assert home_b != home_a
    assert (await router.get_next_server(later_a))[0] == home_a


@pytest.mark.asyncio
@pytest.mark.parametrize("relay",
                         [None, "prompt_token_ids", "prompt_token_ids_b64"])
async def test_responses_request_relayed_prompt_token_ids(relay):
    """Routers use relayed prompt ids, plain or base64, and count the text without them."""
    token_ids = list(range(40))
    request = ResponsesRequest(
        model="m",
        input="hello " * 10,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only" if relay else "context_only"))
    if relay == "prompt_token_ids_b64":
        request.prompt_token_ids_b64 = base64.b64encode(
            np.asarray(token_ids, dtype=np.int32).tobytes()).decode()
    elif relay:
        request.prompt_token_ids = token_ids
    relayed = [token_ids] if relay else None

    router = LoadBalancingRouter(server_role=None,
                                 servers=["server1"],
                                 use_tokens=True)
    await router.get_next_server(request)
    assert router._server_state["server1"]._num_active_tokens == (
        len(token_ids) if relay else len(responses_request_text(request)))
    await router.finish_request(request)
    assert router._server_state["server1"]._num_active_tokens == 0
    assert ConversationRouter._try_extract_token_ids(request) == relayed
    if relay:
        kv_router = KvCacheAwareRouter(server_role=None, servers=["server1"])
        with mock.patch.object(kv_router,
                               "_get_tokenizer",
                               side_effect=AssertionError):
            assert kv_router._tokenize(request) == relayed
    # A base64 relay is decoded for routing, not expanded onto the request.
    assert request.prompt_token_ids == (token_ids if relay == "prompt_token_ids"
                                        else None)


# new_conversation_follow="always": every match is followed and a server's
# load is its backlog of estimated uncached prompt tokens.
_FOLLOW_ALWAYS_ARGS = dict(_NEW_CONV_ARGS, new_conversation_follow="always")


def test_conversation_router_rejects_unknown_follow_mode():
    with pytest.raises(ValueError, match="new_conversation_follow"):
        ConversationRouter(server_role=None,
                           servers=["server1"],
                           new_conversation_follow="sometimes")


@pytest.mark.asyncio
async def test_conversation_router_follow_always_follows_a_shared_preamble():
    """A new conversation follows its match however busy that server is.

    That holds also when the match is a preamble every conversation shares.
    """
    servers = ["server1", "server2", "server3", "server4"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_FOLLOW_ALWAYS_ARGS)
    requests = [
        _conv_token_request(f"conv-{index}", _SHARED_PREFIX + [index] * 40)
        for index in range(16)
    ]
    placed = [(await router.get_next_server(request))[0]
              for request in requests]
    assert set(placed) == {placed[0]}
    for request in requests:
        await router.finish_request(request)


@pytest.mark.asyncio
async def test_conversation_router_follow_always_load_is_the_uncached_backlog():
    """Load counts the estimated uncached prompt tokens.

    A followed conversation adds its prompt past the matched prefix, a known
    conversation the growth of its prompt (at least one block).
    """
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2"],
                                **_FOLLOW_ALWAYS_ARGS)
    root = _conv_token_request("root", _SHARED_PREFIX + [1] * 40)
    server, _ = await router.get_next_server(root)
    assert router._get_content_load(server) == 296

    sibling = _conv_token_request("root::sub", _SHARED_PREFIX + [2] * 40)
    assert (await router.get_next_server(sibling))[0] == server
    assert router._get_content_load(server) == 296 + 40

    turn = _conv_token_request("root", _SHARED_PREFIX + [1] * 40 + [5] * 100)
    assert (await router.get_next_server(turn))[0] == server
    tiny_turn = _conv_token_request("root",
                                    _SHARED_PREFIX + [1] * 40 + [5] * 101)
    assert (await router.get_next_server(tiny_turn))[0] == server
    assert router._get_content_load(server) == 296 + 40 + 100 + 16

    # An unmatched new conversation goes to the server with less backlog.
    other = _conv_token_request("other", list(range(5000, 5300)))
    assert (await router.get_next_server(other))[0] != server
    for request in (root, sibling, turn, tiny_turn, other):
        await router.finish_request(request)
    assert sum(router._server_content_load.values()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("follow", ["specific", "always"])
async def test_conversation_router_logs_follow_counts(monkeypatch, follow):
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2"],
                                new_conversation_follow=follow,
                                **_NEW_CONV_ARGS)
    lines = []
    monkeypatch.setattr("tensorrt_llm.serve.router.logger.info", lines.append)
    for index in range(256):
        tokens = (_SHARED_PREFIX if index % 2 else list(
            range(10_000 * (index + 1), 10_000 * (index + 1) + 256)))
        request = _conv_token_request(f"conv-{index}", tokens + [index] * 8)
        await router.get_next_server(request)
        await router.finish_request(request)
    counts = [line for line in lines if line.startswith("ConversationRouter")]
    assert len(counts) == 1
    assert counts[0].endswith(
        "/256 new conversations followed a matching earlier conversation")


@pytest.mark.asyncio
async def test_conversation_router_follow_always_keys_carry_token_counts():
    """Coordinator path: the routing key carries the token estimate.

    The coordinator adds it to the server's load and /finish subtracts it.
    """
    servers = ["server1", "server2", "server3"]
    router = ConversationRouter(server_role=None,
                                servers=servers,
                                **_FOLLOW_ALWAYS_ARGS)
    sibling_a = _conv_token_request("t::sa:a", _SHARED_PREFIX + [1] * 40)
    sibling_b = _conv_token_request("t::sa:b", _SHARED_PREFIX + [2] * 40)

    key = router.routing_key(sibling_a)
    assert key == {"conversation_id": "t::sa:a", "num_tokens": 296}
    server, info, _ = await router.get_next_server_by_key(key, req_id=1)
    assert server is None and info == {ROUTING_CONTENT_REQUIRED: True}

    content_key = router.content_routing_key(sibling_a)
    assert content_key["num_tokens"] == 296
    server_a, _, _ = await router.get_next_server_by_key(content_key, req_id=1)
    assert router._server_content_load[server_a] == 296
    server_b, _, _ = await router.get_next_server_by_key(
        router.content_routing_key(sibling_b), req_id=2)
    assert server_b == server_a
    assert router._server_content_load[server_a] == 296 + 40

    await router.finish_request_by_id(1)
    await router.finish_request_by_id(2)
    assert sum(router._server_content_load.values()) == 0


@pytest.mark.asyncio
async def test_conversation_router_follow_always_keys_without_id_count_tokens():
    """Coordinator path: a request without a conversation_id counts tokens.

    Its estimated prompt tokens are its load, so loads of requests with and
    without a conversation_id add up in the same unit.
    """
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2"],
                                **_FOLLOW_ALWAYS_ARGS)
    anonymous = CompletionRequest(
        model="TinyLlama",
        prompt=list(range(7000, 7300)),
        disaggregated_params=DisaggregatedParams(request_type="context_only"))
    key = router.routing_key(anonymous)
    assert key == {"conversation_id": None, "num_tokens": 300}
    server, _, _ = await router.get_next_server_by_key(key, req_id=1)
    assert router._server_content_load[server] == 300

    # A conversation goes to the other server, which has no backlog.
    conv = _conv_token_request("conv", list(range(9000, 9100)))
    other, _, _ = await router.get_next_server_by_key(
        router.content_routing_key(conv), req_id=2)
    assert other != server
    assert router._server_content_load[other] == 100

    await router.finish_request_by_id(1)
    await router.finish_request_by_id(2)
    assert sum(router._server_content_load.values()) == 0


_LONG_PROMPT = list(range(20_000, 50_000))  # 30000 tokens


@pytest.mark.asyncio
async def test_conversation_router_follow_always_retry_after_failure_counts_whole_prompt(
):
    """A failed request leaves no prompt behind for the backlog of its retry.

    Its retry is loaded with the whole prompt; a request that succeeds leaves
    its prompt, and a failure puts back no entry a later request has set.
    """
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2"],
                                **_FOLLOW_ALWAYS_ARGS)
    first = _conv_token_request("conv", _LONG_PROMPT)
    server, _ = await router.get_next_server(first)
    await router.finish_request(first, success=False)

    retry = _conv_token_request("conv", _LONG_PROMPT)
    assert (await router.get_next_server(retry))[0] == server
    assert router._get_content_load(server) == 30_000
    await router.finish_request(retry)

    # Succeeded: the next turn adds only its growth.
    turn = _conv_token_request("conv", _LONG_PROMPT + [7] * 100)
    assert (await router.get_next_server(turn))[0] == server
    assert router._get_content_load(server) == 100

    # The turn fails after a later turn was routed: the later turn's entry stays.
    later = _conv_token_request("conv", _LONG_PROMPT + [7] * 200)
    assert (await router.get_next_server(later))[0] == server
    await router.finish_request(turn, success=False)
    await router.finish_request(later)
    last = _conv_token_request("conv", _LONG_PROMPT + [7] * 300)
    await router.get_next_server(last)
    assert router._get_content_load(server) == 100
    await router.finish_request(last)
    assert sum(router._server_content_load.values()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("by_key", [False, True], ids=["request", "req_id"])
async def test_conversation_router_follow_always_two_failed_requests_leave_no_entry(
        by_key):
    """Two requests of a conversation in flight both fail.

    The one that finishes first releases nothing the other still holds: the
    retry counts its whole prompt.
    """
    router = ConversationRouter(server_role=None,
                                servers=["server1", "server2"],
                                **_FOLLOW_ALWAYS_ARGS)
    earlier = _conv_token_request("conv", _LONG_PROMPT)
    later = _conv_token_request("conv", _LONG_PROMPT + [7] * 100)
    retry = _conv_token_request("conv", _LONG_PROMPT + [7] * 100)

    async def route(request, req_id, content=False):
        if not by_key:
            return (await router.get_next_server(request))[0]
        key = (router.content_routing_key(request)
               if content else router.routing_key(request))
        return (await router.get_next_server_by_key(key, req_id=req_id))[0]

    async def finish(request, req_id, success):
        if by_key:
            await router.finish_request_by_id(req_id, success=success)
        else:
            await router.finish_request(request, success=success)

    server = await route(earlier, 1, content=True)
    assert await route(later, 2) == server
    for request, req_id in [(earlier, 1), (later, 2)]:
        await finish(request, req_id, success=False)

    assert await route(retry, 3) == server
    load = (router._server_content_load[server]
            if by_key else router._get_content_load(server))
    assert load == 30_100
    await finish(retry, 3, success=True)
    assert not router._conv_tokens_undo and not router._conv_tokens_setter


@pytest.mark.asyncio
async def test_delegating_router_inline_routing_key_and_batched_finish(
        monkeypatch):
    """Inline O(1) routing keys, batched POST /finish retries, and HTTP 400 fallback."""
    from tensorrt_llm.serve import router as router_mod

    lb_router = LoadBalancingRouter(server_role=None, servers=["s1", "s2"])
    lb_tokens_router = LoadBalancingRouter(server_role=None,
                                           servers=["s1", "s2"],
                                           use_tokens=True)
    conv_router = ConversationRouter(server_role=None,
                                     servers=["s1", "s2"],
                                     new_conversation_min_match_blocks=0)
    conv_always_router = ConversationRouter(server_role=None,
                                            servers=["s1", "s2"],
                                            new_conversation_follow="always",
                                            new_conversation_min_match_blocks=1)
    kv_router = KvCacheAwareRouter(server_role=None, servers=["s1", "s2"])
    assert not lb_router.routing_key_is_cpu_bound
    assert lb_tokens_router.routing_key_is_cpu_bound
    assert not conv_router.routing_key_is_cpu_bound
    assert conv_always_router.routing_key_is_cpu_bound
    assert kv_router.routing_key_is_cpu_bound

    # Inline routing_key avoids asyncio.to_thread for O(1) routers.
    delegating = CoordinatorDelegatingRouter("http://coordinator", lb_router,
                                             "generation")
    delegating._post_select = mock.AsyncMock(return_value={
        "server": "s1",
        "info": {}
    })
    req = CompletionRequest(model="m",
                            prompt="hi",
                            disaggregated_params=DisaggregatedParams(
                                request_type="generation_only",
                                ctx_request_id=7))
    with mock.patch("tensorrt_llm.serve.router.asyncio.to_thread",
                    side_effect=AssertionError("unexpected to_thread")):
        server, _ = await delegating.get_next_server(req)
    assert server == "s1"

    # Transient errors retry until 200, and exhaustion stops cleanly without raising.
    monkeypatch.setattr(router_mod, "COORDINATOR_FINISH_RETRY_DELAY_S", 0.0)
    retry_session = mock.MagicMock()
    retry_session.post = mock.MagicMock(side_effect=[
        _msgpack_response(500, {"error": "temporary"}),
        aiohttp.ClientError("reset"),
        _msgpack_response(200, {}),
    ])
    retry_session.close = mock.AsyncMock()
    delegating._session = retry_session
    await delegating._finish_batch_async([(1, True), (2, True)])
    assert delegating._batch_finish_supported
    assert retry_session.post.call_count == 3

    exhaust_session = mock.MagicMock()
    exhaust_session.post = mock.MagicMock(
        side_effect=[_msgpack_response(503, {"error": "busy"})] *
        router_mod.COORDINATOR_FINISH_MAX_ATTEMPTS)
    exhaust_session.close = mock.AsyncMock()
    delegating._session = exhaust_session
    await delegating._finish_batch_async([(3, True), (4, True)])
    assert delegating._batch_finish_supported
    assert exhaust_session.post.call_count == router_mod.COORDINATOR_FINISH_MAX_ATTEMPTS

    # Legacy 400 fallback releases the 400 response before replaying single items.
    in_flight_posts = 0
    max_concurrent_posts = 0
    responses = iter([
        _msgpack_response(400,
                          {"error": "body must include 'role' and 'req_id'"}),
        _msgpack_response(200, {}),
        _msgpack_response(200, {}),
    ])

    class _TrackedPostCtx:

        def __init__(self, inner):
            self._inner = inner

        async def __aenter__(self):
            nonlocal in_flight_posts, max_concurrent_posts
            in_flight_posts += 1
            max_concurrent_posts = max(max_concurrent_posts, in_flight_posts)
            return await self._inner.__aenter__()

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal in_flight_posts
            try:
                return await self._inner.__aexit__(exc_type, exc, tb)
            finally:
                in_flight_posts -= 1

    session = mock.MagicMock()
    session.post = mock.MagicMock(
        side_effect=lambda *_a, **_kw: _TrackedPostCtx(next(responses)))
    session.close = mock.AsyncMock()
    delegating._session = session
    await delegating._finish_batch_async([(10, True), (11, False)])
    assert not delegating._batch_finish_supported
    assert max_concurrent_posts == 1
    posted = [
        msgpack.unpackb(call.kwargs["data"], raw=False)
        for call in session.post.call_args_list
    ]
    assert posted == [
        {
            "role": "generation",
            "items": [[10, True], [11, False]]
        },
        {
            "role": "generation",
            "req_id": 10,
            "success": True
        },
        {
            "role": "generation",
            "req_id": 11,
            "success": False
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_items",
    [
        [[10, True], [11]],
        [[10, True], [True, True]],
        [[10, True], [11, "yes"]],
        "oversized",
    ],
)
async def test_coordinator_finish_batch_rejects_invalid_before_dispatch(
        bad_items):
    """Malformed or oversized finish batches fail 400 before releasing any ID."""
    from tensorrt_llm.serve.coordinator_server import (
        COORDINATOR_FINISH_BATCH_MAX, CoordinatorServer)

    if bad_items == "oversized":
        bad_items = [[i, True] for i in range(COORDINATOR_FINISH_BATCH_MAX + 1)]
    coord = SimpleNamespace(
        cluster_storage=None,
        finish=mock.AsyncMock(),
        finish_batch=mock.AsyncMock(),
        ctx_router=SimpleNamespace(pooled=False),
        gen_router=SimpleNamespace(pooled=False),
    )
    server = CoordinatorServer(coord)
    raw_req = mock.AsyncMock()
    raw_req.body = mock.AsyncMock(return_value=msgpack.packb(
        {
            "role": "generation",
            "items": bad_items
        }, use_bin_type=True))
    resp = await server.finish(raw_req)
    assert resp.status_code == 400
    coord.finish_batch.assert_not_awaited()
    coord.finish.assert_not_awaited()


@pytest.mark.asyncio
async def test_coordinator_finish_batch_boundaries_and_pooled_rejection():
    """Empty and max-size batches dispatch via finish_batch; pooled roles reject."""
    from tensorrt_llm.serve.coordinator_server import (
        COORDINATOR_FINISH_BATCH_MAX, CoordinatorServer)
    from tensorrt_llm.serve.router import COORDINATOR_FINISH_BATCH_SIZE

    assert COORDINATOR_FINISH_BATCH_SIZE <= COORDINATOR_FINISH_BATCH_MAX

    coord = SimpleNamespace(
        cluster_storage=None,
        finish=mock.AsyncMock(),
        finish_batch=mock.AsyncMock(),
        ctx_router=SimpleNamespace(pooled=False),
        gen_router=SimpleNamespace(pooled=False),
    )
    server = CoordinatorServer(coord)

    def _raw(payload):
        req = mock.AsyncMock()
        req.body = mock.AsyncMock(
            return_value=msgpack.packb(payload, use_bin_type=True))
        return req

    mixed = {
        "role": "context",
        "items": [[10, False]],
        "context_admission": "old"
    }
    assert (await server.finish(_raw(mixed))).status_code == 400
    coord.finish_batch.assert_not_awaited()
    coord.finish.assert_not_awaited()

    assert (await server.finish(_raw({
        "role": "generation",
        "items": [],
    }))).status_code == 200
    coord.finish_batch.assert_not_awaited()
    coord.finish.assert_not_awaited()

    max_items = [[i, True] for i in range(COORDINATOR_FINISH_BATCH_MAX)]
    assert (await
            server.finish(_raw({
                "role": "generation",
                "items": max_items,
            }))).status_code == 200
    coord.finish_batch.assert_awaited_once_with(
        "generation", [(i, True) for i in range(COORDINATOR_FINISH_BATCH_MAX)])
    coord.finish.assert_not_awaited()

    coord.finish_batch.reset_mock()
    assert (await server.finish(
        _raw({
            "role": "generation",
            "items": [[10, True], [11, False]],
        }))).status_code == 200
    coord.finish_batch.assert_awaited_once_with("generation", [(10, True),
                                                               (11, False)])
    coord.finish.assert_not_awaited()

    coord.finish_batch.reset_mock()
    coord.gen_router.pooled = True
    assert (await
            server.finish(_raw({
                "role": "generation",
                "items": [[10, True]],
            }))).status_code == 400
    coord.finish_batch.assert_not_awaited()
    coord.finish.assert_not_awaited()


@pytest.mark.asyncio
async def test_delegating_router_finish_worker_batches_and_respects_bypass():
    """Finish worker caps batches at COORDINATOR_FINISH_BATCH_SIZE and keeps pooled/disabled single."""
    from tensorrt_llm.llmapi.disagg_utils import ServerRole
    from tensorrt_llm.serve.router import (COORDINATOR_FINISH_BATCH_SIZE,
                                           PooledLoadBalancingRouter)

    async def _run_worker(local_router, count, batch_enabled=True):
        router = CoordinatorDelegatingRouter("http://coordinator", local_router,
                                             "generation")
        router._batch_finish_supported = batch_enabled
        posted = []

        def _post(_url, *, data, **_kwargs):
            posted.append(msgpack.unpackb(data, raw=False))
            return _msgpack_response(200, {})

        session = mock.MagicMock()
        session.post = mock.MagicMock(side_effect=_post)
        session.close = mock.AsyncMock()
        router._session = session
        for rid in range(count):
            router._finish_queue.put_nowait((rid, True))
        worker = asyncio.create_task(router._finish_worker())
        router._finish_workers.add(worker)
        try:
            await asyncio.wait_for(router._finish_queue.join(), timeout=2.0)
        finally:
            await router.close()
        return posted

    lb = LoadBalancingRouter(server_role=None, servers=["s1"])
    batched = await _run_worker(lb,
                                COORDINATOR_FINISH_BATCH_SIZE + 1,
                                batch_enabled=True)
    assert batched == [
        {
            "role": "generation",
            "items":
            [[rid, True] for rid in range(COORDINATOR_FINISH_BATCH_SIZE)],
        },
        {
            "role": "generation",
            "req_id": COORDINATOR_FINISH_BATCH_SIZE,
            "success": True,
        },
    ]

    disabled = await _run_worker(lb, 2, batch_enabled=False)
    assert disabled == [
        {
            "role": "generation",
            "req_id": 0,
            "success": True
        },
        {
            "role": "generation",
            "req_id": 1,
            "success": True
        },
    ]

    pooled_lb = PooledLoadBalancingRouter(
        server_role=ServerRole.GENERATION,
        servers=["s1"],
        max_requests_per_server=4,
    )
    pooled_posts = await _run_worker(pooled_lb, 2, batch_enabled=True)
    assert pooled_posts == [
        {
            "role": "generation",
            "req_id": 0,
            "success": True
        },
        {
            "role": "generation",
            "req_id": 1,
            "success": True
        },
    ]


@pytest.mark.asyncio
async def test_coordinator_single_reaper_and_finish_batch(monkeypatch):
    """Single reaper expires stale reservations deterministically and supports finish_batch."""
    from tensorrt_llm.llmapi.disagg_utils import (CtxGenServerConfig,
                                                  DisaggServerConfig,
                                                  ServerRole)
    from tensorrt_llm.serve.disagg_coordinator import (
        COORDINATOR_RESERVATION_TIMEOUT_ENV, DisaggCoordinatorService,
        reservation_timeout)

    for bad_env in ("nan", "inf", "-inf"):
        monkeypatch.setenv(COORDINATOR_RESERVATION_TIMEOUT_ENV, bad_env)
        with pytest.raises(ValueError, match="finite"):
            reservation_timeout()
    monkeypatch.delenv(COORDINATOR_RESERVATION_TIMEOUT_ENV, raising=False)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            reservation_timeout(bad_val)
        with pytest.raises(ValueError, match="finite"):
            reservation_timeout(1.0, bad_val)

    config = DisaggServerConfig(
        ctx_router_config=RouterConfig(type="round_robin",
                                       server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.GENERATION),
        server_configs=[
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9102),
        ],
    )
    coordinator = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=60.0,
    )
    assert isinstance(coordinator.gen_router, LoadBalancingRouter)
    try:
        for rid in range(50):
            await coordinator.select("generation", {}, rid, None)
        reaper = coordinator._reaper_task
        assert reaper is not None and not reaper.done()
        assert len(coordinator._reservation_tasks) == 50

        # Batch-finish 48 items through DisaggCoordinatorService.finish_batch
        # while the long setup TTL prevents runner pauses from expiring early.
        await coordinator.finish_batch("generation",
                                       [(rid, True) for rid in range(48)])
        assert len(coordinator._reservation_tasks) == 2
        assert (sum(
            st._num_active_requests
            for st in coordinator.gen_router._server_state.values()) == 2)

        # Shorten rid=49's deadline while keeping rid=48 renewed to a long TTL.
        expired_49 = asyncio.Event()
        orig_gen_finish = coordinator.gen_router.finish_request_by_id

        async def _track_gen_finish(req_id, success=True):
            await orig_gen_finish(req_id, success)
            if req_id == 49 and not success:
                expired_49.set()

        coordinator.gen_router.finish_request_by_id = _track_gen_finish
        coordinator._reservation_timeout_secs = 0.02
        await coordinator.renew("generation", 49)
        coordinator._reservation_timeout_secs = 60.0
        await coordinator.renew("generation", 48)
        await asyncio.wait_for(expired_49.wait(), timeout=2.0)
        assert ("generation", 49) not in coordinator._reservation_tasks
        assert ("generation", 48) in coordinator._reservation_tasks
        assert (sum(
            st._num_active_requests
            for st in coordinator.gen_router._server_state.values()) == 1)

        # Finishing the last reservation wakes the reaper and lets it exit cleanly.
        await coordinator.finish("generation", 48, True)
        assert coordinator._reservation_tasks == {}
        await asyncio.wait_for(reaper, timeout=2.0)
        assert coordinator._reaper_task is None
    finally:
        await coordinator.stop()

    # Earlier deadline wakes a reaper already waiting on a much longer lease.
    pooled_cfg = DisaggServerConfig(
        ctx_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(
            type="load_balancing",
            server_role=ServerRole.GENERATION,
            args={"max_requests_per_server": 2},
        ),
        server_configs=[
            CtxGenServerConfig(type="ctx", hostname="127.0.0.1", port=9100),
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
        ],
    )
    pooled_coord = DisaggCoordinatorService(
        pooled_cfg,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=0.05,
    )
    try:
        assert isinstance(pooled_coord.ctx_router, LoadBalancingRouter)
        ctx_expired = asyncio.Event()
        orig_ctx_finish = pooled_coord.ctx_router.finish_request_by_id

        async def _track_ctx_finish(req_id, success=True):
            await orig_ctx_finish(req_id, success)
            if req_id == 2 and not success:
                ctx_expired.set()

        pooled_coord.ctx_router.finish_request_by_id = _track_ctx_finish

        # Arm the long pooled generation reservation first and yield so the
        # reaper enters wakeup.wait() on the long lease before context arrives.
        await pooled_coord.select("generation", {}, 1, None)
        await asyncio.sleep(0)
        assert pooled_coord._reaper_wakeup is not None
        assert not pooled_coord._reaper_wakeup.is_set()
        await pooled_coord.select("context", {}, 2, None)
        await asyncio.wait_for(ctx_expired.wait(), timeout=2.0)
        assert ("context", 2) not in pooled_coord._reservation_tasks
        assert ("generation", 1) in pooled_coord._reservation_tasks
        with pytest.raises(ValueError, match="pooled"):
            await pooled_coord.finish_batch("generation", [(1, True)])
    finally:
        await pooled_coord.stop()


@pytest.mark.asyncio
async def test_coordinator_reaper_heap_compaction_preserves_live_expiry(
        monkeypatch):
    """Compacting >1024 stale heap entries preserves live expiry and avoids duplicate dispatches."""
    from tensorrt_llm.llmapi.disagg_utils import (CtxGenServerConfig,
                                                  DisaggServerConfig,
                                                  ServerRole)
    from tensorrt_llm.serve import disagg_coordinator as coord_mod
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    clock = [1000.0]
    monkeypatch.setattr(coord_mod, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))

    config = DisaggServerConfig(
        ctx_router_config=RouterConfig(type="round_robin",
                                       server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.GENERATION),
        server_configs=[
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
        ],
    )
    coordinator = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=10.0,
    )
    assert isinstance(coordinator.gen_router, LoadBalancingRouter)
    try:
        expired_ids = set()
        all_expired = asyncio.Event()
        orig_finish = coordinator.gen_router.finish_request_by_id

        async def _track_finish(req_id, success=True):
            await orig_finish(req_id, success)
            if not success:
                expired_ids.add(req_id)
                if {1024, 1025}.issubset(expired_ids):
                    all_expired.set()

        coordinator.gen_router.finish_request_by_id = _track_finish

        # Arm 1025 reservations, finish 1024 so stale entries remain, then arm
        # one more (>1024 heap entries vs 2 live) to trigger compaction while
        # the controlled clock stays fixed.
        for rid in range(1025):
            await coordinator.select("generation", {}, rid, None)
        await coordinator.finish_batch("generation",
                                       [(rid, True) for rid in range(1024)])
        await coordinator.select("generation", {}, 1025, None)
        assert len(coordinator._reservation_deadlines) == 2
        assert len(coordinator._reservation_heap) == 2

        clock[0] = 1011.0
        assert coordinator._reaper_wakeup is not None
        coordinator._reaper_wakeup.set()
        await asyncio.wait_for(all_expired.wait(), timeout=2.0)
        assert coordinator._reservation_tasks == {}
        assert (sum(
            st._num_active_requests
            for st in coordinator.gen_router._server_state.values()) == 0)

        # Repeated compactions while an expiry release waits on a stripe lock
        # must not spawn duplicate tasks, while a renewed sequence still expires.
        num_stripes = len(coordinator._reservation_locks)
        held_id = 5000
        held_stripe_idx = hash(("generation", held_id)) % num_stripes
        renewed_id = next(i for i in range(5001, 6000)
                          if hash(("generation", i)) %
                          num_stripes != held_stripe_idx)
        held_expired = asyncio.Event()
        renewed_expired = asyncio.Event()

        async def _track_dedup(req_id, success=True):
            await orig_finish(req_id, success)
            if req_id == held_id and not success:
                held_expired.set()
            if req_id == renewed_id and not success:
                renewed_expired.set()

        coordinator.gen_router.finish_request_by_id = _track_dedup
        await coordinator.select("generation", {}, held_id, None)
        await coordinator.select("generation", {}, renewed_id, None)
        await asyncio.sleep(0)

        held_stripe = coordinator._reservation_locks[held_stripe_idx]
        await held_stripe.acquire()
        try:
            clock[0] = 1022.0
            assert coordinator._reaper_wakeup is not None
            coordinator._reaper_wakeup.set()

            # Wait until held_id's single expiry task is dispatched and waiting.
            async def _wait_release_dispatched():
                while len(coordinator._reaper_release_tasks) < 1:
                    await asyncio.sleep(0)

            await asyncio.wait_for(_wait_release_dispatched(), timeout=2.0)
            await asyncio.wait_for(renewed_expired.wait(), timeout=2.0)
            # Let renewed_id's finished task run its done_callback discard.
            await asyncio.sleep(0)
            assert len(coordinator._reaper_release_tasks) == 1

            # Trigger multiple compactions while held_id's release waits on the stripe.
            next_rid = 6000
            for _ in range(3):
                batch_ids: list[int] = []
                while len(batch_ids) < 1050:
                    if hash(("generation",
                             next_rid)) % num_stripes != held_stripe_idx:
                        batch_ids.append(next_rid)
                    next_rid += 1
                for rid in batch_ids:
                    await coordinator.select("generation", {}, rid, None)
                await coordinator.finish_batch("generation",
                                               [(rid, True)
                                                for rid in batch_ids])
                while hash(
                    ("generation", next_rid)) % num_stripes == held_stripe_idx:
                    next_rid += 1
                trigger_rid = next_rid
                next_rid += 1
                await coordinator.select("generation", {}, trigger_rid, None)
                await coordinator.finish("generation", trigger_rid, True)
                assert len(coordinator._reaper_release_tasks) == 1

            # Arm and renew a fresh reservation; compaction must preserve its
            # new sequence so it still expires after advancing the clock.
            renewed_expired.clear()
            await coordinator.select("generation", {}, renewed_id, None)
            clock[0] = 1025.0
            await coordinator.renew("generation", renewed_id)
            coordinator._compact_reservation_heap()
            clock[0] = 1036.0
            assert coordinator._reaper_wakeup is not None
            coordinator._reaper_wakeup.set()
            await asyncio.wait_for(renewed_expired.wait(), timeout=2.0)
            await asyncio.sleep(0)
            assert len(coordinator._reaper_release_tasks) == 1
        finally:
            held_stripe.release()

        await asyncio.wait_for(held_expired.wait(), timeout=2.0)
        await asyncio.sleep(0)
        assert coordinator._reaper_release_tasks == set()
        assert coordinator._dispatched_expiry_seqs == set()
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_coordinator_reaper_yields_during_large_stale_heap_drain(
        monkeypatch):
    """Draining >1024 stale entries (all-stale or live-head due scan) yields mid-drain."""
    import heapq as stdlib_heapq
    import time

    from tensorrt_llm.llmapi.disagg_utils import (CtxGenServerConfig,
                                                  DisaggServerConfig,
                                                  ServerRole)
    from tensorrt_llm.serve import disagg_coordinator as coord_mod
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    config = DisaggServerConfig(
        ctx_router_config=RouterConfig(type="round_robin",
                                       server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.GENERATION),
        server_configs=[
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
        ],
    )

    # Case 1: all-stale heap head drains with yields; probe is enqueued on the
    # first stale pop so it cannot run before the drain begins (even on Py 3.10).
    coordinator = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=60.0,
    )
    orig_heappop = stdlib_heapq.heappop
    try:
        stale_count = 2100
        for rid in range(stale_count):
            await coordinator.select("generation", {}, rid, None)
        reaper = coordinator._reaper_task
        assert reaper is not None
        await asyncio.sleep(0)

        heap_len_at_select: list[int] = []
        select_done = asyncio.Event()
        armed_probe = False

        async def _concurrent_select():
            heap_len_at_select.append(len(coordinator._reservation_heap))
            await coordinator.select("generation", {}, 9999, None)
            select_done.set()

        def _hooked_heappop(heap):
            nonlocal armed_probe
            item = orig_heappop(heap)
            if heap is coordinator._reservation_heap and not armed_probe:
                armed_probe = True
                asyncio.get_running_loop().create_task(_concurrent_select())
            return item

        monkeypatch.setattr(coord_mod.heapq, "heappop", _hooked_heappop)
        await coordinator.finish_batch("generation",
                                       [(rid, True)
                                        for rid in range(stale_count)])
        await asyncio.wait_for(select_done.wait(), timeout=2.0)
        monkeypatch.setattr(coord_mod.heapq, "heappop", orig_heappop)
        assert len(heap_len_at_select) == 1
        assert 0 < heap_len_at_select[0] < stale_count

        await coordinator.finish("generation", 9999, True)
        await asyncio.wait_for(reaper, timeout=2.0)
        assert coordinator._reaper_task is None
    finally:
        monkeypatch.setattr(coord_mod.heapq, "heappop", orig_heappop)
        await coordinator.stop()

    # Case 2: live due entry at the heap head followed by >1024 stale due entries
    # must also yield during the due scan so another callback observes progress.
    mixed_coord = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=60.0,
    )
    assert isinstance(mixed_coord.gen_router, LoadBalancingRouter)
    try:
        live_expired = asyncio.Event()
        orig_finish = mixed_coord.gen_router.finish_request_by_id

        async def _track_live_expire(req_id, success=True):
            await orig_finish(req_id, success)
            if req_id == 0 and not success:
                live_expired.set()

        mixed_coord.gen_router.finish_request_by_id = _track_live_expire

        total = 2101
        for rid in range(total):
            await mixed_coord.select("generation", {}, rid, None)
        await asyncio.sleep(0)
        await mixed_coord.finish_batch("generation",
                                       [(rid, True) for rid in range(1, total)])
        assert len(mixed_coord._reservation_heap) == total
        assert ("generation", 0) in mixed_coord._reservation_deadlines

        # Make every heap entry simultaneously due with live rid=0 at the front.
        due_dl = time.monotonic() - 1.0
        key = ("generation", 0)
        entry = mixed_coord._reservation_deadlines[key]
        mixed_coord._reservation_deadlines[key] = entry._replace(
            deadline=due_dl)
        mixed_coord._reservation_heap[:] = [
            (due_dl, seq, key)
            for _dl, seq, key in mixed_coord._reservation_heap
        ]
        stdlib_heapq.heapify(mixed_coord._reservation_heap)

        seen_during_due_scan: list[int] = []
        callback_ran = asyncio.Event()
        armed_due_probe = False

        def _observe_due_scan():
            seen_during_due_scan.append(len(mixed_coord._reservation_heap))
            callback_ran.set()

        def _hooked_due_heappop(heap):
            nonlocal armed_due_probe
            item = orig_heappop(heap)
            if heap is mixed_coord._reservation_heap and not armed_due_probe:
                armed_due_probe = True
                asyncio.get_running_loop().call_soon(_observe_due_scan)
            return item

        monkeypatch.setattr(coord_mod.heapq, "heappop", _hooked_due_heappop)
        assert mixed_coord._reaper_wakeup is not None
        mixed_coord._reaper_wakeup.set()
        await asyncio.wait_for(callback_ran.wait(), timeout=2.0)
        await asyncio.wait_for(live_expired.wait(), timeout=2.0)
        monkeypatch.setattr(coord_mod.heapq, "heappop", orig_heappop)
        assert len(seen_during_due_scan) == 1
        assert 0 < seen_during_due_scan[0] < total
        assert ("generation", 0) not in mixed_coord._reservation_deadlines
    finally:
        monkeypatch.setattr(coord_mod.heapq, "heappop", orig_heappop)
        await mixed_coord.stop()


@pytest.mark.asyncio
async def test_coordinator_reaper_releases_later_role_while_earlier_release_waits(
):
    """A blocked context release must not delay a later generation reservation's expiry."""
    from tensorrt_llm.llmapi.disagg_utils import (CtxGenServerConfig,
                                                  DisaggServerConfig,
                                                  ServerRole)
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    config = DisaggServerConfig(
        ctx_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.GENERATION),
        server_configs=[
            CtxGenServerConfig(type="ctx", hostname="127.0.0.1", port=9100),
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
        ],
    )
    coordinator = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=0.03,
    )
    assert isinstance(coordinator.ctx_router, LoadBalancingRouter)
    assert isinstance(coordinator.gen_router, LoadBalancingRouter)
    num_stripes = len(coordinator._reservation_locks)
    ctx_id = 1
    ctx_stripe = hash(("context", ctx_id)) % num_stripes
    gen_id = next(i for i in range(1, 10000)
                  if hash(("generation", i)) % num_stripes != ctx_stripe)

    ctx_gate = asyncio.Event()
    ctx_lock_held = asyncio.Event()
    ctx_release_entered = asyncio.Event()
    ctx_release_done = asyncio.Event()
    gen_release_done = asyncio.Event()

    orig_ctx_finish = coordinator.ctx_router.finish_request_by_id
    orig_gen_finish = coordinator.gen_router.finish_request_by_id

    async def _track_ctx_finish(req_id, success=True):
        if req_id == ctx_id and not success:
            ctx_release_entered.set()
        await orig_ctx_finish(req_id, success)
        if req_id == ctx_id and not success:
            ctx_release_done.set()

    async def _track_gen_finish(req_id, success=True):
        await orig_gen_finish(req_id, success)
        if req_id == gen_id and not success:
            gen_release_done.set()

    coordinator.ctx_router.finish_request_by_id = _track_ctx_finish
    coordinator.gen_router.finish_request_by_id = _track_gen_finish

    async def _hold_ctx_router_lock():
        async with coordinator.ctx_router._lock:
            ctx_lock_held.set()
            await ctx_gate.wait()

    lock_holder = None
    try:
        await coordinator.select("context", {}, ctx_id, None)
        lock_holder = asyncio.create_task(_hold_ctx_router_lock())
        await asyncio.wait_for(ctx_lock_held.wait(), timeout=2.0)

        # Wait until the context expiry task has entered its blocked release
        # before arming generation on a distinct reservation lock stripe.
        await asyncio.wait_for(ctx_release_entered.wait(), timeout=2.0)
        assert not ctx_release_done.is_set()

        await coordinator.select("generation", {}, gen_id, None)
        await asyncio.wait_for(gen_release_done.wait(), timeout=2.0)
        assert not ctx_release_done.is_set()
        assert ("generation", gen_id) not in coordinator._reservation_deadlines
        assert (sum(
            st._num_active_requests
            for st in coordinator.gen_router._server_state.values()) == 0)

        ctx_gate.set()
        await asyncio.wait_for(lock_holder, timeout=2.0)
        await asyncio.wait_for(ctx_release_done.wait(), timeout=2.0)
        assert ("context", ctx_id) not in coordinator._reservation_deadlines
    finally:
        ctx_gate.set()
        if lock_holder is not None and not lock_holder.done():
            await asyncio.gather(lock_holder, return_exceptions=True)
        await coordinator.stop()
        assert coordinator._reaper_release_tasks == set()


@pytest.mark.asyncio
async def test_coordinator_finish_batch_settles_independent_stripes_concurrently(
        monkeypatch):
    """finish_batch settles free stripes concurrently while preserving same-stripe order."""
    from tensorrt_llm.llmapi.disagg_utils import (CtxGenServerConfig,
                                                  DisaggServerConfig,
                                                  ServerRole)
    from tensorrt_llm.serve import disagg_coordinator as coord_mod
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    clock = [1000.0]
    monkeypatch.setattr(coord_mod, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))

    config = DisaggServerConfig(
        ctx_router_config=RouterConfig(
            type="conversation",
            server_role=ServerRole.CONTEXT,
            args={
                "new_conversation_min_match_blocks": 1,
                "new_conversation_follow": "always",
            },
        ),
        gen_router_config=RouterConfig(type="load_balancing",
                                       server_role=ServerRole.GENERATION),
        server_configs=[
            CtxGenServerConfig(type="ctx", hostname="127.0.0.1", port=9100),
            CtxGenServerConfig(type="gen", hostname="127.0.0.1", port=9101),
        ],
    )
    coordinator = DisaggCoordinatorService(
        config,
        lambda *args, **kwargs: None,
        reservation_timeout_secs=10.0,
    )
    assert isinstance(coordinator.ctx_router, ConversationRouter)
    assert isinstance(coordinator.gen_router, LoadBalancingRouter)

    num_stripes = len(coordinator._reservation_locks)
    req_g = 100
    gen_stripe = hash(("generation", req_g)) % num_stripes
    req_a = next(i for i in range(1, 10000)
                 if hash(("context", i)) % num_stripes == gen_stripe)
    req_b = next(i for i in range(1, 10000)
                 if hash(("context", i)) % num_stripes != gen_stripe)
    req_a2 = next(i for i in range(req_a + 1, 20000)
                  if hash(("context", i)) % num_stripes == gen_stripe)

    gen_gate = asyncio.Event()
    gen_lock_held = asyncio.Event()
    b_committed = asyncio.Event()

    orig_ctx_finish = coordinator.ctx_router.finish_request_by_id
    observed_ctx_finishes: list[tuple[int, bool]] = []

    async def _track_ctx_finish(req_id, success=True):
        observed_ctx_finishes.append((req_id, success))
        await orig_ctx_finish(req_id, success)
        if req_id == req_b and success:
            b_committed.set()

    coordinator.ctx_router.finish_request_by_id = _track_ctx_finish

    async def _hold_gen_router_lock():
        async with coordinator.gen_router._lock:
            gen_lock_held.set()
            await gen_gate.wait()

    lock_holder = None
    gen_finish_task = None
    batch_task = None
    try:
        # Establish baseline conv_b token count of 20.
        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_b",
                "block_hashes": [],
                "num_tokens": 20,
            },
            999,
            None,
        )
        await coordinator.finish("context", 999, True)
        assert coordinator.ctx_router._conv_num_tokens["conv_b"] == 20

        # Place req_a (colliding stripe with req_g), req_b (free stripe, count 75), and req_g.
        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_a",
                "block_hashes": [],
                "num_tokens": 10,
            },
            req_a,
            None,
        )
        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_b",
                "num_tokens": 75,
            },
            req_b,
            None,
        )
        await coordinator.select("generation", {}, req_g, None)
        assert coordinator.ctx_router._conv_num_tokens["conv_b"] == 75

        # Block generation finish on gen_router._lock while it holds req_a's stripe lock.
        lock_holder = asyncio.create_task(_hold_gen_router_lock())
        await asyncio.wait_for(gen_lock_held.wait(), timeout=2.0)
        gen_finish_task = asyncio.create_task(
            coordinator.finish("generation", req_g, True))
        while not coordinator._reservation_locks[gen_stripe].locked():
            await asyncio.sleep(0)

        # Start context batch [(req_a, True), (req_b, True)]: req_b must commit
        # before expiry while req_a remains blocked behind gen_gate.
        batch_task = asyncio.create_task(
            coordinator.finish_batch("context", [(req_a, True), (req_b, True)]))
        await asyncio.wait_for(b_committed.wait(), timeout=2.0)
        assert not batch_task.done()
        assert ("context", req_b) not in coordinator._reservation_deadlines
        assert coordinator.ctx_router._conv_num_tokens["conv_b"] == 75
        assert ("req_id", req_b) not in coordinator.ctx_router._conv_tokens_undo

        gen_gate.set()
        await asyncio.wait_for(lock_holder, timeout=2.0)
        await asyncio.wait_for(gen_finish_task, timeout=2.0)
        await asyncio.wait_for(batch_task, timeout=2.0)
        assert coordinator.ctx_router._conv_num_tokens["conv_b"] == 75

        # Verify contended same-stripe ordering against expiry: when req_a and
        # req_a2 share one stripe and ctx_router._lock is held past req_a2's
        # lease deadline, holding the stripe lock across the ordered group keeps
        # req_a2's expiry from rolling conv_same back from 75 to 20.
        observed_ctx_finishes.clear()
        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_same",
                "block_hashes": [],
                "num_tokens": 20,
            },
            998,
            None,
        )
        await coordinator.finish("context", 998, True)
        assert coordinator.ctx_router._conv_num_tokens["conv_same"] == 20

        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_s1",
                "block_hashes": [],
                "num_tokens": 10,
            },
            req_a,
            None,
        )
        await coordinator.select(
            "context",
            {
                "conversation_id": "conv_same",
                "num_tokens": 75,
            },
            req_a2,
            None,
        )
        req_a2_seq = coordinator._reservation_deadlines[("context", req_a2)][1]
        observed_ctx_finishes.clear()

        ctx_gate = asyncio.Event()
        ctx_lock_held = asyncio.Event()
        a_entered_ctx_finish = asyncio.Event()

        async def _track_same_stripe(req_id, success=True):
            observed_ctx_finishes.append((req_id, success))
            if req_id == req_a and success:
                a_entered_ctx_finish.set()
            await orig_ctx_finish(req_id, success)

        coordinator.ctx_router.finish_request_by_id = _track_same_stripe

        async def _hold_ctx_router_lock():
            async with coordinator.ctx_router._lock:
                ctx_lock_held.set()
                await ctx_gate.wait()

        ctx_lock_holder = asyncio.create_task(_hold_ctx_router_lock())
        same_batch_task = None
        try:
            await asyncio.wait_for(ctx_lock_held.wait(), timeout=2.0)
            same_batch_task = asyncio.create_task(
                coordinator.finish_batch("context", [(req_a, True),
                                                     (req_a2, True)]))
            await asyncio.wait_for(a_entered_ctx_finish.wait(), timeout=2.0)

            # Only after req_a holds the shared stripe lock, advance the
            # coordinator-local clock past req_a2's deadline and wake the reaper
            # so req_a2's expiry queues behind req_a while ctx_gate stays closed.
            clock[0] = 1011.0
            assert coordinator._reaper_wakeup is not None
            coordinator._reaper_wakeup.set()

            async def _wait_expiry_queued():
                while req_a2_seq not in coordinator._dispatched_expiry_seqs:
                    await asyncio.sleep(0)

            await asyncio.wait_for(_wait_expiry_queued(), timeout=2.0)
            ctx_gate.set()
            await asyncio.wait_for(ctx_lock_holder, timeout=2.0)
            await asyncio.wait_for(same_batch_task, timeout=2.0)
            # Let the queued expiry task wake up and verify it is a no-op.
            if coordinator._reaper_release_tasks:
                await asyncio.wait_for(
                    asyncio.gather(*list(coordinator._reaper_release_tasks)),
                    timeout=2.0,
                )
            assert coordinator.ctx_router._conv_num_tokens["conv_same"] == 75
            assert ("req_id",
                    req_a2) not in coordinator.ctx_router._conv_tokens_undo
            assert observed_ctx_finishes == [(req_a, True), (req_a2, True)]
        finally:
            ctx_gate.set()
            for task in (ctx_lock_holder, same_batch_task):
                if task is not None and not task.done():
                    await asyncio.gather(task, return_exceptions=True)
    finally:
        gen_gate.set()
        for task in (lock_holder, gen_finish_task, batch_task):
            if task is not None and not task.done():
                await asyncio.gather(task, return_exceptions=True)
        await coordinator.stop()


@pytest.mark.parametrize(
    "bad_value", [-1.0, float("nan"),
                  float("inf"), float("-inf")])
def test_conversation_router_rejects_invalid_active_kv_params(bad_value):
    with pytest.raises(ValueError, match="active_kv_ttl_s"):
        ConversationRouter(server_role=None,
                           servers=["s1", "s2"],
                           active_kv_ttl_s=bad_value)
    with pytest.raises(ValueError, match="active_kv_inflight_weight"):
        ConversationRouter(server_role=None,
                           servers=["s1", "s2"],
                           active_kv_inflight_weight=bad_value)


def test_create_router_flat_options():
    from tensorrt_llm.llmapi.disagg_utils import extract_router_config
    config = extract_router_config({
        "router": {
            "type": "conversation",
            "tokens_per_block": 32,
            "active_kv_ttl_s": 45.0,
            "active_kv_inflight_weight": 0.25
        },
        "kv_cache_config": {
            "tokens_per_block": 16
        },
    })
    router = create_router(config, ["s1", "s2"])
    assert isinstance(router, ConversationRouter)
    assert router._tokens_per_block == 32
    assert router._active_kv_ttl_s == 45.0
    assert router._active_kv_inflight_weight == 0.25


@pytest.mark.parametrize("options", [
    {
        "args": {
            "tokens_per_block": 32
        }
    },
    {
        "args": {
            "max_requests_per_server": 1
        },
        "max_queue_wait_s": 1
    },
])
def test_create_router_rejects_nested_args(options):
    with pytest.raises(ValueError, match="nested args"):
        create_router(RouterConfig(type="load_balancing", args=options), ["s1"])


@pytest.mark.asyncio
async def test_conversation_router_active_kv_placement_and_ttl_expiry(
        monkeypatch):
    from tensorrt_llm.serve import router as router_mod

    clock = [1000.0]
    monkeypatch.setattr(router_mod.time, "monotonic", lambda: clock[0])

    router = ConversationRouter(
        server_role=None,
        servers=["s1", "s2"],
        new_conversation_min_match_blocks=0,
        active_kv_ttl_s=60.0,
        active_kv_inflight_weight=0.5,
    )

    # First conversation lands on s1 and records resident KV.
    req1 = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "a" * 4000
        }],
        conversation_params=ConversationParams(conversation_id="conv-a"),
    )
    s1, _ = await router.get_next_server(req1)
    assert s1 == "s1"
    kv_after_req1 = router._server_active_kv["s1"]
    assert kv_after_req1 == 4000 // ConversationRouter.CHAR_PER_TOKEN
    assert router._server_inflight_reqs["s1"] == 1
    await router.finish_request(req1)
    assert router._server_inflight_reqs["s1"] == 0
    assert router._server_active_kv["s1"] == kv_after_req1

    # Shorter follow-up on the same conversation keeps the high-water KV mark.
    req1_short = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "short"
        }],
        conversation_params=ConversationParams(conversation_id="conv-a"),
    )
    s1_again, _ = await router.get_next_server(req1_short)
    assert s1_again == "s1"
    assert router._server_active_kv["s1"] == kv_after_req1
    await router.finish_request(req1_short)

    # New conversation sees s1's resident KV and routes to s2 instead.
    req2 = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "b" * 400
        }],
        conversation_params=ConversationParams(conversation_id="conv-b"),
    )
    s2, _ = await router.get_next_server(req2)
    assert s2 == "s2"
    await router.finish_request(req2)
    assert router._server_active_kv["s2"] > 0

    # Advance past TTL: stale entries expire on next placement selection.
    clock[0] = 1061.0
    router._rr_counter = 0
    req3 = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "c" * 400
        }],
        conversation_params=ConversationParams(conversation_id="conv-c"),
    )
    s3, _ = await router.get_next_server(req3)
    assert s3 == "s1"
    assert router._server_active_kv["s2"] == 0
    assert "conv-a" not in router._active_kv_convs
    assert "conv-b" not in router._active_kv_convs
    await router.finish_request(req3)


@pytest.mark.asyncio
async def test_conversation_router_active_kv_undo_on_failure(monkeypatch):
    from tensorrt_llm.serve import router as router_mod

    clock = [2000.0]
    monkeypatch.setattr(router_mod.time, "monotonic", lambda: clock[0])

    router = ConversationRouter(
        server_role=None,
        servers=["s1", "s2"],
        new_conversation_min_match_blocks=0,
        active_kv_ttl_s=60.0,
        active_kv_inflight_weight=0.5,
    )

    # Coordinator key path: failed initial request rolls back resident KV and inflight.
    srv1, _, rid1 = await router.get_next_server_by_key(
        {
            "conversation_id": "conv-fail",
            "num_tokens": 500,
            "active_kv_tokens": 500,
        },
        req_id=101,
    )
    assert srv1 == "s1"
    assert router._server_active_kv["s1"] == 500
    assert router._server_inflight_reqs["s1"] == 1
    await router.finish_request_by_id(rid1, success=False)
    assert router._server_active_kv["s1"] == 0
    assert router._server_inflight_reqs["s1"] == 0
    assert "conv-fail" not in router._active_kv_convs

    # Successful base request followed by two chained requests where both fail:
    # must restore the committed base entry (500 tokens on s1).
    srv_base, _, rid_base = await router.get_next_server_by_key(
        {
            "conversation_id": "conv-chain",
            "num_tokens": 500,
            "active_kv_tokens": 500,
        },
        req_id=200,
    )
    await router.finish_request_by_id(rid_base, success=True)
    assert router._server_active_kv[srv_base] == 500

    _, _, rid_a = await router.get_next_server_by_key(
        {
            "conversation_id": "conv-chain",
            "num_tokens": 900,
            "active_kv_tokens": 900,
        },
        req_id=201,
    )
    _, _, rid_b = await router.get_next_server_by_key(
        {
            "conversation_id": "conv-chain",
            "num_tokens": 1400,
            "active_kv_tokens": 1400,
        },
        req_id=202,
    )
    assert router._server_active_kv[srv_base] == 1400
    assert router._server_inflight_reqs[srv_base] == 2

    # Earlier chained request fails while later one is still active: later entry stays.
    await router.finish_request_by_id(rid_a, success=False)
    assert router._server_active_kv[srv_base] == 1400
    assert router._server_inflight_reqs[srv_base] == 1

    # Later chained request also fails: rolls back past rid_a to the committed 500 entry.
    await router.finish_request_by_id(rid_b, success=False)
    assert router._server_active_kv[srv_base] == 500
    assert router._server_inflight_reqs[srv_base] == 0
    assert router._active_kv_convs["conv-chain"][1] == 500


def _active_router(**kwargs):
    return ConversationRouter(server_role=None,
                              servers=["s1", "s2"],
                              new_conversation_min_match_blocks=0,
                              active_kv_ttl_s=10,
                              **kwargs)


def test_active_kv_expiry_keeps_heap_entry_at_ttl_boundary():
    router = _active_router()
    router._record_active_kv("key", "s1", 500, now=0.3)
    # 10.3 - 0.3 equals the TTL, but 10.3 - 10 rounds above 0.3.
    router._expire_active_kv(10.3)
    assert router._server_active_kv["s1"] == 500
    router._expire_active_kv(10.4)
    assert router._server_active_kv["s1"] == 0
    assert not router._kv_turns


@pytest.mark.asyncio
async def test_active_kv_implicit_turns(monkeypatch):
    from tensorrt_llm.serve import router as router_mod

    now = 0
    monkeypatch.setattr(router_mod, "time",
                        SimpleNamespace(monotonic=lambda: now))
    router = _active_router(tokens_per_block=16, max_sessions=2)

    async def place(token, length):
        req = CompletionRequest(model="m", prompt=[token] * length)
        server, _ = await router.get_next_server(req)
        return req, server

    # Block keys exclude the final token. Leave four complete blocks to match.
    first, a = await place(1, 65)
    await router.finish_request(first)
    assert router._server_active_kv[a] == 65
    # A longer prompt matches the same four-block prefix. Roll it back on failure.
    retry, owner = await place(1, 81)
    assert owner == a and len(router._session_table) == 1
    assert router._server_active_kv[a] == 81
    await router.finish_request(retry, success=False)
    assert router._server_active_kv[a] == 65

    second, b = await place(2, 16)
    await router.finish_request(second)
    assert b != a and router._server_active_kv[b] == 16
    # With no in-flight requests, residency breaks the tie in favor of b.
    third, owner = await place(3, 32)
    assert owner == b
    assert router._server_active_kv == {a: 0, b: 48}
    await router.finish_request(third)
    now = 11
    fourth, owner = await place(3, 32)
    assert owner == b and router._server_active_kv == {a: 0, b: 32}
    await router.finish_request(fourth, success=False)
    assert not any(router._server_active_kv.values())
    assert not router._active_kv_undo


@pytest.mark.asyncio
async def test_active_kv_implicit_relayed_tokens():
    router = _active_router(tokens_per_block=16)
    request = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "ok"
        }],
        disaggregated_params=DisaggregatedParams(request_type="generation_only",
                                                 ctx_usage={"prompt_tokens":
                                                            5}),
        prompt_token_ids_b64=base64.b64encode(bytes(200 * 4)).decode())
    server, _ = await router.get_next_server(request)
    assert router._server_active_kv[server] == 200
    await router.finish_request(request, success=False)
    assert not any(router._server_active_kv.values())


async def _place_kv(router, rid, pin, tokens, *, owner=None, exclude=None):
    server, _, _ = await router.get_next_server_by_key(
        {
            "conversation_id": pin,
            "active_kv_id": owner or pin,
            "active_kv_tokens": tokens
        },
        req_id=rid,
        exclude_server=exclude)
    return server


@pytest.mark.asyncio
async def test_active_kv_anonymous_coordinator_placement(monkeypatch):
    from tensorrt_llm.serve import router as router_mod

    now = 0
    monkeypatch.setattr(router_mod, "time",
                        SimpleNamespace(monotonic=lambda: now))
    router = _active_router()

    async def place(rid, tokens):
        request = CompletionRequest(model="m", prompt=[1] * tokens)
        key = router.routing_key(request)
        assert key["conversation_id"] is None and key["active_kv_id"] is None
        server, _, _ = await router.get_next_server_by_key(key, req_id=rid)
        return server

    a = await place(1, 20000)
    await router.finish_request_by_id(1)
    b = await place(2, 10)
    await router.finish_request_by_id(2)
    assert a != b and router._server_active_kv == {a: 20000, b: 10}
    # With no requests in flight, the lighter cache wins before expiry.
    now = 9
    assert await place(3, 30) == b
    assert router._server_active_kv[b] == 40
    await router.finish_request_by_id(3, success=False)
    assert router._server_active_kv[b] == 10
    now = 11
    server = await place(4, 5)
    assert sum(router._server_active_kv.values()) == 5
    assert router._server_active_kv[server] == 5
    await router.finish_request_by_id(4, success=False)
    assert not router._kv_turns and not router._active_kv_undo
    assert not router._anonymous_kv
    assert not any(router._server_inflight_reqs.values())


@pytest.mark.asyncio
async def test_active_kv_anonymous_coordinator_bound():
    router = _active_router(max_sessions=2)
    owner = await _place_kv(router, 1, "sticky", 100)
    await router.finish_request_by_id(1)
    for rid in range(2, 8):
        await _place_kv(router, rid, None, rid)
    # Anonymous traffic must neither create sticky sessions nor evict them.
    assert list(router._session_table) == ["sticky"]
    assert len(router._kv_turns) == 3
    assert sum(router._server_active_kv.values()) == 100 + 6 + 7
    for rid in range(2, 8):
        await router.finish_request_by_id(rid, success=False)
    assert router._server_active_kv[owner] == 100
    assert not router._anonymous_kv
    assert not router._active_kv_undo and not router._coord_pending
    assert not any(router._server_inflight_reqs.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [(2, 3), (3, 2)])
async def test_active_kv_failed_peak(order):
    router = _active_router()
    await _place_kv(router, 1, "a", 10)
    await router.finish_request_by_id(1)
    await _place_kv(router, 2, "a", 2000)
    await _place_kv(router, 3, "a", 20)
    for rid in order:
        await router.finish_request_by_id(rid, success=rid == 3)
    assert router._server_active_kv["s1"] == 20
    assert not router._active_kv_undo
    assert len(router._kv_turns["a"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [10, 11])
async def test_active_kv_compacts_completed_turns_behind_pending(
        monkeypatch, gap):
    from tensorrt_llm.serve import router as router_mod

    now = 0
    monkeypatch.setattr(router_mod, "time",
                        SimpleNamespace(monotonic=lambda: now))
    router = _active_router()
    server = await _place_kv(router, 0, "a", 5000)

    async def complete_run(start, peak):
        nonlocal now
        for now in range(start, start + 50):
            await _place_kv(router, now, "a", peak if now == start + 5 else 1)
            await router.finish_request_by_id(now)

    await complete_run(1, 300)
    assert len(router._kv_turns["a"]) == 2
    assert router._server_active_kv[server] == 5000
    now = 55
    await _place_kv(router, now, "a", 7000)
    await complete_run(50 + gap, 90)
    assert len(router._kv_turns["a"]) == 4
    assert router._server_active_kv[server] == 7000

    # Losing the bridge exposes the gap between the two successful runs.
    await router.finish_request_by_id(55, success=False)
    assert router._server_active_kv[server] == (5000 if gap == 10 else 90)
    await router.finish_request_by_id(0, success=False)
    assert router._server_active_kv[server] == (300 if gap == 10 else 90)
    assert len(router._kv_turns["a"]) == 1
    router._expire_active_kv(now + 11)
    assert not router._kv_turns and not router._active_kv_undo


@pytest.mark.asyncio
async def test_active_kv_compaction_respects_pin_eviction():
    router = _active_router(max_sessions=2)
    await _place_kv(router, 1, "parent", 500, owner="child")
    await _place_kv(router, 2, "parent", 300, owner="child")
    await router.finish_request_by_id(2)
    await _place_kv(router, 3, "child", 20, exclude="s2")
    await router.finish_request_by_id(3)
    # Both pins used s1. Evicting the parent must leave the child's own peak.
    await _place_kv(router, 4, "third", 5)
    await router.finish_request_by_id(1, success=False)
    assert router._active_kv_convs["child"][:2] == ("s1", 20)


@pytest.mark.asyncio
@pytest.mark.parametrize("slots", [0, 1])
async def test_active_kv_evicted_pending(slots):
    router = _active_router(max_sessions=slots)
    await _place_kv(router, 1, "a", 10)
    await router.finish_request_by_id(1)
    server = await _place_kv(router, 2, "a", 2000)
    await _place_kv(router, 3, "b", 20)
    assert "a" not in router._kv_turns
    assert router._server_inflight_reqs[server] == 1
    await router.finish_request_by_id(2, success=False)
    assert router._server_inflight_reqs[server] == 0
    assert "a" not in router._active_kv_convs
    assert sum(router._server_active_kv.values()) == 20 * slots


@pytest.mark.asyncio
async def test_active_kv_evicted_saved_parent():
    router = _active_router(max_sessions=2)
    await _place_kv(router, 1, "parent", 2000, owner="child")
    await router.finish_request_by_id(1)
    await _place_kv(router, 2, "child", 20)
    await _place_kv(router, 3, "third", 5)
    await router.finish_request_by_id(2, success=False)
    assert "child" not in router._active_kv_convs
    assert sum(router._server_active_kv.values()) == 5


@pytest.mark.asyncio
async def test_active_kv_rollback_expiry_and_sticky_gap(monkeypatch):
    from tensorrt_llm.serve import router as router_mod
    now = 0
    monkeypatch.setattr(router_mod, "time",
                        SimpleNamespace(monotonic=lambda: now))
    router = _active_router()
    await _place_kv(router, 1, "a", 2000)
    await router.finish_request_by_id(1)
    now = 8
    await _place_kv(router, 2, "b", 500)
    await router.finish_request_by_id(2)
    now = 9
    await _place_kv(router, 3, "a", 4000)
    await router.finish_request_by_id(3, success=False)
    router._expire_active_kv(11)
    assert sum(router._server_active_kv.values()) == 500
    now = 19
    await _place_kv(router, 4, "b", 5)
    assert sum(router._server_active_kv.values()) == 5


def _replace_worker(router, addr):
    servers = router._servers
    remaining = [s for s in servers if s != addr]
    router._on_servers_updated(servers, remaining)
    router._on_servers_updated(remaining, servers)


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", ["s1", "s2"])
async def test_active_kv_rollback_worker_rejoin(removed):
    router = _active_router()
    await _place_kv(router, 1, "a", 2000)
    await router.finish_request_by_id(1)
    await _place_kv(router, 2, "a", 5, exclude="s1")
    _replace_worker(router, removed)
    await router.finish_request_by_id(2, success=False)
    assert router._server_active_kv == {
        "s1": 2000 if removed == "s2" else 0,
        "s2": 0
    }


@pytest.mark.asyncio
async def test_active_kv_parent_pin_surviving_residency():
    router = _active_router()
    await _place_kv(router, 1, "child", 10)
    await router.finish_request_by_id(1)
    await _place_kv(router, 2, "parent", 20000, owner="child", exclude="s1")
    await router.finish_request_by_id(2)
    _replace_worker(router, "s1")
    assert router._active_kv_convs["child"][:2] == ("s2", 20000)
    router._expire_active_kv(float("inf"))
    assert sum(router._server_active_kv.values()) == 0


@pytest.mark.asyncio
async def test_active_kv_late_finish_after_rejoin():
    router = _active_router()
    await _place_kv(router, 1, "a", 100)
    _replace_worker(router, "s1")
    await _place_kv(router, 2, "b", 20, exclude="s2")
    await router.finish_request_by_id(1)
    await router.finish_request_by_id(1)
    assert router._server_inflight_reqs["s1"] == 1
    assert router._server_content_load["s1"] == 1
    await router.finish_request_by_id(2)
    assert router._server_inflight_reqs["s1"] == 0


@pytest.mark.asyncio
async def test_disabled_active_kv_keeps_only_backlog(monkeypatch):
    router = ConversationRouter(server_role=None,
                                servers=["s1"],
                                new_conversation_min_match_blocks=0)
    req = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "ok"
        }],
        conversation_params=ConversationParams(conversation_id="c"))

    def unexpected(*args, **kwargs):
        pytest.fail("Disabled residency must skip KV accounting")

    for name in ("_prepare_active_kv_turn", "_record_active_kv",
                 "_finish_active_kv", "_inc_inflight_req", "_dec_inflight_req"):
        monkeypatch.setattr(router, name, unexpected)
    assert not router.routing_key_needs_thread(req)
    await router.get_next_server(req)
    assert router._server_content_load["s1"] > 0
    await router.finish_request(req)
    assert router._server_content_load["s1"] == 0
    await router.get_next_server_by_key(router.routing_key(req), req_id=1)
    assert router._server_content_load["s1"] == 1
    await router.finish_request_by_id(1)
    assert router._server_content_load["s1"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("follow", ["specific", "always"])
@pytest.mark.parametrize("source", ["tools", "b64", "usage", "tokenize"])
async def test_active_kv_independent_of_backlog(follow, source, monkeypatch):
    router = ConversationRouter(server_role=None,
                                servers=["s1"],
                                new_conversation_follow=follow,
                                active_kv_ttl_s=60)
    req = ChatCompletionRequest(
        model="m",
        messages=[{
            "role": "user",
            "content": "ok"
        }],
        conversation_params=ConversationParams(conversation_id="c"),
        tools=[{
            "type": "function",
            "function": {
                "name": "fn",
                "description": "x" * 500
            }
        }],
    )
    expected = 502 // router.CHAR_PER_TOKEN
    if source != "tools":
        req.disaggregated_params = DisaggregatedParams(
            request_type="generation_only", ctx_usage={"prompt_tokens": 80})
        expected = 80
    if source == "b64":
        req.prompt_token_ids_b64 = base64.b64encode(bytes(20000 * 4)).decode()
        expected = 20000
    assert router.routing_key_is_cpu_bound
    assert router.routing_key_needs_thread(req) == (source == "tools"
                                                    or follow == "always")
    assert router.routing_key(req)["active_kv_tokens"] == expected
    if source in ("tokenize", "b64"):

        def render(request):
            request.prompt_token_ids = [1] * 130
            return []

        monkeypatch.setattr(router, "_conversation_content_hashes", render)
        if source == "tokenize":
            expected = 130
    assert router.content_routing_key(req)["active_kv_tokens"] == expected
    req.prompt_token_ids = None
    await router.get_next_server(req)
    assert router._server_active_kv["s1"] == expected
    await router.finish_request(req)
