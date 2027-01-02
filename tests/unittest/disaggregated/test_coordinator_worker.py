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
"""Coordinator/worker disagg routing: cross-process placement contract.

CPU-only, MPI-free. Wires the real coordinator surface to a real worker-side
coordinator:

  * fake ctx/gen HTTP workers answer ``/health`` (readiness only),
  * a real ``CoordinatorServer`` (wrapping a ``DisaggCoordinatorService`` over the
    configured routers) runs in a uvicorn thread on an internal port,
  * a ``CoordinatorClient`` (what a worker holds) wraps only *stateful* routers
    in a ``CoordinatorDelegatingRouter`` whose ``get_next_server`` computes the
    routing key locally and POSTs it to the coordinator's ``/select``;
    ``finish_request`` releases coordinator-side state via ``/finish`` and the
    returned handle. ``round_robin`` is used as-is and places locally in the
    worker.

This proves the routing split: globally stateful routers (load_balancing,
conversation, kv_cache_aware) delegate to the coordinator via ``routing_key`` +
``get_next_server_by_key``, while round-robin routing remains local.
"""

import asyncio
import dataclasses
import json
import os
import socket
import sys
import tempfile
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import grpc
import msgpack
import pytest
import uvicorn
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException

from tensorrt_llm.llmapi.disagg_utils import (
    CtxGenServerConfig,
    DisaggClusterConfig,
    DisaggServerConfig,
    MetadataServerConfig,
    MinimalInstances,
    OutputLengthPredictionConfig,
    RouterConfig,
    ServerRole,
)
from tensorrt_llm.serve import disagg_coordinator as coordinator_module
from tensorrt_llm.serve import router as router_module
from tensorrt_llm.serve.cluster_storage import (
    Etcd3WatchEventQueue,
    StorageItem,
    WatchEvent,
    WatchEventQueue,
    WatchEventType,
    etcd3,
)
from tensorrt_llm.serve.coordinator_auth import (
    CoordinatorAuthError,
    CoordinatorRequestSigner,
    CoordinatorSession,
)
from tensorrt_llm.serve.coordinator_server import CoordinatorServer
from tensorrt_llm.serve.disagg_auth import (
    build_context_cancellation_headers,
    validate_context_probe,
)
from tensorrt_llm.serve.disagg_auto_scaling import DisaggClusterManager, WorkerInfo
from tensorrt_llm.serve.disagg_coordinator import (
    COORDINATOR_RESERVATION_TIMEOUT_ENV,
    CoordinatorClient,
    DisaggCoordinatorService,
    coordinator_reservation_timeout,
)
from tensorrt_llm.serve.metadata_server import JsonDictionary
from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer
from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    CompletionResponse,
    ConversationParams,
    DisaggregatedParams,
)
from tensorrt_llm.serve.router import (
    KV_CACHE_HASH_ALGO_V1,
    KV_CACHE_HASH_ALGO_V2,
    ROUTING_CONTENT_REQUIRED,
    ConversationRouter,
    CoordinatorDelegatingRouter,
    KvCacheAwareRouter,
    KvCacheAwareServerState,
    LoadBalancingRouter,
    RoundRobinRouter,
    ServerPreparationPending,
)
from tensorrt_llm.serve.router_utils import BlockHashMixin as SharedBlockHashMixin

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _reset_prometheus_registry():
    """Reset role-prefixed Prometheus counters.

    Tests create multiple coordinators in one process, so clear their shared
    default registry between tests to avoid duplicate-timeseries errors.
    """
    from prometheus_client import REGISTRY

    yield
    for collector in list(REGISTRY._collector_to_names):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


def _free_port():
    import socket

    s = socket.socket()
    # SO_REUSEADDR so a port left in TIME_WAIT by a sibling server in the same
    # suite can be rebound immediately (closes the alloc->bind race window).
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _FakeWorker:
    """Minimal HTTP worker exposing health and routing metadata."""

    def __init__(self, server_info=None):
        self.port = _free_port()
        server_info_body = json.dumps(server_info or {}).encode()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                elif self.path == "/server_info":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(server_info_body)))
                else:
                    self.send_response(404)
                self.end_headers()
                if self.path == "/server_info":
                    self.wfile.write(server_info_body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f"127.0.0.1:{self.port}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *a):
        self._httpd.shutdown()


def _make_config(
    ctx_urls, gen_urls, ctx_router_type, gen_router_type, ctx_router_args=None, gen_router_args=None
):
    server_configs = [
        CtxGenServerConfig(type="ctx", hostname=u.split(":")[0], port=int(u.split(":")[1]))
        for u in ctx_urls
    ] + [
        CtxGenServerConfig(type="gen", hostname=u.split(":")[0], port=int(u.split(":")[1]))
        for u in gen_urls
    ]
    return DisaggServerConfig(
        server_configs=server_configs,
        ctx_router_config=RouterConfig(
            type=ctx_router_type, server_role=ServerRole.CONTEXT, args=ctx_router_args or {}
        ),
        gen_router_config=RouterConfig(
            type=gen_router_type, server_role=ServerRole.GENERATION, args=gen_router_args or {}
        ),
    )


def _client_factory(router, role, max_retries=1):
    from tensorrt_llm.serve.openai_client import OpenAIHttpClient

    return OpenAIHttpClient(router, role, 30, max_retries)


class _CoordinatorThread:
    """Run a CoordinatorServer (DisaggCoordinatorService) in a background thread."""

    def __init__(self, config, *, uds=None):
        self.port = _free_port()
        self.url = f"unix:{uds}" if uds else f"http://127.0.0.1:{self.port}"
        # The coordinator builds its own owner routers from config.
        self._cluster = DisaggCoordinatorService(
            config, _client_factory, allow_local_generation=bool(uds)
        )
        server = CoordinatorServer(self._cluster, request_auth_key=config.internal_request_auth_key)
        self._server = uvicorn.Server(
            uvicorn.Config(
                server._uds_app if uds else server.app,
                interface="asgi3",
                host="127.0.0.1",
                port=self.port,
                uds=uds,
                log_level="warning",
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        for _ in range(100):
            if self._server.started:
                break
            time.sleep(0.1)
        return self

    def __exit__(self, *a):
        self._server.should_exit = True
        self._thread.join(timeout=10)


async def _wait_coord_ready(url, timeout_s=30.0, request_auth_key=None):
    deadline = time.time() + timeout_s
    async with coordinator_module.make_coordinator_session(url, request_auth_key) as sess:
        while time.time() < deadline:
            try:
                async with sess.get(f"{url}/health", timeout=1) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
            await asyncio.sleep(0.2)
    return False


def test_coordinator_rejects_unknown_role():
    config = _make_config([], [], "round_robin", "round_robin")
    coordinator = DisaggCoordinatorService(config, _client_factory)

    with pytest.raises(ValueError, match="Unsupported coordinator role"):
        coordinator._router_for_role("typo")


def test_coordinator_rejects_non_loopback_http_cluster_storage():
    config = _make_config([], [], "round_robin", "round_robin")
    config.hostname = "0.0.0.0"
    config.disagg_cluster_config = DisaggClusterConfig(cluster_uri="http://127.0.0.1:18000")

    with pytest.raises(ValueError, match="loopback-only"):
        DisaggCoordinatorService(config, _client_factory)


def test_kv_router_rejects_mixed_prepared_hash_algorithms():
    router = KvCacheAwareRouter(server_role=ServerRole.CONTEXT, servers=["server-a", "server-b"])
    router._prepared_ready_servers.update(router.servers)
    for server, algo in (("server-a", KV_CACHE_HASH_ALGO_V1), ("server-b", KV_CACHE_HASH_ALGO_V2)):
        state = router._server_state[server]
        assert isinstance(state, KvCacheAwareServerState)
        state.set_hash_algo(algo)

    with pytest.raises(RuntimeError, match="one hash algorithm per role"):
        router.routing_key_config()


@pytest.mark.asyncio
async def test_coordinator_exposes_role_hash_algorithm():
    ctx_server = "127.0.0.1:1234"
    gen_server = "127.0.0.1:1235"
    config = _make_config([ctx_server], [gen_server], "kv_cache_aware", "kv_cache_aware")
    coordinator = DisaggCoordinatorService(config, _client_factory)
    ctx_router = coordinator.ctx_router
    gen_router = coordinator.gen_router
    assert isinstance(ctx_router, KvCacheAwareRouter)
    assert isinstance(gen_router, KvCacheAwareRouter)
    ctx_router._prepared_ready_servers.add(ctx_server)
    gen_router._prepared_ready_servers.add(gen_server)
    ctx_state = ctx_router._server_state[ctx_server]
    gen_state = gen_router._server_state[gen_server]
    assert isinstance(ctx_state, KvCacheAwareServerState)
    assert isinstance(gen_state, KvCacheAwareServerState)
    ctx_state.set_hash_algo(KV_CACHE_HASH_ALGO_V2)
    gen_state.set_hash_algo(KV_CACHE_HASH_ALGO_V1)

    info = await coordinator.cluster_info()

    assert info["routing_key_configs"]["context"] == {
        "tokens_per_block": 32,
        "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2,
    }
    assert info["routing_key_configs"]["generation"] == {
        "tokens_per_block": 32,
        "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V1,
    }


@pytest.mark.asyncio
async def test_coordinator_publishes_worker_render_fingerprints_to_the_frontend():
    ctx_server = "127.0.0.1:1234"
    config = _make_config([ctx_server], [], "kv_cache_aware", "round_robin")
    coordinator = DisaggCoordinatorService(config, _client_factory)
    fingerprint = {
        "digest": "d",
        "compared": {"tokenizer": {"complete": True, "vocab_sha256": "big"}},
        "info": {"tool_parser": None, "reasoning_parser": "poolside_v1"},
    }
    coordinator.ctx_router._server_info = {ctx_server: {"render_fingerprint": fingerprint}}

    info = await coordinator.cluster_info()

    # Only what the match reads is published, not the whole fingerprint; the worker's
    # reasoning parser rides along for the router's decision about forwarding ids.
    assert info["render_fingerprints"]["context"] == {
        ctx_server: {
            "digest": "d",
            "compared": {"use_harmony": False, "tokenizer": {"complete": True}},
            "reasoning_parser": "poolside_v1",
        }
    }
    assert info["render_fingerprints"]["generation"] == {}

    client = CoordinatorClient("http://coordinator", config)
    assert isinstance(client.ctx_router, CoordinatorDelegatingRouter)
    local = client.ctx_router._local
    assert isinstance(local, KvCacheAwareRouter)
    client._sync_render_fingerprints(info)
    assert local._published_render_fingerprints == info["render_fingerprints"]["context"]
    await client.stop()


@pytest.mark.asyncio
async def test_coordinator_expires_stale_reservation():
    config = _make_config(
        [],
        ["gen:8000"],
        "round_robin",
        "conversation",
        gen_router_args={"new_conversation_min_match_blocks": 0},
    )
    coordinator = DisaggCoordinatorService(
        config,
        _client_factory,
        reservation_timeout_secs=0.01,
    )

    await coordinator.select("generation", "conversation", 123, None)
    assert isinstance(coordinator.gen_router, ConversationRouter)
    assert coordinator.gen_router._server_content_load["gen:8000"] == 1

    await asyncio.sleep(0.02)

    assert coordinator.gen_router._server_content_load["gen:8000"] == 0
    assert coordinator._reservation_tasks == {}


def _active_gen_load(coordinator) -> int:
    """Requests the generation router still counts as in flight.

    ServerState exposes no accessor for it, so the tests read the counter the
    load-balancing router increments and decrements directly.
    """
    return sum(
        state._num_active_requests for state in coordinator.gen_router._server_state.values()
    )


@pytest.mark.asyncio
async def test_concurrent_select_replaces_same_reservation_without_leaking_load():
    config = _make_config([], ["gen0:8000", "gen1:8000"], "round_robin", "load_balancing")
    coordinator = DisaggCoordinatorService(config, _client_factory, reservation_timeout_secs=60)
    assert isinstance(coordinator.gen_router, LoadBalancingRouter)

    await asyncio.gather(
        coordinator.select("generation", {}, 123, None),
        coordinator.select("generation", {}, 123, None),
    )

    assert _active_gen_load(coordinator) == 1
    await coordinator.finish("generation", 123)
    assert _active_gen_load(coordinator) == 0


@pytest.mark.asyncio
async def test_coordinator_renew_replaces_reservation_timer():
    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing")
    coordinator = DisaggCoordinatorService(config, _client_factory, reservation_timeout_secs=60)

    await coordinator.select("generation", {}, 123, None)
    reservation_key = ("generation", 123)
    original_reservation = coordinator._reservation_deadlines[reservation_key]

    await coordinator.renew("generation", 123)

    assert coordinator._reservation_deadlines[reservation_key][0] > original_reservation[0]
    await coordinator.finish("generation", 123)
    assert coordinator._reservation_tasks == {}


@pytest.mark.asyncio
async def test_coordinator_renew_restarts_the_full_expiration_period():
    """Renewing must reset the deadline, not merely swap the expiration task.

    A renewal that kept the original deadline would still pass an
    identity-only assertion, so this drives the observable behaviour: the
    reservation has to outlive the deadline it was created with and only drop
    once a full timeout has elapsed since the renewal.
    """
    # Generous margins: the assertions sit half a timeout away from either
    # deadline so a loaded CI machine oversleeping a little cannot flip them.
    timeout = 1.0
    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing")
    coordinator = DisaggCoordinatorService(
        config, _client_factory, reservation_timeout_secs=timeout
    )

    await coordinator.select("generation", {}, 123, None)
    assert _active_gen_load(coordinator) == 1

    # Renew shortly before the original deadline would have fired.
    await asyncio.sleep(timeout * 0.75)
    await coordinator.renew("generation", 123)

    # Past the original deadline, but inside the renewed one: still reserved.
    await asyncio.sleep(timeout * 0.5)
    assert ("generation", 123) in coordinator._reservation_tasks
    assert _active_gen_load(coordinator) == 1

    # Past the renewed deadline: released.
    await asyncio.sleep(timeout)
    assert coordinator._reservation_tasks == {}
    assert _active_gen_load(coordinator) == 0


def test_coordinator_compacts_route_info():
    compact = DisaggCoordinatorService._compact_route_info(
        {
            "block_hashes": [["large-hash"]],
            "hash_algo": KV_CACHE_HASH_ALGO_V2,
            "matches": [64, 32],
            "match_length": 64,
            "num_tokens": 128,
            "server_info": {
                "tokens_per_block": 32,
                "disaggregated_params": {"ctx_info_endpoint": "tcp://ctx"},
            },
        }
    )

    assert compact == {
        "match_length": 64,
        "num_tokens": 128,
        "server_info": {"disaggregated_params": {"ctx_info_endpoint": "tcp://ctx"}},
    }


def test_coordinator_reservation_timeout_env(monkeypatch):
    monkeypatch.delenv(COORDINATOR_RESERVATION_TIMEOUT_ENV, raising=False)
    assert coordinator_reservation_timeout() == 180

    monkeypatch.setenv(COORDINATOR_RESERVATION_TIMEOUT_ENV, "60")
    assert coordinator_reservation_timeout() == 60


def test_coordinator_reservation_covers_request_timeout():
    config = _make_config([], [], "round_robin", "round_robin")
    coordinator = DisaggCoordinatorService(
        config,
        _client_factory,
        reservation_timeout_secs=60,
        request_timeout_secs=300,
    )

    assert coordinator._reservation_timeout_secs == 300


def test_coordinator_client_configures_empty_delegating_kv_router():
    config = _make_config([], [], "kv_cache_aware", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    assert isinstance(client.ctx_router, CoordinatorDelegatingRouter)
    local = client.ctx_router._local
    assert isinstance(local, KvCacheAwareRouter)
    assert local.servers == []

    client._sync_delegating_router_configs(
        {
            "routing_key_configs": {
                "context": {
                    "tokens_per_block": 64,
                    "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2,
                }
            }
        }
    )

    request = CompletionRequest(model="m", prompt=[1, 2, 3])
    routing_key = local.routing_key(request)
    assert local.servers == []
    assert local._tokens_per_block == 64
    assert set(routing_key["block_hashes_by_algo"]) == {KV_CACHE_HASH_ALGO_V2}
    assert routing_key["num_tokens"] == 3
    assert "token_lists" not in routing_key


@pytest.mark.asyncio
async def test_coordinator_client_readiness_is_cached():
    """Reuse ready state and keep a shared refresh alive across caller deadlines."""
    config = _make_config([], [], "round_robin", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    client.cluster_info = AsyncMock(side_effect=[{"is_ready": False}, {"is_ready": True}])

    assert await client.is_ready() is False
    assert await client.is_ready() is True
    assert client.cluster_info.await_count == 2
    client.cluster_info.reset_mock()

    assert await client.is_ready() is True
    client.cluster_info.assert_not_awaited()
    assert client._session is None

    client._is_ready = False
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch_when_released() -> dict:
        started.set()
        await release.wait()
        return {"is_ready": True}

    client.cluster_info.side_effect = fetch_when_released
    refresh = client._get_refresh_task()
    try:
        await asyncio.wait_for(started.wait(), timeout=30)
        # The event stays blocked until after both deadlines, regardless of runner speed.
        with patch.object(coordinator_module, "COORDINATOR_READINESS_TIMEOUT_S", 0.01):
            assert await client.is_ready() is False
            assert await client.is_ready() is False
        assert client._refresh_task is refresh
        assert not refresh.done()
        client.cluster_info.assert_awaited_once()
        release.set()
        assert await asyncio.wait_for(asyncio.shield(refresh), timeout=30) is True
        assert await client.is_ready() is True
        client.cluster_info.assert_awaited_once()
    finally:
        release.set()
        await client.stop()


@pytest.mark.asyncio
async def test_coordinator_state_sync_starts_in_background():
    """Recover from refresh failures and drain owned work before closing routers."""
    config = _make_config([], [], "round_robin", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    client._state_sync_interval_s = 10
    client._await_coordinator = AsyncMock(
        return_value={
            "is_ready": True,
            "server_lists": {"context": [], "generation": []},
        }
    )
    client.cluster_info = AsyncMock(
        side_effect=[
            RuntimeError("coordinator unavailable"),
            {"is_ready": False},
            {"is_ready": True},
            {"is_ready": True},
        ]
    )
    client._sync_router_server_lists = AsyncMock(
        side_effect=[None, None, RuntimeError("router preparation failed"), None]
    )
    readiness = []

    async def tick(interval_s: float) -> None:
        """Observe each completed iteration and stop after the recovery sequence."""
        assert interval_s == client._state_sync_interval_s
        readiness.append(client._is_ready)
        if len(readiness) == 5:
            raise asyncio.CancelledError

    # Control loop iterations without patching other tasks' asyncio.sleep.
    controlled_asyncio = SimpleNamespace(**{**vars(asyncio), "sleep": tick})
    with patch.object(coordinator_module, "asyncio", controlled_asyncio):
        try:
            await client.start()
            assert client._is_ready is True
            assert client._sync_task is not None
            with pytest.raises(asyncio.CancelledError):
                await client._sync_task
            assert readiness == [True, False, False, False, True]

            started = asyncio.Event()

            async def unfinished_fetch() -> dict:
                started.set()
                await asyncio.Event().wait()
                return {"is_ready": True}

            client.cluster_info.side_effect = unfinished_fetch
            refresh = client._get_refresh_task()
            await asyncio.wait_for(started.wait(), timeout=30)
            close_router = client.ctx_router.close

            async def close_after_refresh() -> None:
                assert refresh.cancelled()
                await close_router()

            client.ctx_router.close = close_after_refresh
        finally:
            await client.stop()
    assert refresh.cancelled()
    assert client._refresh_task is None
    assert await client.is_ready() is False


def test_service_discovery_sets_coordinator_state_sync_interval():
    config = _make_config([], [], "round_robin", "round_robin")
    config.disagg_cluster_config = DisaggClusterConfig(
        cluster_uri="http://cluster-storage",
        heartbeat_interval_sec=7,
    )

    client = CoordinatorClient("http://coordinator", config)

    assert client._state_sync_interval_s == 7


@pytest.mark.asyncio
async def test_cluster_info_updates_readiness_and_local_servers():
    config = _make_config(["ctx-old:8001"], [], "round_robin", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    client.ctx_router.remove_server = AsyncMock(wraps=client.ctx_router.remove_server)
    client.ctx_router.add_server = AsyncMock(wraps=client.ctx_router.add_server)
    client.ctx_router.prepare_servers = AsyncMock()

    async def fetch_server_info(server: str, timeout: float) -> dict:
        assert client._is_ready is False
        return {}

    client.ctx_router._fetch_server_info = AsyncMock(side_effect=fetch_server_info)
    client._is_ready = True

    await client._apply_cluster_info(
        {
            "is_ready": True,
            "server_lists": {
                "context": ["ctx-new:8001"],
                "generation": [],
            },
        }
    )

    assert await client.is_ready() is True
    assert client.ctx_router.servers == ["ctx-new:8001"]
    client.ctx_router.remove_server.assert_awaited_once_with("ctx-old:8001")
    client.ctx_router.add_server.assert_awaited_once_with("ctx-new:8001")
    client.ctx_router.prepare_servers.assert_awaited_once()
    await client.stop()


def test_content_affinity_key_uses_fixed_seed():
    request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hello"}])

    assert KvCacheAwareRouter._content_affinity_key(request) == 7306401829117098140


def test_prefix_token_cache_retokenizes_extended_text():
    class BoundarySensitiveTokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            self.calls.append(text)
            return {"ab": [1], "abc": [2], "c": [3]}[text]

    tokenizer = BoundarySensitiveTokenizer()
    block_hashing = SharedBlockHashMixin()
    block_hashing._init_block_hashing()

    assert block_hashing._encode_with_prefix_cache("ab", 1, tokenizer) == [1]
    assert block_hashing._encode_with_prefix_cache("abc", 1, tokenizer) == [2]
    assert block_hashing._encode_with_prefix_cache("abc", 1, tokenizer) == [2]
    assert tokenizer.calls == ["ab", "abc"]


def test_router_tokenization_cache_reuses_cached_prompt_prefix():
    class CharTokenizer:
        is_fast = True

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            return {
                "input_ids": [ord(c) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    tokenizer = CharTokenizer()
    block_hashing = SharedBlockHashMixin()
    block_hashing._init_block_hashing(enable_tokenization_cache=True)
    previous = "system prompt and tools. " * 400
    for prompt in (previous, previous + "<|im_start|>user\nmore"):
        ids = block_hashing._encode_with_prefix_cache(prompt, 1, tokenizer)
        assert ids == [ord(c) for c in prompt]
    assert block_hashing._prefix_token_cache(tokenizer).hits == 1


def test_stateless_router_places_locally_in_worker():
    """Verify stateless round-robin placement remains local.

    The worker uses the real router without calling the coordinator.
    """
    from tensorrt_llm.serve.router import CoordinatorDelegatingRouter, RoundRobinRouter

    with _FakeWorker() as ctx0, _FakeWorker() as gen0, _FakeWorker() as gen1:
        config = _make_config([ctx0.url], [gen0.url, gen1.url], "round_robin", "round_robin")
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url)), "coordinator never became healthy"

            async def drive():
                remote = CoordinatorClient(coord.url, config)
                # Stateless -> real local router, not a delegating proxy.
                assert isinstance(remote.gen_router, RoundRobinRouter)
                assert not isinstance(remote.gen_router, CoordinatorDelegatingRouter)
                picks = []
                for _ in range(4):
                    req = CompletionRequest(model="m", prompt="hello")
                    server, _info = await remote.gen_router.get_next_server(req)
                    picks.append(server)
                    await remote.gen_router.finish_request(req)
                await remote.stop()
                return picks

            picks = asyncio.run(drive())
            assert set(picks) == {gen0.url, gen1.url}, (
                f"local round-robin should hit both gen workers, got {picks}"
            )


def test_load_balancing_router_uses_global_coordinator_state():
    """Two fleet workers choose different servers while both requests are active."""
    from tensorrt_llm.serve.router import LoadBalancingRouter

    with _FakeWorker() as ctx0, _FakeWorker() as gen0, _FakeWorker() as gen1:
        config = _make_config([ctx0.url], [gen0.url, gen1.url], "round_robin", "load_balancing")
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url)), "coordinator never became healthy"

            def _request(request_id):
                return CompletionRequest(
                    model="m",
                    prompt="hello",
                    disaggregated_params=DisaggregatedParams(
                        request_type="generation_only",
                        ctx_request_id=request_id,
                    ),
                )

            async def drive():
                first_worker = None
                second_worker = None
                try:
                    first_worker = CoordinatorClient(coord.url, config)
                    second_worker = CoordinatorClient(coord.url, config)
                    assert isinstance(first_worker.gen_router, CoordinatorDelegatingRouter)
                    assert isinstance(first_worker.gen_router._local, LoadBalancingRouter)
                    first_request, second_request = _request(1), _request(2)
                    first, _ = await first_worker.gen_router.get_next_server(first_request)
                    second, _ = await second_worker.gen_router.get_next_server(second_request)
                    await first_worker.gen_router.finish_request(first_request)
                    await second_worker.gen_router.finish_request(second_request)
                    return first, second
                finally:
                    if first_worker is not None:
                        await first_worker.stop()
                    if second_worker is not None:
                        await second_worker.stop()

            first, second = asyncio.run(drive())
            assert {first, second} == {gen0.url, gen1.url}


@pytest.mark.parametrize("request_auth_key", [None, "key"], ids=["unsigned", "signed"])
def test_token_weighted_router_releases_global_load(request_auth_key):
    """A delegated finish releases the selected context server's token load."""
    from tensorrt_llm.serve.router import LoadBalancingRouter

    with _FakeWorker() as ctx0, _FakeWorker() as ctx1, _FakeWorker() as gen0:
        config = _make_config(
            [ctx0.url, ctx1.url],
            [gen0.url],
            "load_balancing",
            "round_robin",
            ctx_router_args={"use_tokens": True},
        )
        config.internal_request_auth_key = request_auth_key
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url, request_auth_key=request_auth_key)), (
                "coordinator never became healthy"
            )

            def _request(request_id, num_tokens):
                return CompletionRequest(
                    model="m",
                    prompt=list(range(num_tokens)),
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=request_id,
                    ),
                )

            async def drive():
                worker = CoordinatorClient(coord.url, config)
                try:
                    assert isinstance(worker.ctx_router, CoordinatorDelegatingRouter)
                    assert isinstance(worker.ctx_router._local, LoadBalancingRouter)
                    large_request = _request(1, 100)
                    small_request = _request(2, 1)
                    released_request = _request(3, 1)
                    large_server, _ = await worker.ctx_router.get_next_server(large_request)
                    await worker.ctx_router.get_next_server(small_request)
                    await worker.ctx_router.finish_request(large_request)
                    await worker.ctx_router._finish_queue.join()
                    released_server, _ = await worker.ctx_router.get_next_server(released_request)
                    await worker.ctx_router.finish_request(small_request)
                    await worker.ctx_router.finish_request(released_request)
                    return large_server, released_server
                finally:
                    await worker.stop()

            large_server, released_server = asyncio.run(drive())
            assert released_server == large_server


@pytest.mark.asyncio
async def test_single_generation_route_keeps_token_weight_validation() -> None:
    config = _make_config(
        [], ["gen:8000"], "round_robin", "load_balancing", gen_router_args={"use_tokens": True}
    )
    owner = DisaggCoordinatorService(config, _client_factory, allow_local_generation=True)
    config.num_workers = 2
    client = CoordinatorClient("http://coordinator", config)
    try:
        info = await owner.cluster_info()
        assert "local_generation_owner_pid" not in info
        # Even a worker with a mismatched configuration must validate its routing key.
        router = client.gen_router
        assert isinstance(router, CoordinatorDelegatingRouter)
        router.set_local_generation("gen:8000", lambda: True)
        assert router.local_generation_server(None) is None
        request = CompletionRequest(
            model="m",
            prompt="hello",
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only", ctx_request_id=7
            ),
        )
        with pytest.raises(ValueError, match="generation_only"):
            await client.gen_router.get_next_server(request)
    finally:
        await client.stop()
        await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["metadata", "cluster", "seat_limit", "prediction"])
async def test_owner_omits_static_route_for_ineligible_singleton(mode: str) -> None:
    args = {"max_requests_per_server": 1} if mode == "seat_limit" else {}
    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing", gen_router_args=args)
    metadata = MetadataServerConfig(server_type="etcd") if mode == "metadata" else None
    if mode == "cluster":
        config.disagg_cluster_config = DisaggClusterConfig(cluster_uri="http://127.0.0.1:18000")
    if mode == "prediction":
        config.output_length_prediction = OutputLengthPredictionConfig()

    with patch.object(coordinator_module, "create_metadata_server", return_value=None):
        owner = DisaggCoordinatorService(
            config, _client_factory, metadata_config=metadata, allow_local_generation=True
        )
    try:
        info = await owner.cluster_info()
        assert info["server_lists"]["generation"] == ["gen:8000"]
        assert "local_generation_owner_pid" not in info
    finally:
        await owner.stop()


@pytest.fixture
def fleet_server_env(tmp_path):
    from test_common.serve.app_factory import isolated_serve_env

    with isolated_serve_env(tmp_path):
        yield


@pytest.mark.asyncio
@pytest.mark.usefixtures("fleet_server_env")
async def test_fleet_negotiates_local_generation_on_start_and_refresh(monkeypatch):
    from tensorrt_llm.commands import serve

    with (
        _FakeWorker() as ctx,
        _FakeWorker() as gen,
        tempfile.TemporaryDirectory(dir="/tmp") as root,
    ):
        config = _make_config([ctx.url], [gen.url], "round_robin", "load_balancing")
        config.num_workers = 2
        with _CoordinatorThread(config, uds=f"{root}/coord.sock") as coord:
            monkeypatch.setenv("TRTLLM_DISAGG_CONFIG_FILE", "test.yaml")
            monkeypatch.setenv("TRTLLM_DISAGG_COORDINATOR_URL", coord.url)
            monkeypatch.setenv("TRTLLM_DISAGG_LOCAL_GENERATION", "1")
            monkeypatch.setattr(serve, "parse_disagg_config_file", lambda _: config)
            # The coordinator runs in a thread here. Model the worker's parent PID.
            with patch.object(coordinator_module, "getppid", return_value=os.getpid()) as parent:
                client = serve._build_disagg_server_from_env()._coordinator
                assert isinstance(client, CoordinatorClient)
                router = client.gen_router
                assert isinstance(router, CoordinatorDelegatingRouter)
                try:
                    legacy = CoordinatorClient(coord.url, config)
                    try:
                        assert "local_generation_owner_pid" not in await legacy.cluster_info()
                    finally:
                        await legacy.stop()
                    info = await client._await_coordinator()
                    await client._apply_cluster_info(info)
                    assert router.local_generation_server(ctx.url) == gen.url
                    assert router.local_generation_server(gen.url) is None
                    parent.return_value = os.getpid() + 1
                    assert router.local_generation_server(ctx.url) is None
                    parent.return_value = os.getpid()
                    # Withdraw authorization without changing the singleton.
                    info.pop("local_generation_owner_pid")
                    await client._apply_cluster_info(info)
                    assert router.local_generation_server(ctx.url) is None
                    request = CompletionRequest(model="m", prompt="hi")
                    with patch.object(router, "_post_select", wraps=router._post_select) as select:
                        server, _ = await router.get_next_server(
                            request, exclude_server=ctx.url, req_id=7
                        )
                        assert server == gen.url
                        assert select.await_args.args[0]["exclude_server"] == ctx.url
                        await router.finish_request(request, req_id=7)
                    await client._apply_cluster_info(await client.cluster_info())
                    assert router.local_generation_server(ctx.url) == gen.url
                    os.unlink(f"{root}/coord.sock")
                    assert router.local_generation_server(ctx.url) is None
                finally:
                    await client.stop()


@pytest.mark.asyncio
@pytest.mark.usefixtures("fleet_server_env")
@pytest.mark.parametrize("mode", ["constructor", "external", "tcp", "default"])
async def test_unowned_or_disabled_fleet_consults_replacement(monkeypatch, mode):
    from tensorrt_llm.commands import serve
    from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer

    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing")
    config.num_workers = 2
    url = "http://coordinator" if mode == "tcp" else "unix:/tmp/coordinator"
    if mode == "external":
        config.disagg_coordinator_url = url
    monkeypatch.setenv("TRTLLM_DISAGG_CONFIG_FILE", "test.yaml")
    monkeypatch.setenv("TRTLLM_DISAGG_COORDINATOR_URL", url)
    monkeypatch.setattr(serve, "parse_disagg_config_file", lambda _: config)
    if mode == "default":
        monkeypatch.delenv("TRTLLM_DISAGG_LOCAL_GENERATION", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_LOCAL_GENERATION", "1")
    server = (
        OpenAIDisaggServer(config, coordinator_url=url)
        if mode == "constructor"
        else serve._build_disagg_server_from_env()
    )
    client = server._coordinator
    assert isinstance(client, CoordinatorClient)
    router = client.gen_router
    assert isinstance(router, CoordinatorDelegatingRouter)
    owner = DisaggCoordinatorService(config, _client_factory)
    try:
        info = await owner.cluster_info()
        assert "local_generation_owner_pid" not in info
        info.update(is_ready=True, local_generation_owner_pid=os.getppid())
        response = SimpleNamespace(status=200, read=AsyncMock(return_value=msgpack.packb(info)))
        with patch.object(client.session, "get") as get:
            get.return_value.__aenter__.return_value = response
            await client._apply_cluster_info(await client._await_coordinator())
            await client._apply_cluster_info(await client.cluster_info())
            assert len(get.call_args_list) == 2
            assert all(call.args[0].endswith("/cluster_info") for call in get.call_args_list)
        assert router.local_generation_server(None) is None
        with patch.object(router, "_post_select", new_callable=AsyncMock) as select:
            select.return_value = {"server": "replacement:8001", "info": {}}
            request = CompletionRequest(model="m", prompt="hi")
            assert await router.get_next_server(request, req_id=7) == ("replacement:8001", {})
            select.assert_awaited_once()
    finally:
        await client.stop()
        await owner.stop()


@pytest.mark.asyncio
async def test_static_refresh_keeps_remote_stream_renewal() -> None:
    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing")
    config.num_workers = 2
    client = CoordinatorClient("http://coordinator", config)
    router = client.gen_router
    assert isinstance(router, CoordinatorDelegatingRouter)
    http = _client_factory(router, ServerRole.GENERATION)
    request = CompletionRequest(model="m", prompt="hello", stream=True)

    renewed = asyncio.Event()
    calls = []

    @asynccontextmanager
    async def post(url: str, *, data: bytes, **kwargs: object) -> AsyncIterator[SimpleNamespace]:
        endpoint = url.rsplit("/", 1)[-1]
        payload = msgpack.unpackb(data, raw=False)
        calls.append((endpoint, payload.get("req_id")))
        reply = {}
        if endpoint == "select":
            # Publish the local route while the first selection is in flight.
            router.set_local_generation("gen:8000", lambda: True)
            params = {"ctx_info_endpoint": f"tcp://gen-{payload['req_id']}"}
            reply = {
                "server": "gen:8000",
                "info": {"server_info": {"disaggregated_params": params}},
                "reservation_timeout_s": 0.15,
            }
        elif endpoint == "renew":
            renewed.set()
        yield SimpleNamespace(status=200, read=AsyncMock(return_value=msgpack.packb(reply)))

    try:
        with patch.object(client.session, "post", side_effect=post):
            for rid in (1, 2):
                _, info = await router.get_next_server(request, req_id=rid)
                params = info["server_info"]["disaggregated_params"]
                assert params["ctx_info_endpoint"] == f"tcp://gen-{rid}"
            for rid in (1, 2):
                renewed.clear()
                task = http.start_reservation_renewal(request, rid)
                assert task is not None
                await asyncio.wait_for(renewed.wait(), timeout=5)
                await http.stop_reservation_renewal(rid, task)
                await router.finish_request(request, req_id=rid)
                await asyncio.wait_for(router._finish_queue.join(), timeout=5)
        for rid in (1, 2):
            ops = [op for op, request_id in calls if request_id == rid]
            assert ops[0] == "select" and ops[-1] == "finish"
            assert set(ops[1:-1]) == {"renew"}
    finally:
        await http.shutdown()
        await client.stop()


@pytest.mark.asyncio
async def test_failed_dispatch_setup_releases_existing_reservation():
    config = _make_config([], ["gen:8000"], "round_robin", "load_balancing")
    client = CoordinatorClient("http://coordinator", config)
    router = client.gen_router
    http = _client_factory(router, ServerRole.GENERATION)
    request = CompletionRequest(model="m", prompt="hello", stream=True)
    try:
        task = http.start_reservation_renewal(request, 7)
        assert task is not None
        with (
            patch.object(http, "_url_server", side_effect=ValueError("setup")),
            patch.object(router, "finish_request", new_callable=AsyncMock) as finish,
            pytest.raises(ValueError, match="setup"),
        ):
            await http.send_request(request, server="gen:8000", req_id=7)
        assert task.done()
        finish.assert_awaited_once_with(request, http._session, success=False, req_id=7)
    finally:
        await http.shutdown()
        await client.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "stream_cancel", "retry", "setup_error"])
async def test_context_first_dispatch_owns_no_local_lease(outcome):
    from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService

    config = _make_config(["ctx:8001"], ["gen:8000"], "round_robin", "load_balancing")
    config.schedule_style = "context_first"
    client = CoordinatorClient("http://coordinator", config)
    router = client.gen_router
    assert isinstance(router, CoordinatorDelegatingRouter)
    router.set_local_generation("gen:8000", lambda: True)
    service = OpenAIDisaggregatedService(config, client, _client_factory)
    service._ctx_client = AsyncMock()
    slot = SimpleNamespace(
        finish_reason="length",
        disaggregated_params=DisaggregatedParams(
            request_type="context_only", ctx_request_id=5, disagg_request_id=7
        ),
    )
    service._ctx_client.send_request.return_value = SimpleNamespace(
        choices=[slot], prompt_token_ids=[1]
    )
    http = service._gen_client = _client_factory(router, ServerRole.GENERATION)
    request = CompletionRequest(model="m", prompt="hi", stream=outcome == "stream_cancel")
    try:
        with (
            patch.object(client.session, "post") as rpc,
            patch.object(
                http,
                "_post",
                side_effect=[ConnectionResetError("transient"), RuntimeError("terminal")],
            ) as post,
            patch.object(http, "_retry_interval_sec", 0),
            patch.object(http._metrics_collector.completed_requests, "inc") as completed,
            patch.object(http, "start_reservation_renewal") as start,
            patch.object(http, "_take_or_start_reservation_renewal") as take,
        ):
            if outcome == "success":
                reply = {
                    "id": "cmpl-7",
                    "model": "m",
                    "choices": [{"index": 0, "text": "done", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }

                @asynccontextmanager
                async def generate(url, *, data, **kwargs):
                    assert url == "http://gen:8000/v1/completions"
                    body = msgpack.unpackb(data, raw=False)
                    assert body["prompt"] == [1]
                    handoff = body["disaggregated_params"]
                    assert handoff["request_type"] == "generation_only"
                    assert handoff["ctx_request_id"] == 5
                    assert handoff["disagg_request_id"] == 7
                    yield SimpleNamespace(
                        status=200, headers={}, json=AsyncMock(return_value=reply)
                    )

                post.side_effect = generate
                result = await service._send_disagg_request_ctx_first(request)
                assert isinstance(result, CompletionResponse)
                assert result.id == "cmpl-7"
                assert result.choices[0].text == "done"
                assert result.choices[0].finish_reason == "stop"
                assert result.usage.total_tokens == 2
                post.assert_called_once()
            elif outcome == "stream_cancel":
                stream = await service._send_disagg_request_ctx_first(request)
                assert isinstance(stream, AsyncGenerator)
                router.set_local_generation(None, lambda: False)
                await stream.aclose()
            elif outcome == "retry":
                with pytest.raises(RuntimeError, match="terminal"):
                    await service._send_disagg_request_ctx_first(request)
                assert post.call_count == 2
                assert post.call_args.args[0] == "http://gen:8000/v1/completions"
            else:
                with patch.object(http, "_url_server", side_effect=ValueError("setup")):
                    with pytest.raises(ValueError, match="setup"):
                        await service._send_disagg_request_ctx_first(request)
            if outcome != "setup_error":
                completed.assert_called_once_with()
            start.assert_not_called()
            take.assert_not_called()
            await asyncio.wait_for(router._finish_queue.join(), timeout=5)
            rpc.assert_not_called()
    finally:
        await http.shutdown()
        await client.stop()


@pytest.mark.asyncio
async def test_delegating_router_syncs_coordinator_server_list():
    config = _make_config(["ctx-old:8000"], [], "load_balancing", "round_robin")
    client = CoordinatorClient("http://coordinator", config)

    assert isinstance(client.ctx_router, CoordinatorDelegatingRouter)
    await client._sync_router_server_lists(
        {"server_lists": {"context": ["ctx-new:8001"], "generation": []}}
    )

    assert client.ctx_router.servers == ["ctx-new:8001"]
    await client.stop()


def test_static_stateless_router_prepares_generation_first_server_info():
    """Fleet startup prepares static local routers for generation-first."""
    from tensorrt_llm.serve.router import RoundRobinRouter

    ctx_info_endpoint = "tcp://127.0.0.1:12345"
    ctx_server_info = {"disaggregated_params": {"ctx_info_endpoint": ctx_info_endpoint}}
    with _FakeWorker(ctx_server_info) as ctx0, _FakeWorker() as gen0:
        config = _make_config([ctx0.url], [gen0.url], "round_robin", "round_robin")
        config.schedule_style = "generation_first"
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url))

            async def drive():
                remote = CoordinatorClient(coord.url, config)
                await remote.start()
                assert isinstance(remote.ctx_router, RoundRobinRouter)
                request = CompletionRequest(model="m", prompt="hello")
                server, info = await remote.ctx_router.get_next_server(request)
                await remote.stop()
                return server, info

            server, info = asyncio.run(drive())
            assert server == ctx0.url
            assert (
                info["server_info"]["disaggregated_params"]["ctx_info_endpoint"]
                == ctx_info_endpoint
            )


@pytest.mark.asyncio
async def test_stateless_router_syncs_coordinator_server_add_remove():
    """Coordinator server lists propagate metadata topology changes."""
    config = _make_config(["ctx-old:8000"], [], "round_robin", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    client.ctx_router._fetch_server_info = AsyncMock(return_value={})

    await client._sync_router_server_lists(
        {"server_lists": {"context": ["ctx-new:8001"], "generation": []}}
    )

    assert client.ctx_router.servers == ["ctx-new:8001"]
    client.ctx_router._fetch_server_info.assert_awaited_once_with("ctx-new:8001", None)
    await client.stop()


@pytest.mark.asyncio
async def test_stateless_router_keeps_old_server_when_replacement_is_unprepared():
    config = _make_config(["ctx-old:8000"], [], "round_robin", "round_robin")
    client = CoordinatorClient("http://coordinator", config)
    client.ctx_router._prepared_ready_servers.add("ctx-old:8000")
    client.ctx_router._fetch_server_info = AsyncMock(
        side_effect=RuntimeError("server info unavailable")
    )

    with pytest.raises(RuntimeError, match="Failed to prepare ctx-new:8001"):
        await client._sync_router_server_lists(
            {"server_lists": {"context": ["ctx-new:8001"], "generation": []}}
        )

    assert client.ctx_router.servers == ["ctx-old:8000"]
    await client.stop()


def test_conversation_coordinator_sticky_by_conv_id():
    """Verify conversation IDs remain sticky through delegated routing.

    The stateful generation router delegates placement to coordinator
    ``/select``.
    """
    from tensorrt_llm.serve.router import CoordinatorDelegatingRouter

    with _FakeWorker() as ctx0, _FakeWorker() as gen0, _FakeWorker() as gen1:
        config = _make_config([ctx0.url], [gen0.url, gen1.url], "round_robin", "conversation")
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url))

            def _req(conv_id, request_id):
                return CompletionRequest(
                    model="m",
                    prompt="hi",
                    conversation_params=ConversationParams(conversation_id=conv_id),
                    disaggregated_params=DisaggregatedParams(
                        request_type="generation_only",
                        ctx_request_id=request_id,
                    ),
                )

            async def drive():
                remote = CoordinatorClient(coord.url, config)
                await remote.start()
                # Stateful -> wrapped in a coordinator-delegating router.
                assert isinstance(remote.gen_router, CoordinatorDelegatingRouter)
                assert await remote.is_ready() is True
                first_request = _req("conv-A", 1)
                first, _ = await remote.gen_router.get_next_server(first_request)
                await remote.gen_router.finish_request(first_request)
                # Repeated conv-A requests must land on the same worker.
                repeats = []
                for request_id in range(2, 5):
                    request = _req("conv-A", request_id)
                    s, _ = await remote.gen_router.get_next_server(request)
                    repeats.append(s)
                    await remote.gen_router.finish_request(request)
                await remote.stop()
                return first, repeats

            first, repeats = asyncio.run(drive())
            assert all(s == first for s in repeats), (
                f"conv-A must be sticky, got first={first} repeats={repeats}"
            )


_NEW_CONV_ROUTER_ARGS = {"tokens_per_block": 16, "new_conversation_min_match_blocks": 16}
_SHARED_PREFIX = list(range(1000, 1256))  # 16 blocks of 16 tokens


def _ctx_conv_request(conv_id, tokens, request_id):
    return CompletionRequest(
        model="m",
        prompt=list(tokens),
        conversation_params=ConversationParams(conversation_id=conv_id),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only", disagg_request_id=request_id
        ),
    )


@pytest.mark.asyncio
async def test_coordinator_select_without_placement_reserves_nothing():
    config = _make_config(
        ["ctx0:8000", "ctx1:8000"],
        ["gen:8000"],
        "conversation",
        "round_robin",
        ctx_router_args=dict(_NEW_CONV_ROUTER_ARGS),
    )
    coordinator = DisaggCoordinatorService(config, _client_factory)
    router = coordinator.ctx_router
    assert isinstance(router, ConversationRouter)

    server, info, req_id = await coordinator.select("context", "t::sa:a", 7, None)
    assert server is None and req_id == 7
    assert info == {ROUTING_CONTENT_REQUIRED: True}
    assert coordinator._reservation_tasks == {}
    assert sum(router._server_content_load.values()) == 0

    request = _ctx_conv_request("t::sa:a", _SHARED_PREFIX + [1] * 40, 7)
    server, _, _ = await coordinator.select("context", router.content_routing_key(request), 7, None)
    assert server in ("ctx0:8000", "ctx1:8000")
    assert ("context", 7) in coordinator._reservation_tasks
    await coordinator.finish("context", 7)
    assert coordinator._reservation_tasks == {}


def test_conversation_coordinator_places_new_conversation_by_content():
    """Delegated routing places a new sibling conversation by content.

    The sibling follows the earlier conversation, and only requests of new
    conversation_ids are hashed on the worker.
    """
    with _FakeWorker() as ctx0, _FakeWorker() as ctx1, _FakeWorker() as gen0:
        config = _make_config(
            [ctx0.url, ctx1.url],
            [gen0.url],
            "conversation",
            "round_robin",
            ctx_router_args=dict(_NEW_CONV_ROUTER_ARGS),
        )
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url))

            async def drive():
                remote = CoordinatorClient(coord.url, config)
                await remote.start()
                router = remote.ctx_router
                assert isinstance(router, CoordinatorDelegatingRouter)
                hashed = []
                assert isinstance(router._local, ConversationRouter)
                original = router._local.content_routing_key

                def counting(request):
                    hashed.append(request.conversation_params.conversation_id)
                    return original(request)

                router._local.content_routing_key = counting
                sibling_a = _ctx_conv_request("t::sa:a", _SHARED_PREFIX + [1] * 40, 1)
                other = _ctx_conv_request("t2", list(range(5000, 5300)), 2)
                sibling_b = _ctx_conv_request("t::sa:b", _SHARED_PREFIX + [2] * 40, 3)
                turn_2 = _ctx_conv_request("t::sa:a", _SHARED_PREFIX + [1] * 80, 4)
                servers = {}
                for request in (sibling_a, other, sibling_b, turn_2):
                    # All stay in flight, so least-loaded avoids busy servers.
                    servers[request.disaggregated_params.disagg_request_id] = (
                        await router.get_next_server(request)
                    )[0]
                for request in (sibling_a, other, sibling_b, turn_2):
                    await router.finish_request(request)
                await remote.stop()
                return servers, hashed

            servers, hashed = asyncio.run(drive())
            assert servers[2] != servers[1]
            assert servers[3] == servers[1]
            assert servers[4] == servers[1]
            assert hashed == ["t::sa:a", "t2", "t::sa:b"]


def test_worker_generates_disagg_request_id_before_generation_routing():
    """Generation routing uses the ID generated by the coordinator client."""
    from tensorrt_llm.serve.router import CoordinatorDelegatingRouter

    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _make_config([ctx0.url], [gen0.url], "round_robin", "conversation")
        with _CoordinatorThread(config) as coord:
            assert asyncio.run(_wait_coord_ready(coord.url))

            async def drive():
                remote = CoordinatorClient(coord.url, config)
                assert isinstance(remote.gen_router, CoordinatorDelegatingRouter)
                assigned_id = await remote.get_disagg_request_id()
                request = CompletionRequest(
                    model="m",
                    prompt="hello",
                    conversation_params=ConversationParams(conversation_id="conv-A"),
                    disaggregated_params=DisaggregatedParams(
                        request_type="generation_only",
                        ctx_request_id=assigned_id,
                        disagg_request_id=None,
                    ),
                )
                await remote.gen_router.get_next_server(request)
                assert request.disaggregated_params.disagg_request_id is None
                assert request.disaggregated_params.ctx_request_id == assigned_id
                await remote.gen_router.finish_request(request)
                await remote.stop()
                return assigned_id

            assigned_id = asyncio.run(drive())
            assert assigned_id > 0


@pytest.mark.asyncio
async def test_coordinator_session_gives_up_idle_connections_before_the_server() -> None:
    """The fleet's pool must drop an idle connection before the coordinator does.

    aiohttp never probes a pooled connection before reuse, so if the SERVER
    closes first the next /select borrows a half-closed socket and fails
    instantly with BrokenPipeError/ConnectionResetError -- a 500 on whichever
    live request happened to draw that connection.
    """
    from tensorrt_llm.serve import disagg_coordinator as dc
    from tensorrt_llm.serve.coordinator_server import TIMEOUT_KEEP_ALIVE

    assert dc.COORDINATOR_KEEPALIVE_TIMEOUT_S < TIMEOUT_KEEP_ALIVE

    for url, connector_type in (
        ("unix:/tmp/trtllm_disagg_coord_8333.sock", dc.aiohttp.UnixConnector),
        ("http://coordinator:8332", dc.aiohttp.TCPConnector),
    ):
        async with dc.make_coordinator_session(url) as session:
            assert isinstance(session.connector, connector_type)
            assert session.connector.limit == 0
            assert session.connector._keepalive_timeout == dc.COORDINATOR_KEEPALIVE_TIMEOUT_S


@pytest.fixture
def uds_listener() -> Iterator[tuple[socket.socket, socket.socket, str]]:
    if sys.platform != "linux":
        pytest.skip("Linux AF_UNIX backlog semantics")
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as root,
        socket.socket(socket.AF_UNIX) as listener,
        socket.socket(socket.AF_UNIX) as filler,
    ):
        path = root + "/coord.sock"
        listener.bind(path)
        listener.listen(0)
        listener.setblocking(False)
        yield listener, filler, "unix:" + path


def _uds_router(
    session: CoordinatorSession, pooled: bool = True, timeout: float = 5.0
) -> CoordinatorDelegatingRouter:
    local = Mock(pooled=pooled, sizes_turns=False)
    local.routing_key_needs_thread.return_value = False
    local.routing_key.return_value = {}
    local.close = AsyncMock()
    return CoordinatorDelegatingRouter(
        "unix:" + session.connector.path,
        local,
        "generation" if pooled else "context",
        session_provider=lambda: session,
        request_timeout_s=timeout,
    )


async def _uds_accept(listener: socket.socket) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    conn, _ = await asyncio.get_running_loop().sock_accept(listener)
    return await asyncio.open_unix_connection(sock=conn)


async def _uds_read(reader: asyncio.StreamReader, path: bytes) -> dict:
    headers = await reader.readuntil(b"\r\n\r\n")
    assert headers.split()[1] == path
    for line in headers.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
            if length:
                return msgpack.unpackb(await reader.readexactly(length), raw=False)
    return {}


def _uds_reply(writer: asyncio.StreamWriter, **fields: object) -> None:
    body = msgpack.packb(fields, use_bin_type=True)
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)


@pytest.mark.asyncio
@pytest.mark.parametrize("return_connection", [False, True])
async def test_cancel_pooled_select_does_not_wait_for_a_seat_while_dialing(
    uds_listener: tuple[socket.socket, socket.socket, str],
    monkeypatch: pytest.MonkeyPatch,
    return_connection: bool,
) -> None:
    """Cancellation must free the socket for the router's actual finish workers."""
    listener, filler, url = uds_listener
    blocked = asyncio.Event()
    monkeypatch.setattr(
        coordinator_module.logger, "warning_once", Mock(side_effect=lambda *a, **kw: blocked.set())
    )
    async with asyncio.timeout(3), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session)
        warm = asyncio.ensure_future(session.get("http://localhost/health"))
        reader, writer = await _uds_accept(listener)
        try:
            await _uds_read(reader, b"/health")
            filler.connect(listener.getsockname())
            task = asyncio.create_task(router.get_next_server(None, req_id=7))
            await blocked.wait()
            if return_connection:
                # Wake the blocked dialer before its parent sees cancellation.
                original = session.connector._wake_next

                def cancel_on_return() -> None:
                    original()
                    task.cancel()

                with patch.object(session.connector, "_wake_next", cancel_on_return):
                    _uds_reply(writer)
                    await warm
            else:
                task.cancel()
                await asyncio.wait({task})
                _uds_reply(writer)
                await warm
            await asyncio.wait({task})
            assert task.cancelled()
            for _ in range(2):
                finish = await _uds_read(reader, b"/finish")
                assert finish["req_id"] == 7 and not finish["success"]
                _uds_reply(writer)
            await router._finish_queue.join()
            assert not session.connector._waiting_finishes
        finally:
            writer.close()
            await writer.wait_closed()
            await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["transport", "status"])
async def test_finish_gets_reused_connection_before_blocked_select(
    uds_listener: tuple[socket.socket, socket.socket, str],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """The pooled release needs the only socket before the next seat waiter."""
    listener, filler, url = uds_listener
    retrying = asyncio.Event()
    monkeypatch.setattr(coordinator_module.logger, "warning", lambda msg: retrying.set())
    monkeypatch.setattr(
        router_module, "COORDINATOR_FINISH_RETRY_DELAY_S", 3 if failure == "transport" else 0.05
    )
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session)
        release = asyncio.create_task(router._finish_async(12, True))
        reader, writer = await _uds_accept(listener)
        tasks = [release]
        try:
            assert (await _uds_read(reader, b"/finish"))["req_id"] == 12
            assert not session.connector._waiting_finishes
            if failure == "transport":
                warm = asyncio.ensure_future(session.get("http://localhost/health"))
                tasks.append(warm)
                spare, other = await _uds_accept(listener)
                await _uds_read(spare, b"/health")
                writer.close()
                await writer.wait_closed()
                reader, writer = spare, other
            else:
                writer.write(b"HTTP/1.1 503 Busy\r\nContent-Length: 1\r\n\r\n\x80")
            filler.connect(listener.getsockname())
            await retrying.wait()
            assert session.connector._waiting_finishes
            select = asyncio.create_task(router.get_next_server(None, req_id=13))
            tasks.append(select)
            if failure == "transport":
                _uds_reply(writer)
            assert (await _uds_read(reader, b"/finish"))["req_id"] == 12
            assert not session.connector._waiting_finishes
            _uds_reply(writer)
            assert (await _uds_read(reader, b"/select"))["req_id"] == 13
            _uds_reply(writer, server="gen", info={})
            assert await select == ("gen", {})
            await asyncio.gather(*tasks)
            assert not session.connector._pending
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_pooled_finish_keeps_priority_after_first_write_fails(
    uds_listener: tuple[socket.socket, socket.socket, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write must register the release between attempts only."""
    import errno

    _, _, url = uds_listener
    attempts = []

    async def fail_write(
        request: aiohttp.ClientRequest, connection: aiohttp.connector.Connection
    ) -> None:
        attempts.append(bool(session.connector._waiting_finishes))
        if len(attempts) == 1:
            raise aiohttp.ClientOSError(errno.EPIPE, "Broken pipe")
        raise asyncio.CancelledError

    monkeypatch.setattr(aiohttp.ClientRequest, "send", fail_write)
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session)
        uds_listener[0].listen(2)

        def check_claim(message: str) -> None:
            assert "finish attempt" in message
            assert session.connector._waiting_finishes

        with patch.object(coordinator_module.logger, "warning", side_effect=check_claim) as warn:
            with pytest.raises(asyncio.CancelledError):
                await router._finish_async(12, True)
            warn.assert_called_once()
        assert attempts == [False, False]
        assert not session.connector._waiting_finishes


@pytest.mark.asyncio
async def test_blocked_finish_leaves_spare_connections_available(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    """Only the newest live socket is reserved. The GEN can still dial."""
    listener, _, url = uds_listener
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        connector = session.connector
        router = _uds_router(session)
        warm = asyncio.ensure_future(session.get("http://localhost/health"))
        reader, writer = await _uds_accept(listener)
        try:
            await _uds_read(reader, b"/health")
            _uds_reply(writer)
            await warm
            key, idle = next(iter(connector._conns.items()))
            fresh = idle.pop()
            expired, closed = Mock(), Mock()
            closed.is_connected.return_value = False
            idle.extend([(expired, fresh[1] - 2), (closed, fresh[1]), fresh])
            claim = router_module._PooledFinish(asyncio.Event(), connector._waiting_finishes)
            claim.reserve()
            request = SimpleNamespace(disaggregated_params=SimpleNamespace(orig_elapsed_s=0.2))
            started = time.monotonic()
            task = asyncio.create_task(router.get_next_server(request, req_id=1))
            cold_reader, cold_writer = await _uds_accept(listener)
            try:
                handoff = (await _uds_read(cold_reader, b"/select"))["routing_key"][
                    "uds_handoff_at"
                ]
                assert started <= handoff <= time.monotonic()
                expired.close.assert_called_once()
                closed.close.assert_called_once()
                assert list(connector._conns[key]) == [fresh]
                _uds_reply(cold_writer, server="gen")
                await task
                second = asyncio.create_task(router.get_next_server(None, req_id=2))
                selected = await _uds_read(reader, b"/select")
                assert selected["req_id"] == 2 and "uds_handoff_at" not in selected["routing_key"]
                assert len(connector._conns[key]) == 1
                _uds_reply(writer, server="gen")
                await second
                claim.release()
            finally:
                cold_writer.close()
                await cold_writer.wait_closed()
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
async def test_queued_renewal_gets_a_turn_between_releases(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    async with asyncio.timeout(3), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session)
        tasks = []
        writers = []
        try:
            for call in (
                router.renew_request(None, req_id=1),
                router._finish_async(2, True),
                router._finish_async(3, True),
            ):
                tasks.append(asyncio.create_task(call))
                while len(session.connector._pending) < len(tasks):
                    await asyncio.sleep(0)
            listener.accept()[0].close()
            for path, rid in [(b"/finish", 2), (b"/renew", 1), (b"/finish", 3)]:
                reader, writer = await _uds_accept(listener)
                writers.append(writer)
                assert (await _uds_read(reader, path))["req_id"] == rid
            # Do not release a single connection until all three dials succeed.
            for writer in writers:
                _uds_reply(writer)
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for writer in writers:
                writer.close()
                await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_finish_reads_split_success_before_reuse(
    uds_listener: tuple[socket.socket, socket.socket, str], batch: bool
) -> None:
    listener, filler, url = uds_listener
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session, pooled=not batch)
        headers = asyncio.Event()
        drain = router._drain_finish

        async def observe(response: aiohttp.ClientResponse) -> None:
            headers.set()
            await drain(response)

        with patch.object(router, "_drain_finish", observe):
            call = (
                router._finish_batch_async([(1, True), (2, False)])
                if batch
                else router._finish_async(1, True)
            )
            task = asyncio.create_task(call)
            reader, writer = await _uds_accept(listener)
            try:
                await _uds_read(reader, b"/finish")
                filler.connect(listener.getsockname())
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n")
                await headers.wait()
                assert not task.done()
                writer.write(b"\x80")
                await task
                renew = asyncio.create_task(router.renew_request(None, req_id=9))
                await _uds_read(reader, b"/renew")
                _uds_reply(writer)
                await renew
            finally:
                writer.close()
                await writer.wait_closed()


@pytest.mark.asyncio
async def test_zero_request_timeout_does_not_leave_a_pooled_finish_hanging(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    listener, _, url = uds_listener
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session, timeout=0)
        router._pooled_finish_window_s = 0.1
        task = asyncio.create_task(router._finish_async(11, True))
        reader, writer = await _uds_accept(listener)
        try:
            await _uds_read(reader, b"/finish")
            await task
            assert not session.connector._waiting_finishes
            assert not session.connector._acquired
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["backlog", "request", "sock_connect", "signature"])
async def test_coordinator_does_not_restart_spent_connection_budget(
    uds_listener: tuple[socket.socket, socket.socket, str],
    monkeypatch: pytest.MonkeyPatch,
    bound: str,
) -> None:
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    short = 0.06
    cap = short if bound == "backlog" else 2
    monkeypatch.setattr(coordinator_module._CoordinatorUnixConnector, "_BACKLOG_TIMEOUT_S", cap)
    key = "test" if bound == "signature" else None
    async with coordinator_module.make_coordinator_session(url, key) as session:
        router = _uds_router(session, timeout=short if bound == "request" else 5)
        if bound == "sock_connect":
            monkeypatch.setattr(
                router, "_select_timeout_s", aiohttp.ClientTimeout(total=None, sock_connect=short)
            )
        if key:
            # Sign at a fixed second. The remaining lifetime is shorter than the backlog cap.
            stamp = int(time.time())
            wall = stamp + coordinator_module.MAX_REQUEST_AGE_S - 1 - short
            monkeypatch.setattr(
                coordinator_module,
                "time",
                SimpleNamespace(monotonic=time.monotonic, time=lambda: wall),
            )
            monkeypatch.setattr(
                "tensorrt_llm.serve.coordinator_auth.time", SimpleNamespace(time=lambda: stamp)
            )
        start = time.monotonic()
        with patch.object(session, "post", wraps=session.post) as post:
            async with asyncio.timeout(1):
                with pytest.raises(asyncio.TimeoutError):
                    await router._post_select({"req_id": 7})
            post.assert_called_once()
        assert short * 0.8 <= time.monotonic() - start < 1
        listener.accept()[0].close()
        with pytest.raises(BlockingIOError):
            listener.accept()
        assert not session.connector._pending


@pytest.mark.asyncio
async def test_unsent_select_timeout_preserves_finish_queue(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        router = _uds_router(session, pooled=False, timeout=0.04)
        with patch.object(router, "finish_request", new_callable=AsyncMock) as finish:
            with pytest.raises(asyncio.TimeoutError):
                await router.get_next_server(None, req_id=4)
            finish.assert_not_awaited()
            listener.accept()[0].close()
            # Once the socket was acquired a timeout still needs compensation.
            with pytest.raises(asyncio.TimeoutError):
                await router.get_next_server(None, req_id=5)
            finish.assert_awaited_once_with(None, success=False, req_id=5)


@pytest.mark.asyncio
async def test_backlog_cannot_extend_coordinator_startup(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    config = _make_config([], [], "round_robin", "round_robin")
    client = CoordinatorClient(url, config, startup_timeout_s=0.05)
    try:
        async with asyncio.timeout(1):
            with pytest.raises(RuntimeError, match="not reachable"):
                await client._await_coordinator()
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_uds_handoff_uses_the_coordinator_kv_deadline() -> None:
    """A stale handoff must expire even if a seat is free on arrival."""
    config = _make_config(
        ["ctx:1"],
        ["gen:2"],
        "round_robin",
        "load_balancing",
        gen_router_args={"max_requests_per_server": 1, "kv_transfer_timeout_ms": 60000},
    )
    owner = DisaggCoordinatorService(config, _client_factory)
    ctx = owner.ctx_router
    ctx._server_info["ctx:1"] = {"kv_transfer_timeout_ms": 1000}
    key = {"uds_handoff_at": time.monotonic() - 1.5}
    with pytest.raises(router_module.NoGenerationSeatError):
        await owner.select("generation", key, 1, None)
    assert (await owner.select("generation", {}, 2, None))[0] == "gen:2"
    with pytest.raises(router_module.NoGenerationSeatError):
        await owner.select("generation", key, 2, None)
    await owner.finish("generation", 2, True)
    ctx._server_info["ctx:1"] = {"kv_transfer_timeout_ms": None}
    assert (await owner.select("generation", key, 3, None))[0] == "gen:2"
    await owner.finish("generation", 3, True)


@pytest.mark.asyncio
async def test_close_coordinator_session_stops_backlog_retry(
    uds_listener: tuple[socket.socket, socket.socket, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    blocked = asyncio.Event()
    monkeypatch.setattr(coordinator_module.logger, "warning_once", lambda *a, **kw: blocked.set())
    async with asyncio.timeout(2), coordinator_module.make_coordinator_session(url) as session:
        post = asyncio.ensure_future(session.post("http://localhost/select"))
        await blocked.wait()
        await session.close()
        with pytest.raises(aiohttp.ClientConnectionError):
            await post


@pytest.mark.asyncio
async def test_expired_coordinator_signature_never_reaches_listener(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    listener, _, url = uds_listener
    async with coordinator_module.make_coordinator_session(url, "test") as session:
        with patch("tensorrt_llm.serve.coordinator_auth.time.time", return_value=1):
            post = session.post("http://localhost/select")
        with pytest.raises(aiohttp.ConnectionTimeoutError):
            await post
        with pytest.raises(BlockingIOError):
            listener.accept()


def test_coordinator_uvloop_cancel_during_socket_handoff(
    uds_listener: tuple[socket.socket, socket.socket, str],
) -> None:
    """Cancelling a connected socket during transport creation must not raise EBADF."""
    uvloop = pytest.importorskip("uvloop")

    async def cancel_post() -> None:
        async with coordinator_module.make_coordinator_session(uds_listener[2]) as session:
            task = asyncio.current_task()
            assert task is not None
            asyncio.get_running_loop().call_soon(task.cancel)
            with pytest.raises(asyncio.CancelledError):
                await session.post("http://localhost/select", timeout=2)

    uvloop.run(cancel_post())


@pytest.mark.asyncio
async def test_coordinator_post_waits_for_accept_queue_space(
    uds_listener: tuple[socket.socket, socket.socket, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full listener must not turn an unsent /select into a failed request."""
    listener, filler, url = uds_listener
    filler.connect(listener.getsockname())
    blocked = asyncio.Event()
    monkeypatch.setattr(coordinator_module.logger, "warning_once", lambda *a, **kw: blocked.set())
    async with asyncio.timeout(3), coordinator_module.make_coordinator_session(url) as session:
        post = asyncio.ensure_future(session.post("http://localhost/select"))
        await blocked.wait()
        listener.accept()[0].close()
        reader, writer = await _uds_accept(listener)
        try:
            await _uds_read(reader, b"/select")
            writer.write(b"HTTP/1.1 204 No Content\r\n\r\n")
            assert (await post).status == 204
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("somaxconn", "expected"), [("4096\n", 4096), ("65535\n", 16384), (None, 16384)]
)
def test_coordinator_uds_backlog_is_capped_by_somaxconn(monkeypatch, somaxconn, expected):
    import io

    from tensorrt_llm.serve import coordinator_server

    real_open = open

    def fake_open(path, *args, **kwargs):
        if path != "/proc/sys/net/core/somaxconn":
            return real_open(path, *args, **kwargs)
        if somaxconn is None:
            raise FileNotFoundError(path)
        return io.StringIO(somaxconn)

    monkeypatch.setattr("builtins.open", fake_open)
    assert coordinator_server._effective_uds_backlog() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("keep_alive_kwargs", "expected_timeout"),
    [({}, 10), ({"keep_alive_timeout": 3600}, 3600)],
)
@pytest.mark.parametrize("uds", ["/tmp/coord.sock", None])
@pytest.mark.parametrize("debug_enabled", [False, True])
async def test_coordinator_keep_alive_timeout_is_passed_to_uvicorn(
    monkeypatch, keep_alive_kwargs, expected_timeout, uds, debug_enabled
):
    """All coordinator listeners honor keep-alive timeout and debug-only access logs."""
    from tensorrt_llm.serve import coordinator_server

    server = object.__new__(CoordinatorServer)
    server._coordinator = AsyncMock()
    server.app = object()

    config_factory = Mock(return_value=object())
    uvicorn_server = SimpleNamespace(serve=AsyncMock(), started=True)
    monkeypatch.setattr(coordinator_server.uvicorn, "Config", config_factory)
    monkeypatch.setattr(coordinator_server.uvicorn, "Server", Mock(return_value=uvicorn_server))
    monkeypatch.setattr(coordinator_server.logger, "is_debug_enabled", lambda: debug_enabled)

    await server("localhost", 8332, uds=uds, **keep_alive_kwargs)

    assert config_factory.call_count == (2 if uds else 1)
    for call in config_factory.call_args_list:
        assert call.kwargs["timeout_keep_alive"] == expected_timeout
        assert call.kwargs["access_log"] is debug_enabled


@pytest.mark.asyncio
async def test_delegating_routers_share_the_client_session():
    """The routers send their requests over the client's signing session, closed after them."""
    config = _make_config([], ["127.0.0.1:8001"], "round_robin", "load_balancing")
    config.internal_request_auth_key = "key"
    client = CoordinatorClient("http://127.0.0.1:7999", config)
    assert isinstance(client.gen_router, CoordinatorDelegatingRouter)
    session = client.session
    assert session.signs_requests
    assert client.gen_router.session is session
    open_while_routers_close = []
    close_router = client.gen_router.close

    async def record_and_close_router():
        open_while_routers_close.append(not session.closed)
        await close_router()

    client.gen_router.close = record_and_close_router
    await client.stop()
    # The routers send their pending /finish calls over the session before it closes.
    assert open_while_routers_close == [True]
    assert session.closed


@pytest.mark.parametrize(
    ("coordinator_key", "fleet_key", "error"),
    [
        ("key", "other", "refused a request of this fleet worker"),
        (None, "key", "does not check internal_request_auth_key"),
    ],
    ids=["other-key", "coordinator-without-key"],
)
def test_fleet_worker_stops_at_once_when_the_coordinator_key_differs(
    coordinator_key, fleet_key, error
):
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _make_config([ctx0.url], [gen0.url], "round_robin", "load_balancing")
        config.internal_request_auth_key = coordinator_key
        with _CoordinatorThread(config) as coord:
            fleet_config = dataclasses.replace(config, internal_request_auth_key=fleet_key)

            async def start_fleet_worker():
                client = CoordinatorClient(coord.url, fleet_config, startup_timeout_s=60)
                try:
                    # Without the check, the probe would retry until its 60 s timeout.
                    await asyncio.wait_for(client.start(), 10)
                finally:
                    await client.stop()

            with pytest.raises(CoordinatorAuthError, match=error):
                asyncio.run(start_fleet_worker())


def test_fleet_worker_signs_a_refused_probe_anew(monkeypatch):
    """A probe refused as a repeat, as a copy that aiohttp resent is, is signed again."""
    sign = CoordinatorRequestSigner.headers
    signed = []

    def resend_the_first_request_once(signer, method, url, body):
        signed.append(sign(signer, method, url, body))
        # The first probe goes out with the headers of the request sent before it.
        return signed[0] if len(signed) == 2 else signed[-1]

    monkeypatch.setattr(CoordinatorRequestSigner, "headers", resend_the_first_request_once)
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _make_config([ctx0.url], [gen0.url], "round_robin", "load_balancing")
        config.internal_request_auth_key = "key"
        with _CoordinatorThread(config) as coord:

            async def start_fleet_worker():
                client = CoordinatorClient(coord.url, config, startup_timeout_s=60)
                try:
                    async with client.session.get(f"{coord.url}/cluster_info") as reply:
                        assert reply.status == 200
                    await asyncio.wait_for(client.start(), 10)
                finally:
                    await client.stop()

            asyncio.run(start_fleet_worker())
    # The request, the refused probe, and the probe signed anew.
    assert len(signed) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("uds", [None, "/tmp/coord.sock"])
async def test_coordinator_tcp_listener_uses_the_prebound_socket(monkeypatch, uds):
    """The TCP listener must serve a socket the caller already bound.

    Letting uvicorn bind the host string makes it resolve the name, and a
    hostname whose AAAA record is link-local resolves to fe80:: with scope id 0
    -- an address the kernel always refuses, since only an interface name
    carries the scope. The standalone server and the fleet workers already
    hand uvicorn a bound socket; the coordinator has to do the same.
    """
    from tensorrt_llm.serve import coordinator_server

    server = object.__new__(CoordinatorServer)
    server._coordinator = AsyncMock()
    server.app = object()

    tcp_server = SimpleNamespace(serve=AsyncMock(), started=True)
    uds_server = SimpleNamespace(serve=AsyncMock(), started=True)
    # uvicorn.Server is constructed UDS first, then TCP.
    servers = [uds_server, tcp_server] if uds else [tcp_server]
    monkeypatch.setattr(coordinator_server.uvicorn, "Config", Mock(return_value=object()))
    monkeypatch.setattr(coordinator_server.uvicorn, "Server", Mock(side_effect=servers))

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with sock:
        await server("fe80::ac31:4bff:fee6:2d43", 8332, uds=uds, sockets=[sock])

        tcp_server.serve.assert_awaited_once_with(sockets=[sock])
        if uds:
            # The UDS listener binds the path itself and takes no socket.
            uds_server.serve.assert_awaited_once_with(sockets=None)


@pytest.mark.asyncio
async def test_coordinator_whose_startup_fails_raises():
    """A coordinator that starts its service in its lifespan raises when that fails."""
    coordinator = AsyncMock(cluster_storage=None)
    coordinator.start.side_effect = RuntimeError("workers not ready")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with sock:
        sock.bind(("127.0.0.1", 0))
        serving = CoordinatorServer(coordinator)("127.0.0.1", 0, sockets=[sock])
        with pytest.raises(RuntimeError, match="Coordinator failed to start"):
            await asyncio.wait_for(serving, 10)
    coordinator.start.assert_awaited_once()


def _context_cancellation_config(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool = True,
    ctx_urls: list[str] | None = None,
    router: str = "round_robin",
) -> DisaggServerConfig:
    """Select the existing protected-mode gates for coordinator tests."""
    monkeypatch.setenv("TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT", str(int(enabled)))
    monkeypatch.setenv("TRTLLM_DISAGG_NO_RETRY", "1")
    config = _make_config(ctx_urls or [], ["gen:8001"], router, "round_robin")
    config.schedule_style = "context_first"
    config.internal_request_auth_key = "secret"
    return config


@pytest.mark.asyncio
async def test_gen_only_benchmark_starts_without_context_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Poll the configured GEN without requiring a CTX grant in the GEN-only benchmark."""
    monkeypatch.setenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", "1")
    owner = DisaggCoordinatorService(
        _context_cancellation_config(monkeypatch), Mock(), server_start_timeout_secs=1
    )
    ctx = Mock(check_ready=AsyncMock())
    gen = Mock(check_ready=AsyncMock(return_value=(["gen:8001"], [])))
    owner.set_clients(ctx, gen)
    owner.ctx_router._fetch_server_info = AsyncMock()
    owner.gen_router._fetch_server_info = AsyncMock(return_value={})
    try:
        await owner.start()
        assert await owner.is_ready()
        assert not (await owner.cluster_info())["context_cancellation_enabled"]
        ctx.check_ready.assert_not_awaited()
        owner.ctx_router._fetch_server_info.assert_not_awaited()
        gen.check_ready.assert_awaited_once()
    finally:
        await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", [None, False, 1, "true"])
async def test_protected_static_start_rejects_incompatible_context(
    monkeypatch: pytest.MonkeyPatch, capability: object
) -> None:
    """A reachable incompatible worker prevents protected static startup."""
    config = _context_cancellation_config(monkeypatch, ctx_urls=["ctx-good:8000", "ctx-bad:8000"])
    owner = DisaggCoordinatorService(config, Mock())
    info = {} if capability is None else {"supports_logical_context_cancellation": capability}
    owner.ctx_router._fetch_server_info = AsyncMock(
        side_effect=[{"supports_logical_context_cancellation": True}, info]
    )
    owner._wait_for_all_servers_ready = AsyncMock()
    with pytest.raises(RuntimeError, match="CTX server ctx-bad:8000"):
        await owner.start()
    assert owner.ctx_router.prepared_servers == {"ctx-good:8000"}
    owner._wait_for_all_servers_ready.assert_not_awaited()
    await owner.stop()


@pytest.mark.asyncio
async def test_protected_start_retries_transport_then_accepts_capable_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the worker startup budget without requiring GEN capability."""
    config = _context_cancellation_config(monkeypatch, ctx_urls=["ctx:8000"])
    owner = DisaggCoordinatorService(
        config, Mock(), health_check_interval_secs=0, server_start_timeout_secs=1
    )
    owner.ctx_router._fetch_server_info = AsyncMock(
        side_effect=[
            RuntimeError("worker is still starting"),
            {"supports_logical_context_cancellation": True},
        ]
    )
    # GEN need not implement the context-side cancellation contract.
    owner.gen_router._fetch_server_info = AsyncMock(return_value={})
    owner._wait_for_all_servers_ready = AsyncMock()
    await owner.start()
    assert owner.ctx_router._fetch_server_info.await_count == 2
    assert owner.ctx_router.prepared_servers == {"ctx:8000"}
    assert (await owner.cluster_info())["context_cancellation_enabled"] is True
    owner._wait_for_all_servers_ready.assert_awaited_once()
    await owner.stop()


def _context_probe_server(responses: list[tuple[int, object]], key: str) -> TestServer:
    """Serve the specified metadata responses to authenticated HTTP probes."""

    async def server_info(request: web.Request) -> web.Response:
        challenge = validate_context_probe(key, request.headers)
        status, body = responses.pop(0)
        headers = (
            build_context_cancellation_headers(
                key,
                "probe-result",
                {
                    "challenge": challenge,
                    "supported": body.get("supports_logical_context_cancellation"),
                },
            )
            if status == 200 and isinstance(body, dict)
            else None
        )
        return web.json_response(body, status=status, headers=headers)

    app = web.Application()
    app.router.add_get("/server_info", server_info)
    return TestServer(app)


@pytest.mark.asyncio
async def test_protected_start_retries_non_success_server_info_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient HTTP response is not a definitive capability rejection."""
    responses: list[tuple[int, object]] = [
        (503, {"error": "starting"}),
        (200, {"supports_logical_context_cancellation": True}),
    ]
    async with _context_probe_server(responses, "secret") as ctx:
        address = f"{ctx.host}:{ctx.port}"
        config = _context_cancellation_config(monkeypatch, ctx_urls=[address])
        owner = DisaggCoordinatorService(
            config, Mock(), health_check_interval_secs=0, server_start_timeout_secs=5
        )
        owner.gen_router._fetch_server_info = AsyncMock(return_value={})
        owner._wait_for_all_servers_ready = AsyncMock()
        try:
            await owner.start()
            assert not responses
            assert owner.ctx_router.prepared_servers == {address}
        finally:
            await owner.ctx_router.close()
            await owner.stop()


@pytest.mark.asyncio
async def test_protected_start_uses_metadata_before_stale_static_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authoritative discovery can replace an unreachable static CTX address."""
    config = _context_cancellation_config(monkeypatch, ctx_urls=["stale:8000"])
    owner = DisaggCoordinatorService(config, Mock(), server_start_timeout_secs=1)
    metadata = {"trtllm/live": {"url": "live:8000", "server_role": "context"}}
    owner._metadata_server = metadata
    owner._metadata_config = SimpleNamespace(refresh_interval=1)
    owner.ctx_router._metadata_server = metadata
    owner.ctx_router.check_servers_health = AsyncMock(return_value=["live:8000"])
    owner.ctx_router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    owner.gen_router._fetch_server_info = AsyncMock(return_value={})
    owner.ctx_router.start_server_monitoring = AsyncMock()
    owner.gen_router.start_server_monitoring = AsyncMock()
    owner._wait_for_all_servers_ready = AsyncMock()
    try:
        await owner.start()
        assert owner.ctx_router.servers == ["live:8000"]
        assert owner.ctx_router.prepared_servers == {"live:8000"}
        assert [call.args[0] for call in owner.ctx_router._fetch_server_info.await_args_list] == [
            "live:8000"
        ]
    finally:
        owner._metadata_server = None
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_metadata_can_recover_after_empty_discovery() -> None:
    """An empty registry removes old routes and remains pollable for recovery."""
    metadata = {"trtllm/v1": {"url": "ctx:8000", "server_role": "context"}}
    router = RoundRobinRouter(
        ServerRole.CONTEXT, metadata_server=metadata, require_context_cancellation=True
    )
    router.check_servers_health = AsyncMock(side_effect=[["ctx:8000"], [], ["ctx:8000"]])
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    try:
        await router.refresh_protected_context_servers()
        assert router.server_registration_id("ctx:8000") == "trtllm/v1"
        metadata.clear()
        await router.refresh_protected_context_servers()
        assert not router.servers and not router.prepared_servers
        metadata["trtllm/v2"] = {"url": "ctx:8000", "server_role": "context"}
        await router.refresh_protected_context_servers()
        assert router.servers == ["ctx:8000"]
        assert router.server_registration_id("ctx:8000") == "trtllm/v2"
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_protected_metadata_rechecks_repaired_registration() -> None:
    """An unreadable registration loses only its own grant until it passes a fresh probe."""
    records = {
        f"trtllm/{name}": json.dumps({"server_role": "context", "url": name}).encode()
        for name in ("healthy", "repaired")
    }
    store = Mock()
    store.keys.side_effect = records.keys
    store.get.side_effect = lambda key: (records[key], None)
    router = RoundRobinRouter(
        ServerRole.CONTEXT, metadata_server=JsonDictionary(store), require_context_cancellation=True
    )
    router._check_server_health = AsyncMock(return_value=True)
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    try:
        await router.refresh_protected_context_servers()
        first = router.context_admissions()
        assert set(first) == {"healthy", "repaired"}
        original = records["trtllm/repaired"]
        records["trtllm/repaired"] = b"{"
        await router.refresh_protected_context_servers()
        assert router.context_admissions() == {"healthy": first["healthy"]}
        router._fetch_server_info.reset_mock()
        records["trtllm/repaired"] = original
        await router.refresh_protected_context_servers()
        after = router.context_admissions()
        assert after["healthy"] == first["healthy"]
        assert after["repaired"] != first["repaired"]
        router._fetch_server_info.assert_awaited_once()
    finally:
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_error",
    [
        ConnectionError("registry unavailable"),
        grpc.RpcError(),
        etcd3.Etcd3Exception(),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
    ],
    ids=["disconnected", "grpc", "etcd", "unreadable-enumeration"],
)
async def test_protected_monitor_revalidates_after_registry_outage(
    snapshot_error: Exception,
) -> None:
    """Revoking placement during an outage must not lose the prior request's finish."""
    server = "ctx:8000"
    record = {"url": server, "server_role": "context"}
    registry = Mock()
    registry.keys.return_value = ["trtllm/v1"]
    registry.get.return_value = record
    router = LoadBalancingRouter(
        ServerRole.CONTEXT, metadata_server=registry, require_context_cancellation=True
    )
    router.check_servers_health = AsyncMock(return_value=[server])
    verified = {"supports_logical_context_cancellation": True}
    router._fetch_server_info = AsyncMock(return_value=verified)
    reprobe, release = asyncio.Event(), asyncio.Event()

    async def verify_again(*args: object) -> dict[str, bool]:
        reprobe.set()
        await release.wait()
        return verified

    async def wait_for_readmission() -> None:
        while not router.has_prepared_server:
            await asyncio.sleep(0.01)

    try:
        await router.refresh_protected_context_servers()
        old_grant = router.context_admissions()[server]
        await router.get_next_server_by_key({}, req_id=41)
        owner = router._server_state[server]
        assert owner._num_active_requests == 1
        router._fetch_server_info.side_effect = verify_again
        # Even an unchanged registration must obtain a fresh grant after an outage.
        registry.keys.side_effect = chain([snapshot_error], repeat(["trtllm/v1"]))
        await router.start_server_monitoring(poll_interval=0.01)
        await asyncio.wait_for(reprobe.wait(), 5)
        assert not router.has_prepared_server and not router.context_admissions()
        with pytest.raises(ValueError, match="No .*servers available"):
            await router.get_next_server_by_key({}, req_id=42)
        await router.finish_request_by_id(41, success=False)
        assert owner._num_active_requests == 0
        release.set()
        await asyncio.wait_for(wait_for_readmission(), 5)
        assert router.server_registration_id(server) == "trtllm/v1"
        assert router.context_admissions()[server] != old_grant
        assert (await router.get_next_server_by_key({}, req_id=42))[0] == server
        await router.finish_request_by_id(42)
    finally:
        release.set()
        await router.stop_server_monitoring()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,protected",
    [(ServerRole.CONTEXT, True), (ServerRole.CONTEXT, False), (ServerRole.GENERATION, False)],
)
async def test_unhealthy_worker_registry_delete_error(role: ServerRole, protected: bool) -> None:
    registry = Mock()
    registry.remove.side_effect = OSError("registry unavailable")
    router = RoundRobinRouter(
        role, metadata_server=registry, require_context_cancellation=protected
    )
    router._check_server_health = AsyncMock(return_value=False)
    try:
        if protected:
            assert await router.check_servers_health({"trtllm/old": "old"}) == []
        else:
            with pytest.raises(OSError, match="registry unavailable"):
                await router.check_servers_health({"trtllm/old": "old"})
        registry.remove.assert_called_once_with("trtllm/old")
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_protected_probe_io_failure_isolates_the_worker() -> None:
    metadata = {"trtllm/good": {"url": "good", "server_role": "context"}}
    failing = True

    async def prepare(server: str) -> None:
        if server == "joining" and failing:
            raise OSError("worker unavailable")

    router = RoundRobinRouter(
        ServerRole.CONTEXT,
        metadata_server=metadata,
        require_context_cancellation=True,
        server_preparation_func=prepare,
    )
    router._check_server_health = AsyncMock(return_value=True)
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    try:
        await router.refresh_protected_context_servers()
        grant = router.context_admissions()["good"]
        metadata["trtllm/joining"] = {"url": "joining", "server_role": "context"}
        await router.refresh_protected_context_servers()
        assert router.context_admissions() == {"good": grant}
        failing = False
        await router.refresh_protected_context_servers()
        assert router.prepared_servers == {"good", "joining"}
        assert router.context_admissions()["good"] == grant
    finally:
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [[], None], ids=["array", "null"])
async def test_protected_metadata_skips_malformed_server_info(malformed: object) -> None:
    """A bad response excludes only its worker; a later valid probe can admit it."""
    valid: tuple[int, object] = (200, {"supports_logical_context_cancellation": True})
    recovering = [(200, malformed), valid]
    healthy = [valid]
    async with (
        _context_probe_server(recovering, "secret") as a,
        _context_probe_server(healthy, "secret") as b,
    ):
        servers = [f"{ctx.host}:{ctx.port}" for ctx in (a, b)]
        metadata = {f"trtllm/{s}": {"url": s, "server_role": "context"} for s in servers}
        router = RoundRobinRouter(
            ServerRole.CONTEXT,
            metadata_server=metadata,
            require_context_cancellation=True,
            context_auth_key="secret",
        )
        router.check_servers_health = AsyncMock(return_value=servers)
        try:
            await router.refresh_protected_context_servers()
            assert router.prepared_servers == {servers[1]}
            assert router.servers == [servers[1]]
            await router.refresh_protected_context_servers()
            assert router.prepared_servers == set(servers)
            assert set(router.servers) == set(servers)
            assert not recovering and not healthy
        finally:
            await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_peer", [False, True], ids=["peer-joins", "peer-leaves"])
async def test_protected_kv_admission_survives_peer_update(remove_peer: bool) -> None:
    """Publishing or removing a peer must not discard a worker's pending hash state."""
    router = KvCacheAwareRouter(
        ServerRole.CONTEXT, tokens_per_block=4, require_context_cancellation=True
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def info(server: str, timeout: float) -> dict[str, bool | str]:
        if server == "pending":
            entered.set()
            await release.wait()
        return {
            "supports_logical_context_cancellation": True,
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2,
        }

    router._fetch_server_info = AsyncMock(side_effect=info)
    if remove_peer:
        assert await router.add_server("peer")
    pending = asyncio.create_task(router.add_server("pending"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert "pending" not in router.servers
        if remove_peer:
            await asyncio.wait_for(router.remove_server("peer"), timeout=5)
        else:
            assert await asyncio.wait_for(router.add_server("peer"), timeout=5)
        assert "pending" not in router.servers
        release.set()
        assert await asyncio.wait_for(pending, timeout=5)
        expected = {"pending"} if remove_peer else {"pending", "peer"}
        assert set(router.servers) == router.prepared_servers == expected
        assert router.routing_key_config() == {
            "tokens_per_block": 4,
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V2,
        }
    finally:
        release.set()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_protected_replacement_keeps_original_load_owner(delegated: bool) -> None:
    """Completion of old work cannot decrement the replacement worker's load."""
    router = LoadBalancingRouter(ServerRole.CONTEXT, require_context_cancellation=True)
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    first = CompletionRequest(model="m", prompt="first")
    second = CompletionRequest(model="m", prompt="second")
    try:
        assert await router.add_server("ctx:8000", registration_id="v1")
        old = router._server_state["ctx:8000"]
        if delegated:
            await router.get_next_server_by_key({}, req_id=1)
        else:
            await router.get_next_server(first)
        assert old._num_active_requests == 1
        assert await router.add_server("ctx:8000", registration_id="v2")
        new = router._server_state["ctx:8000"]
        assert new is not old
        if delegated:
            await router.get_next_server_by_key({}, req_id=2)
            await router.finish_request_by_id(1)
        else:
            await router.get_next_server(second)
            await router.finish_request(first)
        assert old._num_active_requests == 0
        assert new._num_active_requests == 1
        if delegated:
            await router.finish_request_by_id(2)
        else:
            await router.finish_request(second)
        assert new._num_active_requests == 0
        assert not router._request_load_state
    finally:
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_protected_kv_replacement_keeps_load_and_blocks_on_original_owner(
    monkeypatch: pytest.MonkeyPatch, delegated: bool
) -> None:
    """Old completions neither charge nor populate the replacement's cache."""
    router = KvCacheAwareRouter(
        ServerRole.CONTEXT, tokens_per_block=4, require_context_cancellation=True
    )
    router._fetch_server_info = AsyncMock(
        return_value={
            "supports_logical_context_cancellation": True,
            "tokens_per_block": 4,
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V1,
        }
    )
    # Exercise the real routing/cache bookkeeping without a remote event poll.
    monkeypatch.setattr(router, "_poll_server_on_finish", Mock())
    first = CompletionRequest(model="m", prompt=[10] * 9)
    second = CompletionRequest(model="m", prompt=[20] * 9)

    async def route(request: CompletionRequest, request_id: int) -> None:
        if delegated:
            await router.get_next_server_by_key(router.routing_key(request), req_id=request_id)
        else:
            await router.get_next_server(request)

    async def finish(request: CompletionRequest, request_id: int) -> None:
        if delegated:
            await router.finish_request_by_id(request_id)
        else:
            await router.finish_request(request)

    try:
        assert await router.add_server("ctx:8000", registration_id="v1")
        old = router._server_state["ctx:8000"]
        await route(first, 1)
        first_key = 1 if delegated else id(first)
        old_blocks, algo = router._pending_routed_blocks[first_key]
        assert old_blocks and old.num_active_requests() == 1
        assert await router.add_server("ctx:8000", registration_id="v2")
        new = router._server_state["ctx:8000"]
        assert new is not old
        await route(second, 2)
        second_key = 2 if delegated else id(second)
        new_blocks, new_algo = router._pending_routed_blocks[second_key]
        assert new_blocks and new_algo == algo
        assert set(old_blocks).isdisjoint(new_blocks)
        await finish(first, 1)
        assert old.num_active_requests() == 0 and new.num_active_requests() == 1
        assert not new._block_table(algo)
        await finish(second, 2)
        assert new.num_active_requests() == 0
        assert new._block_table(algo) == set(new_blocks)
        assert not router._request_load_state
        assert not router._req_routing_table
        assert not router._pending_routed_blocks
    finally:
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_kv_route_stash_failure_restores_load_and_identity_maps(
    monkeypatch: pytest.MonkeyPatch, delegated: bool
) -> None:
    """Failure before publishing routed blocks cannot leave a charged request."""
    router = KvCacheAwareRouter(ServerRole.CONTEXT, servers=["ctx:8000"], tokens_per_block=4)
    request = CompletionRequest(model="m", prompt=[10] * 9)
    monkeypatch.setattr(router, "_stash_routed_blocks", Mock(side_effect=RuntimeError("stash")))
    try:
        with pytest.raises(RuntimeError, match="stash"):
            if delegated:
                await router.get_next_server_by_key(router.routing_key(request), req_id=1)
            else:
                await router.get_next_server(request)
        assert router._server_state["ctx:8000"].num_active_requests() == 0
        assert not router._request_load_state
        assert not router._req_routing_table
        assert not router._pending_routed_blocks
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_disabled_context_cancellation_accepts_legacy_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled policy preserves workers with no capability metadata."""
    config = _context_cancellation_config(monkeypatch, enabled=False, ctx_urls=["ctx:8000"])
    owner = DisaggCoordinatorService(config, Mock())
    owner.ctx_router._fetch_server_info = AsyncMock(return_value={})
    owner.gen_router._fetch_server_info = AsyncMock(return_value={})
    owner._wait_for_all_servers_ready = AsyncMock()
    await owner.start()
    assert owner.ctx_router.prepared_servers == {"ctx:8000"}
    assert (await owner.cluster_info())["context_cancellation_enabled"] is False
    await owner.stop()


@pytest.mark.asyncio
async def test_protected_dynamic_registration_is_validated_before_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject bad joins and address replacements without disturbing healthy peers."""
    config = _context_cancellation_config(monkeypatch)
    owner = DisaggCoordinatorService(config, Mock())
    capable = {"ctx-good:8000": True, "ctx-bad:8000": False}

    async def info(server: str, timeout: float | None) -> dict[str, bool]:
        """Observe the externally queried worker before routing admission."""
        assert server not in owner.ctx_router.servers
        return {"supports_logical_context_cancellation": capable[server]}

    owner.ctx_router._fetch_server_info = AsyncMock(side_effect=info)
    good = WorkerInfo("good-v1", "ctx-good", 8000, ServerRole.CONTEXT)
    bad = WorkerInfo("bad-v1", "ctx-bad", 8000, ServerRole.CONTEXT)
    await owner._on_worker_event(good, WatchEventType.SET)
    await owner._on_worker_event(bad, WatchEventType.SET)
    assert owner.ctx_router.servers == ["ctx-good:8000"]
    request = CompletionRequest(model="m", prompt="hello")
    assert (await owner.ctx_router.get_next_server(request))[0] == "ctx-good:8000"
    # A heartbeat for the accepted registration does not redo preparation.
    await owner._on_worker_event(good, WatchEventType.SET)
    assert owner.ctx_router._fetch_server_info.await_count == 2
    # An observed process replacement at the same address must be checked again.
    capable["ctx-good:8000"] = False
    replacement = WorkerInfo("good-v2", "ctx-good", 8000, ServerRole.CONTEXT)
    await owner._on_worker_event(replacement, WatchEventType.SET)
    assert owner.ctx_router.servers == []
    assert owner.ctx_router.server_registration_id("ctx-good:8000") is None
    # Re-delivery after failed preparation cannot reuse the rejected registration.
    capable["ctx-good:8000"] = True
    await owner._on_worker_event(replacement, WatchEventType.SET)
    await owner._on_worker_event(good, WatchEventType.DELETE)
    assert owner.ctx_router.servers == ["ctx-good:8000"]
    await owner._on_worker_event(replacement, WatchEventType.DELETE)
    assert not owner.ctx_router.servers
    await owner.stop()


@pytest.mark.asyncio
async def test_protected_etcd_watch_revokes_context_until_revalidated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An observed watch loss supersedes in-flight probes, not accepted request owners."""
    config = _context_cancellation_config(
        monkeypatch, ctx_urls=["static:8000"], router="load_balancing"
    )
    config.disagg_cluster_config = DisaggClusterConfig(
        cluster_uri="etcd://storage", cluster_name="test", minimal_instances=MinimalInstances()
    )
    prefix = "/trtllm-disagg/test/workers"
    watch = Etcd3WatchEventQueue(prefix, Mock(), Mock(), asyncio.get_running_loop())
    storage = Mock(
        watch=AsyncMock(return_value=watch),
        start=AsyncMock(),
        stop=AsyncMock(),
        unwatch=AsyncMock(),
        get_prefix=AsyncMock(),
    )
    monkeypatch.setattr(coordinator_module, "create_cluster_storage", Mock(return_value=storage))
    owner = DisaggCoordinatorService(config, Mock())
    router = owner.ctx_router
    stale_started, stale_reply, fresh_reply = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def probe(server: str, _timeout: float) -> dict:
        calls.append(server)
        if server == "pending:8000" and calls.count(server) == 1:
            stale_started.set()
            try:
                await stale_reply.wait()
            except asyncio.CancelledError:
                # Deliver the old successful result even though the watch revoked it.
                await stale_reply.wait()
        elif calls.count(server) > 1:
            await fresh_reply.wait()
        return {"supports_logical_context_cancellation": True}

    router._fetch_server_info = probe
    owner.gen_router._fetch_server_info = AsyncMock(return_value={})
    records = {
        f"{prefix}/{host}": json.dumps(dict(worker_id=host, host=host, port=port, role=role))
        for host, port, role in [
            ("ctx", 8000, ServerRole.CONTEXT),
            ("pending", 8000, ServerRole.CONTEXT),
            ("gen", 8001, ServerRole.GENERATION),
        ]
    }
    request = CompletionRequest(model="m", prompt="first")
    try:
        await owner.start()
        storage.get_prefix.assert_not_awaited()
        assert not router.servers and not calls
        watch.resync(records)
        watch.set_available(True)
        first = owner._context_admission_tasks["ctx:8000"]
        stale = owner._context_admission_tasks["pending:8000"]
        await asyncio.wait_for(first, 2)
        await asyncio.wait_for(stale_started.wait(), 2)
        assert await owner.is_ready()
        assert (await router.get_next_server(request))[0] == "ctx:8000"
        _, info, _ = await owner.select("context", {}, 10, None)
        original = router._server_state["ctx:8000"]
        assert original._num_active_requests == 2

        watch.set_available(False)
        outage = await owner.cluster_info()
        assert not outage["is_ready"] and outage["context_admissions"] == {}
        assert outage["server_lists"] == {"context": [], "generation": ["gen:8001"]}
        with pytest.raises(ValueError, match="No .*servers available"):
            await router.get_next_server(request)
        with pytest.raises(ServerPreparationPending):
            await owner.select("context", {}, 11, None)

        watch.resync(records)
        watch.set_available(True)
        fresh = list(owner._context_admission_tasks.values())
        stale_reply.set()
        await asyncio.wait_for(stale, 2)
        assert not router.servers and not await owner.is_ready()
        fresh_reply.set()
        await asyncio.wait_for(asyncio.gather(*fresh), 2)
        recovered = await owner.cluster_info()
        assert recovered["is_ready"] and set(recovered["context_admissions"]) == {
            "ctx:8000",
            "pending:8000",
        }
        assert recovered["context_admissions"]["ctx:8000"] != info["context_admission"]
        assert calls.count("ctx:8000") == calls.count("pending:8000") == 2
        assert original is not router._server_state["ctx:8000"]
        # Moving the old value under a different key cannot preserve the worker incarnation.
        watch._queue_stream_events(
            watch.stream,
            [
                WatchEvent(StorageItem(key=f"{prefix}/ctx"), WatchEventType.DELETE),
                WatchEvent(
                    StorageItem(key=f"{prefix}/wrong", value=records[f"{prefix}/ctx"]),
                    WatchEventType.SET,
                ),
            ],
        )
        assert router.context_admissions() == {
            "pending:8000": recovered["context_admissions"]["pending:8000"]
        }
        await router.finish_request(request)
        await owner.finish("context", 10, context_admission=info["context_admission"])
        assert original._num_active_requests == 0
    finally:
        stale_reply.set()
        fresh_reply.set()
        await owner.stop()
    stopped = await owner.cluster_info()
    assert not stopped["is_ready"] and stopped["context_admissions"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_replay", [True, False])
async def test_protected_cluster_watch_survives_incompatible_kv_registration(
    monkeypatch: pytest.MonkeyPatch, initial_replay: bool
) -> None:
    """Reject one KV layout without dropping healthy replay or live registrations."""
    config = _context_cancellation_config(monkeypatch, router="kv_cache_aware")
    config.ctx_router_config.args["tokens_per_block"] = 32
    owner = DisaggCoordinatorService(config, Mock())
    cluster_config = DisaggClusterConfig(
        cluster_uri="http://storage", cluster_name="test", minimal_instances=MinimalInstances()
    )
    events = WatchEventQueue(["/trtllm-disagg/test/workers"])
    storage = Mock()
    storage.watch = AsyncMock(return_value=events)
    storage.unwatch = AsyncMock()
    storage.stop = AsyncMock()
    manager = DisaggClusterManager(cluster_config, storage)
    observed = {name: asyncio.Event() for name in ("good", "later")}

    def registration(name: str) -> WatchEvent:
        """Build a real worker-registration event for the watch queue."""
        return WatchEvent(
            StorageItem(
                key=f"{manager.worker_key_prefix}/{name}",
                value=json.dumps(
                    {
                        "worker_id": name,
                        "host": name,
                        "port": 8000,
                        "role": ServerRole.CONTEXT.value,
                    }
                ),
            ),
            WatchEventType.SET,
        )

    first_events = [registration("bad"), registration("good")]
    storage.get_prefix = AsyncMock(
        return_value={event.storage_item.key: event.storage_item.value for event in first_events}
    )

    async def info(server: str, _timeout: float | None) -> dict:
        """Reject the first layout while exposing compatible later registrations."""
        return {
            "supports_logical_context_cancellation": True,
            "tokens_per_block": 48 if server == "bad:8000" else 32,
            "kv_cache_hash_algo": KV_CACHE_HASH_ALGO_V1,
        }

    async def on_event(worker: WorkerInfo, event_type: WatchEventType) -> None:
        """Observe completion of the real coordinator admission path."""
        await owner._on_worker_event(worker, event_type)
        if worker.worker_id in observed:
            observed[worker.worker_id].set()

    owner.ctx_router._fetch_server_info = AsyncMock(side_effect=info)
    watch_task = None
    try:
        await manager.watch_workers(get_existing_first=initial_replay, on_event=on_event)
        watch_task = manager._watch_task
        if not initial_replay:
            await events.add_events(first_events)
        await asyncio.wait_for(observed["good"].wait(), timeout=1)
        # No new event for the rejected registration is needed to watch later joins.
        await events.add_events([registration("later")])
        await asyncio.wait_for(observed["later"].wait(), timeout=1)
        assert set(owner.ctx_router.servers) == {"good:8000", "later:8000"}
        assert owner.ctx_router.prepared_servers == {"good:8000", "later:8000"}
        assert owner.ctx_router.server_registration_id("bad:8000") is None
        assert "bad:8000" not in owner.ctx_router._server_state
        assert not owner._context_admission_tasks
        assert watch_task is not None and not watch_task.done()
    finally:
        await manager.stop()
        if watch_task is not None:
            await asyncio.wait_for(asyncio.gather(watch_task, return_exceptions=True), timeout=1)
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_cluster_replacement_retries_without_another_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovered registration becomes routable without another watch event."""
    owner = DisaggCoordinatorService(
        _context_cancellation_config(monkeypatch, router="load_balancing"),
        Mock(),
        health_check_interval_secs=0,
    )
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def info(_server: str, _timeout: float) -> dict[str, bool]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("replacement is starting")
        if calls == 3:
            entered.set()
            await release.wait()
        return {"supports_logical_context_cancellation": True}

    owner.ctx_router._fetch_server_info = AsyncMock(side_effect=info)
    first = WorkerInfo("v1", "ctx", 8000, ServerRole.CONTEXT)
    replacement = WorkerInfo("v2", "ctx", 8000, ServerRole.CONTEXT)
    try:
        await owner._on_worker_event(first, WatchEventType.SET)
        await owner._on_worker_event(replacement, WatchEventType.SET)
        await asyncio.wait_for(entered.wait(), timeout=1)
        retry = owner._context_admission_tasks["ctx:8000"]
        assert not owner.ctx_router.servers
        assert owner.ctx_router.server_registration_id("ctx:8000") is None
        # An obsolete DELETE must not cancel the not-yet-admitted replacement.
        await owner._on_worker_event(first, WatchEventType.DELETE)
        assert owner._context_admission_tasks["ctx:8000"] is retry
        assert not retry.done()
        release.set()
        await asyncio.wait_for(asyncio.shield(retry), timeout=1)
        assert owner.ctx_router.servers == ["ctx:8000"]
        assert owner.ctx_router.prepared_servers == {"ctx:8000"}
        assert owner.ctx_router.server_registration_id("ctx:8000") == "v2"
        assert calls == 3
        assert not owner._context_admission_tasks
    finally:
        release.set()
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_cluster_capability_rejection_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful incompatible probe is final for this delivery of SET."""
    owner = DisaggCoordinatorService(
        _context_cancellation_config(monkeypatch), Mock(), health_check_interval_secs=0
    )
    owner.ctx_router._fetch_server_info = AsyncMock(
        side_effect=[{"supports_logical_context_cancellation": True}, {}]
    )
    try:
        await owner._on_worker_event(
            WorkerInfo("v1", "ctx", 8000, ServerRole.CONTEXT), WatchEventType.SET
        )
        await owner._on_worker_event(
            WorkerInfo("v2", "ctx", 8000, ServerRole.CONTEXT), WatchEventType.SET
        )
        assert not owner.ctx_router.servers
        assert not owner._context_admission_tasks
        assert owner.ctx_router._fetch_server_info.await_count == 2
    finally:
        await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["delete", "replace", "stop"])
async def test_protected_cluster_probe_is_drained_before_incarnation_changes(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """No pending probe can resurrect a deleted or superseded worker."""
    owner = DisaggCoordinatorService(
        _context_cancellation_config(monkeypatch, router="load_balancing"),
        Mock(),
        health_check_interval_secs=0,
    )
    entered, cancelled = asyncio.Event(), asyncio.Event()
    calls = 0

    async def info(_server: str, _timeout: float) -> dict[str, bool]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("replacement is starting")
        if calls == 3:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return {"supports_logical_context_cancellation": True}

    owner.ctx_router._fetch_server_info = AsyncMock(side_effect=info)
    second = WorkerInfo("v2", "ctx", 8000, ServerRole.CONTEXT)
    third = WorkerInfo("v3", "ctx", 8000, ServerRole.CONTEXT)
    try:
        await owner._on_worker_event(
            WorkerInfo("v1", "ctx", 8000, ServerRole.CONTEXT), WatchEventType.SET
        )
        await owner._on_worker_event(second, WatchEventType.SET)
        await asyncio.wait_for(entered.wait(), timeout=1)
        retry = owner._context_admission_tasks["ctx:8000"]
        if action == "delete":
            await owner._on_worker_event(second, WatchEventType.DELETE)
        elif action == "replace":
            await owner._on_worker_event(third, WatchEventType.SET)
        else:
            await owner.stop()
            await owner._on_worker_event(third, WatchEventType.SET)
        assert cancelled.is_set() and retry.cancelled()
        assert not owner._context_admission_tasks
        if action == "replace":
            assert calls == 4
            assert owner.ctx_router.server_registration_id("ctx:8000") == "v3"
        else:
            assert calls == 3
            assert not owner._context_worker_registrations
            assert not owner.ctx_router.servers
            assert not owner.ctx_router._server_state
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_metadata_join_is_not_visible_before_capability_validation() -> None:
    """Metadata publication cannot race ahead of the real preparation path."""
    metadata = {
        "trtllm/good": {"url": "good:8000", "server_role": "context"},
        "trtllm/bad": {"url": "bad:8000", "server_role": "context"},
    }
    router = RoundRobinRouter(
        ServerRole.CONTEXT, metadata_server=metadata, require_context_cancellation=True
    )
    router.check_servers_health = AsyncMock(return_value=["bad:8000", "good:8000"])
    probing_bad = asyncio.Event()
    finish_bad = asyncio.Event()
    refreshed = asyncio.Event()
    good_admitted = asyncio.Event()
    real_refresh = router.refresh_protected_context_servers
    publish = router._on_servers_updated

    def on_update(old: list[str], new: list[str]) -> None:
        publish(old, new)
        if "good:8000" in new:
            good_admitted.set()

    router._on_servers_updated = on_update

    async def refresh() -> None:
        """Signal only after the real metadata refresh finishes its routing decision."""
        await real_refresh()
        refreshed.set()

    router.refresh_protected_context_servers = refresh

    async def info(server: str, timeout: float | None) -> dict[str, bool]:
        """Observe the externally queried worker before routing admission."""
        assert server not in router.servers
        if server == "bad:8000":
            probing_bad.set()
            await finish_bad.wait()
            return {}
        return {"supports_logical_context_cancellation": True}

    router._fetch_server_info = AsyncMock(side_effect=info)
    monitor = asyncio.create_task(router._monitor_servers(60))
    try:
        await asyncio.wait_for(probing_bad.wait(), timeout=1)
        await asyncio.wait_for(good_admitted.wait(), timeout=1)
        request = CompletionRequest(model="m", prompt="hello")
        assert router.servers == ["good:8000"]
        assert (await router.get_next_server(request))[0] == "good:8000"
        finish_bad.set()
        await asyncio.wait_for(refreshed.wait(), timeout=1)
        assert not monitor.done()
        assert router.servers == ["good:8000"]
        assert router.prepared_servers == {"good:8000"}
    finally:
        finish_bad.set()
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,published", [(True, None), (True, False), (False, True)])
@pytest.mark.parametrize("router", ["round_robin", "load_balancing"])
async def test_fleet_cancellation_mode_mismatch_precedes_routing_sync(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, published: bool | None, router: str
) -> None:
    """Both fleet router types reject mode drift before publishing routing state."""
    config = _context_cancellation_config(monkeypatch, enabled=enabled, router=router)
    client = CoordinatorClient("http://coordinator", config)
    info = {"is_ready": True, "server_lists": {"context": ["ctx:8000"], "generation": []}}
    if published is not None:
        info["context_cancellation_enabled"] = published
    client._await_coordinator = AsyncMock(return_value=info)
    client._sync_router_server_lists = AsyncMock()
    with pytest.raises(RuntimeError, match="mode differs"):
        await client.start()
    client._sync_router_server_lists.assert_not_awaited()
    assert not client._is_ready
    # A changed mode in a later coordinator snapshot also closes readiness.
    client._is_ready = True
    client.cluster_info = AsyncMock(return_value=info)
    assert await client._refresh_coordinator_state() is False
    client._sync_router_server_lists.assert_not_awaited()
    await client.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "router,capable",
    [
        ("round_robin", True),
        ("round_robin", False),
        ("load_balancing", True),
        ("load_balancing", False),
    ],
)
async def test_fleet_matching_cancellation_mode_prepares_before_ready(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, router: str, capable: bool
) -> None:
    """Matching fleet policy permits only a fully applied coordinator snapshot."""
    config = _context_cancellation_config(monkeypatch, enabled=enabled, router=router)
    client = CoordinatorClient("http://coordinator", config)
    local = getattr(client.ctx_router, "_local", client.ctx_router)
    local._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True} if capable else {}
    )
    info = {"is_ready": True, "server_lists": {"context": ["ctx:8000"], "generation": []}}
    # Missing metadata remains compatible only for a disabled frontend.
    if enabled:
        info["context_cancellation_enabled"] = True
        info["context_admissions"] = {"ctx:8000": "first"}
    try:
        if enabled and not capable:
            with pytest.raises(RuntimeError, match="does not advertise supported"):
                await client._apply_cluster_info(info)
            assert not client._is_ready
            assert not client.ctx_router.servers
            assert not client.ctx_router.prepared_servers
            local._fetch_server_info.assert_awaited_once()
        else:
            await client._apply_cluster_info(info)
            assert client._is_ready
            assert client.ctx_router.servers == ["ctx:8000"]
            if enabled:
                await client._apply_cluster_info(info)
                local._fetch_server_info.assert_awaited_once()
                info["context_admissions"]["ctx:8000"] = "replacement"
                await client._apply_cluster_info(info)
                assert local._fetch_server_info.await_count == 2
                del info["context_admissions"]
                with pytest.raises(RuntimeError, match="did not publish CTX admissions"):
                    await client._apply_cluster_info(info)
                assert not client._is_ready
    finally:
        await client.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("join", ["removed", "same-url", "cold"])
@pytest.mark.parametrize("routing", ["round_robin", "load_balancing"])
async def test_protected_frontend_serves_verified_peer_during_failing_join(
    monkeypatch: pytest.MonkeyPatch, join: str, routing: str
) -> None:
    config = _context_cancellation_config(monkeypatch, router=routing)
    client = CoordinatorClient("http://coordinator", config)
    router = client.ctx_router
    local = getattr(router, "_local", router)
    service = OpenAIDisaggregatedService(config, client, Mock())
    verified = {"supports_logical_context_cancellation": True}
    local._fetch_server_info = AsyncMock(return_value=verified)
    old = "departed:8000"
    keep = "healthy:8000"
    new = old if join == "same-url" else "joining:8000"
    entered, release = asyncio.Event(), asyncio.Event()

    def snapshot(grants: dict[str, str], *, ready: bool = True) -> dict:
        return {
            "is_ready": ready,
            "context_cancellation_enabled": True,
            "server_lists": {"context": list(grants), "generation": []},
            "context_admissions": grants,
        }

    async def pending(server: str, _timeout: float) -> dict:
        if server == keep:
            return verified
        entered.set()
        await release.wait()
        raise RuntimeError("worker not ready")

    request = CompletionRequest(model="m", prompt="one")
    if join != "cold":
        await client._apply_cluster_info(snapshot({old: "v1", keep: "healthy"}))
    client._sync_render_fingerprints = Mock(wraps=client._sync_render_fingerprints)
    local._fetch_server_info.side_effect = pending
    client.cluster_info = AsyncMock(return_value=snapshot({new: "v2", keep: "healthy"}))
    refresh = client._get_refresh_task()
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert router.servers == [keep]
        client._sync_render_fingerprints.assert_called_once_with(client.cluster_info.return_value)
        assert router.server_registration_id(keep) == "healthy"
        await asyncio.wait_for(service._require_ready(), 1)
        if isinstance(router, CoordinatorDelegatingRouter):
            router._post_select = AsyncMock(
                return_value={"server": keep, "info": {"context_admission": "healthy"}}
            )
        assert (await router.get_next_server(request, req_id=41))[0] == keep
        if isinstance(router, CoordinatorDelegatingRouter):
            router._post_select.return_value = {"server": new, "info": {"context_admission": "v2"}}
            router._finish_async = AsyncMock()
            with pytest.raises(ServerPreparationPending):
                await router.get_next_server(request, req_id=42)
            router._finish_async.assert_awaited_once_with(42, False, context_admission="v2")
        release.set()
        assert await refresh
        assert router.servers == [keep]
        await service._require_ready()
        client.cluster_info.return_value = snapshot({keep: "healthy"}, ready=False)
        assert not await client._refresh_coordinator_state()
        assert not await client.is_ready()
        client.cluster_info.return_value = snapshot({}, ready=False)
        with pytest.raises(ServerPreparationPending) as failure:
            await service.openai_completion(request)
        with pytest.raises(HTTPException) as response:
            OpenAIDisaggServer._handle_exception(
                SimpleNamespace(_perf_metrics_collector=Mock()), failure.value
            )
        assert response.value.status_code == 503
    finally:
        release.set()
        await asyncio.gather(refresh, return_exceptions=True)
        await client.stop()


@pytest.mark.asyncio
async def test_interrupted_grant_refresh_gives_untried_worker_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _context_cancellation_config(monkeypatch, router="round_robin")
    client = CoordinatorClient("http://coordinator", config)
    router = client.ctx_router
    router._context_probe_limit = asyncio.Semaphore(1)
    started = asyncio.Queue()
    release = asyncio.Event()
    grants = {"slow:1": "first", "healthy:2": "second"}

    async def probe(server, _timeout):
        started.put_nowait(server)
        if server == "slow:1":
            await release.wait()
            raise RuntimeError("worker unavailable")
        return {"supports_logical_context_cancellation": True}

    router._fetch_server_info = probe

    def refresh():
        return asyncio.create_task(router.sync_context_grants(list(grants), grants, 5))

    task = refresh()
    try:
        assert await asyncio.wait_for(started.get(), 2) == "slow:1"
        task.cancel()  # A bounded refresh expires before all queued probes can start.
        await asyncio.gather(task, return_exceptions=True)
        assert not router.has_prepared_server

        task = refresh()
        assert await asyncio.wait_for(started.get(), 2) == "healthy:2"
        release.set()
        await task
        assert router.servers == ["healthy:2"]
        assert router.server_registration_id("healthy:2") == "second"
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("same_url", [False, True], ids=["new-address", "replacement"])
async def test_delegated_select_rejects_unverified_grant(
    monkeypatch: pytest.MonkeyPatch, same_url: bool
) -> None:
    """Race the signer's pool refresh with a real /select and a guarded /finish."""
    config = _context_cancellation_config(monkeypatch, router="load_balancing")
    owner = DisaggCoordinatorService(config, _client_factory)
    router = owner.ctx_router
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    handlers = CoordinatorServer(owner)
    old = "ctx-old:8000"
    selected = old if same_url else "ctx-new:8000"
    assert await router.add_server(old, registration_id="v1")
    paths = []

    async def dispatch(request: web.Request) -> web.Response:
        """Use the real MessagePack endpoints and interpose a superseding grant on rejection."""
        paths.append(request.path)
        if request.path == "/finish" and same_url:
            # A transport retry re-places this ID after the failed grant. Its
            # counter and timer must outlive the delayed conditional finish.
            assert await router.add_server(selected, registration_id="v3")
            await owner.select("context", {}, 41, None)
        handler = handlers.select if request.path == "/select" else handlers.finish
        response = await handler(SimpleNamespace(body=request.read))
        return web.Response(body=response.body, status=response.status_code)

    app = web.Application()
    app.router.add_post("/select", dispatch)
    app.router.add_post("/finish", dispatch)
    async with TestServer(app) as http:
        frontend = CoordinatorClient(str(http.make_url("")).rstrip("/"), config)
        edge = frontend.ctx_router
        edge._local._fetch_server_info = AsyncMock(
            return_value={"supports_logical_context_cancellation": True}
        )
        request = CompletionRequest(model="m", prompt="one")
        try:
            await edge.sync_servers([old], context_admissions=router.context_admissions())
            if not same_url:
                await router.remove_server(old)
            assert await router.add_server(selected, registration_id="v2")
            rejected_owner = router._server_state[selected]
            with pytest.raises(ServerPreparationPending) as failure:
                await edge.get_next_server(request, req_id=41)
            assert paths == ["/select", "/finish"]
            assert rejected_owner._num_active_requests == 0
            assert (("context", 41) in owner._reservation_tasks) is same_url
            assert router._server_state[selected]._num_active_requests == int(same_url)
            with pytest.raises(HTTPException) as http_error:
                OpenAIDisaggServer._handle_exception(
                    SimpleNamespace(_perf_metrics_collector=Mock()), failure.value
                )
            assert http_error.value.status_code == 503

            await owner.finish("context", 41, False)
            await edge.sync_servers([selected], context_admissions=router.context_admissions())
            server, _ = await edge.get_next_server(request, req_id=42)
            assert server == selected
            assert paths == ["/select", "/finish", "/select"]
            await owner.renew("context", 42)
            await owner.finish("context", 42, False, context_admission="stale-grant")
            assert router._server_state[selected]._num_active_requests == 1
            await owner.finish(
                "context", 42, False, context_admission=router.context_admissions()[selected]
            )
            assert (
                not owner._reservation_tasks
                and router._server_state[selected]._num_active_requests == 0
            )
            # This frontend still has a grant; only the coordinator sees the empty pool.
            await router.remove_server(selected)
            with pytest.raises(ServerPreparationPending) as paused:
                await edge.get_next_server(request, req_id=43)
            with pytest.raises(HTTPException) as unavailable:
                OpenAIDisaggServer._handle_exception(
                    SimpleNamespace(_perf_metrics_collector=Mock()), paused.value
                )
            assert unavailable.value.status_code == 503
            assert not owner._reservation_tasks
        finally:
            await frontend.stop()
            await owner.stop()


@pytest.mark.asyncio
async def test_replaced_delegated_ctx_url_is_not_a_prepared_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _context_cancellation_config(monkeypatch, router="load_balancing")
    client = CoordinatorClient("http://coordinator", config)
    edge = client.ctx_router
    server = "ctx:8000"
    info = {
        "is_ready": True,
        "context_cancellation_enabled": True,
        "server_lists": {"context": [server], "generation": []},
        "context_admissions": {server: "old"},
    }
    edge._local._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    try:
        await client._apply_cluster_info(info)
        assert edge.has_prepared_server
        info["context_admissions"] = {server: "replacement"}
        client.cluster_info = AsyncMock(return_value=info)
        edge._local._fetch_server_info.side_effect = RuntimeError("probe temporarily unavailable")
        with pytest.raises(ServerPreparationPending):
            await client._apply_cluster_info(info)
        assert not edge.servers and not edge.has_prepared_server
        service = OpenAIDisaggregatedService(config, client, Mock())
        with pytest.raises(ServerPreparationPending) as failure:
            await service.openai_completion(CompletionRequest(model="m", prompt="one"))
        with pytest.raises(HTTPException) as response:
            OpenAIDisaggServer._handle_exception(
                SimpleNamespace(_perf_metrics_collector=Mock()), failure.value
            )
        assert response.value.status_code == 503
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_delegated_probe_revokes_retiring_grants_before_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed old select or probe cannot restore an invalidated CTX incarnation."""
    config = _context_cancellation_config(monkeypatch, router="load_balancing")
    frontend = CoordinatorClient("http://coordinator", config)
    edge = frontend.ctx_router
    server = "ctx:8000"
    edge._local._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    await edge.sync_servers([server], context_admissions={server: "old"})
    received = asyncio.Event()
    release = asyncio.Event()

    async def delayed_probe(*args: object) -> dict:
        received.set()
        await release.wait()
        return {"supports_logical_context_cancellation": True}

    edge._local._fetch_server_info = delayed_probe
    ongoing = asyncio.create_task(edge.sync_servers([server], context_admissions={server: "new"}))
    try:
        await asyncio.wait_for(received.wait(), 2)
        edge._post_select = AsyncMock(
            return_value={"server": server, "info": {"context_admission": "old"}}
        )
        edge._finish_async = AsyncMock()
        with pytest.raises(ServerPreparationPending):
            await edge.get_next_server(CompletionRequest(model="m", prompt="one"), req_id=41)
        edge._finish_async.assert_awaited_once_with(41, False, context_admission="old")
        edge._post_select.return_value = {"server": server, "info": {}}
        with pytest.raises(ServerPreparationPending, match="did not identify"):
            await edge.get_next_server(CompletionRequest(model="m", prompt="two"), req_id=42)
        # An untagged reply does not authorize an unconditional finish of this ID.
        edge._finish_async.assert_awaited_once()
        await edge.sync_servers([], context_admissions={})
        release.set()
        with pytest.raises(ServerPreparationPending, match="superseded"):
            await ongoing
        assert edge._local.server_registration_id(server) is None
    finally:
        release.set()
        await asyncio.gather(ongoing, return_exceptions=True)
        await frontend.stop()


@pytest.mark.asyncio
async def test_rejecting_old_conversation_preserves_replacement_load() -> None:
    """A failed old grant cannot debit new work on a re-admitted conversation worker."""
    router = ConversationRouter(ServerRole.CONTEXT, require_context_cancellation=True)
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    server = "ctx:8000"
    try:
        assert await router.add_server(server, registration_id="old")
        await router.get_next_server_by_key(None, req_id=41)
        assert await router.add_server(server, registration_id="new")
        await router.get_next_server_by_key(None, req_id=42)
        await router.finish_request_by_id(41, False)
        assert router._server_content_load == {server: 1}
        await router.finish_request_by_id(42, True)
        assert router._server_content_load == {server: 0}
        assert not router._coord_pending
    finally:
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True], ids=["removed", "replaced"])
async def test_standalone_conversation_finish_after_removal(replace: bool) -> None:
    router = ConversationRouter(
        ServerRole.CONTEXT, require_context_cancellation=True, new_conversation_min_match_blocks=0
    )
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    server = "ctx:8000"

    def request_with_weight(weight: int) -> CompletionRequest:
        return CompletionRequest(
            model="m",
            prompt="x" * (weight * router.CHAR_PER_TOKEN),
            conversation_params=ConversationParams(conversation_id="session"),
        )

    old, new = request_with_weight(10), request_with_weight(4)
    try:
        assert await router.add_server(server, registration_id="old")
        await router.get_next_server(old)
        original = router._server_state[server]
        assert original._num_active_requests == 1
        assert router._server_content_load == {server: 10}
        if replace:
            assert await router.add_server(server, registration_id="new")
            await router.get_next_server(new)
        else:
            await router.remove_server(server)
        expected = {server: 4} if replace else {}
        assert router._server_content_load == expected
        await router.finish_request(old, success=False)
        await router.finish_request(old, success=False)
        assert id(old) not in router._request_load_state
        assert original._num_active_requests == 0
        assert router._server_content_load == expected
        if replace:
            assert router._server_state[server]._num_active_requests == 1
            await router.finish_request(new)
            assert router._server_content_load == {server: 0}
        assert not router._req_content_entry
    finally:
        await router.close()


@pytest.mark.parametrize("coordinator_type", [DisaggCoordinatorService, CoordinatorClient])
@pytest.mark.parametrize("missing", ["no_retry", "auth"])
def test_coordinator_enforces_existing_context_cancellation_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
    coordinator_type: type[DisaggCoordinatorService] | type[CoordinatorClient],
    missing: str,
) -> None:
    """Owner-only processes cannot bypass existing no-retry or auth prerequisites."""
    config = _context_cancellation_config(monkeypatch)
    if missing == "no_retry":
        monkeypatch.delenv("TRTLLM_DISAGG_NO_RETRY")
    else:
        config.internal_request_auth_key = None
    with pytest.raises(ValueError, match="Context cancellation requires"):
        if coordinator_type is CoordinatorClient:
            coordinator_type("http://coordinator", config)
        else:
            coordinator_type(config, Mock())


@pytest.mark.asyncio
@pytest.mark.parametrize("discovered", [False, True], ids=["static", "metadata"])
async def test_protected_transport_startup_wait_is_bounded(
    monkeypatch: pytest.MonkeyPatch, discovered: bool
) -> None:
    """Name unadmitted addresses even if the deadline interrupts the first health probe."""
    config = _context_cancellation_config(monkeypatch, ctx_urls=[] if discovered else ["ctx:8000"])
    owner = DisaggCoordinatorService(
        config, Mock(), health_check_interval_secs=1, server_start_timeout_secs=0.01
    )
    owner.ctx_router._fetch_server_info = AsyncMock(side_effect=RuntimeError("not ready"))
    if discovered:
        entries = {"trtllm/ctx": {"url": "ctx:8000", "server_role": "context"}}
        owner._metadata_server = owner.ctx_router._metadata_server = entries
        owner._metadata_config = SimpleNamespace(refresh_interval=1)

        async def pending(_url: str) -> bool:
            await asyncio.Event().wait()
            return False

        owner.ctx_router._check_server_health = AsyncMock(side_effect=pending)
    try:
        with pytest.raises(RuntimeError, match="Timed out.*CTX servers.*ctx:8000"):
            await asyncio.wait_for(owner.start(), timeout=2)
        assert not owner.ctx_router.prepared_servers
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_static_context_address_is_revalidated_on_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dynamic registration does not inherit a static address's cached support."""
    config = _context_cancellation_config(monkeypatch, ctx_urls=["ctx:8000"])
    owner = DisaggCoordinatorService(config, Mock())
    owner.ctx_router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    await owner.ctx_router.prepare_servers()
    owner.ctx_router._fetch_server_info.return_value = {}
    await owner._on_worker_event(
        WorkerInfo("new-process", "ctx", 8000, ServerRole.CONTEXT), WatchEventType.SET
    )
    assert owner.ctx_router.servers == []
    assert owner.ctx_router.server_registration_id("ctx:8000") is None
    await owner.stop()


@pytest.mark.parametrize("coordinator_type", [DisaggCoordinatorService, CoordinatorClient])
def test_generation_first_does_not_require_context_cancellation_capability(
    monkeypatch: pytest.MonkeyPatch,
    coordinator_type: type[DisaggCoordinatorService] | type[CoordinatorClient],
) -> None:
    """The context-first frontend contract does not change generation-first gating."""
    config = _context_cancellation_config(monkeypatch)
    config.schedule_style = "generation_first"
    config.internal_request_auth_key = None
    monkeypatch.delenv("TRTLLM_DISAGG_NO_RETRY")
    owner = (
        coordinator_type("http://coordinator", config)
        if coordinator_type is CoordinatorClient
        else coordinator_type(config, Mock())
    )
    assert not owner._context_cancellation_enabled
    assert not owner.ctx_router._require_context_cancellation
    assert "require_context_cancellation" not in config.ctx_router_config.args


@pytest.mark.asyncio
async def test_protected_start_does_not_retry_permanent_router_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KV layout incompatibility remains an immediate startup failure."""
    config = _context_cancellation_config(
        monkeypatch, ctx_urls=["ctx:8000"], router="kv_cache_aware"
    )
    config.ctx_router_config.args["tokens_per_block"] = 32
    owner = DisaggCoordinatorService(config, Mock())
    owner.ctx_router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True, "tokens_per_block": 48}
    )
    try:
        with pytest.raises(RuntimeError, match="tokens_per_block mismatch"):
            await asyncio.wait_for(owner.start(), timeout=1)
        owner.ctx_router._fetch_server_info.assert_awaited_once()
    finally:
        await owner.ctx_router.close()
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_start_keeps_unready_metadata_until_health_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed startup probes cannot erase the only registration of a starting worker."""
    config = _context_cancellation_config(monkeypatch)
    owner = DisaggCoordinatorService(
        config, Mock(), health_check_interval_secs=0, server_start_timeout_secs=1
    )
    entries = {"trtllm/ctx": {"url": "ctx:8000", "server_role": "context"}}
    metadata = Mock()
    metadata.keys.side_effect = lambda: list(entries)
    metadata.get.side_effect = entries.get
    metadata.remove.side_effect = lambda key: entries.pop(key)
    owner._metadata_server = metadata
    owner._metadata_config = SimpleNamespace(refresh_interval=1)
    owner.ctx_router._metadata_server = metadata
    owner.ctx_router._check_server_health = AsyncMock(side_effect=[False, False, True])
    owner.ctx_router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    try:
        await owner._prepare_context_servers()
        metadata.remove.assert_not_called()
        assert owner.ctx_router._check_server_health.await_count == 3
        assert owner.ctx_router.servers == ["ctx:8000"]
        assert owner.ctx_router.prepared_servers == {"ctx:8000"}
        owner.ctx_router._fetch_server_info.assert_awaited_once()
    finally:
        owner._metadata_server = None
        await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replace", "add-context", "add-generation"])
async def test_protected_metadata_admission_rechecks_probed_registration(change: str) -> None:
    """A stale probe cannot admit a changed registration set or a conflicting role."""
    metadata = {"trtllm/v1": {"url": "ctx", "server_role": "context"}}
    router = RoundRobinRouter(
        ServerRole.CONTEXT, metadata_server=metadata, require_context_cancellation=True
    )
    router._check_server_health = AsyncMock(return_value=True)

    entered, release = asyncio.Event(), asyncio.Event()

    async def info(_server: str, _timeout: float) -> dict:
        entered.set()
        await release.wait()
        return {"supports_logical_context_cancellation": True}

    router._fetch_server_info = AsyncMock(side_effect=info)
    refresh = asyncio.create_task(router.refresh_protected_context_servers(startup=True))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if change == "replace":
            del metadata["trtllm/v1"]
        role = "generation" if change == "add-generation" else "context"
        metadata["trtllm/v2"] = {"url": "ctx", "server_role": role}
        release.set()
        await asyncio.wait_for(refresh, 1)
        assert not router.servers and not router.prepared_servers
        assert not router.server_infos()
        router._fetch_server_info = AsyncMock(return_value={})
        if change == "add-generation":
            await router.refresh_protected_context_servers(startup=True)
            router._fetch_server_info.assert_not_awaited()
        else:
            with pytest.raises(RuntimeError, match="does not advertise"):
                await router.refresh_protected_context_servers(startup=True)
            router._fetch_server_info.assert_awaited_once()
        assert not router.servers and not router.prepared_servers
    finally:
        release.set()
        await asyncio.gather(refresh, return_exceptions=True)
        await router.close()


def test_context_router_must_forward_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin accepting arbitrary options must not silently discard protection."""

    class LegacyRouter(RoundRobinRouter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)

    monkeypatch.setitem(router_module._CUSTOM_ROUTERS, "legacy_ctx", LegacyRouter)
    config = RouterConfig(type="legacy_ctx", server_role=ServerRole.CONTEXT)
    assert not router_module.create_router(config, []).requires_context_cancellation
    with pytest.raises(ValueError, match="does not support logical context cancellation"):
        router_module.create_router(
            config, [], require_context_cancellation=True, context_auth_key="test"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("old_capable", [True, False], ids=["stale-info", "stale-rejection"])
async def test_context_refresh_tracks_the_admitted_registration(old_capable: bool) -> None:
    """A late refresh must neither update nor revoke a replacement at the same address."""
    router = RoundRobinRouter(ServerRole.CONTEXT, require_context_cancellation=True)
    started, resume = asyncio.Event(), asyncio.Event()
    capable = {"supports_logical_context_cancellation": True}

    async def delayed(*args: object) -> dict:
        started.set()
        await resume.wait()
        return {"supports_logical_context_cancellation": old_capable, "kv_transfer_timeout_ms": 1}

    router._probe_server_info = AsyncMock(return_value=capable)
    router._fetch_server_info = AsyncMock(side_effect=delayed)
    assert await router.admit_context_registration("ctx", "v1", lambda: True)
    refresh = asyncio.create_task(router.refresh_server_infos())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        router.retire_context_registrations({"ctx": "v2"})
        assert await router.admit_context_registration("ctx", "v2", lambda: True)
        grant = router.context_admissions()["ctx"]
        resume.set()
        await asyncio.wait_for(refresh, timeout=5)
        assert "kv_transfer_timeout_ms" not in router.server_infos()["ctx"]
        router._fetch_server_info = AsyncMock(return_value={**capable, "kv_transfer_timeout_ms": 2})
        await router.refresh_server_infos()
        assert router.server_infos()["ctx"]["kv_transfer_timeout_ms"] == 2
        assert router.context_admissions() == {"ctx": grant}
        router._fetch_server_info = AsyncMock(
            return_value={"supports_logical_context_cancellation": False}
        )
        await router.refresh_server_infos()
        assert not router.servers and not router.context_admissions()
    finally:
        resume.set()
        await asyncio.gather(refresh, return_exceptions=True)
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True], ids=["removed", "replaced"])
async def test_protected_preparation_discards_retired_worker_reply(replace: bool) -> None:
    """An old /server_info response must not republish readiness or replace current metadata."""
    router = RoundRobinRouter(ServerRole.CONTEXT, ["ctx"], require_context_cancellation=True)
    started, resume = asyncio.Event(), asyncio.Event()

    async def info(_server: str, _timeout: float) -> dict:
        if not started.is_set():
            started.set()
            await resume.wait()
            return {"supports_logical_context_cancellation": True, "version": "retired"}
        return {"supports_logical_context_cancellation": True, "version": "replacement"}

    router._fetch_server_info = AsyncMock(side_effect=info)
    old = asyncio.create_task(router.prepare_servers(["ctx"]))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        await router.remove_server("ctx")
        if replace:
            assert await router.add_server("ctx", registration_id="v2")
        resume.set()
        await asyncio.wait_for(old, timeout=1)
        assert router.prepared_servers == ({"ctx"} if replace else set())
        assert [entry["version"] for entry in router.server_infos().values()] == (
            ["replacement"] if replace else []
        )
    finally:
        resume.set()
        await asyncio.gather(old, return_exceptions=True)
        await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["context", "generation"])
async def test_protected_readiness_rechecks_current_registration(
    monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    """An obsolete health result, empty router, or pending probe cannot complete startup."""
    owner = DisaggCoordinatorService(
        _context_cancellation_config(monkeypatch), Mock(), health_check_interval_secs=0
    )
    router = owner.ctx_router
    server = "ctx:8000"
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    await router.add_server(server, registration_id="v1")
    seen: list[str | None] = []

    async def check_context() -> tuple[list[str], list[str]]:
        targets = list(router.servers)
        seen.append(router.server_registration_id(server))
        if len(seen) == 1 and during == "context":
            await router.remove_server(server)
        if seen[-1] == "v2" and seen.count("v2") == 1:
            raise ServerPreparationPending("capability temporarily unavailable")
        # OpenAIHttpClient.check_ready prepares the addresses its health check returned.
        await router.prepare_servers(targets)
        return targets, []

    async def check_generation() -> tuple[list[str], list[str]]:
        if len(seen) == 1 and during == "generation":
            await router.add_server(server, registration_id="v2")
        if seen[-1] is None:
            assert not await owner.is_ready()
            await router.add_server(server, registration_id="v2")
        return ["gen:8001"], []

    owner._ctx_client = Mock(check_ready=check_context, shutdown=AsyncMock())
    owner._gen_client = Mock(check_ready=check_generation, shutdown=AsyncMock())
    try:
        await asyncio.wait_for(owner._wait_for_all_servers_ready(), timeout=1)
        assert seen == (["v1", None, "v2", "v2"] if during == "context" else ["v1", "v2", "v2"])
        assert await owner.is_ready()
        assert router.prepared_servers == {server}
        assert router._fetch_server_info.await_count == 2
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_protected_metadata_probes_only_distinct_unambiguous_context_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound startup concurrency; neither duplicate ordering nor other roles reset admission."""
    # Three eligible addresses must take two waves at this limit.
    monkeypatch.setattr(router_module, "_MAX_METADATA_HEALTH_PROBES", 2)
    entries = {
        f"trtllm/{key}": {"url": url, "server_role": role}
        for key, url, role in (
            ("a1", "a", "context"),
            ("a2", "a", "context"),
            ("b", "b", "context"),
            ("c", "c", "context"),
            ("g", "gen", "generation"),
            ("x1", "conflict", "context"),
            ("x2", "conflict", "generation"),
        )
    }
    registry = Mock(wraps=entries)
    router = LoadBalancingRouter(
        ServerRole.CONTEXT, metadata_server=registry, require_context_cancellation=True
    )
    event_loop_thread = threading.get_ident()

    def read_keys() -> list[str]:
        assert threading.get_ident() != event_loop_thread
        assert not router._lock.locked()
        return list(entries)

    registry.keys.side_effect = read_keys
    wave, release = asyncio.Event(), asyncio.Event()
    active = 0
    observed: list[str] = []

    async def health(url: str) -> bool:
        nonlocal active
        active += 1
        try:
            observed.append(url)
            assert active <= 2
            if active == 2:
                wave.set()
            await release.wait()
            return True
        finally:
            active -= 1

    router._check_server_health = AsyncMock(side_effect=health)
    router._fetch_server_info = AsyncMock(
        return_value={"supports_logical_context_cancellation": True}
    )
    refresh = asyncio.create_task(router.refresh_protected_context_servers(startup=True))
    try:
        await asyncio.wait_for(wave.wait(), timeout=1)
        release.set()
        await asyncio.wait_for(refresh, timeout=1)
        assert sorted(observed) == ["a", "b", "c"]
        assert router.prepared_servers == {"a", "b", "c"}
        # Discovery, one post-health snapshot, one post-capability snapshot for all three.
        assert registry.keys.call_count == 3
        assert registry.get.call_count == 3 * len(entries)
        state = router._server_state["a"]
        entries["trtllm/a1"] = entries.pop("trtllm/a1")
        registry.keys.reset_mock()
        await router.refresh_protected_context_servers(startup=True)
        assert registry.keys.call_count <= 2  # Shared snapshots, not one scan per admitted URL.
        assert router._server_state["a"] is state
        assert router._fetch_server_info.await_count == 3

        entries["trtllm/a3"] = dict(entries["trtllm/a1"])
        router._fetch_server_info.return_value = {}
        await router.refresh_protected_context_servers()
        assert router.prepared_servers == {"b", "c"}
        assert router._fetch_server_info.await_count == 4
    finally:
        release.set()
        refresh.cancel()
        await asyncio.gather(refresh, return_exceptions=True)
        await router.close()


@pytest.mark.asyncio
async def test_protected_metadata_layout_rejection_keeps_discovery_running() -> None:
    """A rejected KV layout cannot prevent a later compatible worker from joining."""
    metadata = {"trtllm/bad": {"url": "bad:8000", "server_role": "context"}}
    router = KvCacheAwareRouter(
        ServerRole.CONTEXT,
        metadata_server=metadata,
        tokens_per_block=32,
        require_context_cancellation=True,
    )

    async def healthy(*args: object, **kwargs: object) -> list[str]:
        """Return the unchanged registry's current health without deleting it."""
        return [entry["url"] for entry in metadata.values()]

    router.check_servers_health = AsyncMock(side_effect=healthy)
    router._fetch_server_info = AsyncMock(
        side_effect=lambda server, _: {
            "supports_logical_context_cancellation": True,
            "tokens_per_block": 48 if server == "bad:8000" else 32,
        }
    )
    refreshed = router.refresh_protected_context_servers
    complete = asyncio.Event()
    release = asyncio.Event()
    passes = 0

    async def observe_refresh() -> None:
        """Advance discovery only after the previous real refresh has completed."""
        nonlocal passes
        await refreshed()
        passes += 1
        assert "bad:8000" not in router.servers
        if passes == 1:
            metadata["trtllm/good"] = {"url": "good:8000", "server_role": "context"}
        else:
            complete.set()
            await release.wait()

    monitor = None
    try:
        with pytest.raises(RuntimeError, match="tokens_per_block mismatch"):
            await refreshed(startup=True)
        router.refresh_protected_context_servers = observe_refresh
        monitor = asyncio.create_task(router._monitor_servers(0))
        await asyncio.wait_for(complete.wait(), timeout=1)
        assert not monitor.done()
        assert passes == 2
        assert router.servers == ["good:8000"]
        assert router.prepared_servers == {"good:8000"}
        assert "bad:8000" not in router._server_state
    finally:
        release.set()
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        await router.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
