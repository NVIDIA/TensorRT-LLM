# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.cluster_storage import (
    PUBLIC_STORAGE_HEADER, HttpClusterStorageServer, StorageItem, WatchEvent,
    WatchEventType, create_cluster_storage, create_cluster_storage_client,
    is_loopback_host, jsonify, read_body_within,
    validate_http_cluster_storage_scope)
from tensorrt_llm.serve.coordinator_auth import (CoordinatorAuthError,
                                                 CoordinatorAuthMiddleware)
from tensorrt_llm.serve.disagg_auto_scaling import (WorkerInfo, get_worker_key,
                                                    get_worker_key_prefix)

pytestmark = pytest.mark.cpu_only

_counter = 0


# generate unique keys so that tests can run without affecting each other
def gen_key(prefix):
    global _counter
    _counter += 1
    return f"{prefix}_{_counter}"


class Server(uvicorn.Server):

    @contextlib.contextmanager
    def run_in_thread(self):
        thread = threading.Thread(target=self.run)
        thread.start()
        try:
            while not self.started:
                time.sleep(0.01)
            yield
        finally:
            self.should_exit = True
            thread.join()


timeout = pytest.mark.timeout


@pytest.mark.parametrize(
    "host", ["localhost", "LOCALHOST", "LocalHost", "127.0.0.1", "::1"])
def test_is_loopback_host_accepts_loopback_hosts(host):
    assert is_loopback_host(host)


@pytest.mark.parametrize("host",
                         [None, "", "0.0.0.0", "10.0.0.1", "example.com"])
def test_is_loopback_host_rejects_non_loopback_hosts(host):
    assert not is_loopback_host(host)


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("uri_host", ["localhost", "127.0.0.1", "[::1]"])
@pytest.mark.parametrize("server_host", ["localhost", "127.0.0.1", "::1"])
def test_http_cluster_storage_scope_allows_loopback_only(
        scheme, uri_host, server_host):
    validate_http_cluster_storage_scope(f"{scheme}://{uri_host}:18000",
                                        server_host)


@pytest.mark.parametrize(
    "cluster_uri, server_host",
    [
        ("http://10.0.0.1:18000", "localhost"),
        ("http://localhost:18000", "0.0.0.0"),
        ("https://example.com:18000", "127.0.0.1"),
        ("https://127.0.0.1:18000", "10.0.0.1"),
    ],
)
def test_http_cluster_storage_scope_rejects_non_loopback_scope(
        cluster_uri, server_host):
    with pytest.raises(ValueError, match="loopback-only"):
        validate_http_cluster_storage_scope(cluster_uri, server_host)


@pytest.mark.parametrize(
    "cluster_uri",
    [
        "etcd://10.0.0.1:2379",
        "etcd://example.com:2379",
    ],
)
def test_etcd_cluster_storage_scope_is_unchanged(cluster_uri):
    validate_http_cluster_storage_scope(cluster_uri, "0.0.0.0")


@pytest_asyncio.fixture(scope="function")
async def storage_client(storage_server):
    _, cluster_uri = storage_server
    return create_cluster_storage_client(cluster_uri, "test")


# storage server client is the server itself in HTTP tests
@pytest.fixture
def storage_server_client(storage_server):
    _, cluster_uri = storage_server
    yield create_cluster_storage(cluster_uri, "test")


@pytest.mark.usefixtures("storage_client", "storage_server_client")
class TestClusterStorage:
    __test__ = False

    @timeout(5)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_set(self, storage_server, storage_client):
        assert await storage_client.set("test_key",
                                        "test_value",
                                        overwrite_if_exists=True)
        assert await storage_client.get("test_key") == "test_value"
        assert not await storage_client.set(
            "test_key", "test_value", overwrite_if_exists=False)
        assert await storage_client.get("test_key") == "test_value"

    @timeout(5)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_get(self, storage_server, storage_client):
        assert await storage_client.set("test_key",
                                        "test_value",
                                        overwrite_if_exists=True)
        assert await storage_client.get("test_key") == "test_value"

    @timeout(5)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_expire(self, storage_server, storage_client):
        assert await storage_client.set("test_key",
                                        "test_value",
                                        overwrite_if_exists=True,
                                        ttl=2)
        assert await storage_client.get("test_key") == "test_value"
        time.sleep(1)
        assert await storage_client.get("test_key") == "test_value"
        time.sleep(2)
        assert await storage_client.get("test_key") is None
        assert await storage_client.set("test_key",
                                        "recovered_value",
                                        overwrite_if_exists=True,
                                        ttl=2)
        assert await storage_client.get("test_key") == "recovered_value"
        await storage_client.delete("test_key")

    @timeout(5)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_get_prefix(self, storage_server, storage_client):
        keys = [gen_key("test_key_unique") for _ in range(3)]
        values = [f"test_value{i}" for i in range(3)]
        for key, value in zip(keys, values):
            assert await storage_client.set(key,
                                            value,
                                            overwrite_if_exists=True)

        answer_keys = await storage_client.get_prefix("test_key_unique",
                                                      keys_only=False)
        assert set(keys) == set(answer_keys.keys())
        assert set(values) == set(answer_keys.values())
        answer_keys = await storage_client.get_prefix(keys[0], keys_only=True)
        assert answer_keys == {keys[0]: ""}
        answer_keys = await storage_client.get_prefix(keys[1], keys_only=True)
        assert answer_keys == {keys[1]: ""}

    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.asyncio(loop_scope="module")
    @timeout(5)
    async def test_watch(self, storage_server_client, storage_client):
        item1 = StorageItem(key=gen_key("test_key"), value="test_value1")
        event_queue = await storage_server_client.watch("test_key")
        await storage_server_client.set(key=item1.key, value=item1.value)
        await asyncio.sleep(1)
        watch_events = await event_queue.drain()
        assert watch_events == [
            WatchEvent(storage_item=item1, event_type=WatchEventType.SET)
        ]
        assert await storage_server_client.get(item1.key) == item1.value

    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.asyncio(loop_scope="module")
    @timeout(10)
    async def test_unwatch(self, storage_server_client, storage_client):
        assert await storage_server_client.watch("test_key")
        await storage_server_client.unwatch("test_key")
        with pytest.raises(KeyError):
            await storage_server_client.unwatch("test_key")

    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.asyncio(loop_scope="module")
    @timeout(10)
    async def test_watch_multiple(self, storage_server_client):
        item1 = StorageItem(key=gen_key("test_key"), value="test_value1")
        item2 = StorageItem(key=gen_key("test_key"), value="test_value2")
        event_queue = await storage_server_client.watch("test_key")
        await storage_server_client.set(key=item1.key, value=item1.value)
        await storage_server_client.set(key=item2.key, value=item2.value)
        await asyncio.sleep(1)
        watch_events = await event_queue.drain()
        assert len(watch_events) == 2
        keys = set([event.storage_item.key for event in watch_events])
        assert keys == {item1.key, item2.key}
        assert set([event.event_type
                    for event in watch_events]) == {WatchEventType.SET}

    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.asyncio(loop_scope="module")
    @timeout(10)
    async def test_watch_set_and_delete(self, storage_server_client):
        item1 = StorageItem(key=gen_key("test_key"), value="test_value1")
        item2 = StorageItem(key=gen_key("test_key"), value="test_value2")
        item3 = StorageItem(key=gen_key("test_key"), value="test_value3")
        event_queue = await storage_server_client.watch("test_key")
        await storage_server_client.set(key=item1.key, value=item1.value)
        await storage_server_client.set(key=item2.key, value=item2.value)
        await asyncio.sleep(1)
        watch_events = await event_queue.drain()
        assert len(watch_events) == 2
        assert set([event.storage_item.key
                    for event in watch_events]) == {item1.key, item2.key}
        assert set([event.event_type
                    for event in watch_events]) == {WatchEventType.SET}

        event_queue = await storage_server_client.watch("test_key")
        await storage_server_client.delete(item1.key)
        await storage_server_client.set(key=item3.key, value=item3.value)
        await asyncio.sleep(1)
        watch_events = await event_queue.drain()
        assert len(watch_events) == 2
        assert set([event.storage_item.key
                    for event in watch_events]) == {item1.key, item3.key}
        assert set([event.event_type for event in watch_events
                    ]) == {WatchEventType.DELETE, WatchEventType.SET}


def http_server_storage(port, expire_block_sec=0, request_auth_key=None):
    cluster_storage = HttpClusterStorageServer("", "")

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        await cluster_storage.start()
        yield
        await cluster_storage.stop()

    app = FastAPI(lifespan=lifespan)
    if request_auth_key is not None:
        # As the coordinator that hosts the storage serves it.
        app.add_middleware(CoordinatorAuthMiddleware,
                           internal_request_auth_key=request_auth_key)
    if expire_block_sec > 0:

        async def blocked_expire(key: str, ttl: int) -> bool:
            # Block inside the real HTTP request's event loop so its TTL read
            # is ordered before the overdue expiry-sweep continuation.
            time.sleep(expire_block_sec)
            return await cluster_storage.expire(key, ttl)

        app.add_api_route("/expire", jsonify(blocked_expire), methods=["GET"])
    cluster_storage.add_routes(app)
    server = Server(
        uvicorn.Config(app=app, host="localhost", port=port, log_level="info"))
    return server, cluster_storage


class TestHttpClusterStorage(TestClusterStorage):
    __test__ = True

    @pytest.fixture(scope="class")
    def storage_server(self):
        port = 18000
        server, cluster_storage = http_server_storage(port)
        with server.run_in_thread():
            yield cluster_storage, f"http://localhost:{port}"

    @timeout(5)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_set_refuses_a_body_larger_than_any_record(
            self, storage_server, storage_client):
        cluster_storage, cluster_uri = storage_server
        key = gen_key("large_body")
        value = "v" * cluster_storage.max_request_bytes()
        body = json.dumps({"key": key, "value": value}).encode()

        async def chunks():
            # Without a declared length, the size is checked as it is read.
            yield body[:1024]
            yield body[1024:]

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{cluster_uri}/set",
                                    data=chunks()) as resp:
                assert resp.status == 413
        assert not await storage_client.get(key)


@pytest.mark.asyncio
async def test_a_body_declared_over_the_limit_is_refused_unread():

    async def unread_body():
        raise AssertionError("the body was read")
        yield b""

    request = SimpleNamespace(headers={"content-length": "9"},
                              stream=unread_body)
    assert await read_body_within(request, 8) is None


@timeout(10)
@pytest.mark.asyncio
async def test_workers_sign_their_registry_requests_to_a_server_with_a_key(
        unused_tcp_port):
    server, _ = http_server_storage(unused_tcp_port, request_auth_key="key")
    cluster_uri = f"http://localhost:{unused_tcp_port}"
    with server.run_in_thread():
        worker = create_cluster_storage_client(cluster_uri,
                                               "test",
                                               internal_request_auth_key="key")
        stranger = create_cluster_storage_client(
            cluster_uri, "test", internal_request_auth_key="other")
        try:
            # Each request a worker sends: a body, and queries.
            assert await worker.set("/workers/a b", "record", ttl=10)
            assert await worker.expire("/workers/a b", 10)
            assert await worker.get("/workers/a b") == "record"
            assert await worker.get_prefix("/workers/") == {
                "/workers/a b": "record"
            }
            assert await worker.delete("/workers/a b")
            # A worker with another key stops at its registration.
            with pytest.raises(CoordinatorAuthError):
                await stranger.set("/workers/c", "record")
        finally:
            await worker._session.close()
            await stranger._session.close()


@timeout(10)
@pytest.mark.asyncio
async def test_keyed_worker_fails_fast_against_unauthenticated_direct_storage(
        unused_tcp_port):
    """A keyed client fails fast on a direct HTTP storage without auth.

    A public OpenAIDisaggServer storage route explicitly marks itself public.
    """
    # Direct coordinator-backed storage with auth disabled: no VERIFIED_HEADER,
    # no PUBLIC_STORAGE_HEADER -> keyed client must raise CoordinatorAuthError.
    server, _ = http_server_storage(unused_tcp_port, request_auth_key=None)
    cluster_uri = f"http://localhost:{unused_tcp_port}"
    with server.run_in_thread():
        keyed = create_cluster_storage_client(cluster_uri,
                                              "test",
                                              internal_request_auth_key="key")
        try:
            with pytest.raises(
                    CoordinatorAuthError,
                    match="does not check internal_request_auth_key"):
                await keyed.set("/workers/a", "record", ttl=10)
        finally:
            await keyed._session.close()


@timeout(10)
@pytest.mark.asyncio
async def test_keyed_worker_works_against_public_cluster_storage_routes(
        unused_tcp_port):
    """Public single-process/relay storage routes carry PUBLIC_STORAGE_HEADER."""
    app = FastAPI()
    storage = HttpClusterStorageServer("", "test")
    storage.add_routes(app, public=True)
    server = Server(
        uvicorn.Config(app=app,
                       host="localhost",
                       port=unused_tcp_port,
                       log_level="info"))
    cluster_uri = f"http://localhost:{unused_tcp_port}"
    with server.run_in_thread():
        keyed = create_cluster_storage_client(cluster_uri,
                                              "test",
                                              internal_request_auth_key="key")
        try:
            assert await keyed.set("/workers/a", "record", ttl=10)
            assert await keyed.get("/workers/a") == "record"
        finally:
            await keyed._session.close()


@timeout(10)
@pytest.mark.asyncio
async def test_direct_set_ignores_public_query_param(unused_tcp_port):
    """A direct /set route does not take ``public`` from the query string.

    FastAPI binds a handler's scalar parameters to query parameters, so /set
    is registered through a closure that keeps ``public`` a server-side
    choice: the query string is ignored whether its value parses or not.
    """
    server, storage = http_server_storage(unused_tcp_port,
                                          request_auth_key=None)
    url = f"http://localhost:{unused_tcp_port}/set"
    headers = {"Content-Type": "application/json"}
    with server.run_in_thread():
        async with aiohttp.ClientSession() as session:
            for query, key in (("public=true", "/workers/a"),
                               ("public=notabool", "/workers/b")):
                body = json.dumps({"key": key, "value": "record"}).encode()
                async with session.post(f"{url}?{query}",
                                        data=body,
                                        headers=headers) as resp:
                    assert resp.status == 200
                    assert PUBLIC_STORAGE_HEADER not in resp.headers
                assert await storage.get(key) == "record"
            async with session.post(f"{url}?public=true",
                                    data=b"{not json",
                                    headers=headers) as resp:
                assert resp.status == 422
                assert PUBLIC_STORAGE_HEADER not in resp.headers


@pytest.mark.asyncio
async def test_oversized_cluster_name_rejected_at_startup_and_413_414_fail_fast(
):
    """An oversized cluster_name is rejected at startup.

    HTTP 413/414 responses also raise non-retryable ValueError.
    """
    # ~17 KiB ASCII and percent-expanding UTF-8 both exceed MAX_TARGET_BYTES.
    with pytest.raises(ValueError, match="cluster_name"):
        HttpClusterStorageServer("", "a" * 17000)
    with pytest.raises(ValueError, match="cluster_name"):
        HttpClusterStorageServer("", "é" * 3000)
    with pytest.raises(ValueError, match="cluster_name"):
        create_cluster_storage_client("http://localhost:18000", "a" * 17000)

    client = create_cluster_storage_client("http://localhost:18000",
                                           "test",
                                           internal_request_auth_key="key")
    try:
        for status in (413, 414):
            fake_resp = SimpleNamespace(status=status, headers={})
            with pytest.raises(ValueError, match=f"HTTP {status}"):
                client._check_auth(fake_resp)
    finally:
        await client._session.close()


@timeout(10)
@pytest.mark.asyncio
async def test_http_set_rejects_malformed_and_schema_invalid_json_with_422(
        unused_tcp_port):
    """Malformed JSON and schema-invalid JSON on /set return HTTP 422 and store nothing."""
    server, storage = http_server_storage(unused_tcp_port)
    url = f"http://localhost:{unused_tcp_port}/set"
    with server.run_in_thread():
        async with aiohttp.ClientSession() as session:
            for payload in (b"{not json", b'{"value": "missing-key"}'):
                async with session.post(
                        url,
                        data=payload,
                        headers={"Content-Type": "application/json"}) as resp:
                    assert resp.status == 422
            assert await storage.get_prefix("") == {}


class TestEtcdClusterStorage(TestClusterStorage):
    __test__ = True

    @pytest.fixture(scope="class")
    def storage_server(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.etcd = subprocess.Popen(
                ["etcd", "--data-dir", temp_dir, "--log-level", "debug"])
            time.sleep(2)  # wait for etcd to start
            yield self.etcd, "etcd://localhost:2379"
        self.etcd.kill()
        self.etcd.wait()

    @timeout(15)
    @pytest.mark.asyncio(loop_scope="module")
    async def test_rejected_writes_revoke_leases_and_retry_gets_full_ttl(
            self, storage_server, storage_server_client, storage_client):

        def _list_lease_ids() -> set[int]:
            out = subprocess.check_output(
                [
                    "etcdctl",
                    "--endpoints=http://localhost:2379",
                    "lease",
                    "list",
                ],
                text=True,
            ).strip()
            return {
                int(line.strip(), 16)
                for line in out.splitlines()
                if line.strip() and not line.startswith("found ")
            }

        key = gen_key("contested_ttl_key")
        assert await storage_server_client.set(key,
                                               "other_owner",
                                               overwrite_if_exists=True)
        try:
            before_leases = _list_lease_ids()
            # Repeated rejected conditional writes with alternating TTLs must
            # not renew another owner's key or leave server leases behind.
            for ttl in (300, 301, 300, 301):
                assert not await storage_client.set(
                    key, "mine", overwrite_if_exists=False, ttl=ttl)
                assert not await storage_client.expire(key, ttl)
            assert _list_lease_ids() - before_leases == set()

            # End rejections with the same TTL (10s) used by the retry, verify
            # no extra lease remains, then register and assert etcd attached a
            # brand-new lease ID (absent right before retry) with grantedTTL=10.
            assert not await storage_client.set(
                key, "mine", overwrite_if_exists=False, ttl=10)
            assert not await storage_client.expire(key, 10)
            leases_before_retry = _list_lease_ids()
            assert leases_before_retry - before_leases == set()

            await storage_server_client.delete(key)
            assert await storage_client.set(key,
                                            "mine",
                                            overwrite_if_exists=False,
                                            ttl=10)
            data, meta = storage_client.client.get(key)
            assert data == b"mine"
            assert meta is not None and meta.lease_id > 0
            assert meta.lease_id not in leases_before_retry
            lease_info = storage_client.client.get_lease_info(meta.lease_id)
            assert lease_info.grantedTTL == 10
            assert await storage_client.expire(key, 10)
        finally:
            await storage_client.delete(key)
            await storage_server_client.delete(key)


@pytest.mark.asyncio
async def test_expiry_does_not_charge_the_storage_own_outage():
    """A worker refreshing its TTL must survive a block longer than that TTL.

    Workers refresh over ``/expire`` on the storage's own event loop, so while
    that loop is blocked their refreshes sit unread rather than arriving late.
    Charging the block to the key expires a live worker for the storage's own
    outage, which evicts it from the routers and fails requests routed there
    (https://nvbugs/6786712). Uses the tight functional-test timings
    (ttl=2s, refresh every 1s) against a block that straddles the deadline.
    """
    ttl, refresh_sec, block_sec = 2, 1, 2.5
    storage = HttpClusterStorageServer("", "")
    await storage.start()
    try:
        key = gen_key("outage_key")
        assert await storage.set(key, "worker", ttl=ttl)

        async def refresh_periodically():
            while True:
                await asyncio.sleep(refresh_sec)
                await storage.expire(key, ttl)

        refresher = asyncio.create_task(refresh_periodically())
        try:
            await asyncio.sleep(refresh_sec + 0.2)  # one clean refresh first
            # Busy-wait, holding the loop exactly as a cold tokenizer build does.
            block_end = time.monotonic() + block_sec
            while time.monotonic() < block_end:
                pass
            # Let the loop resume so the expiry sweep runs at least once.
            await asyncio.sleep(storage._check_expired_interval + 0.5)
            assert await storage.get(key) == "worker", (
                "a live, refreshing worker was expired for time the storage "
                "itself could not serve refreshes")
        finally:
            refresher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresher

        # The clock must still expire a worker that really stopped refreshing,
        # otherwise the fix above would keep dead workers registered forever.
        await asyncio.sleep(ttl + storage._check_expired_interval + 0.5)
        assert await storage.get(key) is None
    finally:
        await storage.stop()


@pytest.mark.asyncio
async def test_queued_http_refresh_settles_outage_before_ttl_operations(
        unused_tcp_port):
    """A queued HTTP refresh must settle a storage-loop outage first."""
    ttl, block_sec = 2, 2.5
    server, storage = http_server_storage(unused_tcp_port,
                                          expire_block_sec=block_sec)

    with server.run_in_thread():
        client = create_cluster_storage_client(
            f"http://localhost:{unused_tcp_port}", "test")
        try:
            key = gen_key("queued_outage_key")
            assert await client.set(key, "worker", ttl=ttl)

            # The /expire handler blocks the uvicorn/storage loop past the
            # current TTL, then refreshes before the queued sweep can resume.
            assert await client.expire(key, ttl)
            assert await client.get(key) == "worker"

            # A refresh made with the stale wall clock would extend this TTL
            # by the outage duration a second time.
            await asyncio.sleep(ttl + storage._check_expired_interval + 0.5)
            assert await client.get(key) is None
        finally:
            await client._session.close()


@pytest.mark.asyncio
async def test_consecutive_outages_are_not_charged_to_ttl():
    """A stall right after a settled one must not expire a live worker.

    Any TTL operation settles the overdue outage sample, and the sampling task
    cannot arm the next one until the loop gives it a turn -- which it cannot
    while another ready handler is blocking. Leaving that window unmeasured
    charges the second stall to the key and deletes a worker whose periodic
    refresh is merely queued (https://nvbugs/6786712). Same tight
    functional-test timings as above (ttl=2s, refresh every 1s).
    """
    ttl, refresh_sec, block_sec = 2, 1, 2.5
    storage = HttpClusterStorageServer("", "")
    await storage.start()
    try:
        key = gen_key("consecutive_outage_key")
        assert await storage.set(key, "worker", ttl=ttl)

        async def refresh_periodically():
            while True:
                await asyncio.sleep(refresh_sec)
                await storage.expire(key, ttl)

        def block_the_loop():
            # Busy-wait, holding the loop exactly as a cold tokenizer build does.
            block_end = time.monotonic() + block_sec
            while time.monotonic() < block_end:
                pass

        async def stall_then_read():
            # Settles the first stall's sample before the sweep can resume.
            block_the_loop()
            assert await storage.get(key) == "worker"

        async def stall_again():
            # Already queued, so it runs in the same batch as the handler above
            # and blocks the loop again before the sweep gets a turn.
            block_the_loop()

        refresher = asyncio.create_task(refresh_periodically())
        try:
            await asyncio.sleep(refresh_sec + 0.2)  # one clean refresh first
            await asyncio.gather(stall_then_read(), stall_again())
            assert await storage.get(key) == "worker", (
                "the second consecutive stall was charged to the key's TTL, "
                "expiring a live worker for the storage's own outage")
        finally:
            refresher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresher

        # The clock must still expire a worker that really stopped refreshing.
        await asyncio.sleep(ttl + storage._check_expired_interval + 0.5)
        assert await storage.get(key) is None
    finally:
        await storage.stop()


@pytest.mark.asyncio
async def test_registry_capacity_tracks_live_worker_records(monkeypatch):
    store = HttpClusterStorageServer("", "")
    monkeypatch.setattr(store, "MAX_RECORDS", 2)
    monkeypatch.setattr(store, "MAX_KEY_BYTES", 4)
    monkeypatch.setattr(store, "MAX_VALUE_BYTES", 4)
    assert await store.set("a", "meta")
    assert await store.set("b", "old")
    assert not await store.set("c", "new")
    assert await store.set("b", "new", overwrite_if_exists=True)
    assert await store.get("b") == "new"
    assert not await store.set("a", "large", overwrite_if_exists=True)
    assert await store.get("a") == "meta"
    assert await store.delete("a")
    assert not await store.set("abcde", "old")
    assert not await store.set("ééé", "old")
    assert await store.set("éé", "éé")
    assert not await store.set("éé", "ééé", overwrite_if_exists=True)
    # A lone surrogate has no UTF-8 encoding. The record exists, so the record
    # count does not refuse the write.
    assert not await store.set("éé", "\ud800", overwrite_if_exists=True)
    assert await store.get("éé") == "éé"


@pytest.mark.asyncio
async def test_registry_sets_expiries_itself():
    # The expiry follows the storage's clock, not an expire_time from the client.
    store = HttpClusterStorageServer("", "")
    assert await store._set(StorageItem(key="c", value="1", expire_time=1))
    assert await store.get("c") == "1"


@pytest.mark.asyncio
async def test_registry_key_limit_excludes_the_cluster_name():
    cluster_name = "é" * 1000
    store = HttpClusterStorageServer("", cluster_name)
    worker_key = get_worker_key(cluster_name, ServerRole.CONTEXT,
                                "CONTEXT-127.0.0.1:8001-1-2-003")
    assert await store.set(worker_key, "{}")
    assert await store.get(worker_key) == "{}"
    over_limit = f"{get_worker_key_prefix(cluster_name)}/{'w' * 1024}"
    assert not await store.set(over_limit, "{}")
    # The record of a worker with the longest host name fits the default limits.
    host = "h" * 253
    worker_id = f"GENERATION-{host}:65535-{'9' * 13}-4194304-999"
    worker = WorkerInfo(worker_id=worker_id,
                        host=host,
                        port=65535,
                        role=ServerRole.GENERATION)
    assert await store.set(
        get_worker_key(cluster_name, worker.role, worker.worker_id),
        json.dumps(asdict(worker)))
    # A cluster name that the YAML leaves a number is formatted into keys.
    store = HttpClusterStorageServer("", 1)
    assert await store.set(f"{get_worker_key_prefix('1')}/worker", "{}")


@pytest.mark.asyncio
async def test_registry_watch_keeps_the_latest_change_of_each_key():
    store = HttpClusterStorageServer("", "")
    handle = await store.watch("/w/")
    for value in ("1", "2", "3"):
        assert await store.set("/w/a", value, overwrite_if_exists=True)
    assert await store.set("/w/b", "1")
    # A key removed before the watcher saw it leaves no event.
    assert await store.set("/w/c", "1")
    assert await store.delete("/w/c")
    assert await store.set("/x", "1")
    assert handle.pending_count() == 2
    assert [(event.storage_item.key, event.storage_item.value, event.event_type)
            for event in await handle.drain()] == [
                ("/w/a", "3", WatchEventType.SET),
                ("/w/b", "1", WatchEventType.SET),
            ]
    # The watcher saw /w/a, so it learns of its removal; a later set replaces that.
    assert await store.delete("/w/a")
    assert await store.delete("/w/b")
    assert await store.set("/w/b", "2")
    assert [(event.storage_item.key, event.event_type)
            for event in await handle.drain()] == [
                ("/w/a", WatchEventType.DELETE),
                ("/w/b", WatchEventType.SET),
            ]
    # A record the watcher already knows, such as one listed before the watch,
    # leaves its removal even before the watcher drains.
    await handle.add_events([
        WatchEvent(storage_item=StorageItem(key="/w/d", value="1"),
                   event_type=WatchEventType.SET)
    ])
    handle.put_event(
        WatchEvent(storage_item=StorageItem(key="/w/d"),
                   event_type=WatchEventType.DELETE))
    assert [(event.storage_item.key, event.event_type)
            for event in await asyncio.wait_for(handle.drain(), 5)] == [
                ("/w/d", WatchEventType.DELETE),
            ]


@pytest.mark.asyncio
async def test_registry_watch_wakes_its_consumer_from_another_thread():
    """A storage server that runs its own event loop puts events from its thread."""
    store = HttpClusterStorageServer("", "")
    handle = await store.watch("/w/")
    consumer = asyncio.create_task(handle.drain())
    # The consumer waits for a change.
    await asyncio.sleep(0)
    assert handle._consumer_loop is asyncio.get_running_loop()
    event = WatchEvent(storage_item=StorageItem(key="/w/a", value="1"),
                       event_type=WatchEventType.SET)
    # Put from another thread, as a storage server's does; the delay lets this
    # loop go to sleep on I/O first, which a set() from the thread would not end.
    putter = threading.Timer(0.1, handle.put_event, (event, ))
    started = time.monotonic()
    putter.start()
    try:
        assert await asyncio.wait_for(consumer, 10) == [event]
    finally:
        putter.join()
    # The put wakes the loop; a loop left asleep would wait until the timeout.
    assert time.monotonic() - started < 5


@pytest.mark.asyncio
async def test_registry_watch_add_events_is_atomic_against_cross_thread_delete(
):
    """A concurrent DELETE wins over a stale snapshot SET.

    A cross-thread DELETE that arrives while add_events is still merging an
    initial snapshot must wait for the whole batch: it cannot land between two
    snapshot events and be overwritten by a stale snapshot SET.
    """
    store = HttpClusterStorageServer("", "")
    handle = await store.watch("/w/")
    items = [
        WatchEvent(storage_item=StorageItem(key=f"/w/k{i}", value="v"),
                   event_type=WatchEventType.SET) for i in range(50)
    ]
    delete_event = WatchEvent(storage_item=StorageItem(key="/w/k25"),
                              event_type=WatchEventType.DELETE)
    started = threading.Event()
    done = threading.Event()
    completed_during_add_events = False

    def _put_delete():
        started.set()
        handle.put_event(delete_event)
        done.set()

    thread = threading.Thread(target=_put_delete)

    class _InterleavingEvents(list):

        def __iter__(self):
            nonlocal completed_during_add_events
            for event in super().__iter__():
                if event.storage_item.key == "/w/k25":
                    if not started.is_set():
                        thread.start()
                        assert started.wait(timeout=5)
                    if done.wait(timeout=0.1):
                        completed_during_add_events = True
                yield event

    try:
        await handle.add_events(_InterleavingEvents(items))
    finally:
        if thread.ident is not None:
            thread.join(timeout=5)
    assert started.is_set()
    assert done.is_set()
    assert not completed_during_add_events
    drained = {e.storage_item.key: e.event_type for e in await handle.drain()}
    assert len(drained) == 50
    assert drained["/w/k25"] == WatchEventType.DELETE


@pytest.mark.asyncio
async def test_registry_watch_closed_consumer_loop_does_not_fail_set():
    """A closed consumer loop clears its cached reference instead of failing SET."""
    store = HttpClusterStorageServer("", "")
    handle = await store.watch("/w/")
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    handle._consumer_loop = closed_loop
    assert await store.set("/w/alive", "1")
    assert await store.get("/w/alive") == "1"
    assert handle._consumer_loop is None


@pytest.mark.asyncio
async def test_registry_watch_coalesces_cross_thread_wakeups():
    """Cross-thread put_event calls coalesce into one wakeup.

    Many cross-thread put_event calls schedule at most one
    call_soon_threadsafe wakeup until the loop runs it.
    """
    store = HttpClusterStorageServer("", "")
    handle = await store.watch("/w/")
    scheduled = []

    class _FakeLoop:

        def is_closed(self):
            return False

        def call_soon_threadsafe(self, cb):
            scheduled.append(cb)

    handle._consumer_loop = _FakeLoop()
    for i in range(100):
        handle.put_event(
            WatchEvent(storage_item=StorageItem(key=f"/w/k{i}", value="v"),
                       event_type=WatchEventType.SET))
    assert len(scheduled) == 1
    # Running the scheduled callback resets the flag so the next put schedules again.
    scheduled.pop()()
    handle.put_event(
        WatchEvent(storage_item=StorageItem(key="/w/k100", value="v"),
                   event_type=WatchEventType.SET))
    assert len(scheduled) == 1
