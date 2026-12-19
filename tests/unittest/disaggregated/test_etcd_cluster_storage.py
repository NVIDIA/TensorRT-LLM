# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Etcd3ClusterStorage on a fake etcd client: connecting, logging in and signed records."""

import asyncio
import concurrent.futures
import gc
import json
import secrets
import threading
import weakref
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest import mock

import grpc
import pytest

from tensorrt_llm.serve import cluster_storage
from tensorrt_llm.serve.cluster_storage import (
    Etcd3ClusterStorage,
    StorageItem,
    WatchEvent,
    WatchEventType,
)
from tensorrt_llm.serve.record_signing import sign_record

pytestmark = pytest.mark.cpu_only

ETCD_USER = secrets.token_hex(4)
ETCD_SECRET = secrets.token_hex(16)
ETCD_URI = "etcd://etcd-host:2379"
LOGIN = {"user": ETCD_USER, "password": ETCD_SECRET, "ca_cert": "/ca.pem"}
RECORD_KEY = secrets.token_hex(16)
OTHER_RECORD_KEY = secrets.token_hex(16)
PREFIX = "/trtllm-disagg/c/workers"


class _RpcError(grpc.RpcError):
    def __init__(self, code, details=""):
        super().__init__()
        self._code, self._details = code, details

    def code(self):
        return self._code

    def details(self):
        return self._details


def _connect(*clients):
    return mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=list(clients))


@pytest.mark.asyncio
async def test_etcd_storage_without_options_connects_as_before():
    with (
        mock.patch.object(cluster_storage.etcd3, "Endpoint") as endpoint,
        mock.patch.object(cluster_storage.etcd3, "MultiEndpointEtcd3Client") as client,
    ):
        client.return_value.get.return_value = (None, None)
        storage = Etcd3ClusterStorage("etcd://h1:2379,etcd://h2:2380", "c")
        client.assert_not_called()
        await storage.get("k")
    assert endpoint.call_args_list == [
        mock.call("h1", 2379, secure=False, creds=None),
        mock.call("h2", 2380, secure=False, creds=None),
    ]
    client.assert_called_once_with(
        [endpoint.return_value, endpoint.return_value], timeout=10, user=None, password=None
    )


@pytest.mark.asyncio
async def test_etcd_storage_passes_credentials_and_tls_files_and_keeps_them_for_reconnect():
    with (
        mock.patch.object(cluster_storage.etcd3.Etcd3Client, "get_secure_creds") as secure_creds,
        mock.patch.object(cluster_storage.etcd3, "Endpoint") as endpoint,
        mock.patch.object(cluster_storage.etcd3, "MultiEndpointEtcd3Client") as client,
    ):
        client.return_value.get.return_value = (None, None)
        storage = Etcd3ClusterStorage(
            ETCD_URI, "c", **LOGIN, cert_key="/key.pem", cert_cert="/cert.pem"
        )
        await storage.get("k")
        storage.reconnect()
        await storage.get("k")
    secure_creds.assert_called_with("/ca.pem", "/key.pem", "/cert.pem")
    endpoint.assert_called_with("etcd-host", 2379, secure=True, creds=secure_creds.return_value)
    assert client.call_count == 2
    client.assert_called_with(
        [endpoint.return_value], timeout=10, user=ETCD_USER, password=ETCD_SECRET
    )
    client.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "create",
    [cluster_storage.create_cluster_storage, cluster_storage.create_cluster_storage_client],
)
def test_storage_with_an_unreadable_tls_file_is_not_created(create, tmp_path):
    files = {}
    for name in ("ca_cert", "cert_key", "cert_cert"):
        files[name] = str(tmp_path / f"{name}.pem")
        (tmp_path / f"{name}.pem").write_text("pem")
    with mock.patch.object(Etcd3ClusterStorage, "_connect") as connect:
        assert isinstance(create(ETCD_URI, "c", **files), Etcd3ClusterStorage)
    connect.assert_not_called()
    for name in files:
        for path in (str(tmp_path / "missing.pem"), str(tmp_path)):
            with pytest.raises(ValueError) as excinfo:
                create(ETCD_URI, "c", **{**files, name: path})
            assert str(excinfo.value) == f"disagg_cluster {name} is not a readable file: {path!r}"


@pytest.mark.asyncio
async def test_connect_warning_names_the_file_that_cannot_be_read():
    missing = FileNotFoundError(2, "No such file or directory", "/tls/ca.pem")
    with _connect(missing), mock.patch.object(cluster_storage.logger, "warning") as warning:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        assert await storage.set("k", "v") is False
    (message,), _ = warning.call_args
    assert message.endswith("FileNotFoundError: [Errno 2] No such file or directory: '/tls/ca.pem'")


@pytest.mark.asyncio
async def test_login_runs_on_the_first_call_off_the_event_loop():
    loop_thread = threading.get_ident()
    login_threads = []

    def connect(*args, **kwargs):
        login_threads.append(threading.get_ident())
        client = mock.MagicMock()
        client.get.return_value = (None, None)
        return client

    with mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=connect):
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        assert login_threads == []
        await storage.get("k")
        await storage.get("k")
    assert len(login_threads) == 1 and login_threads[0] != loop_thread


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _RpcError(grpc.StatusCode.UNAVAILABLE),
        cluster_storage.etcd3.exceptions.ConnectionFailedError(),
        FileNotFoundError("/ca.pem"),
    ],
)
async def test_failed_login_returns_the_error_value_and_is_tried_again(error):
    client = mock.MagicMock()
    with _connect(error, client) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        assert await storage.set("k", "v") is False
        assert await storage.set("k", "v", overwrite_if_exists=True) is True
    assert connect.call_count == 2
    client.put.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, details",
    [
        (grpc.StatusCode.UNAUTHENTICATED, "etcdserver: invalid auth token"),
        (grpc.StatusCode.INVALID_ARGUMENT, "etcdserver: revision of auth store is old"),
        (grpc.StatusCode.INVALID_ARGUMENT, "etcdserver: user name is empty"),
    ],
)
async def test_rejected_token_logs_in_again(code, details):
    stale, fresh = mock.MagicMock(), mock.MagicMock()
    stale.get.side_effect = _RpcError(code, details)
    fresh.get.return_value = (b"value", None)
    with _connect(stale, fresh) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        assert await storage.get("k") is None
        assert await storage.get("k") == "value"
    assert connect.call_count == 2
    stale.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, code, details",
    [
        (LOGIN, grpc.StatusCode.PERMISSION_DENIED, "etcdserver: permission denied"),
        (LOGIN, grpc.StatusCode.INVALID_ARGUMENT, "etcdserver: key is not provided"),
        ({}, grpc.StatusCode.UNAUTHENTICATED, "etcdserver: invalid auth token"),
    ],
)
async def test_other_errors_are_raised_without_logging_in_again(login, code, details):
    client = mock.MagicMock()
    client.get.side_effect = _RpcError(code, details)
    with _connect(client) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **login)
        with pytest.raises(grpc.RpcError):
            await storage.get("k")
    assert connect.call_count == 1
    client.close.assert_not_called()


def _bytes(data):
    return data if isinstance(data, bytes) else data.encode()


class FakeEtcdClient:
    """The calls of the etcd client that Etcd3ClusterStorage makes, on a dict."""

    def __init__(self, data=None):
        self.data = {} if data is None else data
        # etcd revision, counted by the writes made through this client.
        self.revision = 0
        self.callbacks = {}
        # start_revision of each watch created, in order.
        self.start_revisions = []
        self.cancelled = []

    def put(self, key, value, lease=None):
        self.data[key] = value
        self.revision += 1

    def put_if_not_exists(self, key, value, lease=None):
        if key in self.data:
            return False
        self.put(key, value)
        return True

    def get(self, key):
        value = self.data.get(key)
        return (None if value is None else _bytes(value)), None

    def get_prefix_response(self, prefix):
        return SimpleNamespace(
            header=SimpleNamespace(revision=self.revision),
            kvs=[
                SimpleNamespace(key=_bytes(key), value=_bytes(value))
                for key, value in self.data.items()
                if _bytes(key).startswith(prefix.encode())
            ],
        )

    def add_watch_prefix_callback(self, prefix, callback, start_revision=None):
        self.callbacks[prefix] = callback
        self.start_revisions.append(start_revision)
        return prefix

    def cancel_watch(self, watch_id):
        self.cancelled.append(watch_id)
        self.callbacks.pop(watch_id, None)

    def close(self):
        # Closing the channel ends the watch streams, as with the real client.
        callbacks, self.callbacks = self.callbacks, {}
        for callback in callbacks.values():
            callback(None)

    def send(self, prefix, *events):
        self.callbacks[prefix](SimpleNamespace(events=list(events)))


class PutEvent:
    def __init__(self, key, value):
        self.key, self.value = _bytes(key), _bytes(value)


class DeleteEvent(PutEvent):
    pass


def _storage(record_auth_key=RECORD_KEY, client=None):
    client = client or FakeEtcdClient()
    storage = Etcd3ClusterStorage("etcd://etcd-host:2379", "c", record_auth_key=record_auth_key)
    storage._connect = lambda *args, **kwargs: client
    return client, storage


def test_signature_format_is_stable():
    # Records signed by one release must still verify on the next one.
    assert sign_record("test-record-auth-key", f"{PREFIX}/a", "value-a") == (
        "sha256=0f22fee56aca4beb74fd61e86842a93a8b1eff74ba82420e0a58e8e6f5f42479"
    )


@pytest.mark.asyncio
async def test_signed_round_trip():
    client, storage = _storage()
    assert await storage.set(f"{PREFIX}/a", "value-a")
    assert not await storage.set(f"{PREFIX}/a", "other")
    stored = json.loads(client.data[f"{PREFIX}/a"])
    assert stored == {
        "value": "value-a",
        "signature": sign_record(RECORD_KEY, f"{PREFIX}/a", "value-a"),
    }
    assert await storage.get(f"{PREFIX}/a") == "value-a"
    assert await storage.get(f"{PREFIX}/missing") is None
    assert await storage.get_prefix(PREFIX) == {f"{PREFIX}/a": "value-a"}
    assert await storage.get_prefix(PREFIX, keys_only=True) == {f"{PREFIX}/a": ""}


@pytest.mark.asyncio
async def test_a_record_changed_in_place_is_ignored():
    client, storage = _storage()
    key = f"{PREFIX}/a"
    await storage.set(key, "value-a")
    record = json.loads(client.data[key])
    record["value"] = "edited"
    client.data[key] = json.dumps(record)
    assert await storage.get(key) is None
    assert await storage.get_prefix(PREFIX) == {}


@pytest.mark.asyncio
async def test_records_without_a_valid_signature_are_ignored():
    client, storage = _storage()
    good = f"{PREFIX}/good"
    await storage.set(good, "good")
    await _storage(OTHER_RECORD_KEY, client)[1].set(f"{PREFIX}/other-key", "x")
    client.data[f"{PREFIX}/copy"] = client.data[good]
    client.data[f"{PREFIX}/not-json"] = "plain"
    client.data[f"{PREFIX}/no-signature"] = json.dumps({"value": "x"})
    client.data[f"{PREFIX}/not-an-object"] = json.dumps(["x"])
    client.data[f"{PREFIX}/not-utf-8"] = b"\xff"

    assert await storage.get(good) == "good"
    for key in client.data:
        if key != good:
            assert await storage.get(key) is None, key
    assert await storage.get_prefix(PREFIX) == {good: "good"}


@pytest.mark.asyncio
@pytest.mark.parametrize("record_auth_key", [RECORD_KEY, None])
async def test_undecodable_records_do_not_hide_valid_ones(record_auth_key):
    client, storage = _storage(record_auth_key)
    await storage.set(f"{PREFIX}/a", "value-a")
    client.data[f"{PREFIX}/bad-value"] = b"\xff\xfe"
    client.data[f"{PREFIX}/bad-key-\xff".encode("latin-1")] = client.data[f"{PREFIX}/a"]
    assert await storage.get_prefix(PREFIX) == {f"{PREFIX}/a": "value-a"}

    handle = await storage.watch(PREFIX)
    client.callbacks[PREFIX](
        SimpleNamespace(
            events=[
                PutEvent(f"{PREFIX}/bad-value", b"\xff\xfe"),
                PutEvent(f"{PREFIX}/bad-key-\xff".encode("latin-1"), client.data[f"{PREFIX}/a"]),
                PutEvent(f"{PREFIX}/a", client.data[f"{PREFIX}/a"]),
            ]
        )
    )
    events = await asyncio.wait_for(handle.drain(), 1)
    assert [(e.storage_item.key, e.storage_item.value) for e in events] == [
        (f"{PREFIX}/a", "value-a")
    ]
    assert PREFIX in client.callbacks  # the watch is still active


@pytest.mark.asyncio
async def test_ignored_records_are_logged_with_the_key_escaped():
    client, storage = _storage()
    key = f"{PREFIX}/a\nfake log line"
    client.data[key] = "plain"
    with mock.patch.object(cluster_storage.logger, "warning_once") as warning_once:
        assert await storage.get(key) is None
    (message,), kwargs = warning_once.call_args
    assert repr(key) in message and "\n" not in message
    assert "record_auth_key" in message and kwargs == {"key": message}


def _changes(events):
    return [(e.event_type.name, e.storage_item.key, e.storage_item.value) for e in events]


@pytest.mark.asyncio
async def test_watch_delivers_only_valid_records():
    client, storage = _storage()
    await storage.set(f"{PREFIX}/a", "value-a")
    await storage.set(f"{PREFIX}/b", "value-b")
    handle = await storage.watch(PREFIX)
    client.send(
        PREFIX,
        PutEvent(f"{PREFIX}/plain", "plain"),
        DeleteEvent(f"{PREFIX}/plain", ""),
        PutEvent(f"{PREFIX}/a", client.data[f"{PREFIX}/a"]),
        PutEvent(f"{PREFIX}/a", client.data[f"{PREFIX}/a"]),
        DeleteEvent(f"{PREFIX}/never-seen", ""),
        PutEvent(f"{PREFIX}/b", client.data[f"{PREFIX}/b"]),
        DeleteEvent(f"{PREFIX}/a", ""),
    )
    events = await asyncio.wait_for(handle.drain(), 1)
    # Removals of records that were never queued, and repeated values, are not queued.
    assert _changes(events) == [
        ("SET", f"{PREFIX}/a", "value-a"),
        ("SET", f"{PREFIX}/b", "value-b"),
        ("DELETE", f"{PREFIX}/a", ""),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_end", [None, _RpcError(grpc.StatusCode.UNAVAILABLE)])
async def test_watch_continues_on_a_new_stream_with_the_changes_made_meanwhile(stream_end):
    client, storage = _storage()
    for name in "abc":
        await storage.set(f"{PREFIX}/{name}", f"value-{name}")
    handle = await storage.watch(PREFIX)
    first_stream = client.callbacks[PREFIX]
    client.send(PREFIX, *(PutEvent(f"{PREFIX}/{n}", client.data[f"{PREFIX}/{n}"]) for n in "abc"))
    assert len(await asyncio.wait_for(handle.drain(), 1)) == 3

    # While the stream is down: b is removed, c changes, d is added (for example, b's worker
    # came back on the same address under the new key d).
    del client.data[f"{PREFIX}/b"]
    await storage.set(f"{PREFIX}/c", "value-c2", overwrite_if_exists=True)
    await storage.set(f"{PREFIX}/d", "value-d")
    first_stream(stream_end)
    await asyncio.sleep(0)
    await asyncio.wait_for(handle.restart_task, 1)

    # Removals come first, so a consumer that keys workers by address drops b before adding d.
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("DELETE", f"{PREFIX}/b", ""),
        ("SET", f"{PREFIX}/c", "value-c2"),
        ("SET", f"{PREFIX}/d", "value-d"),
    ]
    # The new stream starts after the read, which saw revision 5.
    assert client.start_revisions == [None, 6]
    # Events of the ended stream are ignored; the new stream fills the queue.
    late = {"value": "late", "signature": sign_record(RECORD_KEY, f"{PREFIX}/e", "late")}
    first_stream(SimpleNamespace(events=[PutEvent(f"{PREFIX}/e", json.dumps(late))]))
    client.send(PREFIX, DeleteEvent(f"{PREFIX}/d", ""))
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [("DELETE", f"{PREFIX}/d", "")]


@pytest.mark.asyncio
async def test_rejected_token_moves_an_active_watch_to_the_new_login():
    stale = FakeEtcdClient()
    fresh = FakeEtcdClient(stale.data)
    stale.data[f"{PREFIX}/a"] = "value-a"
    with _connect(stale, fresh) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        handle = await storage.watch(PREFIX)
        stale.get = mock.Mock(side_effect=_RpcError(grpc.StatusCode.UNAUTHENTICATED))
        assert await storage.get(f"{PREFIX}/a") is None
        await asyncio.sleep(0)
        await asyncio.wait_for(handle.restart_task, 1)
    assert connect.call_count == 2
    assert stale.cancelled == [PREFIX] and PREFIX in fresh.callbacks
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("SET", f"{PREFIX}/a", "value-a")
    ]
    fresh.send(PREFIX, PutEvent(f"{PREFIX}/b", "value-b"))
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("SET", f"{PREFIX}/b", "value-b")
    ]
    await storage.unwatch(PREFIX)
    assert fresh.cancelled == [PREFIX] and fresh.callbacks == {}


@pytest.mark.asyncio
async def test_watch_is_tried_again_until_etcd_answers(monkeypatch):
    monkeypatch.setattr(cluster_storage, "_WATCH_RETRY_MIN_SEC", 0)
    first, second = FakeEtcdClient(), FakeEtcdClient()
    # etcd goes down: the stream ends, watching on the old client fails, and so does
    # the next login; the login after that succeeds.
    with _connect(first, _RpcError(grpc.StatusCode.UNAVAILABLE), second) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        handle = await storage.watch(PREFIX)
        first.add_watch_prefix_callback = mock.Mock(
            side_effect=cluster_storage.etcd3.exceptions.ConnectionFailedError()
        )
        first.callbacks[PREFIX](_RpcError(grpc.StatusCode.UNAVAILABLE))
        await asyncio.sleep(0)
        await asyncio.wait_for(handle.restart_task, 1)
    assert connect.call_count == 3 and PREFIX in second.callbacks


class _OnWatch(FakeEtcdClient):
    """A client that calls ``hooks[n]`` with the callback of its n-th watch as it creates it."""

    def __init__(self, hooks):
        super().__init__()
        self.hooks = hooks

    def add_watch_prefix_callback(self, prefix, callback, start_revision=None):
        watch_id = super().add_watch_prefix_callback(prefix, callback, start_revision)
        hook = self.hooks.get(len(self.start_revisions))
        if hook:
            hook(callback)
        return watch_id


@pytest.mark.asyncio
async def test_observer_receives_verified_snapshots_but_recovery_does_not_requeue_workers():
    a, b = f"{PREFIX}/a", f"{PREFIX}/b"
    client, storage = _storage()
    assert await storage.set(a, "one")
    handle = await storage.watch(PREFIX)
    snapshots = []
    handle.set_availability_callback(snapshots.append)
    assert snapshots == [None]
    await asyncio.wait_for(handle.restart_task, 1)
    assert snapshots == [None, {a: "one"}]
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [("SET", a, "one")]

    expired = client.callbacks[PREFIX]
    expired(None)
    await asyncio.sleep(0)
    assert snapshots == [None, {a: "one"}, None]
    await asyncio.wait_for(handle.restart_task, 1)
    assert snapshots[-1] == {a: "one"}
    assert handle.events.empty()  # same worker needs a fresh probe, not another SET

    assert await storage.set(b, "two")
    expired(None)
    expired(SimpleNamespace(events=[DeleteEvent(a, "")]))
    client.send(PREFIX, PutEvent(a, client.data[a]), PutEvent(b, "unsigned"))
    await asyncio.sleep(0)
    assert snapshots == [None, {a: "one"}, None, {a: "one"}]
    client.send(PREFIX, DeleteEvent(a, ""), PutEvent(b, client.data[b]))
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("DELETE", a, ""),
        ("SET", b, "two"),
    ]
    assert snapshots == [None, {a: "one"}, None, {a: "one"}, {b: "two"}]
    await storage.unwatch(PREFIX)
    assert snapshots[-1] is None


@pytest.mark.asyncio
async def test_observer_stays_unavailable_if_stream_ends_during_token_check(monkeypatch):
    monkeypatch.setattr(cluster_storage, "_WATCH_RETRY_MIN_SEC", 0)
    client, storage = _storage()
    assert await storage.set(f"{PREFIX}/a", "provisional")
    handle = await storage.watch(PREFIX)
    get = client.get

    def end_during_check(key):
        del client.data[f"{PREFIX}/a"]
        client.callbacks[PREFIX](None)
        client.get = get
        return get(key)

    client.get = end_during_check
    snapshots = []
    handle.set_availability_callback(snapshots.append)
    await asyncio.wait_for(handle.restart_task, 1)
    assert len(client.start_revisions) == 3
    assert snapshots == [None, {}]
    await storage.unwatch(PREFIX)


@pytest.mark.asyncio
async def test_observed_prefix_read_does_not_block_the_loop_or_publish_from_a_replaced_client():
    stale, fresh = FakeEtcdClient(), FakeEtcdClient()
    a = f"{PREFIX}/a"
    stale.put(a, "old")
    fresh.put(a, "current")
    read = stale.get_prefix_response
    loop, loop_thread = asyncio.get_running_loop(), threading.get_ident()

    async def reconnect():
        storage.reconnect()
        await storage.connect()

    def replace_client_during_read(prefix):
        assert threading.get_ident() != loop_thread
        response = read(prefix)
        asyncio.run_coroutine_threadsafe(reconnect(), loop).result(1)
        return response

    stale.get_prefix_response = replace_client_during_read
    with _connect(stale, fresh):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        handle = await storage.watch(PREFIX)
        snapshots = []
        handle.set_availability_callback(snapshots.append)
        await asyncio.wait_for(handle.restart_task, 2)
        assert snapshots == [None, {a: "current"}]
        assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [("SET", a, "current")]
        assert stale.start_revisions == [None] and fresh.start_revisions == [2]
        await storage.unwatch(PREFIX)


@pytest.mark.asyncio
async def test_invalid_replacement_only_withdraws_its_own_verified_registration():
    a, peer = f"{PREFIX}/a", f"{PREFIX}/peer"

    def invalidate(callback):
        client.put(a, "unsigned")
        callback(SimpleNamespace(events=[PutEvent(a, client.data[a])]))

    client, storage = _storage(client=_OnWatch({2: invalidate}))
    assert await storage.set(a, "one")
    assert await storage.set(peer, "two")
    valid_record = client.data[a]
    handle = await storage.watch(PREFIX)
    snapshots = []
    handle.set_availability_callback(snapshots.append)
    await asyncio.wait_for(handle.restart_task, 1)
    assert snapshots == [None, {peer: "two"}]
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("SET", a, "one"),
        ("SET", peer, "two"),
    ]

    # A repair to the same signed value restores the snapshot even though
    # neither the invalid PUT nor the repair changes the legacy event queue.
    client.put(a, valid_record)
    client.send(PREFIX, PutEvent(a, valid_record))
    await asyncio.sleep(0)
    assert snapshots[-1] == {a: "one", peer: "two"} and handle.events.empty()
    invalidate(client.callbacks[PREFIX])
    await asyncio.sleep(0)
    assert snapshots[-1] == {peer: "two"}
    client.callbacks[PREFIX](None)
    client.put(a, valid_record)  # repaired during the outage, without a watch event
    await asyncio.sleep(0)
    await asyncio.wait_for(handle.restart_task, 1)
    assert snapshots[-2:] == [None, {a: "one", peer: "two"}] and handle.events.empty()
    await storage.unwatch(PREFIX)


@pytest.mark.asyncio
async def test_watch_whose_stream_ends_before_watch_returns_is_watched_again():
    # The first stream ends while the watch is being created.
    client, storage = _storage(client=_OnWatch({1: lambda callback: callback(None)}))
    await storage.set(f"{PREFIX}/a", "value-a")
    handle = await storage.watch(PREFIX)
    assert handle.restart_task is not None
    await asyncio.wait_for(handle.restart_task, 1)
    assert client.start_revisions == [None, 2]
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("SET", f"{PREFIX}/a", "value-a")
    ]


@pytest.mark.asyncio
async def test_watch_that_etcd_did_not_start_for_the_login_token_is_created_again(monkeypatch):
    monkeypatch.setattr(cluster_storage, "_WATCH_RETRY_MIN_SEC", 0)

    def reject_login(callback):
        # etcd stops accepting the login as the new watch is created, and answers the watch as
        # if it had started it; reads with that login fail.
        stale.get = stale.get_prefix_response = mock.Mock(
            side_effect=_RpcError(
                grpc.StatusCode.INVALID_ARGUMENT, "etcdserver: revision of auth store is old"
            )
        )

    stale, fresh = _OnWatch({2: reject_login}), FakeEtcdClient()
    stale.data[f"{PREFIX}/removed"] = "provisional"
    with _connect(stale, fresh) as connect:
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        handle = await storage.watch(PREFIX)
        snapshots = []
        handle.set_availability_callback(snapshots.append)
        await asyncio.wait_for(handle.restart_task, 1)
    assert connect.call_count == 2 and PREFIX in fresh.callbacks
    assert snapshots == [None, {}]


@pytest.mark.asyncio
async def test_changes_reported_by_the_new_stream_are_queued_after_the_resync():
    old, new = f"{PREFIX}/old", f"{PREFIX}/new"

    def worker_comes_back(callback):
        # The new stream reports a worker that came back on the address of the old one.
        record = {"value": "host:8001", "signature": sign_record(RECORD_KEY, new, "host:8001")}
        client.put(new, json.dumps(record))
        callback(SimpleNamespace(events=[PutEvent(new, client.data[new])]))

    client, storage = _storage(client=_OnWatch({2: worker_comes_back}))
    await storage.set(old, "host:8001")
    handle = await storage.watch(PREFIX)
    client.send(PREFIX, PutEvent(old, client.data[old]))
    assert len(await asyncio.wait_for(handle.drain(), 1)) == 1

    del client.data[old]  # while the stream is down
    client.callbacks[PREFIX](None)
    await asyncio.sleep(0)
    await asyncio.wait_for(handle.restart_task, 1)
    # A consumer that keys workers by address removes the old worker before adding the new.
    assert _changes(await asyncio.wait_for(handle.drain(), 1)) == [
        ("DELETE", old, ""),
        ("SET", new, "host:8001"),
    ]


@pytest.mark.asyncio
async def test_unwatched_prefix_is_not_watched_again():
    client, storage = _storage()
    handle = await storage.watch(PREFIX)
    client.callbacks[PREFIX](None)  # the stream ends just before the unwatch
    await storage.unwatch(PREFIX)
    await asyncio.sleep(0)
    assert handle.restart_task is None and client.callbacks == {}


@pytest.mark.asyncio
async def test_stream_started_after_an_unwatch_is_cancelled():
    def unwatch(callback):
        # The prefix is unwatched while the new stream starts.
        asyncio.run_coroutine_threadsafe(storage.unwatch(PREFIX), loop).result(5)

    loop = asyncio.get_running_loop()
    client, storage = _storage(client=_OnWatch({2: unwatch}))
    handle = await storage.watch(PREFIX)
    snapshots = []
    handle.set_availability_callback(snapshots.append)
    await asyncio.wait_for(handle.restart_task, 1)
    assert len(client.start_revisions) == 2 and client.callbacks == {}
    assert snapshots == [None]


@pytest.mark.asyncio
async def test_events_added_by_the_caller_are_not_verified():
    # The cluster manager puts the records it has read into the queue before draining it.
    _, storage = _storage()
    handle = await storage.watch(PREFIX)
    await handle.add_events(
        [
            WatchEvent(
                storage_item=StorageItem(key=f"{PREFIX}/a", value="value-a"),
                event_type=WatchEventType.SET,
            )
        ]
    )
    events = await asyncio.wait_for(handle.drain(), 1)
    assert [e.storage_item.value for e in events] == ["value-a"]


@pytest.mark.asyncio
async def test_without_a_key_records_are_stored_as_given():
    client, storage = _storage(record_auth_key=None)
    await storage.set(f"{PREFIX}/a", "value-a")
    assert client.data == {f"{PREFIX}/a": "value-a"}
    assert await storage.get(f"{PREFIX}/a") == "value-a"
    assert await storage.get_prefix(PREFIX) == {f"{PREFIX}/a": "value-a"}
    handle = await storage.watch(PREFIX)
    client.callbacks[PREFIX](SimpleNamespace(events=[PutEvent(f"{PREFIX}/b", "plain")]))
    events = await asyncio.wait_for(handle.drain(), 1)
    assert [e.storage_item.value for e in events] == ["plain"]


_LEASE_NOT_FOUND_ERROR = _RpcError(
    grpc.StatusCode.NOT_FOUND, "etcdserver: requested lease not found"
)


def _keepalive(*responses: SimpleNamespace) -> Iterator[SimpleNamespace]:
    yield from responses


class _FakeEtcdServer:
    """Shared fake etcd server state backing serving and cleanup clients."""

    def __init__(self, lease_ids: list[int] | None = None) -> None:
        self.data: dict[str, str] = {}
        self.live_leases: dict[int, int] = {}
        self.key_leases: dict[str, int] = {}
        self.expired_leases: set[int] = set()
        self.revoked_leases: list[int] = []
        self.submitted_lease_ids: list[int] = []
        self.refreshed_lease_ids: list[int] = []
        self._lease_ids = iter(lease_ids) if lease_ids is not None else iter(range(101, 1000))

    def grant(self, ttl: int) -> SimpleNamespace:
        lease_id = next(self._lease_ids)
        self.live_leases[lease_id] = ttl
        return SimpleNamespace(id=lease_id)

    def revoke(self, lease_id: int) -> None:
        self.revoked_leases.append(lease_id)
        self.live_leases.pop(lease_id, None)
        self.expired_leases.add(lease_id)
        for key in [k for k, lid in self.key_leases.items() if lid == lease_id]:
            self.data.pop(key, None)
            self.key_leases.pop(key, None)

    def expire_lease(self, lease_id: int) -> None:
        self.live_leases.pop(lease_id, None)
        self.expired_leases.add(lease_id)
        for key in [k for k, lid in self.key_leases.items() if lid == lease_id]:
            self.data.pop(key, None)
            self.key_leases.pop(key, None)


class _StatefulLeaseEtcdClient(FakeEtcdClient):
    """FakeEtcdClient with lease grant, revoke, expiry, and NOT_FOUND validation."""

    def __init__(
        self,
        lease_ids: list[int] | None = None,
        server: _FakeEtcdServer | None = None,
        netloc: str = "etcd-host:2379",
    ) -> None:
        self.server = _FakeEtcdServer(lease_ids) if server is None else server
        super().__init__(data=self.server.data)
        self.endpoint_in_use = SimpleNamespace(netloc=netloc)
        self.closed = False
        self.revoke_calls: list[int] = []
        self.write_hook = None
        self.revoke_hook = None
        self.close_hook = None

    @property
    def key_leases(self) -> dict[str, int]:
        return self.server.key_leases

    @property
    def submitted_lease_ids(self) -> list[int]:
        return self.server.submitted_lease_ids

    @property
    def refreshed_lease_ids(self) -> list[int]:
        return self.server.refreshed_lease_ids

    def lease(self, ttl: int) -> SimpleNamespace:
        return self.server.grant(ttl)

    def expire_lease(self, lease_id: int) -> None:
        self.server.expire_lease(lease_id)

    def revoke_lease(self, lease_id: int) -> None:
        self.revoke_calls.append(lease_id)
        if self.revoke_hook is not None:
            self.revoke_hook(lease_id)
            return
        self.server.revoke(lease_id)

    def close(self) -> None:
        self.closed = True
        if self.close_hook is not None:
            self.close_hook()

    def _store(self, key: str, value: str, lease: SimpleNamespace | None) -> None:
        if lease is not None:
            self.server.submitted_lease_ids.append(lease.id)
            if lease.id in self.server.expired_leases:
                raise _LEASE_NOT_FOUND_ERROR
        super().put(key, value, lease=lease)
        if lease is not None:
            self.server.key_leases[key] = lease.id

    def put(self, key: str, value: str, lease: SimpleNamespace | None = None) -> None:
        def apply_write() -> None:
            self._store(key, value, lease)

        if self.write_hook is not None:
            self.write_hook(apply_write)
            return
        apply_write()

    def put_if_not_exists(self, key: str, value: str, lease: SimpleNamespace | None = None) -> bool:
        def apply_write() -> bool:
            if key in self.data:
                return False
            self._store(key, value, lease)
            return True

        if self.write_hook is not None:
            return self.write_hook(apply_write)
        return apply_write()

    def refresh_lease(self, lease_id: int) -> Iterator[SimpleNamespace]:
        self.server.refreshed_lease_ids.append(lease_id)
        ttl = 0 if lease_id in self.server.expired_leases else 5
        return _keepalive(SimpleNamespace(ID=lease_id, TTL=ttl))


@pytest.mark.asyncio
async def test_expire_returns_false_without_cached_lease() -> None:
    client = mock.MagicMock()
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        assert await storage.expire(f"{PREFIX}/missing", ttl=5) is False
    client.lease.assert_not_called()
    client.refresh_lease.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "responses",
    [
        pytest.param([SimpleNamespace(TTL=0)], id="ttl-0"),
        pytest.param([], id="empty-stream"),
    ],
)
async def test_expire_reports_lapsed_lease_and_drops_it(
    responses: list[SimpleNamespace],
) -> None:
    client = mock.MagicMock()
    lease_1, lease_2 = SimpleNamespace(id=101), SimpleNamespace(id=202)
    client.lease.side_effect = [lease_1, lease_2]
    refresh_calls: list[int] = []

    def refresh_lease(lease_id: int) -> Iterator[SimpleNamespace]:
        refresh_calls.append(lease_id)
        if lease_id == 101:
            return _keepalive(*responses)
        return _keepalive(SimpleNamespace(ID=lease_id, TTL=5))

    client.refresh_lease.side_effect = refresh_lease
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key = f"{PREFIX}/worker"
        assert await storage.set(key, "alive", overwrite_if_exists=True, ttl=5) is True
        assert client.put.call_args.kwargs["lease"] is lease_1
        assert await storage.expire(key, ttl=5) is False
        assert await storage.expire(key, ttl=5) is False
        assert await storage.set(key, "recovered", overwrite_if_exists=True, ttl=5) is True
        assert client.put.call_args.kwargs["lease"] is lease_2
        assert await storage.expire(key, ttl=5) is True
    assert refresh_calls == [101, 202]


@pytest.mark.asyncio
async def test_expire_does_not_drain_stream_after_positive_keepalive() -> None:
    closed = False

    def keepalive_stream(lease_id: int) -> Iterator[SimpleNamespace]:
        nonlocal closed
        try:
            yield SimpleNamespace(ID=lease_id, TTL=5)
            raise cluster_storage.etcd3.exceptions.ConnectionTimeoutError()
        finally:
            closed = True

    stream = keepalive_stream(77)
    client = mock.MagicMock()
    client.lease.return_value = SimpleNamespace(id=77)
    client.refresh_lease.return_value = stream
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key = f"{PREFIX}/worker"
        assert await storage.set(key, "alive", overwrite_if_exists=True, ttl=5) is True
        assert await storage.expire(key, ttl=5) is True
        # Keep a strong reference to ``stream`` until after the check so CPython
        # finalization cannot mask a missing explicit close().
        assert closed is True
    assert stream is not None


@pytest.mark.asyncio
async def test_set_revokes_unused_leases_off_serving_client_across_rejections() -> None:
    server = _FakeEtcdServer()
    created: list[_StatefulLeaseEtcdClient] = []

    def make_client(*args: Any, **kwargs: Any) -> _StatefulLeaseEtcdClient:
        client = _StatefulLeaseEtcdClient(server=server)
        created.append(client)
        return client

    with mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=make_client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        contested = f"{PREFIX}/contested"
        server.data[contested] = "held-by-other"

        # 1. Eight rejected conditional writes with alternating TTLs leave zero
        # outstanding server leases, keep expire() False, and never revoke on
        # the shared serving client.
        for ttl in (300, 301, 300, 301, 300, 301, 300, 301):
            assert await storage.set(contested, "v", overwrite_if_exists=False, ttl=ttl) is False
            assert await storage.expire(contested, ttl=ttl) is False
        serving_client = created[0]
        assert server.live_leases == {}
        assert serving_client.revoke_calls == []
        assert len(created) == 9
        assert all(c.closed for c in created[1:])

        # When the key becomes free, registration attaches a fresh lease.
        server.data.pop(contested)
        assert await storage.set(contested, "v", overwrite_if_exists=False, ttl=12) is True
        assert await storage.get(contested) == "v"
        assert await storage.expire(contested, ttl=12) is True
        owned_lease_id = server.key_leases[contested]
        assert server.live_leases == {owned_lease_id: 12}

        # Failed conditional write on an already-owned key does not revoke its lease.
        count_before = len(created)
        assert await storage.set(contested, "v2", overwrite_if_exists=False, ttl=12) is False
        assert len(created) == count_before
        assert await storage.expire(contested, ttl=12) is True

        # 2. Eight pre-apply PERMISSION_DENIED writes leave zero extra leases.
        denied = _RpcError(grpc.StatusCode.PERMISSION_DENIED, "etcdserver: permission denied")
        serving_client.write_hook = lambda apply_write: (_ for _ in ()).throw(denied)
        denied_key = f"{PREFIX}/denied"
        for ttl in (300, 301, 300, 301, 300, 301, 300, 301):
            with pytest.raises(grpc.RpcError):
                await storage.set(denied_key, "v", overwrite_if_exists=True, ttl=ttl)
            assert await storage.expire(denied_key, ttl=ttl) is False
        assert server.live_leases == {owned_lease_id: 12}
        assert serving_client.revoke_calls == []
        assert all(c.closed for c in created[1:])

        # 3. Ambiguous write errors (timeout or quota after commit) must neither
        # revoke the lease nor open a cleanup client.
        def apply_then_timeout(apply_write: Callable[[], Any]) -> Any:
            apply_write()
            raise cluster_storage.etcd3.exceptions.ConnectionTimeoutError()

        def apply_then_quota(apply_write: Callable[[], Any]) -> Any:
            apply_write()
            raise _RpcError(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "etcdserver: mvcc: database space exceeded",
            )

        count_before = len(created)
        serving_client.write_hook = apply_then_timeout
        timeout_key = f"{PREFIX}/timeout"
        assert await storage.set(timeout_key, "v-to", overwrite_if_exists=True, ttl=300) is False
        assert await storage.get(timeout_key) == "v-to"
        assert len(created) == count_before

        serving_client.write_hook = apply_then_quota
        quota_key = f"{PREFIX}/quota"
        with pytest.raises(grpc.RpcError):
            await storage.set(quota_key, "v-q", overwrite_if_exists=True, ttl=300)
        assert await storage.get(quota_key) == "v-q"
        assert len(created) == count_before

    # 4. Both INVALID_ARGUMENT meanings on a logged-in client: empty-key revokes
    # off the serving client and propagates; stale-auth skips revoke and
    # reconnects via handle_etcd_error.
    auth_server = _FakeEtcdServer()
    auth_clients: list[_StatefulLeaseEtcdClient] = []

    def make_auth_client(*args: Any, **kwargs: Any) -> _StatefulLeaseEtcdClient:
        client = _StatefulLeaseEtcdClient(server=auth_server)
        auth_clients.append(client)
        return client

    with mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=make_auth_client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c", **LOGIN)
        auth_server.data[f"{PREFIX}/live"] = "ok"
        assert await storage.get(f"{PREFIX}/live") == "ok"
        serving = auth_clients[0]

        empty_err = _RpcError(grpc.StatusCode.INVALID_ARGUMENT, "etcdserver: key is not provided")
        serving.write_hook = lambda apply_write: (_ for _ in ()).throw(empty_err)
        with pytest.raises(grpc.RpcError) as exc_info:
            await storage.set("", "v", overwrite_if_exists=True, ttl=300)
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert auth_server.live_leases == {}
        assert serving.revoke_calls == []
        assert len(auth_clients) == 2
        assert auth_clients[1].closed is True

        stale_err = _RpcError(
            grpc.StatusCode.INVALID_ARGUMENT,
            "etcdserver: revision of auth store is old",
        )
        serving.write_hook = lambda apply_write: (_ for _ in ()).throw(stale_err)
        assert await storage.set(f"{PREFIX}/auth", "v", overwrite_if_exists=True, ttl=300) is False
        assert serving.closed is True
        assert len(auth_clients) == 2
        assert await storage.get(f"{PREFIX}/live") == "ok"
        assert len(auth_clients) == 3


def test_slow_or_failing_revoke_does_not_block_or_invalidate_serving_client() -> None:
    async def run() -> tuple[
        Etcd3ClusterStorage, list[weakref.ReferenceType[_StatefulLeaseEtcdClient]]
    ]:
        loop = asyncio.get_running_loop()
        server = _FakeEtcdServer()
        live_key = f"{PREFIX}/live"
        other_key = f"{PREFIX}/other-worker"
        contested = f"{PREFIX}/contested"
        server.data[live_key] = "live-val"
        server.data[contested] = "held"

        serving = _StatefulLeaseEtcdClient(server=server)

        # First cleanup client blocks until released, then fails with timeout.
        revoke_1_started = asyncio.Event()
        release_1 = threading.Event()
        cleanup_1 = _StatefulLeaseEtcdClient(server=server)

        def slow_failing_revoke(lease_id: int) -> None:
            loop.call_soon_threadsafe(revoke_1_started.set)
            assert release_1.wait(timeout=5)
            raise cluster_storage.etcd3.exceptions.ConnectionTimeoutError()

        cleanup_1.revoke_hook = slow_failing_revoke

        # Second cleanup client blocks while caller cancels set(), then fails and closes.
        revoke_2_started = asyncio.Event()
        cleanup_2_closed = asyncio.Event()
        release_2 = threading.Event()
        cleanup_2 = _StatefulLeaseEtcdClient(server=server)

        def cancel_failing_revoke(lease_id: int) -> None:
            loop.call_soon_threadsafe(revoke_2_started.set)
            assert release_2.wait(timeout=5)
            raise cluster_storage.etcd3.exceptions.ConnectionFailedError()

        cleanup_2.revoke_hook = cancel_failing_revoke
        cleanup_2.close_hook = lambda: loop.call_soon_threadsafe(cleanup_2_closed.set)

        replacement = _StatefulLeaseEtcdClient(server=server)

        try:
            with _connect(serving, cleanup_1, cleanup_2, replacement):
                storage = Etcd3ClusterStorage(ETCD_URI, "c")
                assert (
                    await storage.set(other_key, "worker", overwrite_if_exists=True, ttl=2) is True
                )

                # Start slow revoke on contested key; another worker's expire() and get()
                # must complete on the event loop while revoke is still blocked.
                slow_set = asyncio.create_task(
                    storage.set(contested, "v", overwrite_if_exists=False, ttl=300)
                )
                await asyncio.wait_for(revoke_1_started.wait(), timeout=5)
                assert not release_1.is_set()
                assert await storage.expire(other_key, ttl=2) is True
                assert await storage.get(live_key) == "live-val"

                release_1.set()
                assert await slow_set is False
                assert cleanup_1.closed is True
                assert serving.closed is False
                assert serving.revoke_calls == []
                # Next read immediately succeeds on the untouched serving client.
                assert await storage.get(live_key) == "live-val"

                # Cancel set() mid-revoke; cleanup still closes its own client and
                # leaves the serving client intact.
                cancelled_set = asyncio.create_task(
                    storage.set(contested, "v", overwrite_if_exists=False, ttl=300)
                )
                await asyncio.wait_for(revoke_2_started.wait(), timeout=5)
                cancelled_set.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled_set
                release_2.set()
                await asyncio.wait_for(cleanup_2_closed.wait(), timeout=5)
                assert cleanup_2.closed is True
                assert serving.closed is False
                assert await storage.get(live_key) == "live-val"

                # After reconnect, no closed serving or cleanup client is retained.
                refs = [weakref.ref(serving), weakref.ref(cleanup_1), weakref.ref(cleanup_2)]
                storage.reconnect()
                assert await storage.get(live_key) == "live-val"
        finally:
            release_1.set()
            release_2.set()

        return storage, refs

    storage, refs = asyncio.run(run())
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert storage.client is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("overwrite_if_exists", [False, True])
async def test_set_retries_once_with_fresh_lease_on_not_found(
    overwrite_if_exists: bool,
) -> None:
    client = _StatefulLeaseEtcdClient([11, 22])
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key = f"{PREFIX}/worker"
        assert await storage.set(key, "v1", overwrite_if_exists=overwrite_if_exists, ttl=5) is True
        assert await storage.get(key) == "v1"
        if not overwrite_if_exists:
            assert await storage.set(key, "blocked", overwrite_if_exists=False, ttl=5) is False
            assert await storage.get(key) == "v1"

        client.expire_lease(11)
        assert await storage.get(key) is None
        assert await storage.set(key, "v2", overwrite_if_exists=overwrite_if_exists, ttl=5) is True
        assert await storage.get(key) == "v2"
        assert await storage.expire(key, ttl=5) is True
    assert client.key_leases[key] == 22
    assert client.submitted_lease_ids == [11, 11, 22]
    assert client.refreshed_lease_ids == [22]


@pytest.mark.asyncio
async def test_set_discards_rejected_lease_when_retry_also_fails() -> None:
    client = mock.MagicMock()
    client.lease.side_effect = [
        SimpleNamespace(id=11),
        SimpleNamespace(id=22),
        SimpleNamespace(id=33),
    ]
    submitted_ids: list[int] = []

    def put(key: str, value: str, lease: SimpleNamespace | None = None) -> None:
        assert lease is not None
        submitted_ids.append(lease.id)
        if lease.id in (11, 22):
            raise _LEASE_NOT_FOUND_ERROR

    client.put.side_effect = put
    client.refresh_lease.side_effect = lambda lease_id: _keepalive(
        SimpleNamespace(ID=lease_id, TTL=5)
    )
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key = f"{PREFIX}/worker"
        with pytest.raises(grpc.RpcError):
            await storage.set(key, "v1", overwrite_if_exists=True, ttl=5)
        assert await storage.expire(key, ttl=5) is False
        assert await storage.set(key, "v2", overwrite_if_exists=True, ttl=5) is True
        assert await storage.expire(key, ttl=5) is True
    assert submitted_ids == [11, 22, 33]
    client.refresh_lease.assert_called_once_with(lease_id=33)


@pytest.mark.asyncio
async def test_reconnect_preserves_live_lease_and_drops_expired_lease() -> None:
    first_client, second_client, third_client = (
        mock.MagicMock(),
        mock.MagicMock(),
        mock.MagicMock(),
    )
    lease_1, lease_2 = SimpleNamespace(id=1), SimpleNamespace(id=2)
    first_client.lease.return_value = lease_1
    second_client.refresh_lease.side_effect = lambda lease_id: _keepalive(
        SimpleNamespace(ID=lease_id, TTL=5)
    )
    third_client.refresh_lease.side_effect = lambda lease_id: _keepalive(
        SimpleNamespace(ID=lease_id, TTL=0)
    )
    third_client.lease.return_value = lease_2
    with _connect(first_client, second_client, third_client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key = f"{PREFIX}/worker"
        assert await storage.set(key, "v1", overwrite_if_exists=True, ttl=5) is True
        assert first_client.put.call_args.kwargs["lease"] is lease_1
        storage.reconnect()
        assert await storage.expire(key, ttl=5) is True
        second_client.refresh_lease.assert_called_once_with(lease_id=1)

        storage.reconnect()
        assert await storage.expire(key, ttl=5) is False
        third_client.refresh_lease.assert_called_once_with(lease_id=1)
        assert await storage.set(key, "v2", overwrite_if_exists=True, ttl=5) is True
        assert third_client.put.call_args.kwargs["lease"] is lease_2


@pytest.mark.asyncio
async def test_delete_and_non_ttl_set_clear_per_key_lease() -> None:
    client = mock.MagicMock()
    client.lease.side_effect = [
        SimpleNamespace(id=1),
        SimpleNamespace(id=2),
        SimpleNamespace(id=3),
    ]
    refresh_calls: list[int] = []

    def refresh_lease(lease_id: int) -> Iterator[SimpleNamespace]:
        refresh_calls.append(lease_id)
        return _keepalive(SimpleNamespace(ID=lease_id, TTL=5))

    client.refresh_lease.side_effect = refresh_lease
    with _connect(client):
        storage = Etcd3ClusterStorage(ETCD_URI, "c")
        key_keep, key_del, key_nottl = f"{PREFIX}/keep", f"{PREFIX}/del", f"{PREFIX}/nottl"
        assert await storage.set(key_keep, "v", overwrite_if_exists=True, ttl=5) is True
        assert await storage.set(key_del, "v", overwrite_if_exists=True, ttl=5) is True
        assert await storage.set(key_nottl, "v", overwrite_if_exists=True, ttl=5) is True

        await storage.delete(key_del)
        assert await storage.set(key_nottl, "v2", overwrite_if_exists=True, ttl=-1) is True
        assert await storage.expire(key_del, ttl=5) is False
        assert await storage.expire(key_nottl, ttl=5) is False
        assert await storage.expire(key_keep, ttl=5) is True
    assert refresh_calls == [1]


@pytest.mark.asyncio
async def test_cleanup_targets_endpoint_in_use_not_full_cluster_uri() -> None:
    serving = mock.MagicMock(spec=cluster_storage.etcd3.MultiEndpointEtcd3Client)
    serving.endpoint_in_use = SimpleNamespace(netloc="good-host:2379")
    serving.lease.return_value = SimpleNamespace(id=505)
    serving.put_if_not_exists.return_value = False
    cleanup = mock.MagicMock()

    connect_uris: list[str] = []

    def fake_connect(cluster_uri: str, **kwargs: Any) -> mock.MagicMock:
        connect_uris.append(cluster_uri)
        return serving if len(connect_uris) == 1 else cleanup

    with mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=fake_connect):
        storage = Etcd3ClusterStorage("etcd://dead-host:2379,etcd://good-host:2379", "c")
        assert (
            await storage.set(f"{PREFIX}/contested", "v", overwrite_if_exists=False, ttl=300)
            is False
        )

    assert connect_uris == [
        "etcd://dead-host:2379,etcd://good-host:2379",
        "etcd://good-host:2379",
    ]
    cleanup.revoke_lease.assert_called_once_with(505)
    cleanup.close.assert_called_once()
    serving.revoke_lease.assert_not_called()


@pytest.mark.asyncio
async def test_cancel_before_executor_starts_still_revokes_unused_lease() -> None:
    loop = asyncio.get_running_loop()
    server = _FakeEtcdServer()
    live_key = f"{PREFIX}/live"
    contested = f"{PREFIX}/contested"
    server.data[live_key] = "live-val"
    server.data[contested] = "held"

    serving = _StatefulLeaseEtcdClient(server=server)
    connected = False
    cleanup_clients: list[_StatefulLeaseEtcdClient] = []
    all_closed = asyncio.Event()

    def make_client(*args: Any, **kwargs: Any) -> _StatefulLeaseEtcdClient:
        nonlocal connected
        if not connected:
            connected = True
            return serving
        client = _StatefulLeaseEtcdClient(server=server)
        cleanup_clients.append(client)

        def on_close() -> None:
            if len(cleanup_clients) == 4 and all(c.closed for c in cleanup_clients):
                loop.call_soon_threadsafe(all_closed.set)

        client.close_hook = on_close
        return client

    blocker_started = asyncio.Event()
    release_blocker = threading.Event()

    def hold_worker() -> None:
        loop.call_soon_threadsafe(blocker_started.set)
        assert release_blocker.wait(timeout=5)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    real_run_in_executor = loop.run_in_executor

    def redirect_to_pool(
        executor: concurrent.futures.Executor | None,
        func: Callable[..., Any],
        *args: Any,
    ) -> asyncio.Future[Any]:
        return real_run_in_executor(pool if executor is None else executor, func, *args)

    try:
        with (
            mock.patch.object(loop, "run_in_executor", side_effect=redirect_to_pool),
            mock.patch.object(Etcd3ClusterStorage, "_connect", side_effect=make_client),
        ):
            storage = Etcd3ClusterStorage(ETCD_URI, "c")
            # Connect before holding the sole executor worker.
            assert await storage.get(live_key) == "live-val"

            blocker = loop.run_in_executor(None, hold_worker)
            await asyncio.wait_for(blocker_started.wait(), timeout=5)

            tasks = [
                asyncio.create_task(storage.set(contested, "v", overwrite_if_exists=False, ttl=300))
                for _ in range(4)
            ]
            # Let every caller grant its lease, see put_if_not_exists == False,
            # and enqueue its revoke on the blocked executor before cancelling.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert len(server.live_leases) == 4
            assert cleanup_clients == []

            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            assert all(isinstance(r, asyncio.CancelledError) for r in results)

            # Releasing the blocked worker must run all 4 queued revokes.
            release_blocker.set()
            await asyncio.wait_for(blocker, timeout=5)
            await asyncio.wait_for(all_closed.wait(), timeout=5)

            assert server.live_leases == {}
            assert len(cleanup_clients) == 4
            assert all(c.closed for c in cleanup_clients)
            assert serving.revoke_calls == []
            assert await storage.get(live_key) == "live-val"
    finally:
        release_blocker.set()
        pool.shutdown(wait=True)
