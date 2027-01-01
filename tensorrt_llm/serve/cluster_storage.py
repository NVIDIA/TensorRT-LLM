# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import abc
import asyncio
import contextlib
import importlib.metadata as importlib_metadata
import importlib.util
import ipaddress
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
from functools import partial, wraps
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import aiohttp
import grpc
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.coordinator_auth import (MAX_REQUEST_BODY_BYTES,
                                                 MAX_TARGET_BYTES,
                                                 VERIFIED_HEADER,
                                                 CoordinatorAuthError,
                                                 CoordinatorSession)
from tensorrt_llm.serve.record_signing import (RECORD_SIGNATURE_FIELD,
                                               sign_record, signature_matches)

# Response header set on HTTP cluster storage routes served from a public
# OpenAIDisaggServer port (single-process or fleet relay), distinguishing them
# from an unauthenticated direct CoordinatorServer port.
PUBLIC_STORAGE_HEADER = "x-trtllm-public-cluster-storage"
# Fixed overhead for "/expire?key=&ttl=<int>" plus the percent-encoded worker
# key suffix beyond cluster_name (up to 3 * MAX_KEY_BYTES).
_HTTP_TARGET_OVERHEAD_BYTES = 64


def is_loopback_host(host: Optional[str]) -> bool:
    if not isinstance(host, str) or not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_http_cluster_storage_scope(cluster_uri: str,
                                        server_host: str) -> None:
    parsed_uri = urlparse(cluster_uri)
    if parsed_uri.scheme not in ("http", "https"):
        return
    if is_loopback_host(parsed_uri.hostname) and is_loopback_host(server_host):
        return
    raise ValueError(
        "HTTP cluster storage is only supported for loopback-only "
        "disaggregated serving. Use a loopback disagg_cluster.cluster_uri and "
        "hostname, or use etcd for cluster storage.")


def _find_module_file_in_distribution(dist, module_name: str):
    module_path = module_name.replace(".", "/")
    candidates = (f"{module_path}/__init__.py", f"{module_path}.py")
    for dist_file in dist.files or []:
        dist_file_str = str(dist_file)
        if dist_file_str.endswith(candidates):
            return dist.locate_file(dist_file)
    return None


def load_module_from_distribution(dist_name: str, module_name: str):
    dist = importlib_metadata.distribution(dist_name)

    module_file = _find_module_file_in_distribution(dist, module_name)
    if not module_file:
        raise ModuleNotFoundError(
            f"{module_name} not found in distribution {dist_name}")

    load_name = module_name
    spec = importlib.util.spec_from_file_location(load_name, module_file)
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not create a module spec for {module_name} in {dist_name}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[load_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(load_name, None)
        raise
    return module


# pyectd and etcd-sdk-python both have package name "pyetcd", we need to find the correct one
# by distribution name
etcd3 = load_module_from_distribution("etcd-sdk-python", "pyetcd")
REGISTRY_IO_ERRORS = (OSError, grpc.RpcError, etcd3.Etcd3Exception)


class StorageItem(BaseModel):
    key: str
    value: Optional[str] = ""
    expire_time: Optional[int] = -1
    ttl: Optional[int] = -1
    overwrite_if_exists: Optional[bool] = False


class WatchEventType(IntEnum):
    SET = 0
    DELETE = 1


@dataclass
class WatchEvent:
    storage_item: StorageItem
    event_type: WatchEventType


class WatchEventQueue:

    def __init__(self, key_prefixes: List[str]):
        self.key_prefixes = key_prefixes
        self.events = asyncio.Queue()

    async def drain(self):
        events = []
        event = await self.events.get()
        events.append(event)
        while not self.events.empty():
            event = self.events.get_nowait()
            events.append(event)
        self.events.task_done()
        return events

    async def add_events(self, events: List[WatchEvent]):
        loop = asyncio.get_event_loop()
        for event in events:
            self.events.put_nowait(event)
        loop.call_soon_threadsafe(lambda: None)


class MergedWatchEventQueue(WatchEventQueue):
    """Changes under a watched prefix, merged per key until the consumer drains them.

    The consumer needs the latest state of each key, not every value in between. A
    later change of a key replaces its pending event, and a key removed before the
    consumer saw it leaves no event. The queue therefore holds at most one event per
    stored record, plus one removal per record the consumer has seen, however far the
    consumer falls behind.

    Events may be put from a thread other than the consumer's, for example by a
    storage server that runs its own event loop.
    """

    def __init__(self, key_prefixes: List[str]):
        super().__init__(key_prefixes)
        self._lock = threading.Lock()
        self._pending: "OrderedDict[str, WatchEvent]" = OrderedDict()
        # Keys whose last drained event was a SET.
        self._delivered: set[str] = set()
        self._changed = asyncio.Event()
        # The event loop of the waiting consumer.
        self._consumer_loop: Optional[asyncio.AbstractEventLoop] = None
        # Whether a cross-thread call_soon_threadsafe wakeup is already queued.
        self._wake_scheduled = False

    def _signal_from_loop(self) -> None:
        with self._lock:
            self._wake_scheduled = False
        self._changed.set()

    def _merge_event_locked(self, event: WatchEvent) -> None:
        key = event.storage_item.key
        self._pending.pop(key, None)
        if event.event_type == WatchEventType.SET or key in self._delivered:
            self._pending[key] = event

    def _prepare_notify_locked(
        self, ) -> Tuple[bool, Optional[asyncio.AbstractEventLoop]]:
        consumer_loop = self._consumer_loop
        if consumer_loop is None:
            return False, None
        if consumer_loop.is_closed():
            self._consumer_loop = None
            self._wake_scheduled = False
            return False, None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if consumer_loop is running_loop:
            return True, None
        if self._wake_scheduled:
            return False, None
        self._wake_scheduled = True
        return False, consumer_loop

    def _finish_notify(
        self,
        same_loop: bool,
        notify_loop: Optional[asyncio.AbstractEventLoop],
    ) -> None:
        if same_loop:
            self._changed.set()
            return
        if notify_loop is None:
            return
        try:
            notify_loop.call_soon_threadsafe(self._signal_from_loop)
        except RuntimeError:
            with self._lock:
                if self._consumer_loop is notify_loop:
                    self._consumer_loop = None
                self._wake_scheduled = False

    def put_event(self, event: WatchEvent) -> None:
        with self._lock:
            self._merge_event_locked(event)
            same_loop, notify_loop = self._prepare_notify_locked()
        self._finish_notify(same_loop, notify_loop)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    async def drain(self):
        while True:
            with self._lock:
                self._consumer_loop = asyncio.get_running_loop()
                self._wake_scheduled = False
                events = list(self._pending.values())
                self._pending.clear()
                for event in events:
                    if event.event_type == WatchEventType.SET:
                        self._delivered.add(event.storage_item.key)
                    else:
                        self._delivered.discard(event.storage_item.key)
                if not events:
                    self._changed.clear()
            if events:
                return events
            await self._changed.wait()

    async def add_events(self, events: List[WatchEvent]):
        """Queue events of records that the consumer already knows, such as existing ones.

        A later removal of such a record is then queued too, even before the consumer
        drains these events. Snapshot marking and merging happen atomically under
        ``_lock`` so a concurrent DELETE cannot be overwritten by a stale SET.
        """
        if not events:
            return
        with self._lock:
            for event in events:
                if event.event_type == WatchEventType.SET:
                    self._delivered.add(event.storage_item.key)
                self._merge_event_locked(event)
            same_loop, notify_loop = self._prepare_notify_locked()
        self._finish_notify(same_loop, notify_loop)


class ClusterStorage(abc.ABC):

    def __init__(self, cluster_uri: str, cluster_name: str):
        ...

    # start the storage, if it's already started, do nothing
    async def start(self):
        ...

    # stop the storage, if it's already stopped, do nothing
    async def stop(self):
        ...

    # set the key with the value; return False if the key already exists and overwrite_if_exists
    # is False, or if the storage refuses the record (for example over a size or count limit)
    async def set(self,
                  key: str,
                  value: str,
                  overwrite_if_exists=False,
                  ttl: int = -1) -> bool:
        ...

    async def expire(self, key: str, ttl: int) -> bool:
        """Refresh ``key``'s TTL.

        Returns True when the registration was refreshed and False when the
        caller must re-register it via ``set()``. ``ttl`` is the duration in
        seconds; the etcd backend keeps the TTL granted at ``set()`` time and
        checks whether the cached lease is still alive rather than reading
        ``key`` on every heartbeat.
        """
        ...

    # get the value of the key, return None if the key does not exist or is expired
    async def get(self, key: str) -> str:
        ...

    # delete the key, return True if the key is deleted, False otherwise
    async def delete(self, key: str) -> bool:
        ...

    # watch the key prefix, return the watch event queue
    async def watch(self, key_prefix: str) -> WatchEventQueue:
        ...

    # unwatch the key prefix, if the key prefix is not in the watch list, raise a KeyError
    async def unwatch(self, key_prefix: str) -> None:
        ...

    # get the value of the key prefix, return the dict of key and value
    # if keys_only is True, the value will be empty string
    async def get_prefix(self,
                         key_prefix: str,
                         keys_only: bool = False) -> Dict[str, str]:
        ...


def create_cluster_storage(cluster_uri, cluster_name, **kwargs):
    if cluster_uri.startswith("http://") or cluster_uri.startswith("https://"):
        return HttpClusterStorageServer(cluster_uri, cluster_name, **kwargs)
    elif cluster_uri.startswith("etcd://"):
        return _create_etcd_storage(cluster_uri, cluster_name, **kwargs)
    raise ValueError(f"Invalid cluster storage URI: {cluster_uri}")


def create_cluster_storage_client(cluster_uri,
                                  cluster_name,
                                  internal_request_auth_key=None,
                                  **kwargs):
    if cluster_uri.startswith("http://") or cluster_uri.startswith("https://"):
        return HttpClusterStorageClient(
            cluster_uri,
            cluster_name,
            internal_request_auth_key=internal_request_auth_key,
            **kwargs)
    elif cluster_uri.startswith("etcd://"):
        return _create_etcd_storage(cluster_uri, cluster_name, **kwargs)
    raise ValueError(f"Invalid cluster storage URI: {cluster_uri}")


def _create_etcd_storage(cluster_uri: str, cluster_name: str,
                         **kwargs) -> "Etcd3ClusterStorage":
    """Create an etcd storage once its TLS files are readable.

    The storage reads the files when it connects, on its first call; checking them here
    reports a wrong path when the server starts.
    """
    for name in ("ca_cert", "cert_key", "cert_cert"):
        path = kwargs.get(name)
        if path is not None and not (os.path.isfile(path)
                                     and os.access(path, os.R_OK)):
            raise ValueError(
                f"disagg_cluster {name} is not a readable file: {path!r}")
    return Etcd3ClusterStorage(cluster_uri, cluster_name, **kwargs)


# All Http endpoints return {"result": <result>} and status code 400
# if result is False or None, 200 otherwise
def jsonify(f, *, public: bool = False):

    @wraps(f)
    async def wrapper(*args, **kwargs):
        result = await f(*args, **kwargs)
        headers = {PUBLIC_STORAGE_HEADER: "1"} if public else None
        return JSONResponse({"result": result},
                            status_code=200 if result else 400,
                            headers=headers)

    return wrapper


def validate_http_cluster_name(cluster_name: object) -> int:
    """Validate ``cluster_name`` fits authenticated HTTP target and body bounds.

    Returns the UTF-8 byte length of ``str(cluster_name)``.
    """
    name = str(cluster_name)
    try:
        name_bytes = len(name.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ValueError(
            "disagg_cluster.cluster_name is not valid UTF-8") from error
    max_encoded_name = (MAX_TARGET_BYTES -
                        3 * HttpClusterStorageServer.MAX_KEY_BYTES -
                        _HTTP_TARGET_OVERHEAD_BYTES)
    encoded_len = len(quote(name, safe=""))
    if encoded_len > max_encoded_name:
        raise ValueError(
            f"disagg_cluster.cluster_name encodes to {encoded_len} bytes, "
            f"exceeding the {max_encoded_name}-byte limit required to fit "
            f"HTTP cluster storage requests within MAX_TARGET_BYTES ({MAX_TARGET_BYTES})"
        )
    max_body = (6 * (HttpClusterStorageServer.MAX_KEY_BYTES + name_bytes +
                     HttpClusterStorageServer.MAX_VALUE_BYTES) + 1024)
    if max_body > MAX_REQUEST_BODY_BYTES:
        raise ValueError(
            f"disagg_cluster.cluster_name ({name_bytes} UTF-8 bytes) makes "
            f"maximum /set bodies ({max_body} bytes) exceed "
            f"MAX_REQUEST_BODY_BYTES ({MAX_REQUEST_BODY_BYTES})")
    return name_bytes


def key_time():
    return time.monotonic()


async def read_body_within(request: Request, limit: int) -> Optional[bytes]:
    """Return the request body, or None once it exceeds ``limit`` bytes.

    Reading stops at the first byte past the limit, or before reading when the
    declared Content-Length is already over it.
    """
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > limit:
        return None
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return None
    return bytes(body)


def _exceeds_utf8_bytes(text: str, limit: int) -> bool:
    """Whether ``text`` is not UTF-8 text of at most ``limit`` bytes.

    A string can hold lone surrogates, which UTF-8 cannot encode.
    """
    if len(text) > limit:
        return True
    if text.isascii():
        return False
    try:
        return len(text.encode("utf-8")) > limit
    except UnicodeEncodeError:
        return True


class HttpClusterStorageServer(ClusterStorage):

    # Granularity at which the expiry sweep samples the event loop.
    _OUTAGE_SAMPLE_SEC = 0.1

    # Each record describes a worker in a few hundred bytes. Bound both the
    # individual record and the number retained by this process; existing
    # workers can renew at capacity. Worker keys embed the configured cluster
    # name, so keys may exceed MAX_KEY_BYTES by its length.
    MAX_RECORDS = 4096
    MAX_KEY_BYTES = 1024
    MAX_VALUE_BYTES = 4 << 10

    def __init__(self,
                 cluster_uri,
                 cluster_name,
                 server: FastAPI = None,
                 **kwargs):
        # Worker keys embed the cluster name as get_worker_key_prefix formats it.
        self._cluster_name_bytes = validate_http_cluster_name(cluster_name)
        self._storage = {}
        self._lock = asyncio.Lock()
        self._watch_handles: Dict[str, MergedWatchEventQueue] = {}
        self._watch_lock = asyncio.Lock()
        self._check_expired_task = None
        self._check_expired_interval = 1  # in seconds
        # Total time this event loop was unable to serve requests, excluded
        # from the clock TTLs are measured on (see _service_now).
        self._unserviceable_sec = 0.0
        self._outage_sample_deadline: Optional[float] = None
        if server:
            self.add_routes(server)

    def _settle_outage_sample(self, now: float) -> None:
        """Account for an overdue event-loop probe exactly once.

        Re-arm rather than disarm: the sampling task cannot re-arm until the
        loop gives it a turn, and everything else already queued runs first.
        Clearing the deadline here would leave that window unmeasured, so a
        second handler blocking back-to-back with the first is charged to TTL
        and expires a live worker. Arming the next sample from ``now`` keeps
        the accounting continuous; ``_sleep_counting_outage`` overwrites this
        deadline with its own the moment it does get a turn.
        """
        deadline = self._outage_sample_deadline
        if deadline is None or now < deadline:
            return
        self._unserviceable_sec += now - deadline
        self._outage_sample_deadline = now + self._OUTAGE_SAMPLE_SEC

    def _service_now(self) -> float:
        """Monotonic time minus however long this loop could not serve requests.

        Workers refresh their TTL over ``/expire`` on this very event loop, so
        while the loop is blocked their refreshes sit unread rather than
        arriving late. Charging that time to a key expires a live worker for
        the storage's own outage: the coordinator evicts it from the routers
        and requests routed there fail. A worker that really stopped refreshing
        still expires, because the clock only pauses while nobody could have
        been served.
        """
        now = key_time()
        # A queued request may run before the sleeping expiry task resumes.
        # Settle its overdue probe here so no TTL operation can observe the
        # stale service clock in that scheduling window.
        self._settle_outage_sample(now)
        return now - self._unserviceable_sec

    def max_request_bytes(self) -> int:
        """Return the largest /set body a record within the limits can take.

        Every UTF-8 byte of the key and value may be a six-character JSON
        escape; 1 KiB covers the other fields.
        """
        return 6 * (self.MAX_KEY_BYTES + self._cluster_name_bytes +
                    self.MAX_VALUE_BYTES) + 1024

    async def _set_from_request(self,
                                request: Request,
                                *,
                                public: bool = False) -> JSONResponse:
        """POST /set, refusing a body larger than any record before reading all of it."""
        headers = {PUBLIC_STORAGE_HEADER: "1"} if public else None
        limit = self.max_request_bytes()
        body = await read_body_within(request, limit)
        if body is None:
            logger.warning_once(
                f"Cluster storage refused a request body over {limit} bytes",
                key="cluster_storage_request_bytes")
            return JSONResponse({"result": False},
                                status_code=413,
                                headers=headers)
        try:
            storage_item = StorageItem.model_validate_json(body)
        except ValidationError:
            return JSONResponse({"result": False},
                                status_code=422,
                                headers=headers)
        return await jsonify(self._set, public=public)(storage_item)

    def add_routes(self, server: FastAPI, *, public: bool = False):

        async def _set_handler(request: Request) -> JSONResponse:
            return await self._set_from_request(request, public=public)

        server.add_api_route("/set", _set_handler, methods=["POST"])
        server.add_api_route("/get",
                             jsonify(self.get, public=public),
                             methods=["GET"])
        server.add_api_route("/delete",
                             jsonify(self.delete, public=public),
                             methods=["DELETE"])
        server.add_api_route("/expire",
                             jsonify(self.expire, public=public),
                             methods=["GET"])
        server.add_api_route("/get_prefix",
                             jsonify(self.get_prefix, public=public),
                             methods=["GET"])

    async def start(self):
        if self._check_expired_task:
            return
        self._check_expired_task = asyncio.create_task(self._check_expired())

    async def stop(self):
        if self._check_expired_task:
            self._check_expired_task.cancel()
            self._check_expired_task = None
            self._outage_sample_deadline = None

    async def set(self,
                  key: str,
                  value: str,
                  overwrite_if_exists: bool = False,
                  ttl: int = -1) -> bool:
        storage_item = StorageItem(key=key,
                                   value=value,
                                   overwrite_if_exists=overwrite_if_exists,
                                   ttl=ttl)
        return await self._set(storage_item)

    async def _set(self, storage_item: StorageItem) -> bool:
        key = storage_item.key
        value = storage_item.value or ""
        max_key_bytes = self.MAX_KEY_BYTES + self._cluster_name_bytes
        if _exceeds_utf8_bytes(key, max_key_bytes):
            logger.warning_once(
                "Cluster storage refused a key that is not UTF-8 text of at "
                f"most {max_key_bytes} bytes",
                key="cluster_storage_key_bytes")
            return False
        if _exceeds_utf8_bytes(value, self.MAX_VALUE_BYTES):
            logger.warning_once(
                "Cluster storage refused a value that is not UTF-8 text of at "
                f"most {self.MAX_VALUE_BYTES} bytes",
                key="cluster_storage_value_bytes")
            return False
        ttl = storage_item.ttl
        async with self._lock:
            if key in self._storage:
                if not storage_item.overwrite_if_exists:
                    return False
            elif len(self._storage) >= self.MAX_RECORDS:
                logger.warning_once(
                    "Cluster storage refused a new record: it holds "
                    f"{self.MAX_RECORDS} records",
                    key="cluster_storage_records")
                return False
            # The expiry follows this storage's clock, so an expire_time sent by
            # the client is not kept.
            storage_item.expire_time = (self._service_now() +
                                        ttl if ttl and ttl > 0 else -1)
            self._storage[key] = storage_item
            await self._notify_watch_event(key, storage_item,
                                           WatchEventType.SET)
            return True

    async def get(self, key: str) -> str:
        async with self._lock:
            if key in self._storage:
                item = self._storage[key]
                now = self._service_now()
                if item.expire_time < 0 or item.expire_time > now:
                    return item.value
                else:
                    await self._notify_watch_event(key, item,
                                                   WatchEventType.DELETE)
                    self._storage.pop(key)
            return None

    async def expire(self, key: str, ttl: int) -> bool:
        async with self._lock:
            if key in self._storage:
                self._storage[key].expire_time = self._service_now() + int(ttl)
                return True
            return False

    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key in self._storage:
                storage_item = self._storage[key]
                await self._notify_watch_event(key, storage_item,
                                               WatchEventType.DELETE)
                self._storage.pop(key)
                return True
            return False

    async def get_prefix(self,
                         key_prefix: str,
                         keys_only: bool = False) -> Dict[str, str]:
        async with self._lock:
            current_time = key_time()
            return {
                k: "" if keys_only else v.value
                for k, v in self._storage.items()
                if k.startswith(key_prefix) and (
                    v.expire_time < 0 or v.expire_time > current_time)
            }

    async def watch(self, key_prefix: str) -> MergedWatchEventQueue:
        async with self._watch_lock:
            if key_prefix in self._watch_handles:
                logger.debug(
                    f"Watch handle for key prefix {key_prefix} already exists, skip"
                )
            else:
                self._watch_handles[key_prefix] = MergedWatchEventQueue(
                    key_prefixes=[key_prefix])
            return self._watch_handles[key_prefix]

    async def unwatch(self, key_prefix: str) -> None:
        async with self._watch_lock:
            if key_prefix in self._watch_handles:
                self._watch_handles.pop(key_prefix)
            else:
                raise KeyError(
                    f"Key prefix {key_prefix} not in watch list, {self._watch_handles.keys()}"
                )

    async def _notify_watch_event(self, key, storage_item: StorageItem,
                                  event_type: WatchEventType):
        loop = asyncio.get_event_loop()
        async with self._watch_lock:
            for watch_key, handle in self._watch_handles.items():
                if key.startswith(watch_key):
                    # update queue immediately and wake up the event loop
                    handle.put_event(WatchEvent(storage_item, event_type))
                logger.info(
                    f"Notifying watch event for watch key {watch_key} with type {event_type}"
                )
            loop.call_soon_threadsafe(lambda: None)
        logger.info(
            f"Notified watch event for key {key} with type {event_type}")

    async def _sleep_counting_outage(self, duration: float) -> None:
        """Sleep, accumulating however long the loop overran its own timers.

        Sliced rather than one long sleep: a single sleep only reveals lateness
        after its own deadline, so a block that started mid-sleep is credited
        short by however far in it began. Crediting happens here, in the sweep's
        own task, because a separate prober and the sweep would both be ready
        when the loop resumes and the sweep could reap first.
        """
        remaining = duration
        while remaining > 0:
            slice_sec = min(self._OUTAGE_SAMPLE_SEC, remaining)
            before = key_time()
            self._outage_sample_deadline = before + slice_sec
            await asyncio.sleep(slice_sec)
            self._settle_outage_sample(key_time())
            remaining -= slice_sec

    async def _check_expired(self):
        while True:
            await self._sleep_counting_outage(self._check_expired_interval)
            try:
                before_len = len(self._storage)
                current_time = self._service_now()
                async with self._lock:
                    kv_to_delete = {
                        k: v
                        for k, v in self._storage.items()
                        if v.expire_time > 0 and v.expire_time < current_time
                    }
                    for k in kv_to_delete.keys():
                        self._storage.pop(k)
                for k, v in kv_to_delete.items():
                    await self._notify_watch_event(k, v, WatchEventType.DELETE)
                if len(kv_to_delete) > 0:
                    logger.debug(
                        f"Checked expired, {before_len} -> {len(self._storage)}, keys to delete: {kv_to_delete.keys()}"
                    )
            except Exception as e:
                logger.error(f"Error checking expired: {e}")


# What a request of the HTTP storage client can fail with. aiohttp's timeouts
# raise asyncio.TimeoutError, which is an OSError only from Python 3.11.
_REQUEST_ERRORS = (aiohttp.ClientError, OSError, asyncio.TimeoutError)


class HttpClusterStorageClient(ClusterStorage):
    """Client of an HTTP cluster storage, such as the one a coordinator hosts.

    With ``internal_request_auth_key``, the client signs its requests like a fleet
    worker, since a coordinator with that key answers only signed requests.
    """

    def __init__(self,
                 cluster_uri,
                 cluster_name,
                 internal_request_auth_key=None,
                 **kwargs):
        validate_http_cluster_name(cluster_name)
        self._session = CoordinatorSession(
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)),
            internal_request_auth_key)
        self._cluster_uri = cluster_uri if cluster_uri.startswith(
            "http") else f"http://{cluster_uri}"
        self._cluster_name = cluster_name

    def __del__(self):
        session = getattr(self, "_session", None)
        if session is None:
            return
        try:
            if asyncio.get_event_loop():
                asyncio.run_coroutine_threadsafe(session.close(),
                                                 asyncio.get_event_loop())
        except RuntimeError:
            pass

    def _url_for(self, endpoint: str) -> str:
        return f"{self._cluster_uri}/{endpoint}"

    def _check_auth(self, resp: aiohttp.ClientResponse) -> None:
        """Raise CoordinatorAuthError on auth mismatch or ValueError on static 413/414 limits."""
        if resp.status == 401:
            raise CoordinatorAuthError(
                f"The cluster storage at {self._cluster_uri} refused a request of "
                "this worker: set the same internal_request_auth_key on this worker "
                "and on the server that hosts the storage")
        if resp.status in (413, 414):
            raise ValueError(
                f"The cluster storage at {self._cluster_uri} rejected a request "
                f"with HTTP {resp.status} for cluster_name {self._cluster_name!r}: "
                "the request exceeds static coordinator body or target limits")
        if (resp.status == 200 and self._session.signs_requests
                and VERIFIED_HEADER not in resp.headers
                and PUBLIC_STORAGE_HEADER not in resp.headers):
            raise CoordinatorAuthError(
                f"The cluster storage at {self._cluster_uri} does not check "
                "internal_request_auth_key: set the same key on the coordinator"
            )

    async def _post_json(self,
                         endpoint: str,
                         data: StorageItem,
                         headers: dict = {},
                         ignore_result: bool = False) -> bool:
        headers = {**headers, "Content-Type": "application/json"}
        try:
            # A signed request takes its body as bytes.
            async with self._session.post(
                    self._url_for(endpoint),
                    headers=headers,
                    data=json.dumps(data.model_dump()).encode()) as resp:
                self._check_auth(resp)
                if resp.status == 200:
                    reply = await resp.json()
                    return reply.get("result") if not ignore_result else True
                return None
        except _REQUEST_ERRORS as e:
            logger.warning(f"Failed to post {endpoint}, error: {e}")
            return False

    async def _get(self,
                   endpoint: str,
                   ignore_result: bool = False,
                   **kwargs) -> bool:
        try:
            async with self._session.get(self._url_for(endpoint),
                                         params=kwargs) as resp:
                self._check_auth(resp)
                if resp.status == 200:
                    json = await resp.json()
                    return json.get("result") if not ignore_result else True
                return None if not ignore_result else False
        except _REQUEST_ERRORS as e:
            logger.warning(f"Failed to get {endpoint}, error: {e}")
            return False

    async def set(self,
                  key: str,
                  value: str,
                  overwrite_if_exists: bool = False,
                  ttl: int = -1) -> bool:
        storage_item = StorageItem(key=key,
                                   value=value,
                                   overwrite_if_exists=overwrite_if_exists,
                                   ttl=ttl)
        return await self._post_json("set", storage_item, ignore_result=True)

    async def expire(self, key: str, ttl: int) -> bool:
        return await self._get("expire",
                               key=key,
                               ttl=str(ttl),
                               ignore_result=True)

    async def get(self, key: str) -> str:
        return await self._get("get", key=key)

    async def get_prefix(self,
                         key_prefix: str,
                         keys_only: bool = False) -> Dict[str, str]:
        return await self._get("get_prefix",
                               key_prefix=key_prefix,
                               keys_only=int(keys_only))

    async def delete(self, key: str) -> bool:
        try:
            async with self._session.delete(self._url_for("delete"),
                                            params={"key": key}) as resp:
                self._check_auth(resp)
                return resp.status == 200
        except _REQUEST_ERRORS as e:
            logger.warning(f"Failed to delete key {key}, error: {e}")
            return False

    async def watch(self, key_prefix: str) -> WatchEventQueue:
        raise NotImplementedError(
            "Watch functionality not implemented for HTTP client")

    async def unwatch(self, key_prefix: str) -> None:
        raise NotImplementedError(
            "Unwatch functionality not implemented for HTTP client")


def _ignore_record(key: object, reason: str) -> None:
    """Warn, once per record and reason, that a record is skipped."""
    message = f"Ignoring cluster record {key!r}: {reason}"
    logger.warning_once(message, key=message)


def _decode_key(raw_key: bytes) -> Optional[str]:
    """The key of a stored record, or None if it is not valid UTF-8."""
    try:
        return raw_key.decode("utf-8")
    except UnicodeDecodeError:
        _ignore_record(raw_key, "its key is not valid UTF-8")
        return None


# Returns the value of the record stored under a key, or None if it is not valid.
_DecodeRecord = Callable[[str, bytes], Optional[str]]
_AvailabilityCallback = Callable[[dict[str, str] | None], None]


class Etcd3WatchEventQueue(WatchEventQueue):
    """Events of an etcd watch, queued on the event loop that created the queue.

    The queue outlives the watch stream that fills it: when a stream ends, the
    storage watches on a new stream and queues the changes made meanwhile. Only
    changes that the consumer has not seen are queued.
    """

    def __init__(self, key_prefix: str, decode_record: _DecodeRecord,
                 on_stream_end: Callable[["Etcd3WatchEventQueue", int], None],
                 loop: asyncio.AbstractEventLoop) -> None:
        self.key_prefix = key_prefix
        self.events = asyncio.Queue()
        # Number of the watch stream that fills the queue; events and the end
        # of an earlier stream are ignored.
        self.stream = 0
        self.stream_ended = False
        self.restart_task: Optional[asyncio.Task] = None
        self._cancel_event: Optional[Callable[[], None]] = None
        self._decode_record = decode_record
        self._on_stream_end = on_stream_end
        self._loop = loop
        # Value of each key as last queued for the consumer.
        self._values: Dict[str, str] = {}
        self._availability_callback: _AvailabilityCallback | None = None
        self._available = False
        # Known keys whose most recent PUT did not verify. Legacy event consumers
        # ignore these PUTs, but their old values no longer qualify for a snapshot.
        self._invalid_keys: set[str] = set()

    @property
    def observes_availability(self) -> bool:
        return self._availability_callback is not None

    def set_availability_callback(
            self, callback: _AvailabilityCallback | None) -> None:
        """Observe verified snapshots on this loop, independently of the event queue.

        A new observer starts unavailable (None). A revision-bound read and watch
        establish the first snapshot. Later snapshots include each batch of changes;
        the observer receives None again as soon as its stream is known to be down.
        """
        self._availability_callback = callback
        self._available = False
        if callback is not None:
            callback(None)
            self.connection_lost()

    def connection_lost(self) -> None:
        """Invalidate an observed snapshot without waiting for the client's end callback."""
        if self.observes_availability:
            self._on_stream_end(self, self.stream)

    def set_available(self, available: bool) -> None:
        if self._availability_callback is not None and self._available != available:
            self._available = available
            self._availability_callback(self._snapshot() if available else None)

    def _snapshot(self) -> dict[str, str]:
        return {
            key: value
            for key, value in self._values.items()
            if key not in self._invalid_keys
        }

    def cancel_event(self) -> None:
        """Cancel the current watch stream on the client that owns it."""
        cancel, self._cancel_event = self._cancel_event, None
        if cancel is None:
            return
        try:
            cancel()
        except (etcd3.Etcd3Exception, grpc.RpcError, ValueError) as e:
            logger.debug(f"Could not cancel the etcd watch of "
                         f"{self.key_prefix!r}: {_describe_error(e)}")

    def set_cancel_event(self, cancel_event: Callable[[], None]) -> None:
        self._cancel_event = cancel_event

    def __del__(self):
        self.cancel_event()

    def add_events_from_resp(self, stream: int, watch_resp) -> None:
        """Watch callback of stream ``stream``, run on the etcd watch thread.

        The etcd client passes an exception or None instead of a response when
        the stream ends. Records that are not valid are skipped.
        """
        if watch_resp is None or isinstance(watch_resp, Exception):
            self._call_soon(self._on_stream_end, self, stream)
            return
        events = []
        for event in watch_resp.events:
            # Event type is not in public interface of etcd3
            event_type = WatchEventType.SET if "Put" in event.__class__.__name__ else WatchEventType.DELETE
            key = _decode_key(event.key)
            if key is None:
                continue
            value = ""
            if event_type == WatchEventType.SET:
                value = self._decode_record(key, event.value)
            events.append(
                WatchEvent(storage_item=StorageItem(key=key, value=value),
                           event_type=event_type))
        self._call_soon(self._queue_stream_events, stream, events)

    async def add_events(self, events: List[WatchEvent]) -> None:
        """Queue events that the caller read itself, such as the records present when watching starts."""
        if self._availability_callback is not None:
            raise RuntimeError(
                "An observed watch reads its own initial records")
        self._queue(events)

    def resync(self, records: Dict[str, str]) -> None:
        """Queue the changes from what the consumer has seen to ``records``, the current records.

        Removals come first: when a worker came back on the same address under a new key, a
        consumer that keys workers by address then removes the old record before adding the new.
        """
        self._invalid_keys.clear()
        events = [
            WatchEvent(storage_item=StorageItem(key=key),
                       event_type=WatchEventType.DELETE)
            for key in self._values if key not in records
        ] + [
            WatchEvent(storage_item=StorageItem(key=key, value=value),
                       event_type=WatchEventType.SET)
            for key, value in records.items()
        ]
        self._queue(events)

    def _call_soon(self, callback: Callable[..., None], *args: object) -> None:
        """Run ``callback`` on the event loop of the queue; called on the etcd watch thread."""
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            # The event loop is closed, so nobody reads this queue any more.
            pass

    def _queue_stream_events(self, stream: int,
                             events: List[WatchEvent]) -> None:
        """Queue the events of watch stream ``stream`` unless a later stream replaced it."""
        if stream == self.stream:
            self._queue(events, from_stream=True)

    def _queue(self,
               events: List[WatchEvent],
               from_stream: bool = False) -> None:
        """Queue the events that change what the consumer has seen; runs on the event loop."""
        changed = False
        for event in events:
            key, value = event.storage_item.key, event.storage_item.value
            if from_stream and event.event_type == WatchEventType.SET and value is None:
                if (self._availability_callback is not None
                        and key in self._values
                        and key not in self._invalid_keys):
                    self._invalid_keys.add(key)
                    changed = True
                continue
            if key in self._invalid_keys:
                self._invalid_keys.remove(key)
                changed = True
            if event.event_type == WatchEventType.SET:
                if self._values.get(key) == value:
                    continue
                self._values[key] = value
            elif self._values.pop(key, None) is None:
                # A record that was never queued, for example one without a
                # valid signature, has nothing to remove.
                continue
            self.events.put_nowait(event)
            changed = True
        if changed and self._available and self._availability_callback is not None:
            self._availability_callback(self._snapshot())


# Details of the INVALID_ARGUMENT errors with which etcd rejects a login token
# that was valid before; the etcd Go client logs in again on these as well.
_REJECTED_TOKEN_DETAILS = frozenset({
    "etcdserver: revision of auth store is old",
    "etcdserver: user name is empty",
})


def _rejects_token(error: grpc.RpcError) -> bool:
    """Whether etcd answered with ``error`` because it no longer accepts the login token."""
    code = error.code()
    return code == grpc.StatusCode.UNAUTHENTICATED or (
        code == grpc.StatusCode.INVALID_ARGUMENT
        and error.details() in _REJECTED_TOKEN_DETAILS)


def _write_not_applied(storage: "Etcd3ClusterStorage",
                       error: grpc.RpcError) -> bool:
    """Whether etcd definitively rejected a KV write before applying it."""
    code = error.code()
    if code == grpc.StatusCode.PERMISSION_DENIED:
        return True
    if code == grpc.StatusCode.INVALID_ARGUMENT:
        return not (storage.logs_in and _rejects_token(error))
    return False


def _describe_error(error: Exception) -> str:
    """Describe ``error`` for a log message.

    A gRPC error is described by its status and details, and an OS error by its message,
    which names the file.
    """
    if isinstance(error, grpc.RpcError):
        return f"{error.code().name}: {error.details()}"
    if isinstance(error, OSError):
        return f"{type(error).__name__}: {error}"
    return repr(error)


def handle_etcd_error(return_on_error: bool | None):

    def decorator(f):

        async def wrap(*args, **kwargs):
            storage = args[0]
            try:
                await storage.connect()
            except REGISTRY_IO_ERRORS as e:
                logger.warning(
                    f"Could not connect to etcd in {f.__name__}, trying again "
                    f"on the next call: {_describe_error(e)}")
                return return_on_error
            try:
                return await f(*args, **kwargs)
            except etcd3.Etcd3Exception as e:
                logger.error(f"Etcd3 error in {f.__name__}: {e}")
                return return_on_error
            except ValueError:
                logger.error(f"Etcd client value error in {f.__name__}")
                storage.reconnect()
                return return_on_error
            except grpc.RpcError as e:
                if not storage.logs_in or not _rejects_token(e):
                    raise
                logger.warning(
                    f"Etcd rejected the login token in {f.__name__}, logging "
                    f"in again on the next call: {_describe_error(e)}")
                storage.reconnect()
                return return_on_error

        return wrap

    return decorator


# Delay before watching again after a failed attempt, doubled up to the maximum.
_WATCH_RETRY_MIN_SEC = 1
_WATCH_RETRY_MAX_SEC = 10


class Etcd3ClusterStorage(ClusterStorage):

    @staticmethod
    def _connect(
            cluster_uri: str,
            user: Optional[str] = None,
            password: Optional[str] = None,
            ca_cert: Optional[str] = None,
            cert_key: Optional[str] = None,
            cert_cert: Optional[str] = None) -> etcd3.MultiEndpointEtcd3Client:
        logger.info(f"Connecting to {cluster_uri}")
        credentials = None if ca_cert is None else etcd3.Etcd3Client.get_secure_creds(
            ca_cert, cert_key, cert_cert)
        endpoints = []
        for url in cluster_uri.split(","):
            parsed_url = urlparse(url)
            endpoints.append(
                etcd3.Endpoint(parsed_url.hostname,
                               parsed_url.port,
                               secure=credentials is not None,
                               creds=credentials))
        return etcd3.MultiEndpointEtcd3Client(endpoints,
                                              timeout=10,
                                              user=user,
                                              password=password)

    def __init__(self,
                 cluster_uri: str,
                 cluster_name: str,
                 one_single_lease: bool = False,
                 user: Optional[str] = None,
                 password: Optional[str] = None,
                 ca_cert: Optional[str] = None,
                 cert_key: Optional[str] = None,
                 cert_cert: Optional[str] = None,
                 record_auth_key: Optional[str] = None,
                 **kwargs) -> None:
        """Keep the connection settings; the first storage call connects to etcd."""
        self._cluster_uri = cluster_uri
        self._client_options = dict(user=user,
                                    password=password,
                                    ca_cert=ca_cert,
                                    cert_key=cert_key,
                                    cert_cert=cert_cert)
        self._record_auth_key = record_auth_key
        self._client: Optional[etcd3.MultiEndpointEtcd3Client] = None
        self._connect_lock = asyncio.Lock()
        self._leases = {}
        self._instance_lease = None
        self._watch_handles = {}
        self._one_single_lease = one_single_lease

    def __del__(self):
        self._watch_handles.clear()
        if self._client is not None:
            self._client.close()

    def _acquire_lease(self,
                       key: str,
                       ttl: int = -1) -> tuple[etcd3.Lease | None, bool]:
        if ttl <= 0:
            return None, False
        if self._one_single_lease:
            return self._instance_lease, False
        lease = self._leases.get(key)
        if lease is not None:
            return lease, False
        return self.client.lease(ttl), True

    def _drop_lease(self, key: str) -> None:
        if not self._one_single_lease:
            self._leases.pop(key, None)

    def _cleanup_cluster_uri(self) -> str:
        client = self._client
        assert client is not None, "Client must be connected"
        endpoint = client.endpoint_in_use
        assert endpoint is not None, "Active etcd endpoint must be selected"
        for url in self._cluster_uri.split(","):
            parsed = urlparse(url)
            if f"{parsed.hostname}:{parsed.port}" == endpoint.netloc:
                return url
        raise ValueError(f"Active etcd endpoint {endpoint.netloc!r} not in "
                         f"{self._cluster_uri!r}")

    def _revoke_lease_sync(self, lease_id: int, cluster_uri: str) -> None:
        cleanup_client = None
        try:
            cleanup_client = self._connect(cluster_uri, **self._client_options)
            cleanup_client.revoke_lease(lease_id)
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.NOT_FOUND:
                return
            logger.debug(f"Could not revoke unused etcd lease {lease_id}: "
                         f"{_describe_error(e)}")
        except (etcd3.Etcd3Exception, OSError, ValueError) as e:
            logger.debug(f"Could not revoke unused etcd lease {lease_id}: "
                         f"{_describe_error(e)}")
        finally:
            if cleanup_client is not None:
                cleanup_client.close()

    async def _revoke_unused_lease(self, lease: etcd3.Lease) -> None:
        cleanup_uri = self._cleanup_cluster_uri()
        loop = asyncio.get_running_loop()
        cleanup_future = loop.run_in_executor(None, self._revoke_lease_sync,
                                              lease.id, cleanup_uri)
        await asyncio.shield(cleanup_future)

    def _put_with_lease(self, key: str, encoded_value: str,
                        overwrite_if_exists: bool,
                        lease: etcd3.Lease | None) -> bool:
        if not overwrite_if_exists:
            return self.client.put_if_not_exists(key,
                                                 encoded_value,
                                                 lease=lease)
        self.client.put(key, encoded_value, lease=lease)
        return True

    @property
    def client(self) -> Optional[etcd3.MultiEndpointEtcd3Client]:
        """The etcd client, or None until a storage call connects."""
        return self._client

    @property
    def logs_in(self) -> bool:
        """Whether the storage logs in to etcd with a user name and password."""
        return self._client_options["user"] is not None

    async def connect(self) -> None:
        """Connect to etcd unless connected.

        With a user name and password, connecting includes a login request, so it
        runs on a worker thread instead of the event loop.
        """
        async with self._connect_lock:
            if self._client is None:
                self._client = await asyncio.to_thread(self._connect,
                                                       self._cluster_uri,
                                                       **self._client_options)

    def reconnect(self) -> None:
        """Close the current connection; the next storage call connects again."""
        client, self._client = self._client, None
        if client is not None:
            for handle in self._watch_handles.values():
                handle.connection_lost()
            client.close()

    def _encode_record(self, key: str, value: str) -> str:
        """The record to store: with record_auth_key, the value and its signature as JSON."""
        if self._record_auth_key is None:
            return value
        return json.dumps({
            "value":
            value,
            RECORD_SIGNATURE_FIELD:
            sign_record(self._record_auth_key, key, value)
        })

    def _decode_record(self, key: str, stored: bytes) -> Optional[str]:
        """The value of the record stored under ``key``, or None if it is not a valid record."""
        try:
            stored = stored.decode("utf-8")
        except UnicodeDecodeError:
            return _ignore_record(key, "its value is not valid UTF-8")
        if self._record_auth_key is None:
            return stored
        try:
            record = json.loads(stored)
        except (ValueError, RecursionError):
            record = None
        if not isinstance(record, dict) or not isinstance(
                record.get("value"), str):
            return _ignore_record(
                key, "it is not a signed record; check that every server and "
                "worker of the cluster sets record_auth_key")
        if not signature_matches(self._record_auth_key, key, record["value"],
                                 record.get(RECORD_SIGNATURE_FIELD)):
            return _ignore_record(
                key, "its signature does not match; check that every server "
                "and worker of the cluster uses the same record_auth_key")
        return record["value"]

    def _read_prefix(
        self,
        key_prefix: str,
        client: Optional[etcd3.MultiEndpointEtcd3Client] = None
    ) -> Tuple[Dict[str, str], int]:
        """The valid records under ``key_prefix`` and the etcd revision of the read."""
        if client is None:
            client = self.client
        response = client.get_prefix_response(key_prefix)
        records = {}
        for kv in response.kvs:
            key = _decode_key(kv.key)
            value = None if key is None else self._decode_record(key, kv.value)
            if value is not None:
                records[key] = value
        return records, response.header.revision

    async def start(self):
        # nothing to do
        ...

    async def stop(self):
        # nothing to do
        ...

    @handle_etcd_error(return_on_error=False)
    async def set(self,
                  key: str,
                  value: str,
                  overwrite_if_exists: bool = False,
                  ttl: int = -1) -> bool:
        encoded_value = self._encode_record(key, value)
        lease, newly_granted = self._acquire_lease(key, ttl)
        try:
            result = self._put_with_lease(key, encoded_value,
                                          overwrite_if_exists, lease)
        except grpc.RpcError as e:
            if (lease is not None and not self._one_single_lease
                    and e.code() == grpc.StatusCode.NOT_FOUND):
                self._drop_lease(key)
                lease, newly_granted = self._acquire_lease(key, ttl)
                try:
                    result = self._put_with_lease(key, encoded_value,
                                                  overwrite_if_exists, lease)
                except grpc.RpcError as retry_err:
                    if (newly_granted and lease is not None
                            and _write_not_applied(self, retry_err)):
                        await self._revoke_unused_lease(lease)
                    raise
            else:
                if (newly_granted and lease is not None
                        and _write_not_applied(self, e)):
                    await self._revoke_unused_lease(lease)
                raise
        if result:
            if lease is None:
                self._drop_lease(key)
            elif not self._one_single_lease:
                self._leases[key] = lease
        elif newly_granted and lease is not None:
            await self._revoke_unused_lease(lease)
        return result

    @handle_etcd_error(return_on_error=None)
    async def get(self, key: str) -> str:
        data, meta = self.client.get(key)
        return self._decode_record(key, data) if data else None

    @handle_etcd_error(return_on_error=False)
    async def delete(self, key: str) -> bool:
        self.client.delete(key)
        self._drop_lease(key)

    @handle_etcd_error(return_on_error=False)
    async def expire(self, key: str, ttl: int) -> bool:
        if ttl <= 0:
            logger.error(f"TTL must be greater than 0, got {ttl}")
            return False
        if self._one_single_lease:
            lease = self._instance_lease
            assert lease is not None, "Lease must be created"
        else:
            lease = self._leases.get(key)
            if lease is None:
                return False
        # TTL will be ignored since it can only be set when creating a lease
        with contextlib.closing(
                self.client.refresh_lease(lease_id=lease.id)) as stream:
            resp = next(stream, None)
        if resp is None or resp.TTL <= 0:
            self._drop_lease(key)
            return False
        return True

    @handle_etcd_error(return_on_error={})
    async def get_prefix(self,
                         key_prefix: str,
                         keys_only: bool = False) -> Dict[str, str]:
        records, _ = self._read_prefix(key_prefix)
        return {key: "" for key in records} if keys_only else records

    @handle_etcd_error(return_on_error=None)
    async def watch(self, key_prefix: str) -> WatchEventQueue:
        if key_prefix in self._watch_handles:
            return self._watch_handles[key_prefix]
        watch_handle = Etcd3WatchEventQueue(key_prefix, self._decode_record,
                                            self._on_watch_stream_end,
                                            asyncio.get_running_loop())
        await self._start_watch(watch_handle)
        self._watch_handles[key_prefix] = watch_handle
        if watch_handle.stream_ended:
            # The stream ended before the handle was cached.
            self._on_watch_stream_end(watch_handle, watch_handle.stream)
        return watch_handle

    async def _start_watch(self,
                           handle: Etcd3WatchEventQueue,
                           start_revision: Optional[int] = None) -> None:
        """Fill ``handle`` from a new watch stream on the current client.

        The stream reports the changes from etcd revision ``start_revision`` on, or from now on
        if it is None.
        """
        handle.cancel_event()
        handle.stream += 1
        handle.stream_ended = False
        client = self.client
        watch_id = await asyncio.to_thread(client.add_watch_prefix_callback,
                                           handle.key_prefix,
                                           partial(handle.add_events_from_resp,
                                                   handle.stream),
                                           start_revision=start_revision)
        # Cancel on the client that owns the watch, also after a reconnect.
        handle.set_cancel_event(partial(client.cancel_watch, watch_id))

    def _on_watch_stream_end(self, handle: Etcd3WatchEventQueue,
                             stream: int) -> None:
        """Watch again when the current stream of a watched prefix ends.

        A handle that ``watch()`` has not cached yet only keeps ``stream_ended`` set;
        ``watch()`` restarts it once cached.
        """
        if stream != handle.stream:
            return
        handle.stream_ended = True
        handle.set_available(False)
        if self._watch_handles.get(handle.key_prefix) is not handle:
            return
        if handle.restart_task is None or handle.restart_task.done():
            logger.warning(
                f"The etcd watch of {handle.key_prefix!r} ended, watching again"
            )
            handle.restart_task = asyncio.create_task(
                self._restart_watch(handle))

    async def _restart_watch(self, handle: Etcd3WatchEventQueue) -> None:
        """Queue what changed meanwhile, then watch on a new stream from there until one starts."""
        delay = _WATCH_RETRY_MIN_SEC
        while self._watch_handles.get(handle.key_prefix) is handle:
            client = None
            try:
                await self.connect()
                client = self.client
                if handle.observes_availability:
                    records, revision = await asyncio.to_thread(
                        self._read_prefix, handle.key_prefix, client)
                    if (self.client is not client or self._watch_handles.get(
                            handle.key_prefix) is not handle):
                        continue
                else:
                    records, revision = self._read_prefix(handle.key_prefix)
                # The new stream reports the changes made after the read, so
                # the consumer gets them after the resync, in etcd's order.
                handle.resync(records)
                await self._start_watch(handle, start_revision=revision + 1)
                if self._watch_handles.get(handle.key_prefix) is not handle:
                    # unwatch() ran while the stream started; nothing reads it.
                    handle.cancel_event()
                    return
                # etcd does not report a watch that it did not start because
                # it rejected the login token; a read with the same login does.
                if handle.observes_availability:
                    await asyncio.to_thread(client.get, handle.key_prefix)
                else:
                    client.get(handle.key_prefix)
            except (etcd3.Etcd3Exception, grpc.RpcError, OSError,
                    ValueError) as e:
                handle.stream_ended = True
                logger.warning(
                    f"Could not watch {handle.key_prefix!r} again, trying "
                    f"again in {delay} seconds: {_describe_error(e)}")
                if self.client is client:
                    self.reconnect()
            if self._watch_handles.get(handle.key_prefix) is not handle:
                return
            if not handle.stream_ended and self.client is client:
                handle.set_available(True)
                logger.info(f"Watching {handle.key_prefix!r} again")
                return
            await asyncio.sleep(delay)
            delay = min(2 * delay, _WATCH_RETRY_MAX_SEC)

    async def unwatch(self, key_prefix: str) -> None:
        handle = self._watch_handles.pop(key_prefix)
        if handle:
            handle.set_available(False)
            handle.set_availability_callback(None)
            handle.cancel_event()
