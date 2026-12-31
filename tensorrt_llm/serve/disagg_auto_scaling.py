# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import asyncio
import json
import os
import random
import socket
import time
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from tensorrt_llm.llmapi.disagg_utils import DisaggClusterConfig, ServerRole
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.coordinator_auth import CoordinatorAuthError

from .cluster_storage import (ClusterStorage, Etcd3WatchEventQueue, StorageItem,
                              WatchEvent, WatchEventType, key_time)


@dataclass
class WorkerInfo:
    worker_id: str
    host: str = ""
    port: int = 0
    role: ServerRole = ServerRole.CONTEXT


def get_worker_key_prefix(cluster_name: str) -> str:
    return f"/trtllm-disagg/{cluster_name}/workers"


def get_worker_key(name: str, role: ServerRole, worker_id: str = "") -> str:
    return f"{get_worker_key_prefix(name)}/{worker_id}"


def get_host_from_uri(uri: str) -> str:
    return uri.split("://")[1].split(":")[0]


# Get the local ip address from a remote host,
# if remote host is not provided, use Google's public DNS server "8.8.8.8"
def get_local_ip(remote_host: str = "8.8.8.8") -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((remote_host, 80))
        return s.getsockname()[0]


class DisaggClusterManager:
    """
    The cluster manager is responsible for managing the workers in the cluster.
    It will watch the workers and notify the router when the workers are changed.
    """

    def __init__(self, config: DisaggClusterConfig, storage: ClusterStorage):
        self._config = config
        self._cluster_storage = storage
        self._lock = asyncio.Lock()
        self._minimal_ctx_worker_num = config.minimal_instances.context_servers
        self._minimal_gen_worker_num = config.minimal_instances.generation_servers
        self._current_ctx_workers = {}  # worker_id -> WorkerInfo
        self._current_gen_workers = {}  # worker_id -> WorkerInfo
        self._watch_handle = None
        self._watch_task = None

    def __del__(self):
        try:
            if asyncio.get_event_loop():
                asyncio.run_coroutine_threadsafe(self.stop(),
                                                 asyncio.get_event_loop())
        except RuntimeError:
            # the event loop may not be running when the cluster manager is destroyed
            pass

    async def start(self) -> None:
        await self._cluster_storage.start()

    async def stop(self) -> None:
        await self.unwatch_workers()
        await self._cluster_storage.stop()

    async def cluster_info(self) -> Dict[str, Any]:
        async with self._lock:
            return {
                "current_workers": {
                    "context_servers": [
                        asdict(worker)
                        for worker in self._current_ctx_workers.values()
                    ],
                    "generation_servers": [
                        asdict(worker)
                        for worker in self._current_gen_workers.values()
                    ]
                },
                "minimal_instances": {
                    "context_servers": self._minimal_ctx_worker_num,
                    "generation_servers": self._minimal_gen_worker_num
                },
            }

    @property
    def current_ctx_worker_num(self) -> int:
        return len(self._current_ctx_workers)

    @property
    def current_gen_worker_num(self) -> int:
        return len(self._current_gen_workers)

    @property
    def worker_key_prefix(self) -> str:
        return get_worker_key_prefix(self._config.cluster_name)

    async def watch_workers(
        self,
        get_existing_first: bool = True,
        on_event: Optional[Callable[[WorkerInfo, WatchEventType],
                                    Awaitable[Any]]] = None,
        on_context_registrations: Optional[Callable[[dict[str, str]],
                                                    None]] = None):
        if self._watch_handle:
            logger.error("Watch handle is already initialized")
            return []
        workers = []
        self._watch_handle = await self._cluster_storage.watch(
            self.worker_key_prefix)

        assert self._watch_handle is not None, "failed to watch workers"

        if on_context_registrations is not None:
            # A revision-bound watch supplies its own initial records. The ordinary
            # event queue still supplies GEN and maintains worker counts.
            if not isinstance(self._watch_handle, Etcd3WatchEventQueue):
                raise RuntimeError(
                    "Protected etcd discovery requires a recoverable watch")
            self._watch_handle.set_availability_callback(
                lambda records: on_context_registrations(
                    self._context_registrations(records or {})))
        elif get_existing_first:
            # There is a tiny gap between getting existing workers and watching the key,
            # which may cause we missing some workers registered in between.
            resp = await self._cluster_storage.get_prefix(
                self.worker_key_prefix, keys_only=False)
            events = []
            for worker_id, data in resp.items():
                event = WatchEvent(storage_item=StorageItem(key=worker_id,
                                                            value=data),
                                   event_type=WatchEventType.SET)
                workers.append(self._parse_worker_info(event))
                events.append(event)
            await self._watch_handle.add_events(events)

        if on_context_registrations is None:
            self._watch_handle = await self._cluster_storage.watch(
                self.worker_key_prefix)

        async def worker_event_loop():
            logger.info(
                f"Start watching worker events with {len(workers)} existing workers"
            )
            for worker_info in workers:
                await on_event(worker_info, WatchEventType.SET)
            while True:
                try:
                    worker_events = await self._watch_handle.drain()
                    for event in worker_events:
                        worker_info = self._parse_worker_info(event)
                        await on_event(worker_info, event.event_type)
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(
                        f"Error updating routers by worker events: {e}")
                    await asyncio.sleep(1)
            logger.info("Stop watching worker events")

        if on_event:
            self._watch_task = asyncio.create_task(worker_event_loop())
        return workers

    @staticmethod
    def _decode_worker(value: Optional[str],
                       *,
                       require_role: bool = False) -> WorkerInfo:
        if value is None:
            raise ValueError("Worker registration has no value")
        fields = json.loads(value)
        worker = WorkerInfo(**fields)
        if require_role and type(fields.get("role")) is not int:
            raise ValueError("Worker registration requires an explicit role")
        worker.role = ServerRole(worker.role)
        return worker

    def _context_registrations(self, records: dict[str, str]) -> dict[str, str]:
        """Map unambiguous CTX addresses in a verified watch snapshot to their incarnations."""
        registrations: dict[str, Optional[str]] = {}
        for key, value in records.items():
            try:
                worker = self._decode_worker(value, require_role=True)
                if (not isinstance(worker.host, str) or not worker.host
                        or type(worker.port) is not int
                        or not 0 < worker.port <= 65535
                        or not isinstance(worker.worker_id, str)
                        or not worker.worker_id or key != get_worker_key(
                            self._config.cluster_name, worker.role,
                            worker.worker_id)):
                    raise ValueError(
                        "Worker registration lacks a valid identity or address")
            except (TypeError, ValueError, RecursionError):
                logger.warning(f"Ignoring invalid worker registration {key}")
                continue
            address = f"{worker.host}:{worker.port}"
            registrations[address] = (
                worker.worker_id if address not in registrations
                and worker.role == ServerRole.CONTEXT else None)
        return {
            address: registration
            for address, registration in registrations.items()
            if registration is not None
        }

    async def unwatch_workers(self) -> None:
        if self._watch_handle:
            await self._cluster_storage.unwatch(self.worker_key_prefix)
            self._watch_handle = None
        if self._watch_task:
            self._watch_task.cancel()
            self._watch_task = None

    async def get_worker_events(
            self) -> List[Tuple[WorkerInfo, WatchEventType]]:
        if self._watch_handle is None:
            raise ValueError("Watch handle is not initialized")
        events = await self._watch_handle.drain()
        worker_events = []
        for event in events:
            try:
                worker_info = self._parse_worker_info(event)
                worker_events.append((worker_info, event.event_type))
            except Exception as e:
                logger.error(
                    f"Failed to parse worker info: {event.storage_item.value}, error: {e}"
                )
                continue
        return worker_events

    def _log_cluster_status(self, worker_info: WorkerInfo, change_event: str):
        logger.info(
            f"Worker {worker_info.worker_id} becomes {change_event}, current context worker: {self.current_ctx_worker_num}/{self._minimal_ctx_worker_num}, current generation worker: {self.current_gen_worker_num}/{self._minimal_gen_worker_num}"
        )

    def _get_workers(self, role: ServerRole) -> dict[str, WorkerInfo]:
        if role == ServerRole.CONTEXT:
            return self._current_ctx_workers
        elif role == ServerRole.GENERATION:
            return self._current_gen_workers
        else:
            raise ValueError(f"Invalid worker role: {role}")

    def _get_workers_by_id(self, worker_id: str) -> dict[str, WorkerInfo]:
        if worker_id in self._current_ctx_workers:
            return self._current_ctx_workers
        elif worker_id in self._current_gen_workers:
            return self._current_gen_workers
        else:
            raise ValueError(f"Worker {worker_id} is unknown")

    def _parse_worker_info(self, event: WatchEvent) -> WorkerInfo:
        # parse the worker info from the event, if it's a delete event, pop the corresponding worker from the current workers
        # if it's a set event, parse the worker info from the value and add it to the current workers
        # return the worker info and whether to notify the event
        if event.event_type == WatchEventType.DELETE:
            workers = self._get_workers_by_id(event.storage_item.key)
            if workers is None:
                logger.warning(
                    f"Failed to parse delete event: Worker {event.storage_item.key} is unknown, "
                )
                worker_info = WorkerInfo(worker_id=event.storage_item.key)
            else:
                worker_info = workers.pop(event.storage_item.key)
        elif event.event_type == WatchEventType.SET:
            try:
                worker_info = self._decode_worker(event.storage_item.value)
                workers = self._get_workers(worker_info.role)
                workers[event.storage_item.key] = worker_info

            except Exception as e:
                logger.error(
                    f"Failed to parse set event: {event.storage_item.key}: {event.storage_item.value}, error: {e}"
                )
                # Generate a dummy worker info with id only, router should be able to ignore it
                worker_info = WorkerInfo(worker_id=event.storage_item.key)
        else:
            raise ValueError(f"Invalid event type: {event.event_type}")
        self._log_cluster_status(
            worker_info, "active/updated"
            if event.event_type == WatchEventType.SET else "inactive")
        return worker_info

    async def is_ready(self) -> bool:
        return self.current_ctx_worker_num >= self._minimal_ctx_worker_num and self.current_gen_worker_num >= self._minimal_gen_worker_num

    async def is_ready_with_router(self, router_ctx_worker_num: int,
                                   router_gen_worker_num: int) -> bool:
        return (await self.is_ready()
                and router_ctx_worker_num >= self._minimal_ctx_worker_num
                and router_gen_worker_num >= self._minimal_gen_worker_num)


class DisaggClusterWorker:
    """
    The cluster worker is responsible for registering and deregistering the worker to the cluster storage.
    It will send heartbeat to the cluster storage every heartbeat_interval_sec seconds.
    If the worker heartbeat fails, it will re-register itself.
    """
    LOCALHOST_IPS = ["localhost", "127.0.0.1", "0.0.0.0", "::1",
                     "::"]  # nosec B104

    # Floor on a refresh attempt's timeout, so a nearly-elapsed TTL window
    # still gets one real attempt and _refresh_registration terminates.
    _MIN_REFRESH_TIMEOUT_SEC = 1.0

    def __init__(self, role: ServerRole, host: str, port: int,
                 config: DisaggClusterConfig, storage: ClusterStorage):
        self._role = role
        self._port = port
        self._config = config
        self._cluster_storage = storage
        self._stop = False
        self._heartbeat_task = None
        self._last_heartbeat = 0
        self._registration_expires_at = 0
        register_host = host
        # if the host is localhost and the cluster uri is not localhost, use the hostname to register the worker
        disagg_host = get_host_from_uri(self._config.cluster_uri)
        if host in self.LOCALHOST_IPS and disagg_host not in self.LOCALHOST_IPS:
            register_host = get_local_ip(disagg_host)
        self._host = register_host
        self._worker_id = f"{role.name}-{register_host}:{port}-{int(time.time()*1000)}-{os.getpid()}-{random.randint(0, 1000):03}"

    def __del__(self):
        try:
            if asyncio.get_event_loop():
                asyncio.run_coroutine_threadsafe(self.deregister_worker(),
                                                 asyncio.get_event_loop())
        except RuntimeError:
            # the event loop may not be running when the worker is destroyed
            pass

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def worker_info(self) -> WorkerInfo:
        return WorkerInfo(worker_id=self._worker_id,
                          role=self._role,
                          host=self._host,
                          port=self._port)

    @property
    def worker_key(self) -> str:
        return get_worker_key(self._config.cluster_name, self._role,
                              self._worker_id)

    async def register_worker(self,
                              validator=None,
                              retry_interval=5,
                              overwrite_if_exists=False) -> bool:
        # Only a new call registers a deregistered worker again: a worker
        # deregistered while this call retries or writes its record stays
        # deregistered.
        self._stop = False
        # Retry in a loop: awaiting this method again would nest one coroutine
        # per attempt, and a long refusal would reach the recursion limit.
        while True:
            await self._cluster_storage.start()
            if validator and not validator():
                logger.warning(
                    f"Worker {self.worker_info.worker_id} is not valid, skipping registration"
                )
                return False
            worker_info = self.worker_info
            logger.debug(
                f"Worker {self.worker_info.worker_id} registering, {asdict(worker_info)}"
            )
            ttl_applied_after = key_time()
            success = await self._cluster_storage.set(
                self.worker_key,
                json.dumps(asdict(worker_info)),
                overwrite_if_exists=overwrite_if_exists,
                ttl=self._config.inactive_timeout_sec)
            if success or self._stop or retry_interval <= 0:
                break
            logger.warning(
                f"Worker {self.worker_info.worker_id} registration failed, retry in {retry_interval} seconds"
            )
            await asyncio.sleep(retry_interval)
            if self._stop:
                break
        if not success or self._stop:
            # A record written after the deregistration is left to its TTL.
            return False
        logger.info(
            f"Worker {self.worker_info.worker_id} registration successful")
        self._last_heartbeat = key_time()
        self._stamp_registration_expiry(ttl_applied_after)
        if self._config.heartbeat_interval_sec > 0 and self._config.heartbeat_interval_sec < self._config.inactive_timeout_sec:
            if not self._heartbeat_task:
                self._heartbeat_task = asyncio.create_task(
                    self._heartbeat(validator))
        else:
            logger.warning(
                f"Heartbeat interval {self._config.heartbeat_interval_sec} is not positive or less than inactive timeout {self._config.inactive_timeout_sec}, heartbeat is disabled"
            )
        return True

    async def deregister_worker(self) -> bool:
        self._stop = True
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        await self._cluster_storage.stop()
        try:
            success = await self._cluster_storage.delete(self.worker_key)
        except (CoordinatorAuthError, ValueError) as error:
            # The server shuts down all the same; the record expires.
            logger.warning(f"Worker {self.worker_info.worker_id} "
                           f"deregistration refused: {error}")
            return False
        if not success:
            logger.warning(
                f"Worker {self.worker_info.worker_id} deregistration failed")
        return success

    def _stamp_registration_expiry(self, ttl_applied_after: float) -> None:
        # Stamp from before the request was sent, not from its reply: the
        # storage applied the new TTL somewhere in between, so the send time is
        # the conservative expiry.
        self._registration_expires_at = (ttl_applied_after +
                                         self._config.inactive_timeout_sec)

    async def _refresh_registration(self) -> bool:
        """Refresh this worker's TTL, retrying until the storage answers.

        A storage RPC is bounded only by the client's own timeout, which is as
        coarse as the heartbeat interval and half of inactive_timeout_sec, so
        awaiting one stalled /expire burns the whole TTL window. Bound each
        attempt to a fraction of the time left and spend the rest retrying.

        A timeout means "no answer yet", not "expired": the storage stamps the
        new TTL when it *receives* the request and reaps lapsed keys lazily, so
        _registration_expires_at is only a conservative local bound and the
        registration normally outlives it. Treating it as definitive tears down
        a healthy worker whose coordinator was merely busy for one interval --
        it re-registers, which the coordinator reads as a leave/join, evicting
        it from the routers so requests routed there fail. So retry through a
        grace period; only an explicit "not refreshed", or silence past the
        grace, is definitive.
        """
        grace_deadline = (self._registration_expires_at +
                          self._config.inactive_timeout_sec)
        while not self._stop:
            attempt_start = key_time()
            remaining = self._registration_expires_at - attempt_start
            try:
                refreshed = await asyncio.wait_for(
                    self._cluster_storage.expire(
                        self.worker_key, self._config.inactive_timeout_sec),
                    timeout=max(self._MIN_REFRESH_TIMEOUT_SEC, remaining / 3))
            except asyncio.TimeoutError:
                now = key_time()
                lapsed = now >= grace_deadline
                action = ("giving up past the grace period"
                          if lapsed else "retrying")
                logger.warning(
                    f"Worker {self.worker_info.worker_id} heartbeat refresh "
                    f"stalled, {action} {now}")
                if lapsed:
                    return False
                continue
            if refreshed:
                self._stamp_registration_expiry(attempt_start)
            return refreshed
        return False

    async def _heartbeat(self, validator=None):
        logger.info(f"Worker {self.worker_info.worker_id} heartbeat started")
        while not self._stop:
            remaining_time = self._config.heartbeat_interval_sec - (
                key_time() - self._last_heartbeat)
            if remaining_time > 0:
                await asyncio.sleep(remaining_time)
            self._last_heartbeat = key_time()
            if validator and not validator():
                logger.warning(
                    f"Worker {self.worker_info.worker_id} is not valid, skipping heartbeat {key_time()}"
                )
                continue
            try:
                expire_res = await self._refresh_registration()
                # A worker deregistered meanwhile does not register again, also
                # when wait_for lost the cancellation of this heartbeat, as it
                # can before Python 3.12.
                if self._stop:
                    break
                if not expire_res:
                    logger.warning(
                        f"Worker {self.worker_info.worker_id} heartbeat failed, re-registering {key_time()}"
                    )
                    # The failed refresh may race with storage expiry. Upsert this
                    # worker's unique key so recovery succeeds whether the stale
                    # registration still exists or has just expired.
                    await self.register_worker(validator,
                                               overwrite_if_exists=True)
                else:
                    logger.debug(
                        f"Worker {self.worker_info.worker_id} heartbeat successful {key_time()}"
                    )
            except CoordinatorAuthError as error:
                # A server that refuses the signature after startup (another key,
                # or clocks apart) may take it again later, so keep beating.
                logger.error(f"Worker {self.worker_info.worker_id} heartbeat "
                             f"refused: {error}")
