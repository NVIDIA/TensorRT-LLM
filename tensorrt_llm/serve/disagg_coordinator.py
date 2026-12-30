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
"""Coordination for disaggregated serving.

A :class:`DisaggCoordinator` owns everything that is *not* a completion: the
ctx/gen routers, readiness, cluster info, and worker/auto-scaling events. The
completions service holds one and reads ``ctx_router`` / ``gen_router`` off it,
then drives ``router.get_next_server`` / ``router.finish_request`` uniformly --
so serving a completion is decoupled from managing the cluster and is identical
whether this process owns the routers or delegates to a remote coordinator.

Two implementations for the coordinator/worker deployment:

* :class:`DisaggCoordinatorService` -- runs in the coordinator (and in the
  collapsed single-process path). Owns the real ctx/gen ``Router`` objects,
  server preparation/monitoring, the auto-scaling ``DisaggClusterManager`` +
  worker events, and readiness. Its :meth:`select` / :meth:`finish` are the
  coordinator's ``/select`` / ``/finish`` handlers.
* :class:`CoordinatorClient` -- runs in each forked worker. Stateful routers
  (conversation, centralized) are wrapped in a :class:`CoordinatorDelegatingRouter`
  that posts the routing key to ``/select`` (finish -> ``/finish``). The
  round-robin router places locally; load-balancing, conversation, and
  KV-cache-aware routers delegate to preserve global routing state. Readiness /
  cluster_info proxy the coordinator over HTTP.
"""

import asyncio
import errno
import heapq
import math
import os
import sys
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from os import getppid
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import aiohttp
import msgpack
from aiohttp.client_exceptions import UnixClientConnectorError
from aiohttp.client_proto import ResponseHandler
from aiohttp.client_reqrep import ConnectionKey
from aiohttp.helpers import async_timeout
from aiohttp.tracing import Trace

from tensorrt_llm.disaggregated_params import get_global_disagg_request_id
from tensorrt_llm.llmapi.disagg_utils import (
    DisaggServerConfig,
    MetadataServerConfig,
    ServerRole,
    get_ctx_gen_server_addrs,
    worker_local_process_id,  # noqa: F401
)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.cluster_storage import (
    ClusterStorage,
    WatchEventType,
    create_cluster_storage,
    validate_http_cluster_storage_scope,
)
from tensorrt_llm.serve.coordinator_auth import (
    MAX_REQUEST_AGE_S,
    TIME_HEADER,
    VERIFIED_HEADER,
    CoordinatorAuthError,
    CoordinatorSession,
)
from tensorrt_llm.serve.disagg_auto_scaling import DisaggClusterManager, WorkerInfo
from tensorrt_llm.serve.metadata_server import create_metadata_server
from tensorrt_llm.serve.openai_client import OpenAIClient
from tensorrt_llm.serve.output_length_predictor import (
    MAX_PENDING_ROWS,
    OUTPUT_LENGTH_KEY,
    PRIOR_TOKENS,
    OnlineLengthPredictor,
    is_token_count,
    priority_of,
    throttled,
)
from tensorrt_llm.serve.render.fingerprint import fingerprint_summary
from tensorrt_llm.serve.router import (
    ROUTING_CONTENT_REQUIRED,
    ContextCancellationCapabilityError,
    CoordinatorDelegatingRouter,
    KeyedRouter,
    KvCacheAwareRouter,
    LoadBalancingRouter,
    PooledLoadBalancingRouter,
    ReservationNotFoundError,
    Router,
    ServerPreparationPending,
    _PooledFinish,
    build_disagg_routers,
)

__all__ = [
    "DisaggCoordinator",
    "DisaggCoordinatorService",
    "CoordinatorClient",
    "coordinator_base_url",
    "make_coordinator_session",
]

COORDINATOR_RESERVATION_TIMEOUT_ENV = "TRTLLM_DISAGG_COORDINATOR_RESERVATION_TIMEOUT"
# A pooled generation seat is released by its /finish, which the fleet worker retries until
# delivered; this expiry only reclaims the seat of a request whose frontend died without one,
# so it must outlast the longest generation. The env timeout above, which expires non-pooled
# reservations (``_reservation_timeout_for``), can lengthen it but not shorten it: a shorter
# expiry would hand on a seat still streaming.
POOLED_RESERVATION_TIMEOUT_S = 6 * 3600.0
COORDINATOR_RESERVATION_LOCK_STRIPES = 256
COORDINATOR_STATE_SYNC_INTERVAL_S = 3.0
COORDINATOR_READINESS_TIMEOUT_S = 5.0

GEN_ONLY_BENCHMARK_ENV = "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"
# Number of metadata refresh intervals `servers` may go un-refreshed before
# readiness treats it as stale. Tolerates an occasional missed poll without
# letting a stopped monitor look healthy.
_MONITOR_STALENESS_POLL_MULTIPLIER = 3


def gen_only_benchmark_enabled() -> bool:
    """Generation-only benchmark mode, which configures no context servers."""
    return envs.TRTLLM_DISAGG_BENCHMARK_GEN_ONLY


class _Reservation(NamedTuple):
    """Coordinator expiry and, for protected CTX, the admission actually granted."""

    deadline: float
    seq: int
    router: KeyedRouter
    context_admission: str | None = None


def coordinator_reservation_timeout() -> float:
    timeout = envs.TRTLLM_DISAGG_COORDINATOR_RESERVATION_TIMEOUT
    if not math.isfinite(timeout):
        raise ValueError(f"{COORDINATOR_RESERVATION_TIMEOUT_ENV} must be finite")
    return timeout


def reservation_timeout(
    configured_s: Optional[float] = None, request_timeout_s: Optional[float] = None
) -> float:
    """A reservation's expiry: ``configured_s`` (else the env timeout), at least the request timeout."""
    configured = coordinator_reservation_timeout() if configured_s is None else configured_s
    if not math.isfinite(configured) or (
        request_timeout_s is not None and not math.isfinite(request_timeout_s)
    ):
        raise ValueError("Coordinator reservation timeout must be finite")
    return max(configured, request_timeout_s or 0)


def pooled_reservation_timeout(reservation_timeout_s: float) -> float:
    """A pooled seat's expiry, given :func:`reservation_timeout`.

    The fleet worker's ``/finish`` retry window uses the same value, so it retries as long as the
    coordinator holds the seat.
    """
    return max(reservation_timeout_s, POOLED_RESERVATION_TIMEOUT_S)


def context_cancellation_enabled(config: DisaggServerConfig) -> bool:
    """Select protected context-first coordination with the existing policy flags.

    Args:
        config: Effective frontend or coordinator configuration.

    Returns:
        Whether this process must enforce independent context cancellation.

    Raises:
        ValueError: Protected coordination lacks no-retry or internal authentication.
    """
    enabled = (
        config.schedule_style != "generation_first"
        and not gen_only_benchmark_enabled()
        and envs.TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT
    )
    if enabled:
        if not envs.TRTLLM_DISAGG_NO_RETRY:
            raise ValueError("Context cancellation requires TRTLLM_DISAGG_NO_RETRY=1")
        if not config.internal_request_auth_key:
            raise ValueError("Context cancellation requires internal_request_auth_key")
    return enabled


class DisaggCoordinator(ABC):
    """Abstract coordinator: ctx/gen routers + readiness + cluster info + lifecycle.

    Placement and finish are driven through ``ctx_router`` / ``gen_router``
    (``Router.get_next_server`` / ``Router.finish_request``), so this surface only
    exposes the routers plus readiness/info/lifecycle.
    """

    @property
    @abstractmethod
    def ctx_router(self) -> Router: ...

    @property
    @abstractmethod
    def gen_router(self) -> Router: ...

    @abstractmethod
    async def is_ready(self) -> bool: ...

    @abstractmethod
    async def cluster_info(self) -> Dict[str, Any]: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    @abstractmethod
    async def get_disagg_request_id(self) -> int: ...

    async def predict_output_length(
        self, conv_id: Optional[str], prompt_tokens: float
    ) -> Tuple[float, int]:
        """Predict a generation request's output tokens (``output_length_prediction``).

        Returns the prediction and a key that ``record_output_length`` passes back.
        """
        raise NotImplementedError("output_length_prediction is not configured")

    async def record_output_lengths(
        self, records: Sequence[Tuple[Optional[str], float, Optional[float], Optional[int]]]
    ) -> int:
        """Learn finished replies, each ``(conv_id, prompt_tokens, output_tokens, key)``.

        ``output_tokens`` None reports a request that failed: its prediction row is dropped.
        Returns how many were learned.
        """
        raise NotImplementedError("output_length_prediction is not configured")


class DisaggCoordinatorService(DisaggCoordinator):
    """In-process coordinator owning the ctx/gen routers and all cluster state.

    Used in the coordinator process and in the single-process (workers==1) path.
    """

    def __init__(
        self,
        config: DisaggServerConfig,
        client_factory,
        metadata_config: Optional[MetadataServerConfig] = None,
        server_preparation_func=None,
        server_start_timeout_secs: int = 180,
        health_check_interval_secs: int = 3,
        reservation_timeout_secs: Optional[float] = None,
        request_timeout_secs: Optional[float] = None,
        allow_local_generation: bool = False,
    ):
        self._allow_local_generation = allow_local_generation
        self._config = config
        self._context_cancellation_enabled = context_cancellation_enabled(config)
        self._client_factory = client_factory
        self._metadata_config = metadata_config
        if config.disagg_cluster_config:
            validate_http_cluster_storage_scope(
                config.disagg_cluster_config.cluster_uri, config.hostname
            )
        # The coordinator owns routing state, so it builds the owner routers here:
        # one shared namespace-aware core + a single ZMQ ingest server. Sole place
        # owner routers are created (fleet workers hold only a CoordinatorClient's
        # delegating surfaces).
        self._metadata_server = create_metadata_server(metadata_config)
        ctx_servers, gen_servers = get_ctx_gen_server_addrs(config.server_configs)
        self._watch_context_registrations = bool(
            self._context_cancellation_enabled
            and config.disagg_cluster_config
            and config.disagg_cluster_config.cluster_uri.startswith("etcd://")
        )
        self._ctx_router, self._gen_router = build_disagg_routers(
            config.ctx_router_config,
            config.gen_router_config,
            [] if self._watch_context_registrations else ctx_servers,
            gen_servers,
            metadata_config,
            self._metadata_server,
            server_preparation_func,
            disagg_node_id=config.node_id,
            require_context_cancellation=self._context_cancellation_enabled,
            context_auth_key=config.internal_request_auth_key,
        )
        # The coordinator owns the disagg cluster storage (auto-scaling backend):
        # it drives the DisaggClusterManager below and, when the storage is an
        # in-process HTTP server, its routes are mounted on the coordinator app.
        self._cluster_storage: Optional[ClusterStorage] = (
            create_cluster_storage(
                config.disagg_cluster_config.cluster_uri,
                config.disagg_cluster_config.cluster_name,
                **config.disagg_cluster_config.cluster_storage_options(),
            )
            if config.disagg_cluster_config
            else None
        )
        self._server_start_timeout_secs = server_start_timeout_secs
        self._health_check_interval_secs = health_check_interval_secs
        # How long `servers` may go un-refreshed before readiness stops
        # trusting it. A few poll intervals, so an occasional slow or failed
        # poll does not flap /health, but a monitor that has stopped is caught.
        self._monitor_staleness_secs = (
            _MONITOR_STALENESS_POLL_MULTIPLIER * metadata_config.refresh_interval
            if metadata_config
            else None
        )
        self._reservation_timeout_secs = reservation_timeout(
            reservation_timeout_secs, request_timeout_secs
        )
        # Expired lazily by one shared min-heap reaper task.
        self._reservation_deadlines: dict[tuple[str, int], _Reservation] = {}
        self._reservation_tasks = self._reservation_deadlines
        self._reservation_heap: list[tuple[float, int, tuple[str, int]]] = []
        self._reservation_seq: int = 0
        self._reaper_wakeup: Optional[asyncio.Event] = None
        self._reaper_task: Optional[asyncio.Task] = None
        self._reaper_next_deadline: float = float("inf")
        self._reaper_release_tasks: set[asyncio.Task] = set()
        self._dispatched_expiry_seqs: set[int] = set()
        self._context_worker_registrations: dict[str, str] = {}
        self._context_admission_tasks: dict[str, asyncio.Task] = {}
        self._retired_context_admissions: set[asyncio.Task] = set()
        self._context_admission_closed = False
        self._reservation_locks = [
            asyncio.Lock() for _ in range(COORDINATOR_RESERVATION_LOCK_STRIPES)
        ]

        self._ctx_client: Optional[OpenAIClient] = None
        self._gen_client: Optional[OpenAIClient] = None
        self._disagg_cluster_manager: Optional[DisaggClusterManager] = None
        # One predictor for every frontend, so that it learns from all replies.
        self._output_length_predictor: Optional[OnlineLengthPredictor] = None
        self._output_length_errors = 0
        # The prediction key of each generation request predicted in /select, until its /finish:
        # a repeated select reuses it, and a failed one drops its row.
        self._prediction_keys: OrderedDict[int, int] = OrderedDict()
        if config.output_length_prediction is not None:
            self._output_length_predictor = OnlineLengthPredictor(
                config.output_length_prediction.predictor
            )

    @property
    def ctx_router(self) -> Router:
        return self._ctx_router

    @property
    def gen_router(self) -> Router:
        return self._gen_router

    @property
    def cluster_storage(self) -> Optional[ClusterStorage]:
        return self._cluster_storage

    @property
    def request_auth_key(self) -> Optional[str]:
        """The ``internal_request_auth_key`` that signs requests to this coordinator, if any."""
        return self._config.internal_request_auth_key

    def set_clients(self, ctx_client: OpenAIClient, gen_client: OpenAIClient) -> None:
        self._ctx_client = ctx_client
        self._gen_client = gen_client

    # -- coordinator-path placement (workers call these via the HTTP server) --

    def _api_lat(self, name: str):
        """Return a lazily created per-API latency logger.

        It measures the coordinator owner's in-process handler time, excluding
        the fleet-to-coordinator HTTP hop captured client-side as
        ``[coord_api] client.*``.
        """
        cache = self.__dict__.setdefault("_coord_api_lat", {})
        if name not in cache:
            from tensorrt_llm.serve.responses_utils import PeriodicLatencyLogger

            cache[name] = PeriodicLatencyLogger(f"owner.{name}")
        return cache[name]

    async def select(
        self, role: str, routing_key: Any, req_id: int, exclude_server: Optional[str]
    ) -> Tuple[Optional[str], dict, Optional[int]]:
        _t0 = time.monotonic()
        normalized_role = self._normalize_role(role)
        router = self._keyed_router_for_role(normalized_role)
        reservation_key = (normalized_role, req_id)
        prediction = self._predict_in_select(normalized_role, routing_key, req_id)
        try:
            if router.pooled:
                server, info, request_id = await self._select_pooled(
                    router, role, routing_key, req_id, exclude_server, _t0
                )
                return server, self._with_prediction(info, prediction), request_id
            server, info, request_id = await self._select_reserved(
                router, routing_key, req_id, exclude_server, reservation_key
            )
        except BaseException:
            if prediction is not None:
                # No placement (no seat, a disconnected client): the request will not report.
                self._drop_prediction(req_id)
            raise
        self._api_lat(f"select[{role}]").record(time.monotonic() - _t0)
        return server, self._with_prediction(self._compact_route_info(info), prediction), request_id

    async def _select_reserved(
        self,
        router: KeyedRouter,
        routing_key: Any,
        req_id: int,
        exclude_server: Optional[str],
        reservation_key: Tuple[str, int],
    ) -> Tuple[Optional[str], dict, Optional[int]]:
        """Select through a non-pooled router under the reservation lock, and reserve the server."""
        async with self._reservation_lock(reservation_key):
            if self._disarm_reservation(
                reservation_key,
                wake_if_empty=reservation_key[0] == "context"
                and self._context_cancellation_enabled,
            ):
                await router.finish_request_by_id(req_id, False)
            if (
                reservation_key[0] == "context"
                and self._context_cancellation_enabled
                and not router.has_prepared_server
            ):
                raise ServerPreparationPending("No admitted CTX worker is available")
            server, info, request_id = await router.get_next_server_by_key(
                routing_key, req_id=req_id, exclude_server=exclude_server
            )
            # A router that placed nothing asks for more routing input; the
            # worker repeats the select with it, so nothing is reserved.
            if server is not None:
                admission = None
                if reservation_key[0] == "context" and self._context_cancellation_enabled:
                    # Use the metadata captured by the grant, not another lookup by URL.
                    admission = info.get("server_info", {}).get("_ctx_admission")
                    if not admission:
                        await router.finish_request_by_id(req_id, False)
                        raise ServerPreparationPending("Selected CTX has no verified admission")
                    info["context_admission"] = admission
                self._arm_reservation(reservation_key, router, context_admission=admission)
            else:
                self._wake_reaper_if_idle()
        return server, info, request_id

    def _drop_prediction(self, req_id: int) -> None:
        key = self._prediction_keys.pop(req_id, None)
        if key is not None and self._output_length_predictor is not None:
            self._output_length_predictor.record(None, 0.0, None, key, time.monotonic())

    def _predict_in_select(self, role: str, routing_key: Any, req_id: int) -> Optional[dict]:
        """Predict a generation request's output length from its routing key's ``OUTPUT_LENGTH_KEY``.

        The prediction's priority replaces the key's ``priority``, so a pooled router orders by it. A predictor
        error gives the key the prior's priority and returns None (the frontend then uses the prior too).
        """
        if not isinstance(routing_key, dict):
            return None
        inputs = routing_key.pop(OUTPUT_LENGTH_KEY, None)
        if (
            inputs is None
            or role != "generation"
            or self._output_length_predictor is None
            or not isinstance(inputs, dict)
        ):
            return None
        conv, isl = inputs.get("conv"), inputs.get("isl")
        if (conv is not None and not isinstance(conv, str)) or not is_token_count(isl):
            return None
        try:
            tokens, key = self._output_length_predictor.predict(
                conv, float(isl), time.monotonic(), self._prediction_keys.get(req_id)
            )
        except Exception as e:  # noqa: BLE001  (an admission hint is never worth failing a placement)
            self._output_length_errors += 1
            if throttled(self._output_length_errors):
                logger.warning(
                    f"[output_length] prediction #{self._output_length_errors} in /select failed, "
                    f"prior used: {type(e).__name__}: {e}"
                )
            routing_key["priority"] = priority_of(PRIOR_TOKENS)
            return None
        keys = self._prediction_keys
        keys[req_id] = key
        keys.move_to_end(req_id)
        if len(keys) > MAX_PENDING_ROWS:
            keys.popitem(last=False)
        priority = priority_of(tokens)
        routing_key["priority"] = priority
        return {"tokens": tokens, "key": key, "priority": priority}

    @staticmethod
    def _with_prediction(info: dict, prediction: Optional[dict]) -> dict:
        if prediction is not None:
            info[OUTPUT_LENGTH_KEY] = prediction
        return info

    def _reservation_timeout_for(self, router: Router) -> float:
        if router.pooled:
            return pooled_reservation_timeout(self._reservation_timeout_secs)
        return self._reservation_timeout_secs

    def reservation_timeout_for_role(self, role: str) -> float:
        """Return the reservation lease timeout in seconds for ``role``."""
        return self._reservation_timeout_for(self._router_for_role(role))

    async def _select_pooled(
        self,
        router: KeyedRouter,
        role: str,
        routing_key: Any,
        req_id: int,
        exclude_server: Optional[str],
        t0: float,
    ) -> Tuple[Optional[str], dict, Optional[int]]:
        """Select through a pooled router, which may wait for a free seat.

        The wait does not take the striped reservation lock: ``finish`` takes that lock to
        free seats, so a waiter holding it could block the finish its seat depends on. A
        repeated select for the same ``req_id`` gets the same seat from the router and only
        renews the reservation's expiry, which is ``POOLED_RESERVATION_TIMEOUT_S``: the seat
        must not be handed on while its generation still streams.

        Nothing is awaited between the seat grant and its reservation, so a caller cancelled
        while it waits (its client left) either gives its place or seat back in the router's
        wait, or returns with the reservation armed.
        """
        reservation_key = (self._normalize_role(role), req_id)
        server, info, request_id = await router.get_next_server_by_key(
            routing_key, req_id=req_id, exclude_server=exclude_server
        )
        self._arm_reservation(reservation_key, router)
        self._api_lat(f"select[{role}]").record(time.monotonic() - t0)
        return server, self._compact_route_info(info), request_id

    @staticmethod
    def _compact_route_info(info: dict) -> dict:
        compact = {
            key: info[key]
            for key in ("match_length", "num_tokens", ROUTING_CONTENT_REQUIRED, "context_admission")
            if key in info
        }
        disaggregated_params = info.get("server_info", {}).get("disaggregated_params")
        if disaggregated_params is not None:
            compact["server_info"] = {"disaggregated_params": disaggregated_params}
        return compact

    async def get_disagg_request_id(self) -> int:
        return get_global_disagg_request_id(self._config.node_id)

    def _length_predictor(self) -> OnlineLengthPredictor:
        if self._output_length_predictor is None:
            raise ValueError("output_length_prediction is not configured")
        return self._output_length_predictor

    async def predict_output_length(
        self, conv_id: Optional[str], prompt_tokens: float
    ) -> Tuple[float, int]:
        return self._length_predictor().predict(conv_id, float(prompt_tokens), time.monotonic())

    async def record_output_lengths(
        self, records: Sequence[Tuple[Optional[str], float, Optional[float], Optional[int]]]
    ) -> int:
        predictor = self._length_predictor()
        now = time.monotonic()
        return sum(predictor.record(conv, isl, out, key, now) for conv, isl, out, key in records)

    def _compact_reservation_heap(self) -> None:
        self._reservation_heap = [
            (entry.deadline, entry.seq, key)
            for key, entry in self._reservation_deadlines.items()
            if entry.seq not in self._dispatched_expiry_seqs
        ]
        heapq.heapify(self._reservation_heap)

    def _wake_reaper_if_idle(self) -> None:
        if not self._reservation_deadlines and self._reaper_wakeup is not None:
            self._reaper_wakeup.set()

    def _arm_reservation(
        self, key: tuple[str, int], router: KeyedRouter, *, context_admission: str | None = None
    ) -> None:
        """Record or refresh a reservation's deadline on the shared single reaper."""
        deadline = time.monotonic() + self._reservation_timeout_for(router)
        self._reservation_seq += 1
        seq = self._reservation_seq
        self._reservation_deadlines[key] = _Reservation(deadline, seq, router, context_admission)
        heapq.heappush(self._reservation_heap, (deadline, seq, key))
        if len(self._reservation_heap) > max(1024, 4 * len(self._reservation_deadlines)):
            self._compact_reservation_heap()
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_wakeup = asyncio.Event()
            self._reaper_next_deadline = deadline
            self._reaper_task = asyncio.create_task(self._reap_expired_reservations())
        elif deadline < self._reaper_next_deadline and self._reaper_wakeup is not None:
            self._reaper_next_deadline = deadline
            self._reaper_wakeup.set()

    def _disarm_reservation(self, key: tuple[str, int], *, wake_if_empty: bool = True) -> bool:
        """Remove an active reservation; wake the reaper when none remain so it exits."""
        removed = self._reservation_deadlines.pop(key, None) is not None
        if removed and wake_if_empty:
            self._wake_reaper_if_idle()
        return removed

    async def _release_expired_reservation(
        self,
        entry_key: tuple[str, int],
        entry_seq: int,
        entry_router: KeyedRouter,
    ) -> None:
        try:
            async with self._reservation_lock(entry_key):
                live_entry = self._reservation_deadlines.get(entry_key)
                if live_entry is None or live_entry[1] != entry_seq:
                    return
                self._reservation_deadlines.pop(entry_key, None)
                timeout_s = self._reservation_timeout_for(entry_router)
                logger.warning(
                    f"Releasing stale coordinator reservation for "
                    f"role={entry_key[0]}, req_id={entry_key[1]} after {timeout_s}s"
                )
                await entry_router.finish_request_by_id(entry_key[1], False)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"Failed releasing stale coordinator reservation for "
                f"role={entry_key[0]}, req_id={entry_key[1]}: {e}"
            )
        finally:
            self._dispatched_expiry_seqs.discard(entry_seq)

    async def _reap_expired_reservations(self) -> None:
        """Single background task expiring stale reservations in deadline order.

        Exits automatically once no active reservations remain so short-lived
        coordinators leave no pending background task behind.
        """
        heap_drain_yield_batch = 1024
        try:
            while True:
                stale_popped = 0
                while self._reservation_heap:
                    _dl, seq, key = self._reservation_heap[0]
                    current = self._reservation_deadlines.get(key)
                    if current is None or current[1] != seq:
                        heapq.heappop(self._reservation_heap)
                        stale_popped += 1
                        if stale_popped >= heap_drain_yield_batch:
                            stale_popped = 0
                            await asyncio.sleep(0)
                        continue
                    break
                if not self._reservation_heap:
                    self._reaper_next_deadline = float("inf")
                    return

                next_dl = self._reservation_heap[0][0]
                now = time.monotonic()
                wait_s = next_dl - now
                if wait_s > 0:
                    self._reaper_next_deadline = next_dl
                    wakeup = self._reaper_wakeup
                    assert wakeup is not None
                    wakeup.clear()
                    try:
                        await asyncio.wait_for(wakeup.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        pass
                    continue

                expired: list[tuple[tuple[str, int], int, KeyedRouter]] = []
                due_popped = 0
                while (
                    self._reservation_heap
                    and self._reservation_heap[0][0] <= now
                    and due_popped < heap_drain_yield_batch
                ):
                    _dl, seq, key = heapq.heappop(self._reservation_heap)
                    due_popped += 1
                    current = self._reservation_deadlines.get(key)
                    if current is not None and current[1] == seq:
                        expired.append((key, seq, current[2]))

                for entry_key, entry_seq, entry_router in expired:
                    if entry_seq in self._dispatched_expiry_seqs:
                        continue
                    self._dispatched_expiry_seqs.add(entry_seq)
                    release_task = asyncio.create_task(
                        self._release_expired_reservation(entry_key, entry_seq, entry_router)
                    )
                    self._reaper_release_tasks.add(release_task)
                    release_task.add_done_callback(self._reaper_release_tasks.discard)

                if due_popped >= heap_drain_yield_batch:
                    await asyncio.sleep(0)
        finally:
            if self._reaper_task is asyncio.current_task():
                self._reaper_task = None
                self._reaper_wakeup = None
                self._reaper_next_deadline = float("inf")

    async def finish(
        self,
        role: str,
        req_id: int,
        success: bool = True,
        turn_completed: Optional[bool] = None,
        *,
        context_admission: str | None = None,
    ) -> None:
        _t0 = time.monotonic()
        normalized_role = self._normalize_role(role)
        reservation_key = (normalized_role, req_id)
        if normalized_role == "generation":
            # Its frontend reports the reply (or the failure) by the key itself.
            self._prediction_keys.pop(req_id, None)
        async with self._reservation_lock(reservation_key):
            reservation = self._reservation_deadlines.get(reservation_key)
            if context_admission is not None and (
                reservation is None or reservation.context_admission != context_admission
            ):
                return
            self._disarm_reservation(reservation_key)
            router = self._keyed_router_for_role(normalized_role)
            if (
                turn_completed is not None
                and isinstance(router, PooledLoadBalancingRouter)
                and router.sizes_turns
            ):
                await router.finish_request_by_id(req_id, success, turn_completed=turn_completed)
            else:
                # Only a router that sizes turns takes turn_completed.
                await router.finish_request_by_id(req_id, success)
        self._api_lat(f"finish[{role}]").record(time.monotonic() - _t0)

    async def finish_batch(self, role: str, items: Sequence[tuple[int, bool]]) -> None:
        """Release a batch of non-pooled reservations for ``role`` in one call.

        Independent reservation lock stripes settle concurrently while items
        mapping to the same stripe preserve their order in ``items``.

        Args:
            role: Target router role (``"context"``, ``"ctx"``, ``"generation"``, or ``"gen"``).
            items: Sequence of ``(req_id, success)`` pairs to release.

        Raises:
            ValueError: If the router for ``role`` is pooled.
        """
        if not items:
            return
        _t0 = time.monotonic()
        normalized_role = self._normalize_role(role)
        router = self._keyed_router_for_role(normalized_role)
        if router.pooled:
            raise ValueError("batched finish is not supported for pooled routers")
        is_gen = normalized_role == "generation"
        num_stripes = len(self._reservation_locks)
        by_stripe: dict[int, list[tuple[int, bool]]] = {}
        for req_id, success in items:
            stripe_idx = hash((normalized_role, req_id)) % num_stripes
            by_stripe.setdefault(stripe_idx, []).append((req_id, success))

        async def _finish_stripe(
            stripe_lock: asyncio.Lock,
            stripe_items: list[tuple[int, bool]],
        ) -> None:
            async with stripe_lock:
                for item_req_id, item_success in stripe_items:
                    if is_gen:
                        self._prediction_keys.pop(item_req_id, None)
                    reservation_key = (normalized_role, item_req_id)
                    self._disarm_reservation(reservation_key, wake_if_empty=False)
                    await router.finish_request_by_id(item_req_id, item_success)

        try:
            if len(by_stripe) == 1:
                stripe_idx, stripe_items = next(iter(by_stripe.items()))
                await _finish_stripe(self._reservation_locks[stripe_idx], stripe_items)
            else:
                await asyncio.gather(
                    *(
                        _finish_stripe(self._reservation_locks[stripe_idx], stripe_items)
                        for stripe_idx, stripe_items in by_stripe.items()
                    )
                )
        finally:
            self._wake_reaper_if_idle()
        self._api_lat(f"finish_batch[{role}]").record(time.monotonic() - _t0)

    async def renew(self, role: str, req_id) -> None:
        """Extend an active reservation while a worker retries its backend request."""
        normalized_role = self._normalize_role(role)
        reservation_key = (normalized_role, req_id)
        async with self._reservation_lock(reservation_key):
            reservation = self._reservation_deadlines.get(reservation_key)
            if reservation is None:
                raise ReservationNotFoundError(
                    f"No active coordinator reservation for role={normalized_role}, req_id={req_id}"
                )
            self._arm_reservation(
                reservation_key,
                self._keyed_router_for_role(normalized_role),
                context_admission=reservation.context_admission,
            )

    def _reservation_lock(self, key: tuple[str, int]) -> asyncio.Lock:
        return self._reservation_locks[hash(key) % len(self._reservation_locks)]

    @staticmethod
    def _normalize_role(role: str) -> str:
        normalized_role = str(role).lower()
        if normalized_role in ("context", "ctx"):
            return "context"
        if normalized_role in ("generation", "gen"):
            return "generation"
        raise ValueError(f"Unsupported coordinator role: {role}")

    def _router_for_role(self, role: str) -> Router:
        normalized_role = self._normalize_role(role)
        if normalized_role == "context":
            return self._ctx_router
        return self._gen_router

    def _keyed_router_for_role(self, role: str) -> KeyedRouter:
        router = self._router_for_role(role)
        if not isinstance(router, KeyedRouter):
            raise ValueError(f"The {role} router does not support keyed routing")
        return router

    async def _prepare_context_servers(self) -> None:
        """Wait for transport readiness, but reject an incompatible CTX immediately."""

        async def prepare() -> None:
            """Retry unavailable workers without downgrading an incompatible one."""
            while True:
                try:
                    if self._metadata_server is not None and self._metadata_config is not None:
                        await self._ctx_router.refresh_protected_context_servers(startup=True)
                        if not self._ctx_router.servers:
                            raise ServerPreparationPending("No capable CTX workers discovered")
                    await self._ctx_router.prepare_servers()
                    return
                except ServerPreparationPending:
                    await asyncio.sleep(self._health_check_interval_secs)

        try:
            await asyncio.wait_for(prepare(), timeout=self._server_start_timeout_secs)
        except asyncio.TimeoutError as error:
            pending = self._ctx_router.unverified_context_servers
            raise RuntimeError(
                "Timed out verifying logical context cancellation for CTX servers: "
                f"{sorted(pending) if pending else 'no CTX registration admitted'}"
            ) from error

    async def start(self) -> None:
        if self._context_cancellation_enabled and not self._watch_context_registrations:
            await self._prepare_context_servers()
        else:
            await self._ctx_router.prepare_servers()
        await self._gen_router.prepare_servers()
        if self._ctx_client is None or self._gen_client is None:
            self._ctx_client = self._client_factory(
                self._ctx_router, ServerRole.CONTEXT, self._config.max_retries
            )
            self._gen_client = self._client_factory(
                self._gen_router, ServerRole.GENERATION, self._config.max_retries
            )

        if self._config.disagg_cluster_config and self._cluster_storage:
            logger.info("Starting disagg cluster manager")
            self._disagg_cluster_manager = DisaggClusterManager(
                self._config.disagg_cluster_config, self._cluster_storage
            )
            await self._disagg_cluster_manager.start()
            await self._disagg_cluster_manager.watch_workers(
                on_event=self._on_worker_event,
                on_context_registrations=(
                    self._on_context_registrations if self._watch_context_registrations else None
                ),
            )
            logger.info("Disagg cluster manager started")
        else:
            if self._metadata_server and self._metadata_config:
                logger.info("Starting server monitoring via metadata service")
                await self._ctx_router.start_server_monitoring(
                    self._metadata_config.refresh_interval
                )
                await self._gen_router.start_server_monitoring(
                    self._metadata_config.refresh_interval
                )
            await self._wait_for_all_servers_ready()

    async def fail_seat_waiters(self) -> None:
        """Fail the requests waiting for a generation seat and refuse new ones (shutdown).

        They would otherwise hold their /select open until a seat frees or their KV transfer
        deadline passes. Idempotent.
        """
        for router in (self._ctx_router, self._gen_router):
            if router.pooled:
                failed = await router.fail_waiters("the disaggregated coordinator is stopping")
                if failed:
                    logger.info(f"Failed {failed} requests waiting for a seat at shutdown")

    async def stop(self) -> None:
        self._context_admission_closed = True
        if self._watch_context_registrations:
            self._ctx_router.retire_context_registrations({})
        admissions = [*self._context_admission_tasks.values(), *self._retired_context_admissions]
        self._context_admission_tasks.clear()
        self._context_worker_registrations.clear()
        for admission in admissions:
            admission.cancel()
        if admissions:
            await asyncio.gather(*admissions, return_exceptions=True)
        await self.fail_seat_waiters()
        self._reservation_deadlines.clear()
        self._reservation_heap.clear()
        reaper = self._reaper_task
        self._reaper_task = None
        self._reaper_wakeup = None
        self._reaper_next_deadline = float("inf")
        pending_tasks: list[asyncio.Task] = []
        if reaper is not None:
            reaper.cancel()
            pending_tasks.append(reaper)
        release_tasks = list(self._reaper_release_tasks)
        self._reaper_release_tasks.clear()
        self._dispatched_expiry_seqs.clear()
        for task in release_tasks:
            task.cancel()
            pending_tasks.append(task)
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if self._disagg_cluster_manager:
            await self._disagg_cluster_manager.stop()
        if self._metadata_server:
            await self._ctx_router.stop_server_monitoring()
            await self._gen_router.stop_server_monitoring()

    async def is_ready(self) -> bool:
        if self._context_cancellation_enabled and not self._ctx_router.has_prepared_server:
            return False
        if self._disagg_cluster_manager:
            return await self._disagg_cluster_manager.is_ready_with_router(
                self._ctx_router.num_prepared_servers,
                self._gen_router.num_prepared_servers,
            )
        # A dead worker must stop being reported as ready: otherwise a client
        # polling /health waits out its whole timeout against a group that can
        # never answer. Deliberately not sticky -- a metadata-driven
        # deployment adds and removes workers routinely, so recovery shows up
        # as recovery.
        if not self._metadata_server:
            # Static server list: no monitor, so the lists never shrink and
            # there is nothing new to report.
            return True

        # Monitoring is what makes `servers` a statement about the cluster. If
        # it has stopped, the list is frozen on its last value and must not be
        # trusted -- report not-ready rather than failing open.
        # None only if a metadata server exists without its config, which
        # create_metadata_server() does not produce; skip rather than raise
        # from a health path if that ever changes.
        max_age = self._monitor_staleness_secs
        if max_age is not None and (
            self._ctx_router.monitoring_is_stale(max_age)
            or self._gen_router.monitoring_is_stale(max_age)
        ):
            logger.warning("Server monitoring is stale or stopped; reporting not-ready")
            return False

        # Disaggregated serving needs at least one generation server, and at
        # least one context server unless this is a generation-only benchmark
        # run, which intentionally configures none.
        if not self._gen_router.servers:
            return False
        if gen_only_benchmark_enabled():
            return True
        return bool(self._ctx_router.servers)

    async def cluster_info(self) -> Dict[str, Any]:
        cluster = (
            await self._disagg_cluster_manager.cluster_info()
            if self._disagg_cluster_manager
            else {}
        )
        info = {
            "is_ready": await self.is_ready(),
            "context_cancellation_enabled": self._context_cancellation_enabled,
            "server_lists": {
                "context": list(self._ctx_router.servers),
                "generation": list(self._gen_router.servers),
            },
        }
        # A single live server in a dynamic pool is not a static route. Only
        # the owner knows whether discovery can change the pool.
        gen = self._gen_router
        if (
            self._allow_local_generation
            and self._metadata_config is None
            and self._config.disagg_cluster_config is None
            and isinstance(gen, LoadBalancingRouter)
            and gen.unweighted_singleton is not None
            and self._output_length_predictor is None
        ):
            # The address is already in server_lists. Never cache transfer parameters.
            info["local_generation_owner_pid"] = os.getpid()
        if self._context_cancellation_enabled:
            info["context_admissions"] = self._ctx_router.context_admissions()
        routing_key_configs = {}
        for role, router in (("context", self._ctx_router), ("generation", self._gen_router)):
            if isinstance(router, KvCacheAwareRouter):
                config = router.routing_key_config()
                if config is not None:
                    routing_key_configs[role] = config
        if routing_key_configs:
            info["routing_key_configs"] = routing_key_configs
        # Delegated placement uses the coordinator's rendering fingerprints.
        info["render_fingerprints"] = {
            role: {
                server: fingerprint_summary(server_info.get("render_fingerprint"))
                for server, server_info in (getattr(router, "_server_info", None) or {}).items()
            }
            for role, router in (("context", self._ctx_router), ("generation", self._gen_router))
        }
        info.update(cluster)
        return info

    async def _wait_for_all_servers_ready(self) -> None:
        gen_only = gen_only_benchmark_enabled()

        async def check_servers_ready():
            interval = self._health_check_interval_secs
            while True:
                # A removal or same-address replacement publishes a new list.
                # Its health cannot be inferred from a previous incarnation.
                ctx_snapshot = self._ctx_router.servers
                try:
                    if gen_only:
                        unready_ctx_servers = []
                    else:
                        _, unready_ctx_servers = await self._ctx_client.check_ready()
                except ServerPreparationPending as error:
                    logger.info(f"Waiting for context server preparation: {error}")
                    await asyncio.sleep(interval)
                    continue
                _, unready_gen_servers = await self._gen_client.check_ready()
                ctx_current = not self._context_cancellation_enabled or (
                    bool(ctx_snapshot)
                    and ctx_snapshot is self._ctx_router.servers
                    and set(ctx_snapshot) <= self._ctx_router.prepared_servers
                )
                if ctx_current and not unready_ctx_servers and not unready_gen_servers:
                    logger.info(
                        "All servers are ready"
                        if not gen_only
                        else "Generation servers are ready (context skipped)"
                    )
                    return
                logger.info(
                    f"Waiting for servers, context: {unready_ctx_servers}, current: {ctx_current}, "
                    f"generation: {unready_gen_servers}"
                )
                await asyncio.sleep(interval)

        try:
            await asyncio.wait_for(check_servers_ready(), timeout=self._server_start_timeout_secs)
        except asyncio.TimeoutError:
            raise TimeoutError("Timeout waiting for context and generation servers to be ready")

    def _on_context_registrations(self, registrations: dict[str, str]) -> None:
        """Retire stale grants on the watch callback's turn, then probe new registrations."""
        if self._context_admission_closed:
            return
        previous = self._context_worker_registrations
        if previous == registrations:
            return
        self._context_worker_registrations = registrations
        self._ctx_router.retire_context_registrations(registrations)
        for address, task in list(self._context_admission_tasks.items()):
            if previous.get(address) != registrations.get(address):
                del self._context_admission_tasks[address]
                self._retired_context_admissions.add(task)
                task.add_done_callback(self._retired_context_admissions.discard)
                task.cancel()
        for address, registration in registrations.items():
            if previous.get(address) != registration:
                self._context_admission_tasks[address] = asyncio.create_task(
                    self._retry_context_admission(address, registration, immediately=True)
                )

    async def _cancel_context_admission(self, address: str) -> None:
        """Drain the old incarnation's probe before replacing or removing it.

        Args:
            address: Worker address whose owned admission task must stop.
        """
        task = self._context_admission_tasks.pop(address, None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _try_context_admission(self, address: str, registration: str) -> bool:
        """Attempt protected placement without retrying an incompatible worker.

        Args:
            address: Worker address to validate.
            registration: Exact worker incarnation being admitted.

        Returns:
            True on admission or permanent rejection; False on transient failure.
        """
        try:
            if self._watch_context_registrations:
                return await self._ctx_router.admit_context_registration(
                    address,
                    registration,
                    lambda: self._context_admission_tasks.get(address) is asyncio.current_task(),
                )
            return await self._ctx_router.add_server(
                address, registration_id=registration, raise_on_capability_error=True
            )
        except ServerPreparationPending:
            return False
        except RuntimeError as error:
            # Preparation rejects an incompatible registration before publication.
            # The watch stream must still process other workers in this batch.
            logger.warning(f"CTX registration {registration} at {address} was rejected: {error}")
            return True

    async def _retry_context_admission(
        self, address: str, registration: str, *, immediately: bool = False
    ) -> None:
        """Retry transient preparation while this registration remains current.

        Args:
            address: Worker address whose first admission attempt failed.
            registration: Incarnation that owns this task and its cleanup.
            immediately: Whether this task owns the initial probe as well as retries.
        """
        try:
            while not self._context_admission_closed:
                if not immediately:
                    await asyncio.sleep(max(0.01, self._health_check_interval_secs))
                immediately = False
                if self._context_worker_registrations.get(address) != registration:
                    return
                if await self._try_context_admission(address, registration):
                    return
        except Exception as error:
            # Background admission errors must be observed, not lost with a task.
            logger.error(f"CTX admission failed for {registration} at {address}: {error}")
        finally:
            if self._context_admission_tasks.get(address) is asyncio.current_task():
                self._context_admission_tasks.pop(address, None)

    async def _on_worker_event(self, worker_info: WorkerInfo, event_type: WatchEventType):
        router_map = {
            ServerRole.CONTEXT: self._ctx_router,
            ServerRole.GENERATION: self._gen_router,
        }
        worker_addr = f"{worker_info.host}:{worker_info.port}"
        try:
            router = router_map[worker_info.role]
            protected_context = (
                worker_info.role == ServerRole.CONTEXT and self._context_cancellation_enabled
            )
            # Protected etcd CTX consumes verified snapshots, never buffered
            # ordinary events that may predate a lost stream.
            if protected_context and (
                self._context_admission_closed or self._watch_context_registrations
            ):
                return
            if event_type == WatchEventType.SET:
                if protected_context:
                    registration = worker_info.worker_id
                    if (
                        self._context_worker_registrations.get(worker_addr) == registration
                        and worker_addr in self._context_admission_tasks
                    ):
                        return
                    await self._cancel_context_admission(worker_addr)
                    if self._context_admission_closed:
                        return
                    self._context_worker_registrations[worker_addr] = registration
                    task = asyncio.create_task(
                        self._try_context_admission(worker_addr, registration)
                    )
                    self._context_admission_tasks[worker_addr] = task
                    try:
                        finished = await task
                    finally:
                        if self._context_admission_tasks.get(worker_addr) is task:
                            self._context_admission_tasks.pop(worker_addr, None)
                    if not finished and not self._context_admission_closed:
                        self._context_admission_tasks[worker_addr] = asyncio.create_task(
                            self._retry_context_admission(worker_addr, registration)
                        )
                else:
                    await router.add_server(worker_addr)
            elif event_type == WatchEventType.DELETE:
                if protected_context:
                    registration = self._context_worker_registrations.get(
                        worker_addr, router.server_registration_id(worker_addr)
                    )
                    if registration not in (None, worker_info.worker_id):
                        return
                    self._context_worker_registrations.pop(worker_addr, None)
                    await self._cancel_context_admission(worker_addr)
                await router.remove_server(worker_addr)
            logger.info(f"Worker {event_type.name} event: {worker_info.worker_id}, {worker_addr}")
        except KeyError:
            logger.error(
                f"Unknown worker role: {worker_info.role}, Worker "
                f"{worker_info.worker_id} event: {event_type.name}"
            )


COORDINATOR_UDS_SCHEME = "unix:"
# Idle lifetime of a pooled connection to the coordinator. Must stay strictly
# below the coordinator listener's own keep-alive (see ``coordinator_server``)
# so the CLIENT always closes an idle connection first; see
# ``make_coordinator_session``. Mirrors ``openai_client``'s worker-facing pool.
COORDINATOR_KEEPALIVE_TIMEOUT_S = 1


def coordinator_base_url(remote_url: str) -> str:
    """The URL prefix to build request URLs against.

    ``remote_url`` is either a TCP URL (``http://host:port``) or a Unix domain
    socket (``unix:/abs/path.sock``). For UDS the socket path routes, so the HTTP
    host is a dummy ``http://localhost`` (aiohttp still needs a valid http URL).
    """
    if remote_url.startswith(COORDINATOR_UDS_SCHEME):
        return "http://localhost"
    return remote_url.rstrip("/")


class _CoordinatorUnixConnector(aiohttp.UnixConnector):
    """Wait for space in the Linux coordinator accept queue before sending HTTP."""

    # A pooled /select can wait an hour for a seat after dispatch. Its caller
    # shields that operation on cancellation. Bound the pre-send backlog wait
    # separately using the regular coordinator connection budget.
    _BACKLOG_TIMEOUT_S = 5.0

    def __init__(
        self,
        path: str,
        *,
        limit: int = 0,
        keepalive_timeout: float = COORDINATOR_KEEPALIVE_TIMEOUT_S,
    ) -> None:
        super().__init__(path, limit=limit, keepalive_timeout=keepalive_timeout)
        self._pending: OrderedDict[aiohttp.ClientRequest, asyncio.Event] = OrderedDict()
        self._waiting_finishes: dict[_PooledFinish, None] = {}
        self._overtaken: aiohttp.ClientRequest | None = None
        self._next_dial = 0.0

    def _wake_next(self) -> None:
        if self._pending:
            next(iter(self._pending.values())).set()

    def _release(
        self, key: ConnectionKey, protocol: ResponseHandler, *, should_close: bool = False
    ) -> None:
        super()._release(key, protocol, should_close=should_close)
        if self._conns.get(key):
            for finish in self._waiting_finishes:
                if finish.reuse_only:
                    finish.wake.set()
                    break
            self._wake_next()

    async def _get(
        self, key: ConnectionKey, traces: list[Trace]
    ) -> aiohttp.connector.Connection | None:
        dial = CoordinatorDelegatingRouter.select_dial.get()
        if dial is not None:
            dial.reserved = False
        if (
            not self._waiting_finishes
            or CoordinatorDelegatingRouter.pooled_finish.get() is not None
        ):
            return await super()._get(key, traces)

        # A seat waiter must leave a socket for each release. A short control
        # only defers to a release that can use the socket immediately.
        reserved = len(self._waiting_finishes)
        if dial is None or not dial.pooled:
            reserved = sum(f.connecting or f.reuse_only for f in self._waiting_finishes)
            if not reserved or self._overtaken is not None:
                return await super()._get(key, traces)

        # aiohttp 3.10 uses a LIFO list. Later versions use a FIFO deque.
        idle = self._conns.get(key)
        if not idle:
            return None
        now = time.monotonic()
        live = []
        visited = 0
        for proto, released in idle:
            visited += 1
            if proto.is_connected() and now - released <= self._keepalive_timeout:
                live.append((proto, released))
                if len(live) > reserved:
                    break
            else:
                proto.close()
        spare = live.pop(0) if len(live) > reserved else None
        if isinstance(idle, list):
            idle[:visited] = live
        else:
            for _ in range(visited):
                idle.popleft()
            idle.extendleft(reversed(live))
        if dial is not None:
            dial.reserved = bool(live)
        if spare is None:
            return None

        # Expose only the selected spare. If it expires during checkout,
        # aiohttp cannot fall through to a reserved socket. Without traces
        # this checkout does not yield. Restore the pool before callbacks.
        self._conns[key] = type(idle)([spare])
        try:
            conn = await super()._get(key, [])
        finally:
            self._conns[key] = idle
        if conn is not None:
            try:
                for trace in traces:
                    await trace.send_connection_reuseconn()
            except BaseException:
                conn.close()
                raise
        return conn

    async def _create_connection(
        self, req: aiohttp.ClientRequest, traces: list[Trace], timeout: aiohttp.ClientTimeout
    ) -> ResponseHandler:
        finish = CoordinatorDelegatingRouter.pooled_finish.get()
        if finish is not None and finish.reuse_only:
            if time.monotonic() < finish.retry_at:
                raise aiohttp.ClientConnectionError("Returned coordinator connection is busy")
            finish.reuse_only = False
        # The event loop owns the socket, including cancellation during handoff.
        protocol = await super()._create_connection(req, traces, timeout)
        # On a full AF_UNIX queue uvloop reports EAGAIN, but asyncio may
        # see SO_ERROR == 0 even though the socket has no peer.
        transport = protocol.transport
        if transport is None:
            raise aiohttp.ClientConnectionError("Missing coordinator transport")
        try:
            transport.get_extra_info("socket").getpeername()
        except OSError as exc:
            protocol.close()
            if exc.errno == errno.ENOTCONN:
                exc = BlockingIOError(errno.EAGAIN, "Coordinator accept queue is full")
            raise UnixClientConnectorError(self.path, req.connection_key, exc) from exc
        return protocol

    async def connect(
        self, req: aiohttp.ClientRequest, traces: list[Trace], timeout: aiohttp.ClientTimeout
    ) -> aiohttp.connector.Connection:
        dial = CoordinatorDelegatingRouter.select_dial.get()
        finish = CoordinatorDelegatingRouter.pooled_finish.get()
        if finish is not None:
            if time.monotonic() >= finish.retry_at:
                finish.reuse_only = False
            if finish.waiters is not self._waiting_finishes:
                finish.release()
                finish.waiters = self._waiting_finishes
                key = req.connection_key
                finish.idle = lambda: bool(self._conns.get(key))
            finish.reserve()
            finish.connecting = True
        start = time.monotonic()
        if dial is not None:
            dial.connecting = True
            dial.observed += 1
        try:
            expires = None
            if TIME_HEADER in req.headers:
                expires = int(req.headers[TIME_HEADER]) + MAX_REQUEST_AGE_S - 1
                if time.time() >= expires:
                    raise asyncio.TimeoutError
            if dial is not None and dial.cancelled:
                raise asyncio.CancelledError
            # A trace-free pool hit cannot suspend. Skip the connection timer.
            conn = None
            if (
                self._conns
                and not self._waiting_finishes
                and not traces
                and not req.proxy
                and not self.closed
            ):
                conn = await self._get(req.connection_key, traces)
            if conn is None:
                if dial is not None:
                    for bound in (dial.sock_connect, timeout.sock_connect, timeout.connect):
                        if bound and bound > 0:
                            dial.remaining = min(dial.remaining, bound)
                conn = await self._connect_with_retry(req, traces, timeout, expires)
            if dial is not None:
                dial.acquired = True
            return conn
        finally:
            if dial is not None:
                dial.remaining -= time.monotonic() - start
                dial.connecting = False
            if finish is not None:
                finish.release()
            if self._pending.pop(req, None) is not None:
                if self._overtaken is req:
                    self._overtaken = None
                self._wake_next()

    async def _connect_with_retry(
        self,
        req: aiohttp.ClientRequest,
        traces: list[Trace],
        timeout: aiohttp.ClientTimeout,
        expires: int | None,
    ) -> aiohttp.connector.Connection:
        dial = CoordinatorDelegatingRouter.select_dial.get()
        finish = CoordinatorDelegatingRouter.pooled_finish.get()
        limits = [t for t in (timeout.connect, timeout.sock_connect) if t and t > 0]
        if dial is not None:
            limits.append(dial.remaining)
        if expires is not None:
            limits.append(expires - time.time())
        deadline = self._loop.time() + min(limits, default=math.inf)
        delay = 0.001
        event = None
        async with async_timeout.timeout_at(deadline if limits else None) as timer:
            while True:
                if self.closed:
                    raise aiohttp.ClientConnectionError("Coordinator connector is closed")
                if dial is not None and dial.cancelled:
                    raise asyncio.CancelledError
                if self._loop.time() >= deadline or (
                    expires is not None and time.time() >= expires
                ):
                    raise asyncio.TimeoutError
                first = next(iter(self._pending), None)
                can_dial = first is None or (first is req and self._loop.time() >= self._next_dial)
                try:
                    if can_dial:
                        conn = await super().connect(req, traces, timeout)
                    else:
                        # A notification only permits another pool lookup.
                        conn = await self._get(req.connection_key, traces)
                except UnixClientConnectorError as exc:
                    conn = None
                    if exc.errno != errno.EAGAIN:
                        # A reserved socket can outlive an unlinked listener.
                        if not (dial and dial.reserved and exc.errno == errno.ENOENT):
                            raise
                    if event is None:
                        logger.warning_once(
                            "Coordinator Unix socket accept queue is full. Waiting for space.",
                            key="coordinator_uds_backlog_full",
                        )
                    if not self._pending or next(iter(self._pending)) is req:
                        self._next_dial = self._loop.time() + delay
                        delay = min(delay * 2, 0.05)
                if conn is not None:
                    if dial is not None and dial.cancelled:
                        conn.release()
                        raise asyncio.CancelledError
                    if self._loop.time() >= deadline or (
                        expires is not None and time.time() >= expires
                    ):
                        conn.release()
                        raise asyncio.TimeoutError
                    if can_dial:
                        self._next_dial = 0.0
                    return conn

                if event is None:
                    deadline = min(deadline, self._loop.time() + self._BACKLOG_TIMEOUT_S)
                    timer.reschedule(deadline)
                    event = self._enqueue(req, finish)
                await self._wait_for_turn(req, event)

    def _enqueue(self, req: aiohttp.ClientRequest, finish: _PooledFinish | None) -> asyncio.Event:
        # Let one release pass the oldest caller. The same caller cannot
        # lose its turn again. A release already dialing keeps its place.
        first = next(iter(self._pending), None)
        event = asyncio.Event()
        self._pending[req] = event
        if (
            finish is not None
            and first is not None
            and self._overtaken is None
            and not any(f.connecting and f is not finish for f in self._waiting_finishes)
        ):
            self._overtaken = first
            self._pending.move_to_end(req, last=False)
        return event

    async def _wait_for_turn(self, req: aiohttp.ClientRequest, event: asyncio.Event) -> None:
        handle = None
        if next(iter(self._pending)) is req:
            if self._next_dial <= self._loop.time():
                return
            handle = self._loop.call_at(self._next_dial, event.set)
        try:
            await event.wait()
        finally:
            if handle is not None:
                handle.cancel()
            event.clear()


def make_coordinator_session(
    remote_url: str, internal_request_auth_key: Optional[str] = None
) -> CoordinatorSession:
    """Create an aiohttp session for the coordinator endpoint.

    A ``unix:/path`` URL uses a UnixConnector to avoid the TCP loopback stack
    when the fleet is co-located with the implicit coordinator. Callers create
    the session lazily so it binds to the running event loop. With
    ``internal_request_auth_key``, the session signs every request (see
    ``coordinator_auth``).

    limit=0 (unlimited pool): each fleet worker has ~concurrency/num_workers
    requests in flight (e.g. 320 at c1280/4), but aiohttp's default pool caps at
    100 -- so most /select,/finish calls were BLOCKING on a free pooled
    connection, which was the real ~hundreds-of-ms client.select latency (not the
    ~0.1ms handler, not the transport). Uncapping lets all concurrent calls hold
    a connection. A pooled /select waits for its seat on its connection, and the
    /finish that frees a seat must not queue behind such waits.

    keepalive_timeout below the coordinator's server-side keep-alive: aiohttp
    does not probe a pooled connection before reuse, so whenever the SERVER
    closes an idle connection first, the next /select borrows a half-closed
    socket and fails instantly with BrokenPipeError/ConnectionResetError -- a
    500 on a live request. Closing client-side first keeps that window shut.
    """
    if remote_url.startswith(COORDINATOR_UDS_SCHEME):
        sock_path = remote_url[len(COORDINATOR_UDS_SCHEME) :]
        session = aiohttp.ClientSession(
            connector=(
                _CoordinatorUnixConnector if sys.platform == "linux" else aiohttp.UnixConnector
            )(path=sock_path, limit=0, keepalive_timeout=COORDINATOR_KEEPALIVE_TIMEOUT_S)
        )
    else:
        session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=0, keepalive_timeout=COORDINATOR_KEEPALIVE_TIMEOUT_S
            )
        )
    return CoordinatorSession(session, internal_request_auth_key)


class CoordinatorClient(DisaggCoordinator):
    """Worker-side coordinator: delegate global routing to the coordinator.

    A router that needs globally shared state (load_balancing, conversation,
    centralized -- it exposes
    ``get_next_server_by_key``) is wrapped in a :class:`CoordinatorDelegatingRouter`
    so the worker computes the small routing key locally and the coordinator makes
    the placement (placement -> ``/select``, finish -> ``/finish``). The
    round-robin router is used as-is and places locally in the worker. A background
    ``/cluster_info`` poll keeps readiness and local-router server lists synchronized
    with the coordinator.

    Args:
        remote_url: Coordinator base URL (e.g. ``http://host:PORT``).
        config: The disagg config; the client builds its own delegating routers
            of the configured type (same config as the coordinator so the keys it
            extracts line up). With its ``internal_request_auth_key``, the client
            signs every request to the coordinator.
    """

    def __init__(
        self,
        remote_url: str,
        config: DisaggServerConfig,
        metadata_config: Optional[MetadataServerConfig] = None,
        request_timeout_s: float = 5.0,
        startup_timeout_s: float = 180.0,
    ):
        # remote_url may be a TCP URL or unix:/path. Resolve to a request base
        # URL now; the session (with the right connector) is created lazily so it
        # binds to the running event loop.
        self._context_cancellation_enabled = context_cancellation_enabled(config)
        self._remote_url_raw = remote_url
        self._remote_url = coordinator_base_url(remote_url)
        self._cluster_info_url = f"{self._remote_url}/cluster_info"
        self._local_owner_pid: Optional[int] = None
        self._owner_socket: Optional[os.stat_result] = None
        self._request_timeout_s = request_timeout_s
        self._startup_timeout_s = startup_timeout_s
        self._request_auth_key = config.internal_request_auth_key
        self._session: Optional[CoordinatorSession] = None
        self._sync_task: Optional[asyncio.Task] = None
        self._refresh_task: Optional[asyncio.Task[bool]] = None
        self._stopping = False
        self._is_ready = False
        if config.disagg_cluster_config is not None:
            self._state_sync_interval_s = config.disagg_cluster_config.heartbeat_interval_sec
        elif metadata_config is not None:
            self._state_sync_interval_s = metadata_config.refresh_interval
        else:
            self._state_sync_interval_s = COORDINATOR_STATE_SYNC_INTERVAL_S
        # Local disagg-id generation (no HTTP hop): (node_id, per-worker process_id)
        # keeps the snowflake unique across co-located workers.
        self._node_id = config.node_id
        self._process_id = worker_local_process_id()
        # A delegating client builds coreless router surfaces (compute routing_key
        # locally, delegate placement to the coordinator; no ingest port / core).
        # Sole place delegating routers are created.
        ctx_servers, gen_servers = get_ctx_gen_server_addrs(config.server_configs)
        ctx_router, gen_router = build_disagg_routers(
            config.ctx_router_config,
            config.gen_router_config,
            ctx_servers,
            gen_servers,
            metadata_config,
            create_metadata_server(metadata_config),
            disagg_node_id=config.node_id,
            require_context_cancellation=self._context_cancellation_enabled,
            context_auth_key=config.internal_request_auth_key,
        )
        self._ctx_router = self._maybe_delegate(ctx_router, "context")
        self._gen_router = self._maybe_delegate(gen_router, "generation")

    def enable_local_generation(self) -> None:
        """Called only by the implicit Unix fleet launcher, before startup."""
        if self._remote_url_raw.startswith("unix:"):
            self._local_owner_pid = getppid()
            self._cluster_info_url = f"{self._remote_url}/cluster_info?local_generation=1"

    def _owner_alive(self) -> bool:
        # Recheck after prefill. A worker may outlive a killed launcher, and
        # a stale socket file alone does not prove the parent is still alive.
        if not self._is_ready or self._stopping or self._local_owner_pid != getppid():
            return False
        try:
            current = os.stat(self._remote_url_raw.removeprefix("unix:"))
        except OSError:
            return False
        return self._owner_socket is not None and os.path.samestat(self._owner_socket, current)

    def _maybe_delegate(self, local_router: Router, role: str) -> Router:
        # Routers that expose get_next_server_by_key delegate placement to the
        # coordinator. Round-robin remains local. Pass the RAW url so the
        # delegating router picks the UDS connector when applicable. The routers
        # send their requests over this client's session, which signs them with
        # the config's internal_request_auth_key.
        if hasattr(local_router, "get_next_server_by_key"):
            return CoordinatorDelegatingRouter(
                self._remote_url_raw,
                local_router,
                role,
                self._request_timeout_s,
                session_provider=lambda: self.session,
            )
        return local_router

    @property
    def ctx_router(self) -> Router:
        return self._ctx_router

    @property
    def gen_router(self) -> Router:
        return self._gen_router

    @property
    def session(self) -> CoordinatorSession:
        if self._session is None:
            self._session = make_coordinator_session(self._remote_url_raw, self._request_auth_key)
        return self._session

    async def start(self) -> None:
        self._stopping = False
        # Fail fast: probe /cluster_info with bounded retry so a delegating server
        # exits non-zero if its coordinator never comes up (vs 500-ing every req).
        info = await self._await_coordinator()
        try:
            await self._apply_cluster_info(info)
        except ServerPreparationPending:
            # A reachable coordinator can precede its CTX backends. Keep this
            # frontend unready; the shared refresh retries a transient probe.
            if not self._context_cancellation_enabled:
                raise
        self._sync_task = asyncio.create_task(
            self._sync_coordinator_state(self._state_sync_interval_s)
        )

    async def _sync_coordinator_state(self, interval_s: float) -> None:
        """Periodically join or start the client's shared state refresh."""
        while True:
            await asyncio.sleep(interval_s)
            await asyncio.shield(self._get_refresh_task())

    def _get_refresh_task(self) -> asyncio.Task[bool]:
        """Keep one refresh in flight, owned by this client rather than a request."""
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(self._refresh_coordinator_state())
        return self._refresh_task

    async def _refresh_coordinator_state(self) -> bool:
        """Apply a coordinator snapshot, leaving readiness false on failure."""
        try:
            await self._apply_cluster_info(await self.cluster_info())
        except Exception as error:  # noqa: BLE001
            self._is_ready = False
            logger.warning(f"CoordinatorClient state sync failed: {error}")
        return self._can_serve()

    async def _await_coordinator(self) -> Dict[str, Any]:
        """Poll the coordinator's /cluster_info until reachable, or raise.

        Returns the cluster_info dict once the coordinator answers HTTP 200. A 200
        means the coordinator process is up (not that all workers are ready --
        that's is_ready's job). Raises RuntimeError if it stays unreachable past
        startup_timeout_s so the delegating server fails fast instead of serving
        against a missing coordinator. Raises CoordinatorAuthError at once when the
        coordinator and this client do not share one ``internal_request_auth_key``,
        since retrying cannot fix that.
        """
        loop = asyncio.get_event_loop()
        deadline = loop.time() + self._startup_timeout_s
        bounded = (
            sys.platform == "linux"
            and self._remote_url_raw.startswith(COORDINATOR_UDS_SCHEME)
            and self._startup_timeout_s > 0
        )
        attempt = 0
        refused = False
        while True:
            try:
                if bounded and loop.time() >= deadline:
                    raise asyncio.TimeoutError("coordinator startup deadline reached")
                async with (
                    async_timeout.timeout_at(deadline if bounded else None),
                    self.session.get(
                        self._cluster_info_url, timeout=self._request_timeout_s
                    ) as resp,
                ):
                    if resp.status == 401 and not refused:
                        # aiohttp sends an idempotent request again, with the same
                        # signature, when its connection drops; the coordinator refuses
                        # that copy if it took the first. A new signature tells that
                        # from a key the coordinator does not take.
                        refused = True
                        continue
                    self._check_request_auth(resp)
                    if resp.status == 200:
                        info = msgpack.unpackb(await resp.read(), raw=False)
                        if bounded and loop.time() >= deadline:
                            raise asyncio.TimeoutError
                        logger.info(
                            f"CoordinatorClient: coordinator reachable at {self._remote_url}"
                        )
                        return info
                    last_err = f"HTTP {resp.status}"
            except CoordinatorAuthError:
                raise
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            # Only two refusals in a row stop the probe.
            refused = False
            attempt += 1
            if loop.time() >= deadline:
                raise RuntimeError(
                    f"Coordinator at {self._remote_url} not reachable after "
                    f"{self._startup_timeout_s}s ({attempt} attempts, last "
                    f"error: {last_err}); aborting delegating server startup"
                )
            logger.info(
                f"CoordinatorClient: waiting for coordinator at "
                f"{self._remote_url} (attempt {attempt}, {last_err})"
            )
            await asyncio.sleep(min(2.0, deadline - loop.time()) if bounded else 2.0)

    def _check_request_auth(self, resp: aiohttp.ClientResponse) -> None:
        """Raise CoordinatorAuthError if the coordinator does not take this client's key."""
        if resp.status == 401:
            raise CoordinatorAuthError(
                f"The coordinator at {self._remote_url} refused a request of this fleet "
                "worker: set the same internal_request_auth_key on the coordinator and on "
                "each of its fleets, and keep the clocks of their nodes within "
                f"{MAX_REQUEST_AGE_S} s of each other"
            )
        if (
            resp.status == 200
            and self.session.signs_requests
            and VERIFIED_HEADER not in resp.headers
        ):
            raise CoordinatorAuthError(
                f"The coordinator at {self._remote_url} does not check "
                "internal_request_auth_key: set the same key on the coordinator"
            )

    async def get_disagg_request_id(self) -> int:
        # Generate locally: the snowflake id is self-contained (not shared state),
        # so the per-worker (node_id, process_id) avoids collisions without any HTTP
        # hop. See disaggregated_params.get_global_disagg_request_id.
        return get_global_disagg_request_id(self._node_id, self._process_id)

    async def _output_length_call(self, body: Dict[str, Any]) -> Dict[str, Any]:
        async with self.session.post(
            f"{self._remote_url}/output_length",
            data=msgpack.packb(body, use_bin_type=True),
            headers={"Content-Type": "application/msgpack"},
            timeout=self._request_timeout_s,
        ) as resp:
            reply = msgpack.unpackb(await resp.read(), raw=False)
            if resp.status != 200:
                raise RuntimeError(f"coordinator /output_length returned {resp.status}: {reply}")
            return reply

    async def predict_output_length(
        self, conv_id: Optional[str], prompt_tokens: float
    ) -> Tuple[float, int]:
        reply = await self._output_length_call(
            {"op": "predict", "conv": conv_id, "isl": float(prompt_tokens)}
        )
        return float(reply["tokens"]), int(reply["key"])

    async def record_output_lengths(
        self, records: Sequence[Tuple[Optional[str], float, Optional[float], Optional[int]]]
    ) -> int:
        reply = await self._output_length_call(
            {
                "op": "record",
                "records": [
                    [conv, float(isl), None if out is None else float(out), key]
                    for conv, isl, out, key in records
                ],
            }
        )
        return int(reply["learned"])

    def enable_output_length_prediction_in_select(self) -> bool:
        """Have ``/select`` predict the output length of delegated generation placements.

        Returns whether the generation router is delegated (else the frontend asks
        ``/output_length``).
        """
        if isinstance(self._gen_router, CoordinatorDelegatingRouter):
            return self._gen_router.enable_output_length_prediction()
        return False

    async def is_ready(self) -> bool:
        """Use cached readiness or await shared refresh work within the caller budget."""
        if self._stopping:
            return False
        if not self._can_serve():
            # Another fleet worker may have passed /health before this worker's
            # next background poll. Refresh its local routing state before rejecting.
            try:
                # Limit this caller's wait without interrupting shared preparation.
                await asyncio.wait_for(
                    asyncio.shield(self._get_refresh_task()),
                    timeout=COORDINATOR_READINESS_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                pass
        return self._can_serve()

    def _can_serve(self) -> bool:
        return self._is_ready and (
            not self._context_cancellation_enabled or self._ctx_router.has_prepared_server
        )

    async def _apply_cluster_info(self, info: Dict[str, Any]) -> None:
        """Serve only through a ready coordinator and locally verified routes."""
        self._is_ready = False
        if (
            info.get("context_cancellation_enabled", False)
            is not self._context_cancellation_enabled
        ):
            raise RuntimeError(
                "Context cancellation mode differs between frontend and coordinator; "
                "align TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT and schedule_style"
            )
        self._sync_delegating_router_configs(info)
        if self._local_owner_pid is not None and isinstance(
            self._gen_router, CoordinatorDelegatingRouter
        ):
            servers = info.get("server_lists", {}).get("generation", [])
            server = None
            if (
                info.get("local_generation_owner_pid") == self._local_owner_pid
                and len(servers) == 1
            ):
                if self._owner_socket is None:
                    try:
                        self._owner_socket = os.stat(self._remote_url_raw.removeprefix("unix:"))
                    except OSError:
                        # The listener disappeared while preparing the worker.
                        pass
                if self._owner_socket is not None:
                    server = servers[0]
            self._gen_router.set_local_generation(server, self._owner_alive)
        await self._sync_router_server_lists(info)
        if not self._context_cancellation_enabled:
            self._sync_render_fingerprints(info)
        self._is_ready = bool(info.get("is_ready")) and (
            not self._context_cancellation_enabled or self._ctx_router.has_prepared_server
        )

    def _sync_render_fingerprints(self, info: Dict[str, Any]) -> None:
        published = info.get("render_fingerprints")
        if published is None:
            return
        for role, router in (("context", self._ctx_router), ("generation", self._gen_router)):
            local = getattr(router, "_local", None)
            setter = getattr(local, "set_published_render_fingerprints", None)
            if setter is not None:
                setter(published.get(role, {}))

    def _sync_delegating_router_configs(self, info: Dict[str, Any]) -> None:
        configs = info.get("routing_key_configs", {})
        for role, router in (("context", self._ctx_router), ("generation", self._gen_router)):
            config = configs.get(role)
            local = getattr(router, "_local", None)
            if config is not None and isinstance(local, KvCacheAwareRouter):
                local.set_routing_key_config(config)

    async def _sync_router_server_lists(self, info: Dict[str, Any]) -> None:
        server_lists = info.get("server_lists")
        if self._context_cancellation_enabled:
            context_admissions = info.get("context_admissions")
            if not isinstance(context_admissions, dict) or not isinstance(server_lists, dict):
                raise ContextCancellationCapabilityError(
                    "Protected coordinator did not publish CTX admissions"
                )
            desired_ctx = set(server_lists.get("context", []))
            if (
                set(context_admissions) != desired_ctx
                or not all(
                    isinstance(value, str) and value for value in context_admissions.values()
                )
                or (info.get("is_ready") and not desired_ctx)
            ):
                raise ServerPreparationPending("Waiting for the coordinator's admitted CTX pool")
            # Revoke every stale route before GEN preparation or a joining CTX can yield.
            ctx = self._ctx_router
            local = ctx._local if isinstance(ctx, CoordinatorDelegatingRouter) else ctx
            local.retire_context_registrations(context_admissions)
            await self._sync_router_servers(self._gen_router, server_lists.get("generation", []))
            self._sync_render_fingerprints(info)
            # The request gate checks the independently published CTX pool as well.
            self._is_ready = bool(info.get("is_ready"))
            try:
                # One slow join must not indefinitely delay the next coordinator snapshot.
                await asyncio.wait_for(
                    local.sync_context_grants(
                        server_lists.get("context", []),
                        context_admissions,
                        self._request_timeout_s,
                        mirror=isinstance(ctx, CoordinatorDelegatingRouter),
                    ),
                    timeout=self._request_timeout_s,
                )
            except asyncio.TimeoutError as error:
                if not self._can_serve():
                    self._is_ready = False
                    raise ServerPreparationPending("Timed out verifying CTX grants") from error
                logger.warning("CTX join timed out; retaining admitted peers")
            except (ServerPreparationPending, ContextCancellationCapabilityError):
                self._is_ready = False
                raise
            return
        if server_lists is None:
            return
        await self._sync_router_servers(self._ctx_router, server_lists.get("context", []))
        await self._sync_router_servers(self._gen_router, server_lists.get("generation", []))

    @staticmethod
    async def _sync_router_servers(router: Router, servers: list[str]) -> None:
        if isinstance(router, CoordinatorDelegatingRouter):
            await router.sync_servers(servers)
            return
        desired = set(servers)
        for server in desired - set(router.servers):
            if not await router.add_server(server):
                raise RuntimeError(
                    f"Failed to prepare {server} before adding it to the {router.server_role.name} router"
                )
        await router.prepare_servers(list(desired))
        unprepared = desired - router.prepared_servers
        if unprepared:
            raise RuntimeError(
                f"Servers are not prepared for {router.server_role.name}: {sorted(unprepared)}"
            )
        for server in set(router.servers) - desired:
            await router.remove_server(server)

    async def cluster_info(self) -> Dict[str, Any]:
        try:
            async with self.session.get(
                self._cluster_info_url, timeout=self._request_timeout_s
            ) as resp:
                if resp.status == 200:
                    return msgpack.unpackb(await resp.read(), raw=False)
                if resp.status == 401:
                    logger.warning(
                        f"CoordinatorClient cluster_info refused by {self._remote_url}: "
                        "check internal_request_auth_key and the clocks of both nodes"
                    )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"CoordinatorClient cluster_info failed: {e}")
        return {"is_ready": False}

    async def proxy_cluster_storage_request(
        self,
        method: str,
        path: str,
        query: list[tuple[str, str]],
        body: bytes,
        content_type: Optional[str],
    ) -> Tuple[bytes, int, Optional[str]]:
        """Forward a public HTTP-storage request to the coordinator."""
        headers = {"Content-Type": content_type} if content_type else None
        async with self.session.request(
            method,
            f"{self._remote_url}{path}",
            params=query,
            data=body,
            headers=headers,
            timeout=self._request_timeout_s,
        ) as resp:
            return await resp.read(), resp.status, resp.headers.get("Content-Type")

    async def stop(self) -> None:
        """Stop owned refresh work before closing its sessions and routers."""
        self._stopping = True
        tasks = [task for task in (self._sync_task, self._refresh_task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._sync_task = None
        self._refresh_task = None
        self._is_ready = False
        # The routers send their pending /finish calls over this client's session.
        try:
            await self._ctx_router.close()
            await self._gen_router.close()
        finally:
            if self._session is not None:
                await self._session.close()
                self._session = None
