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
import heapq
import importlib
import inspect
import math
import secrets
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from array import array
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import (TYPE_CHECKING, Any, Awaitable, Callable, Dict, Iterable,
                    List, Optional)

import aiohttp
import msgpack
from aiohttp.helpers import async_timeout
from blake3 import blake3

from tensorrt_llm.llmapi.disagg_utils import (BUILTIN_ROUTER_TYPES,
                                              MetadataServerConfig,
                                              RouterConfig, ServerRole)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.cluster_storage import REGISTRY_IO_ERRORS
from tensorrt_llm.serve.conversation_id import (get_request_conversation_id,
                                                get_request_routing_id)
from tensorrt_llm.serve.coordinator_auth import CoordinatorSession
from tensorrt_llm.serve.disagg_auth import (CONTEXT_PROBE_HEADER,
                                            build_context_probe_headers,
                                            validate_context_cancellation_auth)
from tensorrt_llm.serve.metadata_server import JsonDictionary
from tensorrt_llm.serve.openai_protocol import (ChatCompletionRequest,
                                                ResponsesRequest)
from tensorrt_llm.serve.output_length_predictor import (OUTPUT_LENGTH_KEY,
                                                        has_request_priority,
                                                        request_inputs)
# Shared tokenization / block-hashing utilities (single source of truth).
# Re-exported here for backward compat.
from tensorrt_llm.serve.router_utils import (  # noqa: F401
    KV_CACHE_HASH_ALGO_DEFAULT, KV_CACHE_HASH_ALGO_V1, KV_CACHE_HASH_ALGO_V2,
    KV_CACHE_HASH_ALGO_V2_SHA256_64, KV_CACHE_HASH_ALGOS, BlockHash,
    BlockHashMixin, OpenAIRequest, block_key_hasher, get_request_num_tokens,
    hash_v1_block_key, responses_request_text, truncate_sha256_hash_to_int64)
from tensorrt_llm.serve.seat_pool import (ORDER_PRIORITY,
                                          ORDER_SHORTEST_PREVIOUS_TURN,
                                          SHORTEST_TURN_CAP_FRACTION,
                                          NoGenerationSeatError, SeatPool,
                                          Waiter, priority_or_default)

_MSGPACK_HEADERS = {"Content-Type": "application/msgpack"}
# Retries ride out a burst that fills the coordinator's accept queue; select is
# idempotent per req_id (see _post_select), so a replay is safe.
COORDINATOR_SELECT_MAX_ATTEMPTS = 4
COORDINATOR_SELECT_RETRY_DELAY_S = 0.05
COORDINATOR_FINISH_MAX_ATTEMPTS = 3
COORDINATOR_FINISH_RETRY_DELAY_S = 0.1
COORDINATOR_FINISH_TIMEOUT_S = 5.0
COORDINATOR_FINISH_WORKERS = 16
COORDINATOR_FINISH_BATCH_SIZE = 64
COORDINATOR_FINISH_QUEUE_SIZE = 4096
COORDINATOR_FINISH_DRAIN_TIMEOUT_S = 5.0
_MAX_METADATA_HEALTH_PROBES = 16
_CONTEXT_CAPABILITY_PROBE_TIMEOUT_S = 5.0
# Coalesce completed capability probes without waiting for a cold peer.
_METADATA_ADMISSION_BATCH_WINDOW_S = 0.05
# Backoff cap of a pooled /finish, which is retried until delivered (see _finish_async).
COORDINATOR_POOLED_FINISH_MAX_RETRY_DELAY_S = 5.0
# A fleet worker's bound on a pooled generation /select, which waits for a free seat.
POOLED_SELECT_TIMEOUT_S = 3600.0
# How long, and for how many request ids, a pooled router placed by id remembers a /finish: a
# /select for that id arriving later (it raced the finish of a cancelled request) is refused.
POOLED_FINISHED_TTL_S = 600.0
POOLED_FINISHED_MAX = 1 << 17
_UNREAD = object()
# The context servers report a null kv_transfer_timeout_ms: no seat-wait bound.
_NO_KV_TIMEOUT = object()

# Max number of conversations whose home-server pin is retained (LRU).
ROUTE_AFFINITY_CACHE_SIZE = 50000
ROUTE_AFFINITY_HASH_SEED = b"TensorRT-LLM-route-affinity-v1!!"
# Leading token-id count folded into the affinity key so pre-tokenized
# requests (placeholder message content) still key per conversation.
ROUTE_AFFINITY_TOKEN_PREFIX = 256

# ConversationRouter remembers every CONVERSATION_CONTENT_STRIDE-th block hash
# of the first request of the CONVERSATION_CONTENT_CACHE_SIZE most recent new
# conversation_ids, to place later new conversation_ids by prefix match.
CONVERSATION_CONTENT_STRIDE = 8
CONVERSATION_CONTENT_CACHE_SIZE = 4096
# blake3 key of the first link of a conversation's content-key chain (32 bytes).
CONVERSATION_CONTENT_HASH_SEED = b"TensorRT-LLM-conv-content-v1!!!!"
# Route-info flag of a get_next_server_by_key answer that placed nothing: the
# caller must repeat it with ConversationRouter.content_routing_key().
ROUTING_CONTENT_REQUIRED = "routing_content_required"


class ServerState:

    def __init__(
            self,
            server: str,
            use_tokens: bool = False,
            session_provider: Optional[Callable[[],
                                                aiohttp.ClientSession]] = None):
        self._server = server
        self._base_url = server if server.startswith(
            "http") else f"http://{server}"
        self._num_active_requests = 0
        self._num_active_tokens = 0
        self._use_tokens = use_tokens
        self._session_provider = session_provider
        self._lock = asyncio.Lock()

    @property
    def _session(self) -> Optional[aiohttp.ClientSession]:
        return self._session_provider() if self._session_provider else None

    async def increment_load(self, request: OpenAIRequest):
        num_tokens = get_request_num_tokens(request) if self._use_tokens else 0
        await self.increment_load_by(num_tokens)

    async def increment_load_by(self, num_tokens: int = 0):
        async with self._lock:
            self._num_active_requests += 1
            self._num_active_tokens += num_tokens

    async def decrement_load(self, request: OpenAIRequest):
        num_tokens = get_request_num_tokens(request) if self._use_tokens else 0
        await self.decrement_load_by(num_tokens)

    async def decrement_load_by(self, num_tokens: int = 0):
        async with self._lock:
            self._num_active_requests -= 1
            self._num_active_tokens -= num_tokens


class KvCacheAwareServerState(ServerState):

    def __init__(
            self,
            server: str,
            use_tokens: bool = False,
            tokens_per_block: int = 32,
            session_provider: Optional[Callable[[],
                                                aiohttp.ClientSession]] = None):
        super().__init__(server, use_tokens, session_provider)
        self._kv_cache_block_table: set[BlockHash] = set()
        self._kv_cache_block_tables: dict[str, set[BlockHash]] = {
            KV_CACHE_HASH_ALGO_V1: self._kv_cache_block_table
        }
        self._kv_cache_hash_algo = KV_CACHE_HASH_ALGO_DEFAULT
        self._tokens_per_block = tokens_per_block
        self._poll_task: Optional[asyncio.Task] = None
        self._poll_pending: bool = False
        self._poll_session = None

    @property
    def hash_algo(self) -> str:
        return self._kv_cache_hash_algo

    def _block_table(self, hash_algo: str) -> set[BlockHash]:
        if hash_algo not in self._kv_cache_block_tables:
            self._kv_cache_block_tables[hash_algo] = set()
        return self._kv_cache_block_tables[hash_algo]

    def set_hash_algo(self, hash_algo: str):
        self._kv_cache_hash_algo = hash_algo
        self._block_table(hash_algo)

    async def get_hash_algo(self, hash_algo: Optional[str] = None) -> str:
        async with self._lock:
            if hash_algo is not None:
                self.set_hash_algo(hash_algo)
            return self._kv_cache_hash_algo

    def _resolve_hash_algo(self, hash_algo: Optional[str]) -> str:
        return self._kv_cache_hash_algo if hash_algo is None else hash_algo

    def add_blocks(self,
                   block_hashes: Iterable[BlockHash],
                   hash_algo: Optional[str] = None):
        hash_algo = self._resolve_hash_algo(hash_algo)
        self.set_hash_algo(hash_algo)
        block_table = self._block_table(hash_algo)
        block_table.update(block_hashes)

    def remove_blocks(self,
                      block_hashes: Iterable[BlockHash],
                      hash_algo: Optional[str] = None):
        hash_algo = self._resolve_hash_algo(hash_algo)
        self.set_hash_algo(hash_algo)
        block_table = self._block_table(hash_algo)
        block_table.difference_update(block_hashes)

    def update_with_events(self, events: Iterable[dict]):
        # event_raw: {"id": <id>, "data": <event body>}
        for event_raw in events:
            if "data" in event_raw:
                event = event_raw["data"]
            else:
                event = event_raw

            hash_algo = event_raw.get(
                "hash_algo", event.get("hash_algo", KV_CACHE_HASH_ALGO_DEFAULT))
            if event["type"] == "created":
                self.set_hash_algo(hash_algo)
            if event["type"] == "stored":
                block_hashes = [
                    block["block_hash"] for block in event["blocks"]
                ]
                self.add_blocks(block_hashes, hash_algo=hash_algo)
            elif event["type"] == "removed":
                self.remove_blocks(event["block_hashes"], hash_algo=hash_algo)
            elif event["type"] == "all_cleared":
                for block_table in self._kv_cache_block_tables.values():
                    block_table.clear()

    async def poll_events(self, session: aiohttp.ClientSession):
        async with session.post(
                f"{self._base_url}/kv_cache_events") as response:
            events_raw = await response.json()
        return events_raw

    async def matched_tokens(
            self,
            block_hashes: list[list[BlockHash]],
            hash_algo: str = KV_CACHE_HASH_ALGO_DEFAULT) -> int:
        match_count = 0
        async with self._lock:
            block_table = self._block_table(hash_algo)
            for hash_list in block_hashes:
                for block_hash in hash_list:
                    if block_hash in block_table:
                        match_count += self._tokens_per_block
                    else:
                        break
        return match_count

    async def decrement_load(self, request: OpenAIRequest):
        num_tokens = get_request_num_tokens(request) if self._use_tokens else 0
        async with self._lock:
            self._num_active_requests -= 1
            self._num_active_tokens -= num_tokens

    async def poll_and_update(self, session=None):
        """Poll KV cache events and update block table. Called outside the critical path."""
        try:
            session = session if session is not None else self._session
            assert session is not None, "session must be provided to poll_and_update"
            events_raw = await self.poll_events(session)
            async with self._lock:
                if events_raw is not None:
                    self.update_with_events(events_raw)
        except Exception as e:
            logger.warning(
                f"Failed to poll KV cache events from {self._server}: {e}")

    def schedule_poll_and_update(self, session=None) -> None:
        # Coalesce concurrent polls into one in-flight task, but record that a
        # fresh poll was requested so the running task re-polls once more before
        # exiting. Without the re-arm, a poll requested by the LAST
        # finish_request while a poll is already in flight would be dropped and
        # its KV events stranded until the next request (which may never come).
        # The strong ref on _poll_task keeps the task alive for the GC.
        self._poll_pending = True
        self._poll_session = session
        if self._poll_task is not None and not self._poll_task.done():
            return
        self._poll_task = asyncio.create_task(self._drain_poll_and_update())

    async def _drain_poll_and_update(self) -> None:
        while self._poll_pending:
            self._poll_pending = False
            await self.poll_and_update(self._poll_session)

    def request_poll_stop(self) -> None:
        """Request cancellation without waiting while a router lock is held."""
        self._poll_pending = False
        if self._poll_task is not None and not self._poll_task.done():
            self._poll_task.cancel()

    async def cancel_poll_task(self) -> None:
        # Cancel and await the background poll so shutdown leaves no orphaned
        # task polling a closed session.
        self.request_poll_stop()
        if self._poll_task is not None and not self._poll_task.done():
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._poll_task = None

    def num_active_tokens(self):
        return self._num_active_tokens

    def num_active_requests(self):
        return self._num_active_requests


class LoadBalancingMixin:
    """Mixin providing common server state and request tracking.

    Subclasses should set ``_server_state_class`` and call
    ``_init_load_balancing()`` in ``__init__``.
    """

    if TYPE_CHECKING:
        _servers: list[str]
        _metadata_server: JsonDictionary | None
        _server_role: ServerRole

        @property
        def session(self) -> aiohttp.ClientSession:
            ...

    _server_state_class: type = ServerState

    def _init_load_balancing(self,
                             servers: Optional[List[str]],
                             use_tokens: bool = False):
        self._use_tokens = use_tokens
        self._server_state: dict[str, ServerState] = {}
        self._req_routing_table: dict[int, str] = {}
        self._request_load_state: dict[int, ServerState] = {}
        self._rr_counter = 0
        for server in servers or []:
            self._server_state[server] = self._create_server_state(server)

    def _create_server_state(self, server: str) -> ServerState:
        return self._server_state_class(server, self._use_tokens,
                                        lambda: self.session)

    def _stage_server(self, server: str) -> None:
        self._server_state.setdefault(server, self._create_server_state(server))

    def _unstage_server(self, server: str) -> None:
        if server not in self._servers:
            self._server_state.pop(server, None)

    def _get_server_load(self, server: str) -> int:
        state = self._server_state[server]
        return state._num_active_tokens if self._use_tokens \
            else state._num_active_requests

    def _validate_servers_available(self):
        if not self._servers:
            if self._metadata_server:
                raise ValueError(
                    f"No {self._server_role} servers available in metadata service"
                )
            else:
                raise ValueError(f"No {self._server_role} servers available")

    async def _register_request(self, server: str, request: OpenAIRequest):
        state = self._server_state[server]
        await state.increment_load(request)
        self._req_routing_table[id(request)] = server
        self._request_load_state[id(request)] = state

    async def _unregister_request(self, request: OpenAIRequest) -> str:
        # Removal may already have evicted the route. Settle the original
        # load owner even if a new worker has since claimed the address.
        server = self._req_routing_table.pop(id(request), "")
        state = self._request_load_state.pop(id(request), None)
        if state is not None:
            await state.decrement_load(request)
        return server

    def _select_least_loaded(
            self,
            exclude_server: Optional[str] = None,
            candidates: Optional[List[str]] = None) -> Optional[str]:
        """Pick the server with the lowest load. Round-robin breaks ties.

        ``candidates`` (default: every server but ``exclude_server``) are the servers to pick from.
        """
        if candidates is None:
            candidates = [s for s in self._servers if s != exclude_server]
        if not candidates:
            return None
        loads = {s: self._get_server_load(s) for s in candidates}
        min_load = min(loads.values())
        tied = [s for s in candidates if loads[s] == min_load]
        server = tied[self._rr_counter % len(tied)]
        self._rr_counter += 1
        logger.debug(f"LoadBalancingMixin: selected={server}, "
                     f"loads={loads}, tied={tied}, rr={self._rr_counter - 1}")
        return server


class ContextCancellationCapabilityError(RuntimeError):
    """A reachable CTX worker does not support the requested cancellation contract."""


class ServerPreparationPending(RuntimeError):
    """Required worker metadata is not yet available for preparation."""


def _check_context_capability(server: str, info: dict) -> None:
    """Distinguish a currently unavailable capability RPC from a completed rejection."""
    field = "supports_logical_context_cancellation"
    if field in info and info[field] is None:
        raise ServerPreparationPending(
            f"CTX server {server} cancellation capability is temporarily unavailable"
        )
    if info.get(field) is not True:
        raise ContextCancellationCapabilityError(
            f"CTX server {server} does not advertise supported logical context cancellation"
        )


class Router(ABC):

    # True for a router whose placement may wait for capacity (a generation seat). The coordinator
    # then runs its select outside the reservation lock that its finish takes, waits for it longer
    # (POOLED_SELECT_TIMEOUT_S), and fails its waiters (fail_waiters) when it stops.
    pooled: bool = False
    # True for a router that sizes conversations from their turns. Only such a router takes
    # turn_completed in finish_request and finish_request_by_id.
    sizes_turns: bool = False

    def __init__(
            self,
            server_role: ServerRole,
            servers: List[str],
            metadata_server_cfg: Optional[MetadataServerConfig],
            metadata_server: Optional[JsonDictionary],
            server_preparation_func: Optional[Callable[[str],
                                                       Awaitable[None]]] = None,
            require_context_cancellation: bool = False,
            context_auth_key: Optional[str] = None,
            **kwargs):
        self._servers = servers or []
        self._metadata_server = metadata_server
        self._server_info: dict[str, dict] = {}
        self._server_role = server_role
        self._lock = asyncio.Lock()
        self._monitor_task = None
        # Wall-clock of the last poll that completed without error, used by
        # ``monitoring_is_stale()``. ``None`` means monitoring was never
        # started (a static server list), which is not staleness.
        self._last_successful_poll: Optional[float] = None
        # When the monitor task was created. Stands in for
        # ``_last_successful_poll`` until the first poll lands, so a monitor
        # whose every poll has failed still ages into staleness instead of
        # holding the initial server list healthy forever.
        self._monitor_started_at: Optional[float] = None
        self._session = None
        self._health_check_timeout = metadata_server_cfg.health_check_timeout if metadata_server_cfg else None
        self._server_preparation_func = server_preparation_func
        self._prepared_ready_servers: set[str] = set()
        self._server_reg_tokens: dict[str, int] = {}
        self._active_prepares: dict[tuple[str, int], int] = {}
        self._next_server_reg_token: int = 0
        self._require_context_cancellation = require_context_cancellation
        self._context_auth_key = context_auth_key if require_context_cancellation else None
        self._server_registration_ids: dict[str, str] = {}
        self._metadata_registration_keys: dict[str, frozenset[str]] = {}
        self._discovered_context_servers: set[str] = set()
        self._context_probe_limit = asyncio.Semaphore(
            _MAX_METADATA_HEALTH_PROBES)
        self._last_grant_probe: Optional[str] = None

    async def close(self):
        """Close the shared HTTP session."""
        if self._session:
            try:
                await self._session.close()
                self._session = None
                logger.debug("HTTP session closed")
            except Exception as e:
                logger.error(f"Error closing session: {e}")
                self._session = None

    @abstractmethod
    def _on_servers_updated(self, old_servers, new_servers):
        """Called when the server list changes.

        Override in subclasses to handle index resets.
        Called with lock already held.

        Args:
            old_servers: The previous server list
            new_servers: The new server list
        """

    @property
    def servers(self) -> List[str]:
        return self._servers

    @property
    def num_prepared_servers(self) -> int:
        return len(self._prepared_ready_servers)

    def monitoring_is_stale(self, max_age_secs: float) -> bool:
        """Whether metadata-driven monitoring has stopped keeping up.

        True when the monitor task has ended, or when no poll has completed
        within ``max_age_secs``. Both mean ``servers`` is no longer a
        statement about the cluster, so a readiness probe must not trust it.

        Before the first poll lands, the monitor's own start time is the
        reference point. Otherwise a monitor whose every poll has failed since
        startup would never age into staleness, and readiness would keep
        trusting the initial server list -- the same fail-open this is meant
        to close, just entered from startup rather than from a later death.

        Always False when monitoring was never started -- a static server list
        has no monitor to go stale, and its list is correct by construction.
        """
        if self._monitor_task is None:
            return False
        if self._monitor_task.done():
            return True
        # Explicit None checks throughout: 0.0 is a legitimate
        # ``time.monotonic()`` value, and `or` would silently discard it.
        reference = self._last_successful_poll
        if reference is None:
            reference = self._monitor_started_at
        if reference is None:
            # Task exists but was not created by ``start_server_monitoring()``.
            # Nothing to measure against; do not invent staleness.
            return False
        return (time.monotonic() - reference) > max_age_secs

    @property
    def has_prepared_server(self) -> bool:
        return not self._prepared_ready_servers.isdisjoint(self._servers)

    @property
    def requires_context_cancellation(self) -> bool:
        """Whether CTX placement requires a verified cancellation grant."""
        return self._require_context_cancellation

    @property
    def has_verified_live_registration(self) -> bool:
        """Whether a currently listed worker has a verified registration."""
        return not self._server_registration_ids.keys().isdisjoint(
            self._servers)

    @property
    def prepared_servers(self) -> set[str]:
        return set(self._prepared_ready_servers)

    @property
    def unverified_context_servers(self) -> set[str]:
        """Discovered or configured CTX addresses still awaiting admission."""
        return (self._discovered_context_servers
                | set(self._servers)) - self._prepared_ready_servers

    @property
    def server_role(self) -> ServerRole:
        return self._server_role

    def server_registration_id(self, server: str) -> Optional[str]:
        """Return the accepted registration for an address.

        Args:
            server: Worker address.

        Returns:
            The validated registration, or None for an unregistered address.
        """
        return self._server_registration_ids.get(server)

    def server_infos(self) -> dict[str, dict]:
        """The ``/server_info`` of every prepared server, by server."""
        return self._server_info

    def context_admissions(self) -> dict[str, str]:
        """Identify each currently admitted CTX incarnation without sharing its proof."""
        return {
            server: self._server_info[server]["_ctx_admission"]
            for server in self._servers
            if server in self._prepared_ready_servers
        }

    @staticmethod
    def _ensure_url(server: str) -> str:
        return server if server.startswith("http") else f"http://{server}"

    async def _fetch_server_info(self, server: str,
                                 timeout: Optional[float]) -> dict:
        try:
            url = self._ensure_url(server)
            headers = None
            if self._require_context_cancellation:
                if not self._context_auth_key:
                    raise ContextCancellationCapabilityError(
                        "Missing CTX probe authentication key")
                if timeout is None:
                    # A stalled worker must release its admission probe slot.
                    timeout = _CONTEXT_CAPABILITY_PROBE_TIMEOUT_S
                headers = build_context_probe_headers(self._context_auth_key)
                request = self.session.get(f"{url}/server_info",
                                           headers=headers,
                                           timeout=timeout,
                                           allow_redirects=False)
            else:
                request = self.session.get(f"{url}/server_info",
                                           timeout=timeout)
            async with request as response:
                if headers is not None and (300 <= response.status < 400
                                            or response.status
                                            in (400, 401, 403, 404, 405, 409)):
                    raise ContextCancellationCapabilityError(
                        f"CTX server {server} rejected the cancellation challenge (HTTP {response.status})"
                    )
                response.raise_for_status()
                info = await response.json()
                if not isinstance(info, dict):
                    raise ValueError("/server_info must return a JSON object")
                if headers is not None:
                    try:
                        validate_context_cancellation_auth(
                            self._context_auth_key, "probe-result", {
                                "challenge":
                                headers[CONTEXT_PROBE_HEADER],
                                "supported":
                                info.get(
                                    "supports_logical_context_cancellation")
                            }, response.headers)
                    except ValueError as error:
                        raise ContextCancellationCapabilityError(
                            f"CTX server {server} did not authenticate the cancellation challenge"
                        ) from error
                return info
        except ContextCancellationCapabilityError:
            raise
        except Exception as e:
            logger.warning(
                f"Error fetching server info for server {server}: {e}")
            raise RuntimeError(
                f"Failed to fetch server info for server {server}") from e

    async def _probe_server_info(self, server: str) -> dict:
        if self._server_preparation_func:
            await self._server_preparation_func(server)
        return await self._fetch_server_info(server, self._health_check_timeout)

    def _accept_server_info(self, server: str, server_info: dict) -> None:
        """Validate ``/server_info`` before marking ``server`` prepared and ready."""
        del server, server_info

    def _commit_server_info(self, server: str, info: dict) -> None:
        if self._require_context_cancellation:
            _check_context_capability(server, info)
            info = {**info, "_ctx_admission": secrets.token_hex(16)}
        self._accept_server_info(server, info)
        self._server_info[server] = info
        self._prepared_ready_servers.add(server)
        logger.info(f"Server {server} is ready")

    async def _prepare_server(self, server: str):
        if server in self._prepared_ready_servers:
            return
        membership = (self._servers if self._require_context_cancellation
                      and server in self._servers else None)
        token = self._server_reg_tokens.get(server)
        if token is None:
            # Overlapping prepares of one registration share its token;
            # removal paths or the last failing prepare for a server not in
            # self._servers drop it.
            self._next_server_reg_token += 1
            token = self._next_server_reg_token
            self._server_reg_tokens[server] = token
        prep_key = (server, token)
        self._active_prepares[prep_key] = self._active_prepares.get(
            prep_key, 0) + 1
        try:
            try:
                server_info = await self._probe_server_info(server)
            except ContextCancellationCapabilityError:
                raise
            except RuntimeError as e:
                # swallow the error, if the server becomes ready or is added later, it will be prepared again
                logger.warning(f"Error preparing server {server}: {e}")
                return
            if (self._server_reg_tokens.get(server) != token
                    or server in self._prepared_ready_servers):
                return
            if membership is not None and membership is not self._servers:
                # A health check may have started preparation for a retired
                # address. Its result cannot update a new incarnation.
                return
            self._commit_server_info(server, server_info)
        except ServerPreparationPending as e:
            logger.warning(f"Error preparing server {server}: {e}")
        finally:
            remaining = self._active_prepares.get(prep_key, 1) - 1
            if remaining <= 0:
                self._active_prepares.pop(prep_key, None)
                if (server not in self._prepared_ready_servers
                        and server not in self._servers
                        and self._server_reg_tokens.get(server) == token):
                    self._server_reg_tokens.pop(server, None)
            else:
                self._active_prepares[prep_key] = remaining

    async def refresh_server_infos(self) -> None:
        """Refresh cached ``/server_info`` snapshots for already-prepared servers.

        Merges only non-empty ``disaggregated_params`` dicts and present
        ``kv_transfer_timeout_ms`` values into the cached snapshot (retaining
        prior cached values when the refreshed payload omits a key or returns an
        empty ``disaggregated_params`` dict during engine reconnect), without
        removing healthy servers from the routing pool. Stale refreshes from a
        removed and re-added server registration are ignored. Failed refreshes
        retain the prior snapshot. Runs only in a ``ServerRole.CONTEXT`` router
        that runs the metadata monitor.
        """
        async with self._lock:
            targets = [(s, self._server_reg_tokens.get(s))
                       for s in self._prepared_ready_servers]
        if not targets:
            return
        timeout = (self._health_check_timeout
                   if self._health_check_timeout is not None else 5.0)

        async def _refresh_one(
                server: str, token: Optional[int]
        ) -> tuple[str, Optional[int], Optional[dict]]:
            try:
                refreshed = await self._fetch_server_info(server, timeout)
                if self._require_context_cancellation:
                    _check_context_capability(server, refreshed)
            except ContextCancellationCapabilityError:
                async with self._lock:
                    if self._server_reg_tokens.get(server) == token:
                        self._retire_servers({server})
                return server, token, None
            except RuntimeError as e:
                logger.debug(
                    f"Skipping /server_info refresh for server {server}: {e}")
                return server, token, None
            if not isinstance(refreshed, dict):
                logger.warning(
                    f"Ignoring non-dict /server_info response for server "
                    f"{server}: {type(refreshed).__name__}")
                return server, token, None
            return server, token, refreshed

        updates = await asyncio.gather(*(_refresh_one(s, tok)
                                         for s, tok in targets))
        async with self._lock:
            for server, token, refreshed in updates:
                if (refreshed is None
                        or server not in self._prepared_ready_servers
                        or self._server_reg_tokens.get(server) != token):
                    continue
                prior = self._server_info.get(server)
                merged = dict(prior) if isinstance(prior, dict) else {}
                new_disagg = refreshed.get("disaggregated_params")
                if isinstance(new_disagg, dict) and new_disagg:
                    merged["disaggregated_params"] = new_disagg
                if "kv_transfer_timeout_ms" in refreshed:
                    merged["kv_transfer_timeout_ms"] = refreshed[
                        "kv_transfer_timeout_ms"]
                self._server_info[server] = merged

    async def prepare_servers(self, servers: Optional[List[str]] = None):
        targets = self._servers if servers is None else servers
        for server in targets:
            if server not in self._servers:
                continue
            await self._prepare_server(server)
        if self._require_context_cancellation:
            unprepared = set(targets).intersection(
                self._servers) - self._prepared_ready_servers
            if unprepared:
                raise ServerPreparationPending(
                    f"CTX servers lack verified logical context cancellation: {sorted(unprepared)}"
                )

    def _stage_server(self, server: str) -> None:
        pass

    def _unstage_server(self, server: str) -> None:
        pass

    def _unstage_if_idle(self, server: str) -> None:
        token = self._server_reg_tokens.get(server)
        if (server not in self._servers
                and server not in self._prepared_ready_servers and
            (token is None or (server, token) not in self._active_prepares)):
            self._unstage_server(server)

    def _publish_server(self, server: str,
                        registration_id: Optional[str]) -> None:
        if server not in self._servers:
            old_servers = self._servers.copy()
            self._servers = [*old_servers, server]
            self._on_servers_updated(old_servers, self._servers)
        if self._require_context_cancellation and registration_id is not None:
            self._server_registration_ids[server] = registration_id

    async def add_server(self,
                         server: str,
                         *,
                         registration_id: Optional[str] = None,
                         raise_on_capability_error: bool = False) -> bool:
        """Validate a worker before making it available for placement.

        Args:
            server: Worker address.
            registration_id: Observed process registration, if available.
            raise_on_capability_error: Distinguish permanent rejection from
                transient preparation failure for an admission retry owner.

        Returns:
            Whether the worker is admitted. A rejected replacement stays unroutable.

        Raises:
            ContextCancellationCapabilityError: The worker is incompatible and
                raise_on_capability_error is enabled.
        """
        if server in self._servers:
            if (self._require_context_cancellation
                    and registration_id is not None
                    and self._server_registration_ids.get(server)
                    != registration_id):
                # An observed replacement must be validated before this address is routable.
                await self.remove_server(server)
            else:
                logger.warning(f"Server {server} already exists")
                return not self._require_context_cancellation or server in self._prepared_ready_servers
        async with self._lock:
            self._stage_server(server)
        try:
            await self._prepare_server(server)
        except ContextCancellationCapabilityError as error:
            async with self._lock:
                self._unstage_if_idle(server)
            logger.warning(f"Server {server} was not added: {error}")
            if raise_on_capability_error:
                raise
            return False
        except asyncio.CancelledError:
            self._unstage_if_idle(server)
            raise
        except Exception:
            async with self._lock:
                self._unstage_if_idle(server)
            raise
        async with self._lock:
            if server not in self._prepared_ready_servers:
                self._unstage_if_idle(server)
                logger.warning(
                    f"Server {server} was not added because preparation failed")
                return False
            if server not in self._servers:
                self._publish_server(server, registration_id)
        logger.debug(
            f"Added server {server}, {self._server_role.name} current server list: {self._servers}"
        )
        return True

    async def remove_server(self, server: str):
        if server not in self._servers:
            logger.warning(f"Server {server} does not exist")
            return
        async with self._lock:
            self._retire_servers({server})
        logger.debug(
            f"Removed server {server}, current server list: {self._servers}")

    def _retire_servers(self, retired: set[str]) -> None:
        if not retired:
            return
        old_servers = self._servers
        self._servers = [
            server for server in old_servers if server not in retired
        ]
        self._on_servers_updated(old_servers, self._servers)
        self._prepared_ready_servers.difference_update(retired)
        for server in retired:
            self._server_reg_tokens.pop(server, None)
            self._server_info.pop(server, None)
            self._server_registration_ids.pop(server, None)
            self._metadata_registration_keys.pop(server, None)

    def retire_context_registrations(self, registrations: dict[str,
                                                               str]) -> None:
        """Revoke departed grants on the watcher event-loop turn, before any probe can yield."""
        self._retire_servers({
            server
            for server in self._servers if server not in registrations or
            self._server_registration_ids.get(server) != registrations[server]
        })

    async def admit_context_registration(
            self, server: str, registration: str,
            is_current: Callable[[], bool]) -> bool:
        """Probe without staging mutable state; publish only into the same watch incarnation."""
        async with self._context_probe_limit:
            if not is_current():
                return True
            try:
                info = await self._probe_server_info(server)
            except ContextCancellationCapabilityError:
                raise
            except (RuntimeError, OSError):
                return False
        async with self._lock:
            if is_current():
                self._publish_context_registration(server, registration, info)
        return True

    def _publish_context_registration(self, server: str,
                                      registration: Optional[str],
                                      info: dict) -> None:
        self._stage_server(server)
        try:
            self._commit_server_info(server, info)
            # Watch admissions bypass _prepare_server. A refresh from an
            # earlier registration must not update this worker at the same URL.
            self._next_server_reg_token += 1
            self._server_reg_tokens[server] = self._next_server_reg_token
            self._publish_server(server, registration)
        finally:
            if server not in self._servers:
                self._prepared_ready_servers.discard(server)
                self._server_info.pop(server, None)
                self._unstage_if_idle(server)

    async def mirror_servers(self, servers: List[str]) -> None:
        """Replace the server list with ``servers`` without preparing them.

        For a router whose servers are prepared elsewhere (the disaggregated
        coordinator publishes the list): servers that leave lose their
        prepared state and server info; servers that join are not prepared.
        Unlike ``add_server``/``remove_server`` it fetches nothing and does
        not stage servers.
        """
        async with self._lock:
            self._mirror_servers_locked(servers)

    def _mirror_servers_locked(self, servers: list[str]) -> None:
        """Update the mirrored pool while the caller holds the router lock."""
        old_servers = self._servers.copy()
        if old_servers == servers:
            return
        self._servers = list(servers)
        self._on_servers_updated(old_servers, self._servers)
        self._prepared_ready_servers.intersection_update(servers)
        self._server_info = {
            server: info
            for server, info in self._server_info.items() if server in servers
        }
        self._server_reg_tokens = {
            server: tok
            for server, tok in self._server_reg_tokens.items()
            if server in servers
        }

    async def sync_context_grants(self,
                                  servers: list[str],
                                  admissions: dict[str, str],
                                  timeout_s: float,
                                  *,
                                  mirror: bool = False) -> None:
        """Publish each independently verified CTX grant while this snapshot remains current."""
        self.retire_context_registrations(admissions)
        verified = self._server_registration_ids.copy()
        self._server_registration_ids = verified
        pending = [server for server in servers if server not in verified]
        # A refresh can expire with probes still waiting for the semaphore.
        # Start the next pass after the last probe that actually got a slot.
        last = self._last_grant_probe
        if last is not None and last in pending:
            pivot = pending.index(last) + 1
            pending = pending[pivot:] + pending[:pivot]

        async def verify(server: str) -> Optional[RuntimeError]:
            try:
                async with self._context_probe_limit:
                    if self._server_registration_ids is not verified:
                        return None
                    self._last_grant_probe = server
                    info = await self._fetch_server_info(server, timeout_s)
                async with self._lock:
                    if self._server_registration_ids is verified:
                        if mirror:
                            _check_context_capability(server, info)
                            self._publish_server(server, admissions[server])
                        else:
                            self._publish_context_registration(
                                server, admissions[server], info)
            except (ContextCancellationCapabilityError,
                    ServerPreparationPending) as error:
                logger.warning(
                    f"CTX grant at {server} remains unverified: {error}")
                return error
            except (RuntimeError, OSError) as error:
                logger.warning(f"CTX probe unavailable for {server}: {error}")
                return ServerPreparationPending(
                    f"CTX probe unavailable for {server}")
            return None

        errors = await asyncio.gather(*(verify(server) for server in pending))
        if self._server_registration_ids is not verified:
            raise ServerPreparationPending(
                "A newer CTX admission snapshot superseded the probe")
        if not verified:
            for error in errors:
                if error is not None:
                    raise error

    @abstractmethod
    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        """Select server by request and return some intermediate information"""

    @abstractmethod
    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None):
        pass

    async def fail_waiters(self, reason: str) -> int:
        """Fail every request waiting for capacity (``pooled`` routers); returns how many."""
        del reason
        return 0

    def set_unpredicted_priority(self, priority: float) -> None:
        """The priority of requests whose model has no ``priority`` field (``pooled`` routers)."""
        del priority

    async def renew_request(self,
                            request: OpenAIRequest,
                            req_id: Optional[int] = None,
                            timeout_s: Optional[float] = None) -> None:
        """Extend a request reservation while the backend request is active."""
        del request, req_id, timeout_s

    @property
    def reservation_renewal_interval_s(self) -> Optional[float]:
        """Interval in seconds for renewing active stream reservations, or None."""
        return None

    @property
    def routing_key_is_cpu_bound(self) -> bool:
        """Whether ``routing_key()`` does CPU-bound work and should run in a thread."""
        return True

    def routing_key_needs_thread(self, request: OpenAIRequest) -> bool:
        """Allow a router to recognize requests with a cheap routing key."""
        return self.routing_key_is_cpu_bound

    @property
    def session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = aiohttp.ClientSession()
        return self._session

    async def start_server_monitoring(self, poll_interval: float = 10.0):
        """Start monitoring servers update from metadata service"""
        if not self._metadata_server:
            raise RuntimeError("Metadata server is not initialized")

        logger.info(
            f"Starting server monitoring for {self._server_role} servers")
        # Set before the task exists so staleness has a reference point from
        # the very first poll onwards, including the polls that fail.
        self._monitor_started_at = time.monotonic()
        self._last_successful_poll = None
        self._monitor_task = asyncio.create_task(
            self._monitor_servers(poll_interval))

    async def stop_server_monitoring(self):
        """Stop monitoring servers update from metadata service"""
        if self._monitor_task:
            logger.info(
                f"Stopping server monitoring for {self._server_role} servers")
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None

        await self.close()

    async def _monitor_servers(self, poll_interval: float = 10.0):
        while True:
            try:
                if self._require_context_cancellation:
                    try:
                        await self.refresh_protected_context_servers()
                    except ServerPreparationPending as error:
                        logger.warning(
                            f"CTX placement paused until registry recovery: {error}"
                        )
                    else:
                        await self.refresh_server_infos()
                        self._last_successful_poll = time.monotonic()
                    await asyncio.sleep(poll_interval)
                    continue
                # Get servers from metadata
                server_key_map = await self.fetch_live_servers()

                # Check health and get live servers
                live_servers = await self.check_servers_health(server_key_map)

                # Filter by server role if needed
                role_specific_servers = (self._filter_servers_by_role(
                    live_servers, server_key_map) if live_servers else [])

                # Use filtered servers if available. An empty list is a valid
                # state -- every worker of this role is gone -- and must be
                # published so readiness reflects it. Asserting here instead
                # would kill the loop and leave a stale, healthy-looking list.
                final_servers = role_specific_servers
                if not final_servers:
                    logger.warning(
                        f"No live {self._server_role} servers; publishing an "
                        "empty server list for this role")

                # Update server list
                async with self._lock:
                    if final_servers != self._servers:
                        old_servers = self._servers.copy()
                        self._servers = final_servers

                        # Call handler for server list changes
                        self._on_servers_updated(old_servers, self._servers)

                        # Log removed servers
                        for server in old_servers:
                            if server not in final_servers:
                                self._prepared_ready_servers.discard(server)
                                self._server_info.pop(server, None)
                                self._server_reg_tokens.pop(server, None)
                                logger.info(f"Server {server} is removed")

                        # Log added servers
                        for server in final_servers:
                            if server not in old_servers:
                                await self._prepare_server(server)
                                logger.info(f"Server {server} is added")
                    else:
                        logger.debug(
                            f"No change in {self._server_role} server list: {len(self._servers)} servers"
                        )
                if self._server_role == ServerRole.CONTEXT:
                    # Refresh prepared context servers outside self._lock so
                    # routing is never stalled on HTTP I/O.
                    await self.refresh_server_infos()
                self._last_successful_poll = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # Keep polling. Re-raising ends the loop, and a monitor that is
                # no longer running leaves ``self._servers`` frozen on its last
                # value -- which readiness would then read as healthy forever.
                # ``_last_successful_poll`` is deliberately not updated, so
                # ``monitoring_is_stale()`` starts reporting the gap.
                logger.error(f"Error in server monitoring: {e}")

            # Wait before next poll
            await asyncio.sleep(poll_interval)

    async def refresh_protected_context_servers(self,
                                                *,
                                                startup: bool = False) -> None:
        """Refresh the authoritative metadata set before protected placement.

        Empty discovery removes unavailable addresses but does not stop future
        polling. Each new worker must pass the existing capability gate.

        Args:
            startup: Preserve registrations while workers become ready and fail
                immediately on an incompatible worker.

        Raises:
            RuntimeError: A worker is incompatible during strict startup validation.
        """
        server_key_map = await self._read_context_registrations()
        keys_by_server = self._group_registration_keys(server_key_map)
        for server in list(self._servers):
            if (server not in keys_by_server
                    or self._metadata_registration_keys.get(server)
                    != keys_by_server[server]):
                # Revoke obsolete admissions before awaiting health on any peer.
                await self.remove_server(server)
        live_servers = await self.check_servers_health(server_key_map,
                                                       remove_dead=not startup)
        # Recheck the whole fleet once after health I/O.
        current = self._group_registration_keys(
            await self._read_context_registrations())
        healthy = set(live_servers)
        for server in list(self._servers):
            if (server not in healthy or server not in current
                    or self._metadata_registration_keys.get(server)
                    != current[server]):
                await self.remove_server(server)
        candidates = {
            server: frozenset(keys_by_server[server])
            for server in live_servers
            if keys_by_server[server] == current.get(server)
            and server not in self._metadata_registration_keys
        }
        await self._admit_metadata_servers(candidates, startup=startup)

    async def _read_context_registrations(self) -> dict[str, str]:
        """An unreadable registry invalidates all grants, unlike a failed worker probe."""
        try:
            return await self.fetch_live_servers(matching_role_only=True)
        except (*REGISTRY_IO_ERRORS, UnicodeDecodeError) as error:
            # Revoke placement grants together; request records retain their
            # original owners for finish and worker-side cancellation.
            async with self._lock:
                self.retire_context_registrations({})
            raise ServerPreparationPending(
                "Cannot verify CTX registrations") from error

    async def _admit_metadata_servers(self, candidates: dict[str,
                                                             frozenset[str]], *,
                                      startup: bool) -> None:
        """Publish completed probes against one fresh registry read per cohort."""
        limit = asyncio.Semaphore(_MAX_METADATA_HEALTH_PROBES)

        async def probe(server: str) -> dict | None:
            try:
                async with limit:
                    return await self._probe_server_info(server)
            except ContextCancellationCapabilityError:
                raise
            except (RuntimeError, OSError) as error:
                logger.warning(f"Error preparing server {server}: {error}")
                return None

        tasks = {
            asyncio.create_task(probe(server)): (order, server)
            for order, server in enumerate(candidates)
        }
        pending = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED)
                if pending:
                    more, pending = await asyncio.wait(
                        pending, timeout=_METADATA_ADMISSION_BATCH_WINDOW_S)
                    done.update(more)
                current = self._group_registration_keys(
                    await self._read_context_registrations())
                for server, keys in list(
                        self._metadata_registration_keys.items()):
                    if keys != current.get(server):
                        await self.remove_server(server)
                async with self._lock:
                    for task in sorted(done, key=tasks.__getitem__):
                        _, server = tasks[task]
                        keys = candidates[server]
                        if current.get(server) != keys:
                            continue
                        try:
                            info = task.result()
                            if info is None:
                                continue
                            self._publish_context_registration(
                                server,
                                next(iter(keys)) if len(keys) == 1 else None,
                                info)
                        except RuntimeError as error:
                            if startup and not isinstance(
                                    error, ServerPreparationPending):
                                raise
                            logger.warning(
                                f"CTX server {server} remains excluded: {error}"
                            )
                        else:
                            self._metadata_registration_keys[server] = keys
        finally:
            for task in pending:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _group_registration_keys(
            registrations: dict[str, str]) -> dict[str, set[str]]:
        grouped: dict[str, set[str]] = {}
        for key, server in registrations.items():
            grouped.setdefault(server, set()).add(key)
        return grouped

    def _filter_servers_by_role(self, servers: List[str],
                                server_key_map: Dict[str, str]) -> List[str]:
        """Filter servers by role (context or generation)

        Returns an empty list when no server of this role is live. That is a
        legitimate observation, not an error: callers such as a readiness
        probe need to be able to see "this role has no workers left". Raising
        here instead would kill the monitor loop and freeze ``self._servers``
        on its last known-good value, which reports the role as healthy
        forever.
        """
        if not servers:
            return []

        filtered_servers = []
        # Invert to get {url: key} for lookup
        url_to_key = {url: key for key, url in server_key_map.items()}

        for server_url in servers:
            key = url_to_key.get(server_url)
            if key:
                server_metadata = self._metadata_server.get(key)
                if server_metadata:
                    server_type = self._get_server_type(server_metadata)

                    if self._is_matching_role(server_type):
                        filtered_servers.append(server_url)

        return filtered_servers

    def _get_server_type(self, server_metadata: dict) -> str:
        return (server_metadata.get('server_type')
                or server_metadata.get('server_role') or '').lower()

    def _is_matching_role(self, server_type: str) -> bool:
        return (self._server_role == ServerRole.CONTEXT and server_type == 'context') or \
            (self._server_role == ServerRole.GENERATION and server_type == 'generation')

    async def fetch_live_servers(self,
                                 *,
                                 matching_role_only: bool = False
                                 ) -> Dict[str, str]:
        """Return registration keys and URLs, excluding ambiguous roles when filtering."""
        metadata_server = self._metadata_server
        if metadata_server is None:
            raise RuntimeError("Metadata server is not initialized")

        # If metadata server is available, ignore static server list entirely
        server_key_map = {}
        other_roles = set()
        try:

            def read_records() -> list[tuple[str, object]]:
                records = []
                for key in metadata_server.keys():
                    if not key.startswith("trtllm/"):
                        continue
                    try:
                        record = metadata_server.get(key)
                    except (ValueError, RecursionError):
                        if not matching_role_only:
                            raise
                        logger.warning(
                            f"Ignoring unreadable CTX registry record {key!r}")
                        continue
                    records.append((key, record))
                return records

            records = await asyncio.to_thread(
                read_records) if matching_role_only else read_records()
            for key, server_metadata in records:
                if isinstance(server_metadata,
                              dict) and 'url' in server_metadata:
                    url = server_metadata['url']
                    if matching_role_only:
                        if not isinstance(url, str) or not url:
                            continue
                        role = (server_metadata.get('server_type')
                                or server_metadata.get('server_role'))
                        if not isinstance(role, str):
                            other_roles.add(url)
                            continue
                    if matching_role_only and not self._is_matching_role(
                            self._get_server_type(server_metadata)):
                        other_roles.add(url)
                    else:
                        server_key_map[key] = url

            if matching_role_only:
                self._discovered_context_servers = set(server_key_map.values())
                conflicts = self._discovered_context_servers & other_roles
                if conflicts:
                    logger.warning(
                        f"Excluding conflicting CTX registrations: {sorted(conflicts)}"
                    )
                    server_key_map = {
                        key: url
                        for key, url in server_key_map.items()
                        if url not in conflicts
                    }

            if server_key_map:
                logger.debug(
                    f"Using {len(server_key_map)} servers from metadata service"
                )
            elif not self._require_context_cancellation:
                raise ValueError("No servers found in metadata service")

        except Exception as e:
            logger.error(f"Error fetching servers from metadata service: {e}")
            raise

        return server_key_map

    async def check_servers_health(self,
                                   server_key_map: Dict[str, str],
                                   *,
                                   remove_dead: bool = True) -> List[str]:
        """Probe registered workers, optionally removing unhealthy registrations.

        Args:
            server_key_map: Metadata registration keys mapped to worker addresses.
            remove_dead: Whether two failed probes may delete a registration.
                Startup keeps registrations so workers can finish initialization.

        Returns:
            Addresses that passed a health probe.
        """

        async def probe(server_url: str) -> bool:
            try:
                return (await self._check_server_health(server_url)
                        or await self._check_server_health(server_url))
            except Exception as e:
                logger.error(
                    f"Error checking health for server {server_url}: {e}")
                return False

        urls = list(server_key_map.values())
        if self._require_context_cancellation:
            urls = list(dict.fromkeys(urls))
            limit = asyncio.Semaphore(_MAX_METADATA_HEALTH_PROBES)

            async def bounded_probe(url: str) -> bool:
                async with limit:
                    return await probe(url)

            healthy = await asyncio.gather(*(bounded_probe(url)
                                             for url in urls))
            by_url = dict(zip(urls, healthy))
            record_health = [by_url[url] for url in server_key_map.values()]
        else:
            healthy = [await probe(url) for url in urls]
            record_health = healthy
        live_servers = [url for url, ok in zip(urls, healthy) if ok]

        # Remove dead servers from etcd
        for (key, dead_server), ok in zip(server_key_map.items(),
                                          record_health):
            if ok or not remove_dead:
                continue
            try:
                logger.info(
                    f"Removing dead server {dead_server} from metadata server")
                self._metadata_server.remove(key)
            except Exception as e:
                logger.error(
                    f"Error removing dead server from metadata service: {e}")
                # Protected placement still requires a fresh authoritative read.
                if not (self._require_context_cancellation
                        and isinstance(e, REGISTRY_IO_ERRORS)):
                    raise

        return live_servers

    async def _check_server_health(self, server_url) -> bool:
        """Check if a server is healthy by querying its health endpoint"""
        assert self._health_check_timeout is not None, "health_check_timeout is not set"
        try:
            async with self.session.get(
                    f"{server_url}/health",
                    timeout=self._health_check_timeout) as response:
                if response.status != 200:
                    logger.warning(
                        f"Server {server_url} is not healthy (status: {response.status})"
                    )
                    return False
                return True
        except Exception as e:
            logger.warning(f"Server {server_url} is not reachable: {e}")
            return False


class RoundRobinRouter(Router):

    def __init__(self,
                 server_role: ServerRole,
                 servers: List[str] = None,
                 metadata_server_cfg: MetadataServerConfig = None,
                 metadata_server: JsonDictionary = None,
                 **kwargs):
        super().__init__(server_role, servers, metadata_server_cfg,
                         metadata_server, **kwargs)
        self._server_idx = 0

    def _on_servers_updated(self, old_servers, new_servers):
        pass

    def _get_next_server(self) -> str:
        server = self._servers[self._server_idx % len(self._servers)]
        self._server_idx += 1
        return server

    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        del req_id
        if not self._servers:
            if self._metadata_server:
                raise ValueError(
                    f"No {self._server_role} servers available in metadata service"
                )
            else:
                raise ValueError(f"No {self._server_role} servers available")

        async with self._lock:
            server = self._get_next_server()
            if exclude_server and server == exclude_server:
                server = self._get_next_server()
                if server == exclude_server:
                    raise ValueError(
                        f"No available servers after excluding {exclude_server}"
                    )
        return server, {"server_info": self._server_info.get(server, {})}

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None):
        del request, session, success, req_id


class LoadBalancingRouter(LoadBalancingMixin, Router):

    def __init__(self,
                 server_role: ServerRole,
                 servers: List[str] = None,
                 metadata_server_cfg: MetadataServerConfig = None,
                 metadata_server: JsonDictionary = None,
                 use_tokens: bool = False,
                 **kwargs):
        super().__init__(server_role, servers, metadata_server_cfg,
                         metadata_server, **kwargs)
        self._init_load_balancing(servers, use_tokens)
        # The coordinator path cannot retain the request object, so preserve its
        # token weight by disaggregated request ID until /finish arrives.
        self._coord_request_tokens: dict[int, int] = {}

    @property
    def unweighted_singleton(self) -> Optional[str]:
        """Only plain load balancing has no other placement policy to run."""
        if (type(self) is LoadBalancingRouter and not self._use_tokens
                and len(self.servers) == 1):
            return self.servers[0]
        return None

    def _on_servers_updated(self, old_servers, new_servers):
        new_state = {}
        for server in new_servers:
            new_state[server] = (self._server_state.get(server)
                                 or self._create_server_state(server))
        self._server_state = new_state

    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        del req_id
        self._validate_servers_available()

        async with self._lock:
            server = self._select_least_loaded(exclude_server)
            if server is None:
                raise ValueError(
                    f"No available servers after excluding {exclude_server}")
            await self._register_request(server, request)

        return server, {"server_info": self._server_info.get(server, {})}

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None):
        del session, success, req_id
        async with self._lock:
            await self._unregister_request(request)

    # ---- coordinator delegation -------------------------------------------------

    @property
    def routing_key_is_cpu_bound(self) -> bool:
        return self._use_tokens

    def routing_key(self, request: OpenAIRequest) -> dict[str, int]:
        """Return the request's load weight for coordinator-side placement."""
        return {
            "num_tokens":
            get_request_num_tokens(request) if self._use_tokens else 0,
        }

    async def get_next_server_by_key(self,
                                     routing_key,
                                     exclude_server=None,
                                     req_id=None):
        """Place globally and retain the worker-provided token weight by ID."""
        if req_id is None:
            raise ValueError(
                "Load-balancing coordinator routing requires a request ID")
        self._validate_servers_available()
        num_tokens = int((routing_key or {}).get("num_tokens", 0))
        async with self._lock:
            server = self._select_least_loaded(exclude_server)
            if server is None:
                raise ValueError(
                    f"No available servers after excluding {exclude_server}")
            await self._server_state[server].increment_load_by(num_tokens)
            self._req_routing_table[req_id] = server
            self._request_load_state[req_id] = self._server_state[server]
            self._coord_request_tokens[req_id] = num_tokens
        return server, {
            "server_info": self._server_info.get(server, {})
        }, req_id

    async def finish_request_by_id(self, req_id, success=True):
        del success
        if req_id is None:
            return
        async with self._lock:
            self._req_routing_table.pop(req_id, None)
            num_tokens = self._coord_request_tokens.pop(req_id, 0)
            state = self._request_load_state.pop(req_id, None)
            if state is not None:
                await state.decrement_load_by(num_tokens)


class PooledLoadBalancingRouter(LoadBalancingRouter):
    """Generation router that queues requests until a server has a free seat.

    Built for ``load_balancing`` with ``max_requests_per_server`` (generation only). A
    server with fewer active requests than that has a free seat. With a free seat and
    nobody waiting, a request is placed at once by the parent's rule (least loaded,
    round-robin among ties); otherwise it waits in one queue (:class:`SeatPool`), and
    each finished request gives its seat to the first waiter in order: the highest
    request priority first, ties in arrival order, and with ``max_queue_wait_s`` the
    requests that waited that long first. With queue_order shortest_previous_turn, the
    waiters that are not aged go by their conversation's previous seat time instead (see
    :mod:`seat_pool`). In disaggregated serving the coordinator owns the queue; its
    ``select`` waits for the seat outside the reservation lock.

    A request whose context phase has finished (``disaggregated_params.orig_elapsed_s``
    set) ages from its arrival at the orchestrator. With ``kv_transfer_timeout_ms`` every
    request fails once it has waited that long for a seat (see :mod:`seat_pool` for what the
    context side does by then). The value is the smallest one the context servers report in
    ``/server_info`` (:meth:`set_context_router`), else the configured one; there is no bound
    when they all report null.

    A seat is released on the server state it was taken from: a server that leaves while
    requests hold its seats keeps that state, and gets it back if it rejoins, so its seat
    count stays right across a re-registration.

    Placed by request id (the coordinator), the router remembers each finished id for
    ``POOLED_FINISHED_TTL_S`` and refuses a later select for it: a cancelled request's
    /finish can overtake its own /select. After :meth:`fail_waiters` (shutdown) it refuses
    every new request.
    """

    pooled = True

    def __init__(self,
                 server_role: ServerRole,
                 servers: List[str] = None,
                 metadata_server_cfg: MetadataServerConfig = None,
                 metadata_server: JsonDictionary = None,
                 use_tokens: bool = False,
                 max_requests_per_server: int = 1,
                 max_queue_wait_s: Optional[float] = None,
                 kv_transfer_timeout_ms: Optional[float] = None,
                 queue_order: Optional[str] = None,
                 **kwargs: Any) -> None:
        if server_role != ServerRole.GENERATION:
            raise ValueError(
                "max_requests_per_server is a generation router option")
        if use_tokens:
            raise ValueError(
                "max_requests_per_server counts requests; it cannot be "
                "combined with use_tokens")
        super().__init__(server_role,
                         servers,
                         metadata_server_cfg,
                         metadata_server,
                         use_tokens=False,
                         **kwargs)
        if kv_transfer_timeout_ms is not None and (
                isinstance(kv_transfer_timeout_ms, bool)
                or not isinstance(kv_transfer_timeout_ms, (int, float))
                or not math.isfinite(kv_transfer_timeout_ms)
                or kv_transfer_timeout_ms <= 0):
            raise ValueError(
                "kv_transfer_timeout_ms must be a finite positive number or "
                f"None, got {kv_transfer_timeout_ms!r}")
        self._configured_kv_timeout_ms = kv_transfer_timeout_ms
        self._pool = SeatPool(
            max_requests_per_server,
            max_queue_wait_s,
            kv_transfer_timeout_s=(None if kv_transfer_timeout_ms is None else
                                   kv_transfer_timeout_ms / 1000.0),
            order=ORDER_PRIORITY if queue_order is None else queue_order)
        self._by_previous_turn = (
            self._pool.order == ORDER_SHORTEST_PREVIOUS_TURN)
        self._warned_unsized_key = False
        # The server state each granted seat was taken from, by request id.
        self._seat_state: dict[int, ServerState] = {}
        # Removed servers that still have seated requests, by server.
        self._departed_state: dict[str, ServerState] = {}
        self._context_router: Optional[Router] = None
        # The value last read from the context servers (_UNREAD: none yet).
        self._reported_kv_timeout_ms: Any = _UNREAD
        # Request ids finished by id -> when, oldest first.
        self._finished_ids: OrderedDict[int, float] = OrderedDict()
        # Set by fail_waiters: why new requests are refused.
        self._stopping_reason: Optional[str] = None
        # The priority of a request whose model has no priority field (set_unpredicted_priority).
        self._unpredicted_priority: Optional[float] = None
        logger.info(f"PooledLoadBalancingRouter: "
                    f"{self._pool.describe(len(self._servers))}")
        self._warn_if_cap_exceeds_kv_timeout(kv_transfer_timeout_ms)

    def _warn_if_cap_exceeds_kv_timeout(
            self, kv_transfer_timeout_ms: Optional[float]) -> None:
        max_queue_wait_s = self._pool.max_wait_s
        if max_queue_wait_s is None or kv_transfer_timeout_ms is None:
            return
        if max_queue_wait_s * 1000.0 > kv_transfer_timeout_ms:
            logger.warning(
                f"max_queue_wait_s ({max_queue_wait_s} s) exceeds the context "
                f"servers' kv_transfer_timeout_ms ({kv_transfer_timeout_ms} "
                f"ms): a request fails at that timeout before the cap can "
                f"move it ahead")
        elif self._by_previous_turn and max_queue_wait_s * 1000.0 > (
                SHORTEST_TURN_CAP_FRACTION * kv_transfer_timeout_ms):
            logger.warning(
                f"max_queue_wait_s ({max_queue_wait_s} s) is more than "
                f"{SHORTEST_TURN_CAP_FRACTION:.0%} of the context servers' "
                f"kv_transfer_timeout_ms ({kv_transfer_timeout_ms} ms): with "
                f"queue_order shortest_previous_turn, a conversation whose "
                f"previous turn was long waits the cap and then for a seat to "
                f"free, and can fail at that timeout first; keep the cap at "
                f"or below {SHORTEST_TURN_CAP_FRACTION:.0%} of it")

    def set_context_router(self, context_router: Router) -> None:
        """Bound the seat wait by the KV transfer timeout the context servers report."""
        self._context_router = context_router

    def _refresh_kv_timeout(self) -> None:
        """Align the seat-wait bound with the 4-state ``kv_transfer_timeout_ms`` contract.

        States reported by context servers in ``/server_info``:
        1. Key absent (missing): server did not report a timeout (non-disagg or
           legacy worker) -> fall back to ``_configured_kv_timeout_ms``.
        2. ``null`` (``None``): server explicitly configured unbounded KV
           transfer -> unbounded wait when no server reports a positive bound
           or an unspecified ``0``.
        3. ``0``: proto3 ``uint32`` default/unspecified value on remote gRPC
           engines (cannot distinguish unset from unbounded) -> conservatively
           treated as unspecified rather than unbounded; positive bounds still
           win, otherwise fall back to ``_configured_kv_timeout_ms``.
        4. Positive number (``> 0``): explicit upper bound in ms; smallest
           positive bound across all reporting servers wins.
        """
        if self._context_router is None:
            return
        reported = [
            info["kv_transfer_timeout_ms"]
            for info in self._context_router.server_infos().values()
            if "kv_transfer_timeout_ms" in info
        ]
        bounds = [
            value for value in reported
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0
        ]
        has_zero_unspecified = any(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and value == 0 for value in reported)
        if bounds:
            value = min(bounds)
        elif reported and all(value is None for value in reported):
            value = _NO_KV_TIMEOUT
        else:
            value = None
        if value == self._reported_kv_timeout_ms:
            return
        self._reported_kv_timeout_ms = value
        if value is _NO_KV_TIMEOUT:
            value = None
            logger.info(
                "PooledLoadBalancingRouter: the context servers have no "
                "kv_transfer_timeout_ms; generation requests wait for a "
                "seat without a bound")
        elif value is None:
            value = self._configured_kv_timeout_ms
            configured_desc = ("without a bound (configured None)"
                               if value is None else
                               f"at most the configured {value} ms")
            if has_zero_unspecified:
                logger.warning(
                    "PooledLoadBalancingRouter: context server(s) reported "
                    "kv_transfer_timeout_ms=0 (unspecified on proto3); "
                    f"generation requests wait {configured_desc} for a seat")
            else:
                logger.warning(
                    "PooledLoadBalancingRouter: no context server reports "
                    "kv_transfer_timeout_ms in /server_info; generation "
                    f"requests wait {configured_desc} for a seat")
        else:
            logger.info(f"PooledLoadBalancingRouter: generation requests wait "
                        f"at most {value} ms for a seat, the context servers' "
                        f"smallest kv_transfer_timeout_ms")
        self._pool.kv_transfer_timeout_s = (None if value is None else value /
                                            1000.0)
        self._warn_if_cap_exceeds_kv_timeout(value)

    def set_unpredicted_priority(self, priority: float) -> None:
        """Give requests whose model has no ``priority`` field (``/v1/responses``) this priority.

        ``output_length_prediction`` sets the prior's priority here; without it they rank at
        the default priority.
        """
        self._unpredicted_priority = priority

    def _request_priority(self, request: OpenAIRequest) -> Optional[float]:
        """The request's ``priority`` field, else the unpredicted priority.

        A ``priority`` a client sent to a request model that allows extra fields
        (``ResponsesRequest``) is not a priority field and is ignored.
        """
        if has_request_priority(request):
            return request.priority
        return self._unpredicted_priority

    @staticmethod
    def _orig_elapsed_s(request: OpenAIRequest) -> Optional[float]:
        params = getattr(request, "disaggregated_params", None)
        return getattr(params, "orig_elapsed_s", None)

    def _conversation_id(self, request: OpenAIRequest) -> Optional[str]:
        """The request's routing id with shortest_previous_turn, else None.

        An id the server generated for one request (a sub-agent call with only its
        parent's header) names no conversation.
        """
        params = getattr(request, "conversation_params", None)
        if not self._by_previous_turn or params is None:
            return None
        if (getattr(params, "generated_for_one_request", False)
                and getattr(params, "subagent_affinity_id", None) is None):
            return None
        return get_request_routing_id(request)

    def routing_key(self, request: OpenAIRequest) -> dict:
        """The parent's key plus the priority and, past the context phase, ``orig_elapsed_s``.

        With shortest_previous_turn, also conversation_id (see _conversation_id).
        """
        key = super().routing_key(request)
        key["priority"] = priority_or_default(self._request_priority(request))
        orig_elapsed_s = self._orig_elapsed_s(request)
        if orig_elapsed_s is not None:
            key["orig_elapsed_s"] = orig_elapsed_s
        if self._by_previous_turn:
            # Present even when None: the coordinator checks that the worker sizes requests.
            key["conversation_id"] = self._conversation_id(request)
        return key

    def _on_servers_updated(self, old_servers: list[str],
                            new_servers: list[str]) -> None:
        # A leaving server keeps its state while requests hold its seats; it
        # gets that state back if it rejoins, so their releases stay counted.
        for server in old_servers:
            state = self._server_state.get(server)
            if (server not in new_servers and state is not None
                    and state._num_active_requests > 0):
                self._departed_state[server] = state
        super()._on_servers_updated(old_servers, new_servers)
        for server in new_servers:
            state = self._departed_state.pop(server, None)
            if state is not None:
                self._server_state[server] = state
        if len(self._pool):
            # New servers may seat waiters; called with the lock held.
            try:
                asyncio.get_running_loop().create_task(self._redispatch())
            except RuntimeError:
                pass

    async def _redispatch(self) -> None:
        async with self._lock:
            await self._dispatch_locked()

    def _active_servers(self) -> List[str]:
        return [s for s in self._servers if s in self._server_state]

    def _expire_locked(self, waiter: Optional[Waiter] = None) -> None:
        """Fail the waiters past their KV transfer deadline, and ``waiter``."""
        for expired in self._pool.expire(waiter):
            if not expired.future.done():
                expired.future.set_exception(
                    NoGenerationSeatError(self._pool.expiry_message(expired)))

    async def fail_waiters(self, reason: str) -> int:
        """Fail the requests waiting for a seat and refuse new ones (shutdown)."""
        async with self._lock:
            self._stopping_reason = reason
            waiters = self._pool.waiters()
            for waiter in waiters:
                self._pool.remove(waiter.rid)
                if not waiter.future.done():
                    waiter.future.set_exception(NoGenerationSeatError(reason))
        return len(waiters)

    async def _dispatch_locked(self) -> None:
        """Give free seats to waiters, best first. Called with ``self._lock`` held."""
        self._expire_locked()
        while len(self._pool):
            free = [
                s for s in self._active_servers()
                if self._get_server_load(s) < self._pool.seats
            ]
            picked = self._pool.pick(free)
            if picked is None:
                break
            waiter, candidates = picked
            server = self._select_least_loaded(candidates=candidates)
            state = self._server_state[server]
            await state.increment_load_by(0)
            self._req_routing_table[waiter.rid] = server
            self._seat_state[waiter.rid] = state
            self._pool.record_grant(waiter)
            if not waiter.future.done():
                waiter.future.set_result(server)
        servers = self._active_servers()
        self._pool.maybe_log_stats(
            sum(self._get_server_load(s) for s in servers),
            self._pool.seats * len(servers))

    async def _acquire(self,
                       rid: int,
                       priority: Optional[float],
                       exclude_server: Optional[str],
                       orig_elapsed_s: Optional[float] = None,
                       by_id: bool = False,
                       conversation_id: Optional[str] = None,
                       handoff_at: Optional[float] = None) -> str:
        """Wait for a seat and return its server.

        A repeated call for a request that holds a seat returns that seat; one for a
        waiting request shares its place in the queue. Raises ``NoGenerationSeatError``
        once the request has waited the context servers' KV transfer timeout (every
        waiter, when that timeout is known) or when :meth:`fail_waiters` runs at
        shutdown (also for a new request afterwards), and ``ValueError`` if the request
        is finished while it waits or, with ``by_id``, was finished before this call.
        """
        async with self._lock:
            server = self._req_routing_table.get(rid)
            if server is not None:
                # A replay after a lost reply must also respect the handoff.
                if handoff_at is not None:
                    self._refresh_kv_timeout()
                    self._pool.check_handoff(handoff_at)
                return server
            waiter = self._pool.waiter(rid)
            if waiter is None:
                if self._stopping_reason is not None:
                    raise NoGenerationSeatError(self._stopping_reason)
                if by_id and self._was_finished_locked(rid):
                    raise ValueError(f"generation request {rid} was finished "
                                     f"before its placement")
                self._refresh_kv_timeout()
                waiter = self._pool.add(
                    rid,
                    priority,
                    exclude_server,
                    asyncio.get_running_loop().create_future(),
                    orig_elapsed_s,
                    conversation_id,
                    handoff_at=handoff_at)
            waiter.holders += 1
            await self._dispatch_locked()
            waiter.arriving = False
        try:
            try:
                return await asyncio.wait_for(asyncio.shield(waiter.future),
                                              self._pool.remaining_s(waiter))
            except asyncio.TimeoutError:
                async with self._lock:
                    if not waiter.future.done():
                        self._expire_locked(waiter)
                return await asyncio.shield(waiter.future)
        except asyncio.CancelledError:
            async with self._lock:
                waiter.holders -= 1
                if waiter.holders <= 0:
                    if (waiter.future.done() and not waiter.future.cancelled()
                            and waiter.future.exception() is None):
                        # Placed, but nobody will use the seat: give it back.
                        await self._release_locked(rid, success=False)
                    elif self._pool.remove(rid) is not None:
                        waiter.future.cancel()
            raise

    @property
    def sizes_turns(self) -> bool:
        return self._by_previous_turn

    async def _release_locked(self,
                              rid: int,
                              success: bool = True,
                              turn_completed: Optional[bool] = None) -> None:
        server = self._req_routing_table.pop(rid, None)
        if server is None:
            # Finished before its placement: drop it from the queue.
            waiter = self._pool.remove(rid)
            if waiter is not None and not waiter.future.done():
                waiter.future.set_exception(
                    ValueError(
                        "generation request finished while waiting for a seat"))
            return
        self._pool.record_finish(rid, success, turn_completed)
        # Release on the state the seat was taken from, even if its server has
        # left (and maybe rejoined) since.
        state = self._seat_state.pop(rid, None)
        if state is not None:
            await state.decrement_load_by(0)
            if (state._num_active_requests <= 0
                    and self._departed_state.get(server) is state):
                del self._departed_state[server]
        await self._dispatch_locked()

    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        del req_id
        self._validate_servers_available()
        server = await self._acquire(
            id(request),
            self._request_priority(request),
            exclude_server,
            self._orig_elapsed_s(request),
            conversation_id=self._conversation_id(request))
        return server, {"server_info": self._server_info.get(server, {})}

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None,
                             turn_completed: Optional[bool] = None) -> None:
        del session, req_id
        async with self._lock:
            await self._release_locked(id(request), success, turn_completed)

    async def get_next_server_by_key(
            self,
            routing_key: Optional[dict],
            exclude_server: Optional[str] = None,
            req_id: Optional[int] = None) -> tuple[str, dict, int]:
        if req_id is None:
            raise ValueError(
                "Pooled generation routing through the coordinator requires a "
                "request ID")
        self._validate_servers_available()
        routing_key = routing_key or {}
        if (self._by_previous_turn and "conversation_id" not in routing_key
                and not self._warned_unsized_key):
            self._warned_unsized_key = True
            logger.warning(
                "queue_order is shortest_previous_turn, but a /select routing key "
                "has no conversation_id: the worker's generation router does not "
                "set queue_order shortest_previous_turn, so its requests keep "
                "their arrival position; give the workers the same router config"
            )
        handoff_at = routing_key.get("uds_handoff_at")
        if not isinstance(handoff_at, float) or not math.isfinite(handoff_at):
            handoff_at = None
        server = await self._acquire(
            req_id,
            routing_key.get("priority"),
            exclude_server,
            routing_key.get("orig_elapsed_s"),
            by_id=True,
            conversation_id=routing_key.get("conversation_id"),
            handoff_at=handoff_at)
        return server, {
            "server_info": self._server_info.get(server, {})
        }, req_id

    async def finish_request_by_id(
            self,
            req_id: Optional[int],
            success: bool = True,
            turn_completed: Optional[bool] = None) -> None:
        if req_id is None:
            return
        async with self._lock:
            self._remember_finished_locked(req_id)
            await self._release_locked(req_id, success, turn_completed)

    def _remember_finished_locked(self, rid: int) -> None:
        now = time.monotonic()
        finished = self._finished_ids
        finished[rid] = now
        finished.move_to_end(rid)
        while finished and (len(finished) > POOLED_FINISHED_MAX or next(
                iter(finished.values())) <= now - POOLED_FINISHED_TTL_S):
            finished.popitem(last=False)

    def _was_finished_locked(self, rid: int) -> bool:
        finished_at = self._finished_ids.get(rid)
        return (finished_at is not None
                and time.monotonic() - finished_at < POOLED_FINISHED_TTL_S)


class KvCacheAwareRouter(BlockHashMixin, LoadBalancingMixin, Router):

    _server_state_class = KvCacheAwareServerState
    _server_state: dict[str, KvCacheAwareServerState]

    def __init__(self,
                 server_role: ServerRole = None,
                 servers: list[str] = None,
                 metadata_server_cfg: MetadataServerConfig = None,
                 metadata_server: JsonDictionary = None,
                 use_tokens: bool = False,
                 max_batch_size: int = 64,
                 tokens_per_block: Optional[int] = None,
                 custom_tokenizer: Optional[str] = None,
                 tokenizer_dir: Optional[str] = None,
                 use_harmony: Optional[bool] = None,
                 model_path: Optional[str] = None,
                 track_routed_blocks: bool = True,
                 load_weight: float = 0.25,
                 load_cap: float = float("inf"),
                 enable_tokenization_cache: bool = False,
                 checkpoint_format: Optional[str] = None,
                 revision: Optional[str] = None,
                 **kwargs) -> None:
        super().__init__(server_role, servers, metadata_server_cfg,
                         metadata_server, **kwargs)
        self._init_block_hashing(
            tokens_per_block,
            custom_tokenizer,
            tokenizer_dir,
            use_harmony=use_harmony,
            model_path=model_path,
            enable_tokenization_cache=enable_tokenization_cache,
            checkpoint_format=checkpoint_format,
            revision=revision)
        self._init_load_balancing(servers, use_tokens)
        # TODO: use max_num_tokens? per server?
        self._max_batch_size = max_batch_size
        self._load_weight = load_weight
        self._load_cap = load_cap
        self._track_routed_blocks = track_routed_blocks
        self._pending_routed_blocks: dict[int, tuple[list[BlockHash], str]] = {}
        # A coordinator client has no local server pool. The coordinator injects
        # the role's effective hash algorithm so this router can act solely as a
        # routing-key encoder.
        self._routing_hash_algo: Optional[str] = None

    def _create_server_state(self, server: str) -> KvCacheAwareServerState:
        return KvCacheAwareServerState(server, self._use_tokens,
                                       self._tokens_per_block,
                                       lambda: self.session)

    async def close(self):
        for state in self._server_state.values():
            await state.cancel_poll_task()
        await super().close()

    def _stash_routed_blocks(self, key: int,
                             block_hashes: list[list[BlockHash]],
                             hash_algo: str) -> None:
        if not self._track_routed_blocks:
            return
        flat_block_hashes = [h for hashes in block_hashes for h in hashes]
        self._pending_routed_blocks[key] = (flat_block_hashes, hash_algo)

    def _get_server_hash_algo(self, server: str) -> str:
        # Lock-free attribute read; state is seeded at handshake and refreshed
        # by update_with_events.
        return self._server_state[server].hash_algo

    def routing_key_config(self) -> Optional[dict[str, int | str]]:
        """Return the encoding configuration shared by prepared servers."""
        hash_algos = {
            self._get_server_hash_algo(server)
            for server in self._prepared_ready_servers
        }
        if len(hash_algos) > 1:
            raise RuntimeError(
                f"KV-cache-aware routing requires one hash algorithm per role; "
                f"found {sorted(hash_algos)} for {self._server_role}")
        if not hash_algos:
            return None
        return {
            "tokens_per_block": self._tokens_per_block,
            "kv_cache_hash_algo": hash_algos.pop(),
        }

    def set_routing_key_config(self, config: dict[str, int | str]) -> None:
        hash_algo = str(config["kv_cache_hash_algo"])
        if hash_algo not in KV_CACHE_HASH_ALGOS:
            raise ValueError(f"Unknown KV cache hash algorithm {hash_algo!r}; "
                             f"expected one of {sorted(KV_CACHE_HASH_ALGOS)}")
        self._tokens_per_block = int(config["tokens_per_block"])
        self._tpb_auto = False
        self._routing_hash_algo = hash_algo

    def _events_aligned(self, server: str) -> bool:
        worker_tpb = self._server_info.get(server, {}).get("tokens_per_block")
        return worker_tpb is None or worker_tpb == self._tokens_per_block

    def _accept_server_info(self, server: str, server_info: dict) -> None:
        worker_tpb = server_info.get("tokens_per_block")
        if worker_tpb is not None and getattr(self, "_tpb_auto", False):
            if worker_tpb != self._tokens_per_block:
                logger.info(
                    "router tokens_per_block unset: adopting worker's %d on %s",
                    worker_tpb, server)
                self._tokens_per_block = worker_tpb
            self._tpb_auto = False
        elif worker_tpb is not None and worker_tpb != self._tokens_per_block:
            larger = max(worker_tpb, self._tokens_per_block)
            smaller = min(worker_tpb, self._tokens_per_block)
            if larger % smaller != 0:
                raise RuntimeError(
                    f"tokens_per_block mismatch on {server}: "
                    f"router={self._tokens_per_block} worker={worker_tpb} are not divisible. "
                    f"Align kv_cache_config.tokens_per_block so that one evenly divides the other."
                )
            logger.warning(
                "tokens_per_block mismatch on %s: router=%d worker=%d. "
                "KV events from worker cannot align with router block hashes; "
                "skipping event polling and relying on routed-block tracking "
                "for hit rate.", server, self._tokens_per_block, worker_tpb)
        worker_algo = server_info.get("kv_cache_hash_algo")
        known_algos = {
            KV_CACHE_HASH_ALGO_V1,
            KV_CACHE_HASH_ALGO_V2,
            KV_CACHE_HASH_ALGO_V2_SHA256_64,
        }
        if worker_algo is None:
            # Silent default would map a V2 worker's hashes to V1.
            logger.warning(
                f"{server} did not expose kv_cache_hash_algo in /server_info; "
                f"router will assume {KV_CACHE_HASH_ALGO_DEFAULT}.")
        elif worker_algo not in known_algos:
            raise RuntimeError(
                f"Unknown kv_cache_hash_algo on {server}: {worker_algo!r}. "
                f"Router supports {sorted(known_algos)}.")
        else:
            # Persist once so per-request reads can skip the lock+await.
            self._server_state[server].set_hash_algo(worker_algo)

    @staticmethod
    def _content_affinity_key(
            request: OpenAIRequest,
            token_ids: Optional[List[int]] = None) -> Optional[int]:
        """Conversation key from the first messages and the first prompt tokens.

        ``token_ids`` are the router's own ids, for a request it did not write them
        back into: the key must not depend on whether the ids were forwarded.
        """
        messages = getattr(request, "messages", None)
        if not messages:
            return None
        parts = []
        for message in messages[:2]:
            content = (message.get("content") if isinstance(message, dict) else
                       getattr(message, "content", ""))
            parts.append(str(content))
        token_ids = getattr(request, "prompt_token_ids", None) or token_ids
        if token_ids:
            parts.append(str(list(token_ids[:ROUTE_AFFINITY_TOKEN_PREFIX])))
        digest = blake3("".join(parts).encode("utf-8"),
                        key=ROUTE_AFFINITY_HASH_SEED).digest(length=8)
        return int.from_bytes(digest, "little", signed=False)

    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        del req_id
        # Standalone (in-process) entry point = routing_key(tokenize+hash) then
        # the shared _route core -- the SAME core the coordinator path uses.
        algos = None
        if self._require_context_cancellation:
            # Membership can change while the encoder runs on a worker thread.
            algos = {
                self._get_server_hash_algo(s)
                for s in self._placement_servers()
            }
        key = await asyncio.to_thread(self._routing_key_sync, request, algos)
        server, info, _handle = await self._route(key,
                                                  exclude_server=exclude_server,
                                                  request=request)
        return server, info

    def _placement_servers(self) -> list[str]:
        """Return published workers; protected CTX needs a current admission."""
        if not self._require_context_cancellation:
            return self._servers
        admitted = [
            s for s in self._servers if s in self._prepared_ready_servers
        ]
        if not admitted:
            raise ServerPreparationPending(
                "No admitted CTX worker is available")
        return admitted

    def _routing_key_sync(self,
                          request: OpenAIRequest,
                          algos: set[str] | None = None) -> dict:
        """Build the coordinator routing key.

        Tokenization and per-algorithm block hashing are CPU-bound and run in a
        thread. The returned plain dict can be sent over HTTP unchanged.
        """
        cache_salt = self._get_request_cache_salt(request)
        # Hash for every algo any server might use (usually one).
        if algos is None:
            algos = ({self._routing_hash_algo}
                     if self._routing_hash_algo is not None else {
                         self._get_server_hash_algo(s)
                         for s in self._server_state.keys()
                     })
        if not algos:
            raise RuntimeError(
                "KV-cache routing-key encoder has no hash algorithm; "
                "synchronize it with the coordinator before routing")
        token_lists, block_hashes_by_algo = \
            self._tokenize_and_compute_block_hashes_by_algo(
                request, algos, cache_salt)
        return {
            "block_hashes_by_algo":
            block_hashes_by_algo,
            "conv_key":
            self._content_affinity_key(
                request, token_lists[0] if len(token_lists) == 1 else None),
            "num_tokens":
            sum(len(token_list) for token_list in token_lists),
        }

    async def _route(self, key, exclude_server=None, request=None, req_id=None):
        """Route through the core shared by standalone and coordinator paths.

        Servers are scored by cache match and load before applying the load cap,
        conversation affinity, and round-robin tie-breaking. Standalone requests
        are keyed by ``id(request)``; coordinator requests use ``req_id``.
        """
        block_hashes_by_algo = (key or {}).get("block_hashes_by_algo") or {}
        conv_key = (key or {}).get("conv_key")
        num_tokens = (key or {}).get("num_tokens", 0)
        async with self._lock:
            placement_servers = self._placement_servers()
            server_states = {
                server: state
                for server, state in self._server_state.items()
                if server in placement_servers and server != exclude_server
            }
        servers = list(server_states)
        if not servers:
            raise ValueError(
                f"No available servers after excluding {exclude_server}")

        def _hashes(server):
            algo = server_states[server].hash_algo
            return algo, block_hashes_by_algo.get(algo, [])

        workloads = [
            server_states[server].num_active_requests() for server in servers
        ]
        load_fractions = [
            workloads[i] / self._max_batch_size for i in range(len(servers))
        ]
        scores, matches = [], []
        for i, server in enumerate(servers):
            algo, bh = _hashes(server)
            matches.append(await server_states[server].matched_tokens(bh, algo))
            scores.append(matches[-1] / self._tokens_per_block -
                          self._load_weight * workloads[i])
        candidate_idx = [
            i for i, lf in enumerate(load_fractions) if lf < self._load_cap
        ] or list(range(len(servers)))
        affinity = getattr(self, "_route_affinity", None)
        if affinity is None:
            affinity = self._route_affinity = OrderedDict()
        winner = None
        if conv_key is not None:
            pinned = affinity.get(conv_key)
            if pinned in servers:
                pinned_idx = servers.index(pinned)
                if pinned_idx in candidate_idx:
                    winner = pinned_idx
        if winner is None:
            max_score = max(scores[i] for i in candidate_idx)
            tied = [i for i in candidate_idx if scores[i] == max_score]
            winner = tied[self._rr_counter % len(tied)]
        self._rr_counter += 1
        server = servers[winner]
        if conv_key is not None:
            affinity[conv_key] = server
            affinity.move_to_end(conv_key)
            while len(affinity) > ROUTE_AFFINITY_CACHE_SIZE:
                affinity.popitem(last=False)
        hash_algo, block_hashes = _hashes(server)

        # Same load/routing maps as the standalone path; only the key differs:
        # id(request) standalone, disagg req_id under the coordinator (the id that
        # crosses the /finish HTTP hop).
        key = id(request) if req_id is None else req_id
        async with self._lock:
            if self._server_state.get(server) is not server_states[server]:
                if self._require_context_cancellation:
                    raise ServerPreparationPending(
                        "Selected CTX admission is no longer available")
                raise ValueError(
                    f"Selected server {server} is no longer available")
            await server_states[server].increment_load(request)
            self._req_routing_table[key] = server
            self._request_load_state[key] = server_states[server]
            try:
                self._stash_routed_blocks(key, block_hashes, hash_algo)
            except Exception:
                self._req_routing_table.pop(key, None)
                self._request_load_state.pop(key, None)
                await server_states[server].decrement_load(request)
                raise
        return server, {
            "block_hashes": block_hashes,
            "hash_algo": hash_algo,
            "matches": matches,
            "match_length": matches[winner],
            "num_tokens": num_tokens,
            "server_info": self._server_info.get(server, {}),
        }, req_id

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None):
        del req_id
        # Standalone entry point: key by id(request); pass request so token-load
        # accounting matches the increment_load(request) done at route time.
        await self._finish(id(request),
                           success,
                           request=request,
                           session=session)

    async def _finish(self, key, success, request=None, session=None):
        """Finish through the core shared by standalone and coordinator paths.

        This removes the maps populated by ``_route``, decrements load, and
        applies routed blocks only after successful completion.
        """
        async with self._lock:
            server = self._req_routing_table.pop(key, None)
            pending = self._pending_routed_blocks.pop(key, None)
            state = self._request_load_state.pop(key, None)
            if state is not None:
                await state.decrement_load(request)
        if (success and pending is not None and server is not None
                and self._server_state.get(server) is state):
            block_hashes, hash_algo = pending
            self._server_state[server].add_blocks(block_hashes,
                                                  hash_algo=hash_algo)
        if self._server_state.get(server) is state:
            self._poll_server_on_finish(server, session)

    def _poll_server_on_finish(self, server, session=None):
        """Refresh a server's KV-cache block table after a request finishes.

        This is shared by standalone and coordinator finish paths so the block
        table remains warm for delegated routing.
        """
        if (server is not None and server in self._server_state
                and self._events_aligned(server)):
            # Fire-and-forget; poll runs in background and coalesces per server.
            self._server_state[server].schedule_poll_and_update(session)

    # ---- coordinator delegation: thin wrappers over the shared _route core ---
    # The fleet worker computes routing_key() locally; the coordinator (owns
    # _server_state) runs get_next_server_by_key(). Both use the same _route core
    # as the standalone get_next_server.

    def routing_key(self, request: OpenAIRequest):
        """Return the worker-side JSON-serializable routing key.

        The returned tokenization and block hashes are consumed by ``_route``.
        """
        return self._routing_key_sync(request)

    async def get_next_server_by_key(self,
                                     routing_key,
                                     exclude_server=None,
                                     req_id=None):
        """Place a coordinator-side request.

        The shared routing core is keyed by the caller's disaggregated request
        ID rather than ``id(request)``.
        """
        return await self._route(routing_key,
                                 exclude_server=exclude_server,
                                 request=None,
                                 req_id=req_id)

    async def finish_request_by_id(self, req_id, success=True):
        """Finish a coordinator-side request by its disaggregated request ID."""
        if req_id is None:
            return
        await self._finish(req_id, success)

    def _on_servers_updated(self, old_servers, new_servers):
        # Unpublished state can belong to a concurrent admission awaiting /server_info.
        # Only a departure from the published set retires this worker's poll.
        for server in set(old_servers) - set(new_servers):
            state = self._server_state.pop(server, None)
            if state is not None:
                state.request_poll_stop()
        for server in new_servers:
            if server not in self._server_state:
                self._server_state[server] = self._create_server_state(server)


class _BlockHashTrie:
    """Prefix tree mapping block-hash sequences to session IDs.

    Each session ID is stored at every node along its hash path so that
    partial prefix matches are discovered in O(L) time (L = query length).
    """

    class _Node:
        __slots__ = ('children', 'session_ids')

        def __init__(self):
            self.children: dict[int, '_BlockHashTrie._Node'] = {}
            self.session_ids: set[str] = set()

    def __init__(self):
        self._root = self._Node()

    def insert(self, session_id: str, block_hashes: list[int]):
        """Register *session_id* at every node along *block_hashes*."""
        node = self._root
        for h in block_hashes:
            if h not in node.children:
                node.children[h] = self._Node()
            node = node.children[h]
            node.session_ids.add(session_id)

    def remove(self, session_id: str, block_hashes: list[int]):
        """Remove *session_id* from its hash path and prune empty nodes."""
        node = self._root
        path = []  # list of (parent_node, hash_key)
        for h in block_hashes:
            if h not in node.children:
                break
            path.append((node, h))
            node = node.children[h]
            node.session_ids.discard(session_id)
        # Prune empty leaf nodes bottom-up
        for parent, key in reversed(path):
            child = parent.children[key]
            if not child.session_ids and not child.children:
                del parent.children[key]
            else:
                break

    def find_longest_prefix_match(
        self,
        block_hashes: list[int],
        valid_fn: Optional[Callable[[str], bool]] = None,
    ) -> tuple[Optional[str], int]:
        """Return ``(session_id, match_depth)`` for the deepest valid match.

        Returns ``(None, 0)`` when no valid session matches.
        """
        node = self._root
        best_id: Optional[str] = None
        best_depth = 0
        for depth, h in enumerate(block_hashes, 1):
            if h not in node.children:
                break
            node = node.children[h]
            for sid in node.session_ids:
                if valid_fn is None or valid_fn(sid):
                    best_id = sid
                    best_depth = depth
                    break
        return best_id, best_depth

    def session_count(self, block_hashes: list[int]) -> int:
        """Number of sessions whose hash path starts with *block_hashes*."""
        node = self._root
        for h in block_hashes:
            node = node.children.get(h)
            if node is None:
                return 0
        return len(node.session_ids)


def _chained_chunk_hashes(data: bytes, chunk_bytes: int) -> list[int]:
    """One key per full *chunk_bytes* chunk of *data*.

    Each chunk is hashed with keyed blake3 under the previous chunk's full
    digest, so each key identifies the whole prefix up to its chunk; the low 8
    bytes of the digest are the key.
    """
    view = memoryview(data)
    key = CONVERSATION_CONTENT_HASH_SEED
    hashes = []
    for start in range(0, len(view) - chunk_bytes + 1, chunk_bytes):
        key = blake3(view[start:start + chunk_bytes], key=key).digest()
        hashes.append(int.from_bytes(key[:8], "little"))
    return hashes


@dataclass
class _KvTurn:
    """A pending placement or a run of consecutive successful placements."""
    pin: str
    server: Optional[str]
    tokens: int
    first_ts: float
    ts: float  # Last placement, used for expiry and the gap to the next run.
    req_key: Optional[object]


class ConversationRouter(BlockHashMixin, LoadBalancingMixin, Router):
    """Router that provides session affinity for multi-turn conversations.

    Routing priority:
    1. Explicit ``conversation_params.conversation_id`` — sticky
       routing to the previously assigned server.  A conversation_id
       without a server is pinned to the server of the earlier
       conversation whose first request shares the longest block prefix
       with it (for example a subagent that starts from the context of an
       earlier sibling), when that prefix covers at least
       ``new_conversation_min_match_blocks`` blocks and
       ``new_conversation_follow`` allows it; else to the least-loaded
       server.  With ``"specific"`` (the default) the prefix must be
       specific to a few conversations: one earlier conversation has it, or
       the conversations that have it are at most a 1/N share (N servers)
       of the remembered conversations.  A prefix that more conversations
       share, such as a common system prompt, is a preamble: following it
       would put more than one server's share of the new conversations on
       one server.  With ``"always"`` every such match is followed, whatever
       that server's load, and a server's load is its backlog: the
       estimated uncached prompt tokens of the requests in flight on it.  A
       request of a known conversation counts the growth of its prompt
       since the conversation's previous request (at least one block), a
       followed new conversation the part of its prompt past the matched
       prefix, any other request its whole prompt.
    2. Implicit block-hash prefix matching — find the session whose
       stored block hashes share the longest prefix with the new request.
       If the match ratio exceeds ``match_threshold`` the request is
       treated as a continuation.
    3. Fallback — least-loaded server (load-balancing).

    Args:
        use_token_ids: When ``True``, tokenize text requests with a
            real tokenizer (same hashing as ``KvCacheAwareRouter``).
            When ``False`` (default), convert raw text to unicode
            code-point sequences for hashing.  Pre-existing token IDs
            in the request are always used regardless of this flag.
        hash_skip_count: Number of leading tokens or code-points to
            skip before computing block hashes.  Set this to the
            approximate length of a shared system prompt so that every
            request does not trivially prefix-match on the common
            preamble.
        new_conversation_min_match_blocks: Minimum shared prefix, in hash
            blocks of ``tokens_per_block`` tokens or code points, for a new
            conversation_id to follow an earlier conversation.  Matches are
            found at a granularity of
            ``CONVERSATION_CONTENT_STRIDE`` blocks.  ``0`` disables
            following: new conversation_ids go to the least-loaded server
            and request content is never hashed for them.
        use_tokens, max_batch_size, max_num_tokens: accepted for config
            compatibility; ignored, because this router computes its own load.
    """

    CHAR_PER_TOKEN = 5  # approximately 4 characters per token + 1 space

    def __init__(self,
                 server_role: ServerRole,
                 servers: List[str] = None,
                 metadata_server_cfg: MetadataServerConfig = None,
                 metadata_server: JsonDictionary = None,
                 match_threshold: float = 0.75,
                 tokens_per_block: int = 128,
                 use_token_ids: bool = False,
                 hash_skip_count: int = 0,
                 max_sessions: int = 100000,
                 use_harmony: Optional[bool] = None,
                 enable_tokenization_cache: bool = False,
                 new_conversation_min_match_blocks: int = 32,
                 new_conversation_follow: str = "specific",
                 active_kv_ttl_s: float = 0.0,
                 active_kv_inflight_weight: float = 0.5,
                 use_tokens: bool = False,
                 max_batch_size: Optional[int] = None,
                 max_num_tokens: Optional[int] = None,
                 server_preparation_func: Optional[Callable[
                     [str], Awaitable[None]]] = None,
                 disagg_node_id: int = 0,
                 require_context_cancellation: bool = False,
                 context_auth_key: Optional[str] = None) -> None:
        del max_batch_size, max_num_tokens, use_tokens
        super().__init__(
            server_role,
            servers,
            metadata_server_cfg,
            metadata_server,
            server_preparation_func=server_preparation_func,
            require_context_cancellation=require_context_cancellation,
            context_auth_key=context_auth_key)
        self._init_load_balancing(servers)
        self._init_block_hashing(
            tokens_per_block,
            use_harmony=use_harmony,
            enable_tokenization_cache=enable_tokenization_cache)

        if new_conversation_min_match_blocks < 0:
            raise ValueError("new_conversation_min_match_blocks must be >= 0")
        if new_conversation_follow not in ("specific", "always"):
            raise ValueError("new_conversation_follow must be 'specific' or "
                             f"'always', got {new_conversation_follow!r}")
        if (isinstance(active_kv_ttl_s, bool)
                or not isinstance(active_kv_ttl_s, (int, float))
                or not math.isfinite(active_kv_ttl_s) or active_kv_ttl_s < 0):
            raise ValueError("active_kv_ttl_s must be a finite number >= 0")
        if (isinstance(active_kv_inflight_weight, bool)
                or not isinstance(active_kv_inflight_weight, (int, float))
                or not math.isfinite(active_kv_inflight_weight)
                or active_kv_inflight_weight < 0):
            raise ValueError(
                "active_kv_inflight_weight must be a finite number >= 0")
        self._active_kv_ttl_s = float(active_kv_ttl_s)
        self._active_kv_inflight_weight = float(active_kv_inflight_weight)
        self._active_kv_convs: dict[str, tuple[str, int, float]] = {}
        self._server_active_kv: dict[str, int] = {s: 0 for s in (servers or [])}
        self._server_inflight_reqs: dict[str, int] = {
            s: 0
            for s in (servers or [])
        }
        self._req_inflight_server: dict[object, str] = {}
        # A settled prefix and any overlapping turns, keyed by true conversation.
        self._kv_turns: dict[str, list[_KvTurn]] = {}
        self._active_kv_undo: dict[object, str] = {}
        self._kv_by_pin: dict[str, set[str]] = {}
        self._kv_expiry: list[tuple[float, str]] = []
        # Anonymous coordinator turns have no sticky session to bound their
        # lifetime. Cap them separately so they cannot evict conversation pins.
        self._anonymous_kv: OrderedDict[str, None] = OrderedDict()
        self._active_kv_placements = 0
        if self._active_kv_ttl_s > 0:
            logger.info(
                "ConversationRouter: active-KV-aware placement enabled "
                f"(ttl={self._active_kv_ttl_s:.1f}s, "
                f"inflight_weight={self._active_kv_inflight_weight:.2f})")
        self._match_threshold = match_threshold
        self._use_token_ids = use_token_ids
        self._hash_skip_count = hash_skip_count
        self._max_sessions = max_sessions
        self._new_conv_min_match_blocks = new_conversation_min_match_blocks
        # Follow every match and count load as the uncached-token backlog.
        self._follow_every_match = (new_conversation_min_match_blocks > 0
                                    and new_conversation_follow == "always")
        self._disagg_node_id = disagg_node_id

        # conversation_id -> strided block hashes of its first request (LRU),
        # indexed by a prefix tree separate from the implicit-session one.
        self._conv_content: OrderedDict[str, list[int]] = OrderedDict()
        self._conv_content_trie = _BlockHashTrie()
        # conversation_id -> estimated prompt tokens of its latest request,
        # for the backlog load of its next request ("always" only).
        self._conv_num_tokens: dict[str, int] = {}
        # The requests in flight that set their conversation's entry above,
        # chained in the order they set it: request key -> [conversation_id,
        # the entry before it, key of the previous request in flight, key of
        # the next]. A request that fails is taken out of the chain, so that
        # a retry is not taken for a turn whose prompt the server holds.
        # conversation_id -> key of the last request in its chain.
        self._conv_tokens_undo: dict[object, list] = {}
        self._conv_tokens_setter: dict[str, object] = {}
        self._num_new_conversations = 0
        self._num_new_conversations_followed = 0
        if self._follow_every_match:
            logger.info(
                "ConversationRouter: new conversation_ids follow the longest "
                "matching earlier conversation (min_match_blocks="
                f"{self._new_conv_min_match_blocks}, tokens_per_block="
                f"{self._tokens_per_block}); load is the backlog of "
                "uncached prompt tokens")

        # conversation_id -> (server, block_hashes)  LRU-ordered
        self._session_table: OrderedDict[str,
                                         tuple[str,
                                               list[int]]] = (OrderedDict())
        # Prefix tree for O(L) block-hash matching
        self._hash_trie = _BlockHashTrie()
        # server -> set of conversation_ids (reverse index)
        self._server_sessions: dict[str, set[str]] = {
            s: set()
            for s in (servers or [])
        }
        self._implicit_id_counter = 0

        # In-flight content-load tracking: estimated tokens currently
        # being processed on each server.  Incremented on assignment,
        # decremented on finish.  When loads are equal, round-robin
        # breaks ties to ensure balanced assignment.
        self._server_content_load: dict[str, int] = {
            s: 0
            for s in (servers or [])
        }
        # Load charges retain the server incarnation that received the work.
        self._req_content_entry: dict[int, tuple[str, int, ServerState]] = {}
        # The disagg req_id replaces id(request) across the coordinator HTTP hop.
        self._coord_pending: dict[int, tuple[str, int, ServerState]] = {}

    # ── content-based load tracking ──

    def _estimate_content_weight(
            self,
            request: OpenAIRequest,
            block_hashes: Optional[list[int]] = None) -> int:
        """Estimate request weight in tokens without tokenization.

        When *block_hashes* are available (IMPLICIT / FALLBACK paths),
        uses ``len(block_hashes) * tokens_per_block``.  Otherwise
        estimates from text character length.
        """
        if block_hashes is not None:
            return len(block_hashes) * self._tokens_per_block
        text = self._extract_text(request)
        return max(len(text) // self.CHAR_PER_TOKEN, 1)

    def _add_content_load(self, server: str, request: OpenAIRequest,
                          weight: int):
        self._server_content_load[server] = (
            self._server_content_load.get(server, 0) + weight)
        self._req_content_entry[id(request)] = (server, weight,
                                                self._server_state[server])

    def _remove_content_load(self, server: str, weight: int,
                             owner: ServerState):
        if (server in self._server_content_load
                and (not self._require_context_cancellation
                     or self._server_state.get(server) is owner)):
            self._server_content_load[server] = max(
                0, self._server_content_load[server] - weight)

    def _get_content_load(self, server: str) -> int:
        return self._server_content_load.get(server, 0)

    def _get_server_load(self, server: str) -> int:
        """Use content weight so ``_select_least_loaded`` balances by
        estimated tokens rather than request count.
        """
        return self._get_content_load(server)

    def _on_servers_updated(self, old_servers, new_servers):
        """Rebuild reverse index and evict stale sessions.

        Also syncs ``LoadBalancingMixin._server_state`` so that
        ``_select_least_loaded`` stays consistent with the live server list.
        """
        # Sync load-balancer state (same pattern as RoundRobinRouter).
        new_state = {}
        for server in new_servers:
            new_state[server] = (self._server_state.get(server)
                                 or self._create_server_state(server))
        self._server_state = new_state

        new_server_sessions: dict[str, set[str]] = {}
        for server in new_servers:
            new_server_sessions[server] = self._server_sessions.get(
                server, set())
            if server not in self._server_content_load:
                self._server_content_load[server] = 0
            if server not in self._server_active_kv:
                self._server_active_kv[server] = 0
            if server not in self._server_inflight_reqs:
                self._server_inflight_reqs[server] = 0

        # Evict sessions pointing to removed servers
        removed_servers = set(old_servers) - set(new_servers)
        for removed in removed_servers:
            for conv_id in list(self._server_sessions.get(removed, ())):
                entry = self._session_table.pop(conv_id, None)
                if entry is not None:
                    self._hash_trie.remove(conv_id, entry[1])
                self._forget_conversation_content(conv_id)
            self._server_content_load.pop(removed, None)
            self._server_active_kv.pop(removed, None)
            self._server_inflight_reqs.pop(removed, None)
        if removed_servers:
            # Addresses can be reused. Late finishes must not debit a new worker.
            for table in (self._req_inflight_server, self._req_routing_table):
                for handle, addr in list(table.items()):
                    if addr in removed_servers:
                        del table[handle]
            for table in (self._req_content_entry, self._coord_pending):
                for handle, entry in list(table.items()):
                    if entry[0] in removed_servers:
                        del table[handle]
            # Affinity pins and KV owners can differ. Retire even saved owners,
            # keeping pending turns so a failure can expose a live predecessor.
            now = time.monotonic()
            for key, turns in list(self._kv_turns.items()):
                if any(t.server in removed_servers for t in turns):
                    for turn in turns:
                        if turn.server in removed_servers:
                            turn.server = None
                    self._settle_active_kv(key, now)

        self._server_sessions = new_server_sessions

    # ── active-KV resident tracking (TTL-bounded per-server working set) ──

    def _get_active_kv_id(self, request: OpenAIRequest) -> Optional[str]:
        """True conversation_id (preferred over subagent_affinity_id) for KV accounting."""
        return get_request_conversation_id(
            request) or self._get_conversation_id(request)

    @staticmethod
    def _relayed_token_count(request: OpenAIRequest) -> Optional[int]:
        """Capture CTX int32 IDs before hashing can render stripped history."""
        params = request.disaggregated_params
        if params is None or params.request_type != "generation_only":
            return None
        encoded = getattr(request, "prompt_token_ids_b64", None)
        if encoded:
            padding = 2 if encoded.endswith("==") else int(
                encoded.endswith("="))
            return max(1, (len(encoded) // 4 * 3 - padding) // 4)
        return None

    def _estimate_prompt_tokens_fast(self, request: OpenAIRequest) -> int:
        """Fast O(messages) prompt-token estimate without large string joins."""
        token_ids = self._try_extract_token_ids(request)
        if token_ids is not None:
            return max(sum(len(ids) for ids in token_ids), 1)
        params = request.disaggregated_params
        if (params is not None and params.request_type == "generation_only"
                and params.ctx_usage is not None
                and params.ctx_usage.prompt_tokens > 0):
            return params.ctx_usage.prompt_tokens
        if isinstance(request, ChatCompletionRequest):
            total_chars = 0
            for msg in request.messages:
                is_dict = isinstance(msg, dict)
                content = msg.get("content") if is_dict else getattr(
                    msg, "content", None)
                if isinstance(content, str):
                    total_chars += len(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            t = part.get("text")
                            if isinstance(t, str):
                                total_chars += len(t)
                        elif isinstance(part, str):
                            total_chars += len(part)
                rc = (msg.get("reasoning_content") if is_dict else getattr(
                    msg, "reasoning_content", None))
                if isinstance(rc, str):
                    total_chars += len(rc)
                tcalls = msg.get("tool_calls") if is_dict else getattr(
                    msg, "tool_calls", None)
                if isinstance(tcalls, list):
                    for tc in tcalls:
                        fn = (tc.get("function") if isinstance(tc, dict) else
                              getattr(tc, "function", None))
                        if fn is not None:
                            args = (fn.get("arguments") if isinstance(fn, dict)
                                    else getattr(fn, "arguments", None))
                            if isinstance(args, str):
                                total_chars += len(args)
            tools = getattr(request, "tools", None)
            if isinstance(tools, list) and tools:
                for tool in tools:
                    fn = (tool.get("function") if isinstance(tool, dict) else
                          getattr(tool, "function", None))
                    if fn is not None:
                        desc = (fn.get("description") if isinstance(fn, dict)
                                else getattr(fn, "description", None))
                        if isinstance(desc, str):
                            total_chars += len(desc)
                        params = (fn.get("parameters") if isinstance(fn, dict)
                                  else getattr(fn, "parameters", None))
                        if params is not None:
                            total_chars += len(str(params))
            return max(total_chars // self.CHAR_PER_TOKEN, 1)
        if isinstance(request, ResponsesRequest):
            return max(
                len(responses_request_text(request)) // self.CHAR_PER_TOKEN, 1)
        prompt = getattr(request, "prompt", None)
        if isinstance(prompt, str):
            return max(len(prompt) // self.CHAR_PER_TOKEN, 1)
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], str):
                return max(
                    sum(len(p) for p in prompt) // self.CHAR_PER_TOKEN, 1)
            if prompt and isinstance(prompt[0], int):
                return max(len(prompt), 1)
            if prompt and isinstance(prompt[0], list):
                return max(sum(len(p) for p in prompt), 1)
        return max(len(self._extract_text(request)) // self.CHAR_PER_TOKEN, 1)

    def _expire_active_kv(self, now: float) -> None:
        # Rollback can restore an older timestamp behind newer placements.
        # Match the subtraction in _settle_active_kv at the floating-point TTL boundary.
        while (self._kv_expiry
               and now - self._kv_expiry[0][0] > self._active_kv_ttl_s):
            ts, key = heapq.heappop(self._kv_expiry)
            turns = self._kv_turns.get(key)
            if turns and turns[-1].ts == ts:
                self._settle_active_kv(key, now)

    def _settle_active_kv(self,
                          key: str,
                          now: float,
                          failed: Optional[object] = None,
                          evicted: Optional[str] = None) -> None:
        """Replay raw estimates in placement order, compacting settled turns."""
        old = self._active_kv_convs.pop(key, None)
        if old and old[0] in self._server_active_kv:
            self._server_active_kv[old[0]] -= old[1]
        turns = self._kv_turns.pop(key)
        for pin in {t.pin for t in turns}:
            keys = self._kv_by_pin.get(pin)
            if keys:
                keys.discard(key)
                if not keys:
                    del self._kv_by_pin[pin]

        if evicted is not None:
            # Drop the evicted setter and everything it could roll back to.
            last = max(i for i, t in enumerate(turns) if t.pin == evicted)
            for turn in turns[:last + 1]:
                self._active_kv_undo.pop(turn.req_key, None)
            turns = turns[last + 1:]
        if failed is not None:
            turns = [t for t in turns if t.req_key != failed]
        if not turns or now - turns[-1].ts > self._active_kv_ttl_s:
            self._anonymous_kv.pop(key, None)
            for turn in turns:
                self._active_kv_undo.pop(turn.req_key, None)
            return

        compacted: list[_KvTurn] = []
        tokens = 0
        for turn in turns:
            prev = compacted[-1] if compacted else None
            continuous = (prev is not None and prev.server == turn.server
                          and turn.first_ts - prev.ts <= self._active_kv_ttl_s)
            tokens = max(tokens, turn.tokens) if continuous else turn.tokens
            if (prev is not None and prev.req_key is None
                    and turn.req_key is None):
                if len(compacted) == 1:
                    # No earlier pending request can change the settled base.
                    turn.tokens = tokens
                    compacted[0] = turn
                    continue
                if continuous and prev.pin == turn.pin:
                    # Behind a pending request, keep only this run's own peak.
                    # Earlier charges can still roll back or be evicted by pin.
                    prev.tokens = max(prev.tokens, turn.tokens)
                    prev.ts = turn.ts
                    continue
            compacted.append(turn)
        turns = compacted
        if turns[0].req_key is None and turns[0].server is None:
            # A retired worker has no base to restore.
            turns = turns[1:]
        if not turns:
            self._anonymous_kv.pop(key, None)
            return
        self._kv_turns[key] = turns
        for turn in turns:
            self._kv_by_pin.setdefault(turn.pin, set()).add(key)
        latest = turns[-1]
        if latest.server is not None:
            self._active_kv_convs[key] = (latest.server, tokens, latest.ts)
            self._server_active_kv[latest.server] += tokens
        if old is None or old[2] != latest.ts:
            heapq.heappush(self._kv_expiry, (latest.ts, key))
        # Bound stale heap entries even when a single hot key is refreshed.
        if len(self._kv_expiry) > 2 * len(self._kv_turns) + 64:
            self._kv_expiry = [(v[-1].ts, k) for k, v in self._kv_turns.items()]
            heapq.heapify(self._kv_expiry)

    def _record_active_kv(self,
                          kv_key: Optional[str],
                          server: str,
                          tokens: Optional[int],
                          req_key: Optional[object] = None,
                          now: Optional[float] = None,
                          pin: Optional[str] = None) -> None:
        if self._active_kv_ttl_s <= 0 or not self._max_sessions:
            return
        ts = time.monotonic() if now is None else now
        self._expire_active_kv(ts)
        if not kv_key:
            if tokens is None:
                return
            # The coordinator cannot match anonymous prefixes. Charge each
            # placement independently, even when a request ID is reused.
            if len(self._anonymous_kv) >= self._max_sessions:
                oldest, _ = self._anonymous_kv.popitem(last=False)
                self._settle_active_kv(oldest, ts, evicted=oldest)
            kv_key = f"anonymous:{uuid.uuid4().hex}"
            self._anonymous_kv[kv_key] = None
        turn = _KvTurn(pin or kv_key, server, max(int(tokens or 1), 1), ts, ts,
                       req_key)
        self._kv_turns.setdefault(kv_key, []).append(turn)
        if req_key is not None:
            self._active_kv_undo[req_key] = kv_key
        self._settle_active_kv(kv_key, ts)

    def _finish_active_kv(self, req_key: Optional[object],
                          success: bool) -> None:
        key = self._active_kv_undo.pop(req_key, None)
        if key is None:
            return
        if success:
            for turn in self._kv_turns[key]:
                if turn.req_key == req_key:
                    turn.req_key = None
                    break
        self._settle_active_kv(key,
                               time.monotonic(),
                               failed=None if success else req_key)

    def _inc_inflight_req(self, req_key: Optional[object], server: str) -> None:
        if req_key is None:
            return
        self._server_inflight_reqs[server] += 1
        self._req_inflight_server[req_key] = server

    def _dec_inflight_req(self, req_key: Optional[object]) -> None:
        if req_key is None:
            return
        server = self._req_inflight_server.pop(req_key, None)
        if server is not None and server in self._server_inflight_reqs:
            self._server_inflight_reqs[server] = max(
                0, self._server_inflight_reqs[server] - 1)

    def _select_active_kv_least_loaded(self,
                                       exclude_server: Optional[str] = None
                                       ) -> Optional[str]:
        candidates = [s for s in self._servers if s != exclude_server]
        if not candidates:
            return None
        now = time.monotonic()
        self._expire_active_kv(now)
        kvs = {s: self._server_active_kv.get(s, 0) for s in candidates}
        # Always use in-flight request count (identical dimension in coordinator & standalone).
        infs = {s: self._server_inflight_reqs.get(s, 0) for s in candidates}
        avg_kv = max(sum(kvs.values()) / len(candidates), 1.0)
        avg_inf = max(sum(infs.values()) / len(candidates), 1.0)
        w_inf = self._active_kv_inflight_weight
        scores = {
            s: (kvs[s] / avg_kv) + w_inf * (infs[s] / avg_inf)
            for s in candidates
        }
        min_score = min(scores.values())
        tied = [s for s in candidates if abs(scores[s] - min_score) <= 1e-12]
        server = tied[self._rr_counter % len(tied)]
        self._rr_counter += 1
        self._active_kv_placements += 1
        if self._active_kv_placements % 1000 == 0:
            kv_vals = [self._server_active_kv.get(s, 0) for s in self._servers]
            inf_vals = [
                self._server_inflight_reqs.get(s, 0) for s in self._servers
            ]
            mean_kv = max(sum(kv_vals) / max(len(kv_vals), 1), 1.0)
            logger.info(
                f"ConversationRouter[active_kv]: placements={self._active_kv_placements} "
                f"active_convs={len(self._active_kv_convs)} "
                f"kv_Mtok min/avg/max={min(kv_vals)/1e6:.2f}/{mean_kv/1e6:.2f}/{max(kv_vals)/1e6:.2f} "
                f"(max/avg={max(kv_vals)/mean_kv:.3f}) "
                f"inflight min/max={min(inf_vals)}/{max(inf_vals)}")
        return server

    # ── text extraction & block-hash prefix matching ──

    @staticmethod
    def _extract_text(request: OpenAIRequest) -> str:
        """Return a canonical text representation of the request content."""
        if isinstance(request, ResponsesRequest):
            return responses_request_text(request)
        if isinstance(request, ChatCompletionRequest):
            parts = []
            for msg in request.messages:
                m = msg if isinstance(msg, dict) else dict(msg)
                parts.append(f"{m.get('role', '')}:{m.get('content', '')}")
            return "\n".join(parts)

        # CompletionRequest
        prompt = request.prompt
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], str):
                return "\n".join(prompt)
            return str(prompt)
        return str(prompt)

    @staticmethod
    def _try_extract_token_ids(
            request: OpenAIRequest) -> Optional[list[list[int]]]:
        """Return pre-existing token-ID lists from the request.

        Returns ``None`` when the request does not already carry them.
        """
        if isinstance(request, ResponsesRequest):
            token_ids = request.relayed_prompt_token_ids()
            return None if token_ids is None else [token_ids]
        if isinstance(request, ChatCompletionRequest):
            if request.prompt_token_ids is not None:
                return [request.prompt_token_ids]
            return None

        # CompletionRequest
        prompt = request.prompt
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], list):
                return prompt
            if prompt and isinstance(prompt[0], int):
                return [prompt]
        return None

    def _request_to_block_hashes(self, request: OpenAIRequest) -> list[int]:
        """Compute block hashes for *request*.

        Resolution order:
        1. Pre-existing token IDs in the request → use directly.
        2. ``use_token_ids=True`` → tokenize text via ``_tokenize()``.
        3. Fallback → convert raw text to unicode code-point sequences.

        When ``hash_skip_count > 0`` the first *hash_skip_count*
        elements (tokens or code-points) are stripped before hashing,
        which is useful for ignoring a shared system prompt that would
        otherwise cause every request to prefix-match.
        """
        token_ids = self._try_extract_token_ids(request)
        if token_ids is not None:
            int_sequences = token_ids
            skip_count = self._hash_skip_count
        elif self._use_token_ids:
            int_sequences = self._tokenize(request)
            skip_count = self._hash_skip_count
        else:
            text = self._extract_text(request)
            int_sequences = self._text_to_int_sequences([text])
            skip_count = self._hash_skip_count * self.CHAR_PER_TOKEN

        if skip_count > 0:
            int_sequences = [seq[skip_count:] for seq in int_sequences]

        return self._compute_block_hashes(int_sequences)[0]

    def _find_matching_session(self, block_hashes: list[int],
                               exclude_server: Optional[str]) -> Optional[str]:
        """Find the session with the longest matching block-hash prefix.

        Uses ``_hash_trie`` for O(L) lookup.  Returns ``None`` when no
        session meets the match-ratio threshold.
        """
        if not block_hashes:
            return None

        def _valid(conv_id: str) -> bool:
            entry = self._session_table.get(conv_id)
            if entry is None:
                return False
            server = entry[0]
            return (server in self._server_state and server != exclude_server)

        best_conv_id, best_depth = self._hash_trie.find_longest_prefix_match(
            block_hashes, _valid)

        if best_conv_id is None:
            return None
        ratio = best_depth / len(block_hashes)
        if ratio >= self._match_threshold:
            best_server = self._session_table[best_conv_id][0]
            logger.debug(
                f"ConversationRouter: implicit match conv_id={best_conv_id}, "
                f"server={best_server}, match_ratio={ratio:.3f} "
                f"({best_depth}/{len(block_hashes)} blocks)")
            return best_conv_id
        return None

    # ── routing helpers ──

    def _get_conversation_id(self, request: OpenAIRequest) -> Optional[str]:
        return get_request_routing_id(request)

    def _generate_implicit_id(self) -> str:
        self._implicit_id_counter += 1
        return f"conv_id:{self._disagg_node_id}_{self._implicit_id_counter}"

    def _update_session(self, conv_id: str, server: str,
                        block_hashes: list[int]):
        old = self._session_table.get(conv_id)
        if old is not None:
            old_server, old_hashes = old
            if old_server in self._server_sessions:
                self._server_sessions[old_server].discard(conv_id)
            self._hash_trie.remove(conv_id, old_hashes)
        self._session_table[conv_id] = (server, block_hashes)
        self._session_table.move_to_end(conv_id)
        self._hash_trie.insert(conv_id, block_hashes)
        if server in self._server_sessions:
            self._server_sessions[server].add(conv_id)
        # LRU eviction when over capacity
        while len(self._session_table) > self._max_sessions:
            self._evict_oldest_session()

    def _evict_oldest_session(self):
        """Remove the least-recently-used session from all indices."""
        conv_id, (server, hashes) = self._session_table.popitem(last=False)
        self._hash_trie.remove(conv_id, hashes)
        if server in self._server_sessions:
            self._server_sessions[server].discard(conv_id)
        for key in tuple(self._kv_by_pin.get(conv_id, ())):
            self._settle_active_kv(key, time.monotonic(), evicted=conv_id)
        self._forget_conversation_content(conv_id)

    # ── placement of new conversation_ids ──

    def _is_routable_session(self, conv_id: str,
                             exclude_server: Optional[str]) -> bool:
        entry = self._session_table.get(conv_id)
        return (entry is not None and entry[0] in self._server_state
                and entry[0] != exclude_server)

    def _needs_content(self, conv_id: str,
                       exclude_server: Optional[str]) -> bool:
        """Whether placing *conv_id* needs the content of its request."""
        return (self._new_conv_min_match_blocks > 0
                and not self._is_routable_session(conv_id, exclude_server))

    def _conversation_content_hashes(self, request: OpenAIRequest) -> list[int]:
        """One key per ``CONVERSATION_CONTENT_STRIDE`` blocks of *request*.

        Each key identifies the whole prefix up to its chunk (chained keyed
        blake3), so the list is a valid trie path. The keys are only compared
        with each other, also between the workers and the coordinator of a
        two-step setup, never with worker block keys; hashing bytes in a few
        calls keeps a long first request cheap on the event loop. The input is
        chosen as in ``_request_to_block_hashes``: token ids when the request
        carries them or ``use_token_ids`` is set (as int32), else the text's
        code points (as UTF-32), after ``hash_skip_count`` leading elements.
        """
        token_ids = self._try_extract_token_ids(request)
        if token_ids is None and self._use_token_ids:
            token_ids = self._tokenize(request)
        if token_ids is not None:
            tokens = array("i", token_ids[0][self._hash_skip_count:])
            if sys.byteorder != "little":
                tokens.byteswap()
            data = tokens.tobytes()
        else:
            skip = self._hash_skip_count * self.CHAR_PER_TOKEN
            data = self._extract_text(request)[skip:].encode(
                "utf-32-le", errors="surrogatepass")
        chunk_bytes = 4 * CONVERSATION_CONTENT_STRIDE * self._tokens_per_block
        return _chained_chunk_hashes(data, chunk_bytes)

    def _remember_conversation_content(self, conv_id: str,
                                       content_hashes: list[int]):
        self._conv_content[conv_id] = content_hashes
        self._conv_content_trie.insert(conv_id, content_hashes)
        while len(self._conv_content) > CONVERSATION_CONTENT_CACHE_SIZE:
            old_id, old_hashes = self._conv_content.popitem(last=False)
            self._conv_content_trie.remove(old_id, old_hashes)

    def _forget_conversation_content(self, conv_id: str):
        content_hashes = self._conv_content.pop(conv_id, None)
        if content_hashes is not None:
            self._conv_content_trie.remove(conv_id, content_hashes)
        self._conv_num_tokens.pop(conv_id, None)
        self._conv_tokens_setter.pop(conv_id, None)

    def _record_conversation_tokens_setter(self, key: object, conv_id: str,
                                           previous: Optional[int]):
        """Note that the request *key* set *conv_id*'s prompt-token entry.

        *previous* is the entry before it. Call with ``self._lock`` held.
        """
        prev_key = self._conv_tokens_setter.get(conv_id)
        if prev_key is not None:
            self._conv_tokens_undo[prev_key][3] = key
        self._conv_tokens_undo[key] = [conv_id, previous, prev_key, None]
        self._conv_tokens_setter[conv_id] = key

    def _finish_conversation_tokens(self, key: object, success: bool):
        """Settle the prompt-token entry the request *key* set, if any.

        A request that succeeds leaves its entry, and the requests of its
        conversation in flight before it no longer set the entry. One that
        fails is taken out of its conversation's chain: if a later request is
        in flight, that one puts back the entry from before the failed one
        should it fail too; otherwise that entry is put back now. Call with
        ``self._lock`` held.
        """
        undo = self._conv_tokens_undo.pop(key, None)
        if undo is None:
            return
        conv_id, previous, prev_key, next_key = undo
        if success:
            if prev_key is not None:
                self._conv_tokens_undo[prev_key][3] = None
            if next_key is not None:
                self._conv_tokens_undo[next_key][2] = None
            elif self._conv_tokens_setter.get(conv_id) == key:
                del self._conv_tokens_setter[conv_id]
            return
        if prev_key is not None:
            self._conv_tokens_undo[prev_key][3] = next_key
        if next_key is not None:
            later = self._conv_tokens_undo[next_key]
            later[1], later[2] = previous, prev_key
            return
        if self._conv_tokens_setter.get(conv_id) != key:
            # A later request succeeded, or placing the conversation again
            # dropped its entry, since.
            return
        if previous is None:
            self._conv_num_tokens.pop(conv_id, None)
        else:
            self._conv_num_tokens[conv_id] = previous
        if prev_key is None:
            del self._conv_tokens_setter[conv_id]
        else:
            self._conv_tokens_setter[conv_id] = prev_key

    def _request_tokens(self, request: OpenAIRequest) -> tuple[int, float]:
        """``(estimated prompt tokens, tokens per hash block)`` of *request*.

        Text is estimated at ``CHAR_PER_TOKEN`` characters per token, and so
        is a hash block of code points; nothing is tokenized.
        """
        token_ids = self._try_extract_token_ids(request)
        if token_ids is not None:
            return (sum(len(ids)
                        for ids in token_ids), float(self._tokens_per_block))
        num_tokens = max(
            len(self._extract_text(request)) // self.CHAR_PER_TOKEN, 1)
        block_tokens = (self._tokens_per_block if self._use_token_ids else
                        self._tokens_per_block / self.CHAR_PER_TOKEN)
        return num_tokens, float(block_tokens)

    def _known_conversation_load(self, conv_id: str,
                                 num_tokens: Optional[int]) -> Optional[int]:
        """Backlog of a request of a known conversation.

        The growth of its prompt since the conversation's previous request,
        which is what the context server has to compute; at least one block.
        None without *num_tokens*.
        """
        if num_tokens is None:
            return None
        previous = self._conv_num_tokens.get(conv_id)
        self._conv_num_tokens[conv_id] = num_tokens
        if previous is None:
            return num_tokens
        return max(num_tokens - previous, self._tokens_per_block)

    def _place_conversation(
            self,
            conv_id: str,
            content_hashes: Optional[list[int]],
            exclude_server: Optional[str],
            num_tokens: Optional[int] = None,
            block_tokens: Optional[float] = None) -> tuple[str, Optional[int]]:
        """Pin *conv_id*, which has no routable server, to a server.

        It follows the earlier conversation whose first request shares the
        longest prefix with *content_hashes* when that prefix covers at least
        ``new_conversation_min_match_blocks`` blocks and
        ``new_conversation_follow`` allows it (see the class docstring), else
        goes to the least-loaded server.  Returns the server and the request's
        backlog (None without *num_tokens*).  Call with ``self._lock`` held.
        """
        self._forget_conversation_content(conv_id)
        match_id, depth = None, 0
        if content_hashes:
            match_id, depth = self._conv_content_trie.find_longest_prefix_match(
                content_hashes,
                lambda cid: self._is_routable_session(cid, exclude_server))
        match_blocks = depth * CONVERSATION_CONTENT_STRIDE
        sharers = 0
        follow = (match_id is not None
                  and match_blocks >= self._new_conv_min_match_blocks)
        if follow and not self._follow_every_match:
            # Conversations whose first request has the matched prefix; it is
            # specific while they are one, or at most a server's share.
            sharers = self._conv_content_trie.session_count(
                content_hashes[:depth])
            server_share = len(self._conv_content) // len(self._servers)
            follow = sharers <= max(1, server_share)
        if follow:
            server = self._session_table[match_id][0]
        else:
            if self._active_kv_ttl_s > 0:
                server = self._select_active_kv_least_loaded(exclude_server)
            else:
                server = self._select_least_loaded(exclude_server)
            if server is None:
                raise ValueError(
                    f"No available servers after excluding {exclude_server}")
        # Store no block hashes in the session: the implicit-session trie is
        # only read for conversation_id-less requests.
        self._update_session(conv_id, server, [])
        if content_hashes:
            self._remember_conversation_content(conv_id, content_hashes)
        load = None
        if num_tokens is not None:
            self._conv_num_tokens[conv_id] = num_tokens
            load = num_tokens
            if follow:
                match_tokens = int(match_blocks *
                                   (block_tokens or self._tokens_per_block))
                load = max(num_tokens - match_tokens, self._tokens_per_block)
        logger.debug(f"ConversationRouter: NEW conv_id={conv_id} -> "
                     f"server={server}, matched_blocks={match_blocks}, "
                     f"sharers={sharers}, followed={follow}")
        if self._new_conv_min_match_blocks > 0:
            self._num_new_conversations += 1
            self._num_new_conversations_followed += int(follow)
            if self._num_new_conversations % 256 == 0:
                logger.info("ConversationRouter: "
                            f"{self._num_new_conversations_followed}/"
                            f"{self._num_new_conversations} new conversations "
                            "followed a matching earlier conversation")
        return server, load

    def _prepare_active_kv_turn(
        self, request: OpenAIRequest, needs_content: bool
    ) -> tuple[Optional[int], Optional[float], Optional[int],
               Optional[list[int]], int]:
        """Compute backlog before hashing, then use any newly produced IDs for residency."""
        num_tokens = block_tokens = weight = None
        if self._follow_every_match:
            num_tokens, block_tokens = self._request_tokens(request)
        else:
            weight = self._estimate_content_weight(request)
        relayed = self._relayed_token_count(request)
        hashes = (self._conversation_content_hashes(request)
                  if needs_content else None)
        kv_tokens = relayed or self._estimate_prompt_tokens_fast(request)
        return num_tokens, block_tokens, weight, hashes, kv_tokens

    # ── public interface ──

    async def get_next_server(self,
                              request: OpenAIRequest,
                              exclude_server: Optional[str] = None,
                              req_id: Optional[int] = None) -> tuple[str, dict]:
        del req_id
        self._validate_servers_available()

        conv_id = self._get_conversation_id(request)

        # Only new or displaced sessions need prefix hashes. Prepare hashes
        # and expensive text estimates before acquiring the placement lock.
        if conv_id:
            needs_content = self._needs_content(conv_id, exclude_server)

            if self._active_kv_ttl_s:
                if (needs_content or not self._follow_every_match
                        or self.routing_key_needs_thread(request)):
                    prepared = await asyncio.to_thread(
                        self._prepare_active_kv_turn, request, needs_content)
                else:
                    prepared = self._prepare_active_kv_turn(request, False)
                num_tokens, block_tokens, weight, content_hashes, kv_toks = prepared
            else:
                # Keep the disabled sticky path free of KV preparation.
                num_tokens = block_tokens = weight = content_hashes = kv_toks = None
                if self._follow_every_match:
                    num_tokens, block_tokens = self._request_tokens(request)
                else:
                    weight = self._estimate_content_weight(request)
                if needs_content:
                    content_hashes = await asyncio.to_thread(
                        self._conversation_content_hashes, request)
            async with self._lock:
                if self._require_context_cancellation and not self.has_prepared_server:
                    raise ServerPreparationPending(
                        "No admitted CTX worker is available")
                if self._is_routable_session(conv_id, exclude_server):
                    # Sticky hit: keep the pinned server, refresh LRU only.
                    server = self._session_table[conv_id][0]
                    self._session_table.move_to_end(conv_id)
                    previous = load = None
                    if num_tokens is not None:
                        previous = self._conv_num_tokens.get(conv_id)
                        load = self._known_conversation_load(
                            conv_id, num_tokens)
                else:
                    # New conversation_id (or its server is gone/excluded).
                    # Placing it drops its entry: the server holds none of it.
                    previous = None
                    server, load = self._place_conversation(
                        conv_id, content_hashes, exclude_server, num_tokens,
                        block_tokens)
                if num_tokens is not None:
                    self._record_conversation_tokens_setter(
                        id(request), conv_id, previous)
                if kv_toks is not None:
                    self._record_active_kv(self._get_active_kv_id(request),
                                           server,
                                           kv_toks,
                                           req_key=id(request),
                                           pin=conv_id)
                    self._inc_inflight_req(id(request), server)
                await self._register_request(server, request)
                self._add_content_load(server, request,
                                       weight if load is None else load)
                return server, {
                    "server_info": self._server_info.get(server, {})
                }

        # Capture relayed IDs before hashing can tokenize stripped history.
        if self._active_kv_ttl_s:
            block_hashes, kv_toks = await asyncio.to_thread(
                self._prepare_implicit_turn, request)
        else:
            block_hashes = self._request_to_block_hashes(request)
            kv_toks = None
        weight = self._estimate_content_weight(request, block_hashes)

        async with self._lock:
            if self._require_context_cancellation and not self.has_prepared_server:
                raise ServerPreparationPending(
                    "No admitted CTX worker is available")
            matched_id = self._find_matching_session(block_hashes,
                                                     exclude_server)
            if matched_id is not None:
                server, _ = self._session_table[matched_id]
                pin = matched_id
            else:
                server = (self._select_active_kv_least_loaded(exclude_server)
                          if kv_toks is not None else
                          self._select_least_loaded(exclude_server))
                if server is None:
                    raise ValueError(
                        f"No available servers after excluding {exclude_server}"
                    )
                pin = self._generate_implicit_id()
            await self._register_request(server, request)
            self._add_content_load(server, request, weight)
            self._update_session(pin, server, block_hashes)
            if kv_toks is not None:
                self._inc_inflight_req(id(request), server)
                self._record_active_kv(pin,
                                       server,
                                       kv_toks,
                                       req_key=id(request),
                                       pin=pin)
            logger.debug(
                f"ConversationRouter: {'IMPLICIT match' if matched_id is not None else 'FALLBACK'} "
                f"conv_id={pin} -> server={server}, weight={weight}")
            return server, {"server_info": self._server_info.get(server, {})}

    def _prepare_implicit_turn(self,
                               request: OpenAIRequest) -> tuple[list[int], int]:
        relayed = self._relayed_token_count(request)
        hashes = self._request_to_block_hashes(request)
        return hashes, relayed or self._estimate_prompt_tokens_fast(request)

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None):
        del session, req_id
        async with self._lock:
            server = await self._unregister_request(request)
            entry = self._req_content_entry.pop(id(request), None)
            if entry is not None:
                self._remove_content_load(*entry)
            if self._conv_tokens_undo:
                self._finish_conversation_tokens(id(request), success)
            if self._active_kv_ttl_s:
                self._dec_inflight_req(id(request))
                self._finish_active_kv(id(request), success)
            if logger.is_debug_enabled():
                loads = {s: self._get_content_load(s) for s in self._servers}
                logger.debug(f"ConversationRouter: FINISH server={server}, "
                             f"content_loads={loads}")

    # -- coordinator-path: conversation_id-only sticky routing --
    # The coordinator has no request object, so per-request load is tracked by an
    # opaque handle instead of id(request). Only explicit conversation_id sessions
    # are supported over the coordinator (no implicit content match). A select
    # for a conversation_id that needs its content to be placed places nothing
    # and answers ROUTING_CONTENT_REQUIRED; the worker then repeats it with
    # content_routing_key(), so only those requests are hashed.

    @property
    def routing_key_is_cpu_bound(self) -> bool:
        return self._follow_every_match or self._active_kv_ttl_s > 0

    def routing_key_needs_thread(self, request: OpenAIRequest) -> bool:
        if not self._follow_every_match and not self._active_kv_ttl_s:
            return False
        if isinstance(request, ChatCompletionRequest):
            if request.prompt_token_ids is not None:
                return False
            if not self._follow_every_match:
                if self._relayed_token_count(request) is not None:
                    return False
                params = request.disaggregated_params
                if (params is not None
                        and params.request_type == "generation_only"
                        and params.ctx_usage is not None
                        and params.ctx_usage.prompt_tokens > 0):
                    return False
        return True

    def routing_key(self, request: OpenAIRequest):
        """The conversation_id (or None); no tokenization on the worker.

        With ``new_conversation_follow="always"``:
        ``{"conversation_id", "num_tokens"}`` with a character-count token
        estimate for the backlog load, also for a request without a
        conversation_id, so that every request counts in tokens.
        With ``active_kv_ttl_s > 0``: carries ``active_kv_tokens`` and true
        ``active_kv_id`` so the coordinator maintains per-server active resident
        KV totals without changing in-flight request-count load tracking.
        """
        if not self._follow_every_match and not self._active_kv_ttl_s:
            return self._get_conversation_id(request)
        return self._conversation_key(request, include_content=False)

    def content_routing_key(self, request: OpenAIRequest) -> dict:
        """Routing key carrying the content needed to place a new conversation."""
        return self._conversation_key(request, include_content=True)

    def _conversation_key(self, request: OpenAIRequest, include_content: bool):
        key = {"conversation_id": self._get_conversation_id(request)}
        relayed = (self._relayed_token_count(request)
                   if self._active_kv_ttl_s > 0 else None)
        if include_content:
            key["block_hashes"] = self._conversation_content_hashes(request)
        if self._follow_every_match:
            key["num_tokens"], block_tokens = self._request_tokens(request)
            if include_content:
                key["block_tokens"] = block_tokens
        if self._active_kv_ttl_s > 0:
            key["active_kv_id"] = self._get_active_kv_id(request)
            key["active_kv_tokens"] = relayed or self._estimate_prompt_tokens_fast(
                request)
        return key

    async def get_next_server_by_key(self,
                                     routing_key,
                                     exclude_server=None,
                                     req_id=None):
        """Place by a ``routing_key()`` or ``content_routing_key()`` key.

        Returns ``(None, {ROUTING_CONTENT_REQUIRED: True}, req_id)``, placing
        nothing, when a ``routing_key()`` names a conversation_id whose
        placement needs the request content.
        """
        conv_id = routing_key
        content_hashes = num_tokens = block_tokens = active_kv_tokens = active_kv_id = None
        if isinstance(routing_key, dict):
            conv_id = routing_key.get("conversation_id")
            content_hashes = routing_key.get("block_hashes")
            num_tokens = routing_key.get("num_tokens")
            block_tokens = routing_key.get("block_tokens")
            active_kv_tokens = routing_key.get("active_kv_tokens")
            active_kv_id = routing_key.get("active_kv_id")
        self._validate_servers_available()
        async with self._lock:
            load = previous = None
            if conv_id and self._is_routable_session(conv_id, exclude_server):
                server = self._session_table[conv_id][0]
                self._session_table.move_to_end(conv_id)
                if num_tokens is not None:
                    previous = self._conv_num_tokens.get(conv_id)
                    load = self._known_conversation_load(conv_id, num_tokens)
            elif conv_id:
                if (content_hashes is None
                        and self._needs_content(conv_id, exclude_server)):
                    return None, {ROUTING_CONTENT_REQUIRED: True}, req_id
                server, load = self._place_conversation(conv_id, content_hashes,
                                                        exclude_server,
                                                        num_tokens,
                                                        block_tokens)
            else:
                if self._active_kv_ttl_s > 0:
                    server = self._select_active_kv_least_loaded(exclude_server)
                else:
                    server = self._select_least_loaded(exclude_server)
                if server is None:
                    raise ValueError(
                        f"No available servers after excluding {exclude_server}"
                    )
                load = num_tokens
            if self._active_kv_ttl_s:
                req_handle = ("req_id", req_id) if req_id is not None else None
                kv_toks = (active_kv_tokens
                           if active_kv_tokens is not None else num_tokens)
                self._record_active_kv(active_kv_id or conv_id,
                                       server,
                                       kv_toks,
                                       req_key=req_handle,
                                       pin=conv_id)
                self._inc_inflight_req(req_handle, server)
            # The backlog when the key carries a token count, else 1
            # (request-count load: there is no request object at the
            # coordinator). Keyed by the disagg req_id -- the sole id crossing
            # the HTTP hop on /finish.
            load = 1 if load is None else load
            self._server_content_load[server] = (
                self._server_content_load.get(server, 0) + load)
            if req_id is not None:
                self._coord_pending[req_id] = (server, load,
                                               self._server_state[server])
                if conv_id and num_tokens is not None:
                    self._record_conversation_tokens_setter(("req_id", req_id),
                                                            conv_id, previous)
        return server, {
            "server_info": self._server_info.get(server, {})
        }, req_id

    async def finish_request_by_id(self, req_id, success=True):
        if req_id is None:
            return
        async with self._lock:
            if self._conv_tokens_undo:
                self._finish_conversation_tokens(("req_id", req_id), success)
            if self._active_kv_ttl_s:
                req_handle = ("req_id", req_id)
                self._finish_active_kv(req_handle, success)
                self._dec_inflight_req(req_handle)
            pending = self._coord_pending.pop(req_id, None)
            if pending is not None:
                self._remove_content_load(*pending)


class _CoordinatorFinishError(RuntimeError):
    """A non-200 ``/finish`` reply; a 4xx (malformed request) is not retried for pooled seats."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class ReservationNotFoundError(ValueError):
    """Raised when renewing a coordinator reservation that is no longer active."""


KeyedRouter = LoadBalancingRouter | KvCacheAwareRouter | ConversationRouter


class UnreservedGenerationServer(str):
    """Address for one dispatch that holds no lease, including its HTTP retries."""


@dataclass
class _SelectDial:
    """Share cancellation only while the shielded select is connecting."""

    pooled: bool
    remaining: float
    waiter: Optional[asyncio.Future] = None
    connecting: bool = False
    # Each POST is ambiguous until the Linux connector observes it.
    attempts: int = 0
    observed: int = 0
    sock_connect: Optional[float] = None
    acquired: bool = False
    reserved: bool = False

    def start_attempt(self, session: CoordinatorSession) -> None:
        self.attempts += 1
        timeout = session.timeout
        if isinstance(timeout, aiohttp.ClientTimeout):
            if timeout.connect and timeout.connect > 0:
                self.remaining = min(self.remaining, timeout.connect)
            self.sock_connect = timeout.sock_connect

    @property
    def cancelled(self) -> bool:
        # Task.cancel() cancels the shield immediately, before the parent
        # coroutine can observe CancelledError and interrupt a blocked dial.
        return self.waiter is not None and self.waiter.cancelled()


@dataclass(eq=False)
class _PooledFinish:
    """Keep a blocked seat release visible across HTTP retry backoff."""

    wake: asyncio.Event
    waiters: Optional[dict["_PooledFinish", None]] = None
    retry_at: float = 0.0
    reuse_only: bool = False
    idle: Optional[Callable[[], bool]] = None
    connecting: bool = False

    def reserve(self) -> None:
        if self.waiters is not None:
            self.waiters[self] = None

    def release(self) -> None:
        self.connecting = False
        if self.waiters is not None:
            self.waiters.pop(self, None)
            if self.idle is not None and self.idle():
                for other in self.waiters:
                    if other.reuse_only:
                        other.wake.set()
                        break


class CoordinatorDelegatingRouter(Router):
    """Worker-side Router that delegates placement to the disagg coordinator.

    Used for routers with global routing state (load_balancing, conversation,
    kv_cache_aware): the worker must not keep its own copy of that state, so it
    wraps a local router of the same type and, for each request, computes the small
    ``routing_key`` locally and POSTs it to the coordinator's ``/select``.
    ``finish_request`` POSTs the returned handle to ``/finish`` so the coordinator
    releases per-request state.
    Server-pool / prepare / close operations delegate to the wrapped local router.

    The round-robin router is NOT wrapped -- the worker holds the real router and
    places locally, so it never reaches this class (see ``CoordinatorClient``).
    ``OpenAIClient`` already drives
    ``router.get_next_server`` / ``router.finish_request``, so the completions
    service needs no worker-specific branching.
    """

    # Only the select task inherits this signal. The owner's compensating
    # /finish request must still be able to dial after cancellation.
    select_dial: ContextVar[Optional[_SelectDial]] = ContextVar(
        "coordinator_select_dial", default=None)
    pooled_finish: ContextVar[Optional[_PooledFinish]] = ContextVar(
        "coordinator_pooled_finish", default=None)

    def __init__(
            self,
            coordinator_url: str,
            local_router: KeyedRouter,
            role: str,
            request_timeout_s: float = 5.0,
            session_provider: Optional[Callable[[],
                                                CoordinatorSession]] = None):
        # Intentionally NOT calling Router.__init__: this is a thin proxy whose
        # server-pool state lives on the wrapped local router (see __getattr__).
        # coordinator_url may be a TCP URL or unix:/path (UDS avoids the TCP
        # loopback stack for the hot /select,/finish calls). Resolve the request
        # base URL now; the session (with UnixConnector when applicable) is made
        # lazily so it binds to the running event loop.
        from tensorrt_llm.serve.disagg_coordinator import coordinator_base_url
        self._unix = sys.platform == "linux" and coordinator_url.startswith(
            "unix:")
        self._coordinator_url_raw = coordinator_url
        self._coordinator_url = coordinator_base_url(coordinator_url)
        self._local = local_router
        self._role = role  # "context" | "generation"
        self._request_timeout_s = request_timeout_s
        # A pooled router's /select waits in the coordinator for a free seat.
        self.pooled = local_router.pooled
        self.sizes_turns = local_router.sizes_turns
        self._select_timeout_s = (POOLED_SELECT_TIMEOUT_S
                                  if self.pooled else request_timeout_s)
        # Ask /select for the output-length prediction (output_length_prediction).
        self._predict_output_length = False
        self._session: Optional[CoordinatorSession] = None
        # The coordinator session of the owner, which signs the requests with the
        # owner's key and closes the session; without one this router opens and
        # closes an unsigned session of its own.
        self._session_provider = session_provider
        # A pooled seat is a hard admission cap released only by its /finish: the pooled
        # queue is unbounded, and each finish is retried until the coordinator would have
        # expired the reservation itself.
        self._finish_queue: asyncio.Queue[tuple[int, bool]] = asyncio.Queue(
            maxsize=0 if self.pooled else COORDINATOR_FINISH_QUEUE_SIZE)
        self._finish_workers: set[asyncio.Task] = set()
        self._dropped_finishes = 0
        from tensorrt_llm.serve.disagg_coordinator import (
            pooled_reservation_timeout, reservation_timeout)
        base_reservation_timeout = reservation_timeout(
            request_timeout_s=request_timeout_s)
        self._reservation_timeout_s: Optional[float] = (
            pooled_reservation_timeout(base_reservation_timeout)
            if self.pooled else base_reservation_timeout)
        # The coordinator's own expiry of the seat (it gets the same request timeout).
        self._pooled_finish_window_s = (self._reservation_timeout_s
                                        if self.pooled else None)
        # Coordinator HTTP-client API latency (includes network round-trip to the
        # coordinator + its in-process handler). Compare against the owner-side
        # [coord_api] to isolate the fleet /select|/finish HTTP overhead.
        from tensorrt_llm.serve.responses_utils import PeriodicLatencyLogger
        self._select_lat = PeriodicLatencyLogger(f"client.select[{role}]")
        self._finish_lat = PeriodicLatencyLogger(f"client.finish[{role}]")
        self._finish_batch_lat = PeriodicLatencyLogger(
            f"client.finish_batch[{role}]")
        self._batch_finish_supported = True
        self._local_generation: Optional[tuple[str, Callable[[], bool]]] = None

    def __getattr__(self, name):
        # servers / prepare_servers / num_prepared_servers / start_server_monitoring
        # / routing_key / ... all delegate to the local router.
        return getattr(self._local, name)

    @property
    def has_prepared_server(self) -> bool:
        if self._role == "context" and self._local.requires_context_cancellation is True:
            # A superseded URL can remain in the mirror while its new grant is probed.
            return self._local.has_verified_live_registration
        return self._local.has_prepared_server

    @property
    def session(self) -> CoordinatorSession:
        if self._session_provider is not None:
            return self._session_provider()
        if self._session is None:
            from tensorrt_llm.serve.disagg_coordinator import \
                make_coordinator_session
            self._session = make_coordinator_session(self._coordinator_url_raw)
        return self._session

    def _on_servers_updated(self, old_servers, new_servers):
        pass

    async def mirror_servers(self, servers: List[str]) -> None:
        """Mirror ``servers`` onto the wrapped local router.

        The inherited ``Router.mirror_servers`` would run on this wrapper,
        which holds no server-pool state of its own (``__init__`` skips
        ``Router.__init__``): its reads would reach the wrapped router via
        ``__getattr__`` but its assignments would create attributes on the
        wrapper, silently splitting the state. Delegate explicitly instead.
        """
        await self._local.mirror_servers(servers)

    async def sync_servers(
            self,
            servers: list[str],
            *,
            context_admissions: Optional[dict[str, str]] = None) -> None:
        """Mirror placement state; verify protected CTX with the frontend's own key and clock."""
        if context_admissions is None:
            await self._local.mirror_servers(servers)
        else:
            await self._local.sync_context_grants(servers,
                                                  context_admissions,
                                                  self._request_timeout_s,
                                                  mirror=True)

    def set_unpredicted_priority(self, priority: float) -> None:
        # The local router computes the routing key's priority.
        self._local.set_unpredicted_priority(priority)

    def enable_output_length_prediction(self) -> bool:
        """Have the coordinator predict a generation request's output length in ``/select``.

        The routing key then carries the request's conversation id and prompt tokens; the
        coordinator orders the placement by the predicted priority and returns the prediction
        in the route info under ``OUTPUT_LENGTH_KEY``, which also sets ``request.priority``.
        Returns whether it is on: only for a generation router with a dict routing key (not
        ``conversation``, whose key is the conversation id).
        """
        self._predict_output_length = (
            self._role == "generation"
            and not isinstance(self._local, ConversationRouter))
        return self._predict_output_length

    def _output_length_inputs(self, request: OpenAIRequest) -> Optional[dict]:
        if not self._predict_output_length or not has_request_priority(request):
            return None
        conv_id, isl = request_inputs(request)
        if isl is None:
            return None
        return {"conv": conv_id, "isl": isl}

    def _request_id(self,
                    request: OpenAIRequest,
                    req_id: Optional[int] = None) -> int:
        """The request's disagg id -- the sole cross-process key for select/finish.

        Context requests carry disagg_request_id; generation requests inherit the
        SAME id as ctx_request_id (set by OpenAIDisaggregatedService before
        routing). This id is what the ctx worker registered its KV-transfer
        TxSession under, so the gen request MUST keep it -- never re-issue a new
        id here, or the gen transceiver waits on a key the ctx side never
        registered (transfer never completes -> DISAGG_GENERATION_TRANS_IN_PROGRESS
        fills the gen IndexMapper and throughput collapses).
        """
        if req_id is not None:
            return req_id
        dp = request.disaggregated_params
        if dp is None:
            raise ValueError("delegated routing requires disaggregated_params")
        rid = (dp.disagg_request_id
               if self._role == "context" else dp.ctx_request_id)
        if rid is None:
            raise ValueError(
                f"delegated {self._role} routing requires a disagg request id "
                "(disagg_request_id/ctx_request_id) on the request")
        return rid

    def set_local_generation(self, server: Optional[str],
                             owner_alive: Callable[[], bool]) -> None:
        """A missing server withdraws the grant even if the pool is unchanged."""
        self._local_generation = (server, owner_alive) if server else None

    def local_generation_server(
            self, exclude_server: Optional[str]
    ) -> Optional[UnreservedGenerationServer]:
        """Only address-only dispatch may bypass a coordinator reservation."""
        if (self._local_generation is None or self._role != "generation"
                or self._predict_output_length or self.pooled
                or not isinstance(self._local, LoadBalancingRouter)):
            return None
        server, owner_alive = self._local_generation
        if (server == exclude_server
                or server != self._local.unweighted_singleton
                or not owner_alive()):
            return None
        return UnreservedGenerationServer(server)

    async def get_next_server(
            self,
            request: OpenAIRequest,
            exclude_server: Optional[str] = None,
            req_id: Optional[int] = None,
            *,
            on_cancel: Optional[Callable[[], None]] = None) -> tuple[str, dict]:
        handoff_at = None
        if (self._unix and self._role == "generation" and
                PooledLoadBalancingRouter._orig_elapsed_s(request) is not None):
            handoff_at = time.monotonic()
        # Offload routing_key() to a worker thread only for routers that perform
        # CPU-bound work (such as tokenization or block hashing).
        if self._local.routing_key_needs_thread(request):
            key = await asyncio.to_thread(self._local.routing_key, request)
        else:
            key = self._local.routing_key(request)
        prediction_inputs = self._output_length_inputs(request)
        if prediction_inputs is not None and isinstance(key, dict):
            key[OUTPUT_LENGTH_KEY] = prediction_inputs
        # Send the request's existing disagg id as the cross-process key (the
        # coordinator keys pending state by it for /finish); placement must not
        # change it, since the ctx<->gen KV transfer is keyed by it.
        payload = {
            "role": self._role,
            "routing_key": key,
            "req_id": self._request_id(request, req_id),
            "exclude_server": exclude_server
        }

        dial = self._new_dial() if self._unix else None
        if handoff_at is not None and isinstance(key, dict):
            # Co-located Linux processes share the monotonic clock. Include
            # connection retries in the coordinator's existing seat deadline.
            payload["routing_key"] = dict(key, uds_handoff_at=handoff_at)

        _t0 = time.monotonic()
        selection, shield = self._start_select(payload, dial)
        try:
            body = await shield
            info = body.get("info") or {}
            if body["server"] is None and info.get(ROUTING_CONTENT_REQUIRED):
                if not isinstance(self._local, ConversationRouter):
                    raise ValueError(
                        "Only conversation routing supports a content key")
                # The coordinator placed nothing; repeat with the content key.
                payload["routing_key"] = await asyncio.to_thread(
                    self._local.content_routing_key, request)
                selection, shield = self._start_select(payload, dial)
                body = await shield
                info = body.get("info") or {}
        except asyncio.CancelledError:
            if dial is not None and dial.connecting:
                # Interrupt a pending dial. A sent request must settle.
                selection.cancel()
            if on_cancel is not None:
                # Notify the request owner before waiting for a remote placement.
                on_cancel()
            if self.pooled:
                # A pooled select may wait long for a seat. This finish fails
                # its coordinator-side wait at once; the one below releases a
                # seat granted before this finish arrived.
                await self.finish_request(request,
                                          success=False,
                                          req_id=payload["req_id"])
            # /finish must not overtake /select and leave a late reservation.
            # Keep its existing HTTP timeout/retry bounds, even if the caller
            # cancels again while we wait to release the original routing ID.
            settled = asyncio.gather(selection, return_exceptions=True)
            while not settled.done():
                try:
                    await asyncio.shield(settled)
                except asyncio.CancelledError:
                    pass
            await self.finish_request(request,
                                      success=False,
                                      req_id=payload["req_id"])
            raise
        except asyncio.TimeoutError:
            # A prior acquisition or an unobserved POST can still own a reservation.
            if (self.pooled or dial is None or dial.acquired
                    or not dial.attempts or dial.observed != dial.attempts):
                await self.finish_request(request,
                                          success=False,
                                          req_id=payload["req_id"])
            raise
        except Exception:
            if self.pooled:
                # A select the coordinator took may still wait there, or hold a
                # seat whose reply was lost (a transport error, or a refused
                # retry); /finish ends either.
                await self.finish_request(request,
                                          success=False,
                                          req_id=payload["req_id"])
            raise
        finally:
            if dial is not None:
                dial.waiter = None
        self._select_lat.record(time.monotonic() - _t0)
        if body["server"] is None:
            raise ValueError(f"coordinator /select placed no {self._role} "
                             f"server: {info}")
        lease_s = body.get("reservation_timeout_s")
        if (isinstance(lease_s, (int, float)) and not isinstance(lease_s, bool)
                and lease_s > 0):
            self._reservation_timeout_s = float(lease_s)
        if self._role == "context" and self._local.requires_context_cancellation is True:
            admission = info.get("context_admission")
            if not isinstance(admission, str) or not admission:
                # Without the grant's identity an unconditional finish could
                # release a later placement. Its coordinator timer still owns it.
                raise ServerPreparationPending(
                    "Coordinator did not identify the selected CTX admission")
            if self._local.server_registration_id(body["server"]) != admission:
                await self._finish_async(payload["req_id"],
                                         False,
                                         context_admission=admission)
                raise ServerPreparationPending(
                    "Selected CTX admission is not verified by this frontend")
        # Only ConversationRouter asks for content, and it never asks for a prediction.
        prediction = info.get(OUTPUT_LENGTH_KEY)
        if isinstance(prediction, dict):
            priority = prediction.get("priority")
            if isinstance(
                    priority, float
            ) and 0.0 <= priority <= 1.0 and has_request_priority(request):
                request.priority = priority
        return body["server"], info

    def _new_dial(self) -> _SelectDial:
        from tensorrt_llm.serve.disagg_coordinator import \
            _CoordinatorUnixConnector
        limit = _CoordinatorUnixConnector._BACKLOG_TIMEOUT_S
        if self._request_timeout_s > 0:
            limit = min(limit, self._request_timeout_s)
        return _SelectDial(self.pooled, limit)

    def _start_select(
            self, payload: dict,
            dial: Optional[_SelectDial]) -> tuple[asyncio.Task, asyncio.Future]:
        if dial is None:
            post = self._post_select(payload)
        else:
            post = self._post_select(payload, dial)
        task = asyncio.create_task(post)
        shield = asyncio.shield(task)
        if dial is not None:
            dial.waiter = shield
        return task, shield

    async def _post_select(self,
                           payload: dict,
                           dial: Optional[_SelectDial] = None) -> dict:
        """POST /select, retrying connection-level failures.

        A pooled connection the coordinator closed first fails instantly with
        BrokenPipeError/ConnectionResetError; without a retry that transport
        blip becomes a 500 on a live request. The coordinator's ``select`` is
        idempotent for a repeated req_id -- it cancels the prior reservation and
        re-places -- so replaying is safe even when the first attempt did reach
        it. Only connection errors retry: an error status from the coordinator
        is a real placement failure and must propagate, and a timeout means it
        is already overloaded, so retrying would only add load.
        """
        token = None
        if self._unix:
            dial = dial or self._new_dial()
            token = self.select_dial.set(dial)
        try:
            data = msgpack.packb(payload, use_bin_type=True)
            for attempt in range(1, COORDINATOR_SELECT_MAX_ATTEMPTS + 1):
                try:
                    session = self.session
                    if dial is not None:
                        dial.start_attempt(session)
                    async with session.post(
                            f"{self._coordinator_url}/select",
                            data=data,
                            headers=_MSGPACK_HEADERS,
                            timeout=self._select_timeout_s) as resp:
                        body = msgpack.unpackb(await resp.read(), raw=False)
                        if resp.status != 200:
                            message = (
                                f"coordinator /select returned "
                                f"{resp.status}: {body.get('error', body)}")
                            if body.get("no_generation_seat"):
                                raise NoGenerationSeatError(message)
                            if body.get("context_preparation_pending"):
                                raise ServerPreparationPending(message)
                            raise ValueError(message)
                    return body
                except aiohttp.ClientConnectionError as e:
                    if (attempt == COORDINATOR_SELECT_MAX_ATTEMPTS
                            or (dial is not None
                                and isinstance(e, asyncio.TimeoutError))):
                        raise
                    logger.warning(
                        f"CoordinatorDelegatingRouter select attempt {attempt} "
                        f"failed: {e}; retrying")
                    delay = COORDINATOR_SELECT_RETRY_DELAY_S * 2**(attempt - 1)
                    if dial is not None and delay >= dial.remaining:
                        raise asyncio.TimeoutError from e
                    if dial is None:
                        await asyncio.sleep(delay)
                        continue
                    start = time.monotonic()
                    await asyncio.sleep(delay)
                    dial.remaining -= time.monotonic() - start
                    if dial.remaining <= 0:
                        raise asyncio.TimeoutError
        finally:
            if token is not None:
                self.select_dial.reset(token)

    async def finish_request(self,
                             request: OpenAIRequest,
                             session: Optional[aiohttp.ClientSession] = None,
                             success: bool = True,
                             req_id: Optional[int] = None,
                             turn_completed: Optional[bool] = None):
        # /finish only releases coordinator bookkeeping, so enqueue it off the
        # request path. A fixed worker pool bounds tasks and connections during a
        # coordinator outage; overflow relies on coordinator-side expiration.
        del session
        req_id = self._request_id(request, req_id)
        self._ensure_finish_workers()
        try:
            self._finish_queue.put_nowait((req_id, success, turn_completed))
        except asyncio.QueueFull:
            # Non-pooled only (the pooled queue is unbounded).
            self._dropped_finishes += 1
            if self._dropped_finishes == 1 or self._dropped_finishes % 1000 == 0:
                logger.warning(
                    f"CoordinatorDelegatingRouter finish queue full; "
                    f"coordinator expiration will release dropped requests "
                    f"(dropped={self._dropped_finishes})")

    @property
    def reservation_renewal_interval_s(self) -> Optional[float]:
        """Renew active stream reservations well before coordinator expiry."""
        if (self._reservation_timeout_s is None
                or self._reservation_timeout_s <= 0):
            return None
        return self._reservation_timeout_s / 3.0

    async def renew_request(self,
                            request: OpenAIRequest,
                            req_id: Optional[int] = None,
                            timeout_s: Optional[float] = None) -> None:
        req_id = self._request_id(request, req_id)
        payload = {"role": self._role, "req_id": req_id}
        renew_timeout = (
            min(self._request_timeout_s, COORDINATOR_FINISH_TIMEOUT_S)
            if self._request_timeout_s > 0 else COORDINATOR_FINISH_TIMEOUT_S)
        if (self._reservation_timeout_s is not None
                and self._reservation_timeout_s > 0):
            # Cap each /renew attempt at one renewal interval (lease / 3) so a
            # timed-out attempt still leaves room to back off and retry before expiry.
            renew_timeout = min(renew_timeout,
                                self._reservation_timeout_s / 3.0)
        if timeout_s is not None and timeout_s > 0:
            renew_timeout = min(renew_timeout, timeout_s)
        async with self.session.post(
                f"{self._coordinator_url}/renew",
                data=msgpack.packb(payload, use_bin_type=True),
                headers=_MSGPACK_HEADERS,
                timeout=aiohttp.ClientTimeout(total=renew_timeout)) as resp:
            body = msgpack.unpackb(await resp.read(), raw=False)
            if resp.status == 404:
                raise ReservationNotFoundError(
                    f"coordinator /renew returned {resp.status}: "
                    f"{body.get('error', body)}")
            if resp.status != 200:
                raise ValueError(f"coordinator /renew returned {resp.status}: "
                                 f"{body.get('error', body)}")

    def _ensure_finish_workers(self) -> None:
        if self._finish_workers:
            return
        for _ in range(COORDINATOR_FINISH_WORKERS):
            task = asyncio.create_task(self._finish_worker())
            self._finish_workers.add(task)

    async def _finish_worker(self) -> None:
        while True:
            first = await self._finish_queue.get()
            if not self.pooled and self._batch_finish_supported:
                batch = [first]
                while len(batch) < COORDINATOR_FINISH_BATCH_SIZE:
                    try:
                        batch.append(self._finish_queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                try:
                    if len(batch) == 1:
                        await self._finish_async(*batch[0])
                    else:
                        await self._finish_batch_async(batch)
                finally:
                    for _ in batch:
                        self._finish_queue.task_done()
            else:
                try:
                    await self._finish_async(*first)
                finally:
                    self._finish_queue.task_done()

    @staticmethod
    async def _read_finish_error(resp: aiohttp.ClientResponse) -> Any:
        raw_body = await resp.read()
        try:
            body = msgpack.unpackb(raw_body, raw=False)
        except Exception:  # noqa: BLE001
            body = raw_body.decode(errors="replace")
        return body.get("error", body) if isinstance(body, dict) else body

    async def _drain_finish(self, resp: aiohttp.ClientResponse) -> None:
        """Keep the UDS reusable when the one-byte success body follows the headers."""
        if not self._unix or resp.content.at_eof():
            return
        try:
            async with async_timeout.timeout(COORDINATOR_FINISH_TIMEOUT_S):
                # An empty MessagePack map takes one byte. Read through EOF.
                if await resp.content.read(1) and await resp.content.read(1):
                    resp.close()
        except (aiohttp.ClientError, OSError):
            # HTTP 200 already confirmed the release. Never replay it.
            resp.close()

    async def _finish_batch_async(self, batch: list[tuple]) -> None:
        """POST a batched ``/finish`` payload with retries and single-item fallback.

        Each item is `(req_id, success)` or `(req_id, success, turn_completed)`. Only a router that is
        not pooled batches, so no batched item has a turn_completed.
        """
        _t0 = time.monotonic()
        try:
            payload = msgpack.packb(
                {
                    "role": self._role,
                    "items": [[item[0], item[1]] for item in batch],
                },
                use_bin_type=True,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"CoordinatorDelegatingRouter failed to encode finish batch "
                f"({len(batch)} items): {e}")
            return
        timeout_s = min(self._request_timeout_s, COORDINATOR_FINISH_TIMEOUT_S)
        for attempt in range(1, COORDINATOR_FINISH_MAX_ATTEMPTS + 1):
            try:
                fallback_single = False
                async with self.session.post(f"{self._coordinator_url}/finish",
                                             data=payload,
                                             headers=_MSGPACK_HEADERS,
                                             timeout=timeout_s) as resp:
                    if resp.status == 400:
                        error = await self._read_finish_error(resp)
                        if self._batch_finish_supported:
                            logger.warning(
                                f"Disabling coordinator /finish batching after "
                                f"HTTP 400 ({error}); falling back to per-item "
                                f"/finish")
                        self._batch_finish_supported = False
                        fallback_single = True
                    elif resp.status != 200:
                        error = await self._read_finish_error(resp)
                        raise _CoordinatorFinishError(
                            resp.status,
                            f"coordinator /finish batch returned {resp.status}: {error}"
                        )
                    else:
                        await self._drain_finish(resp)
                if fallback_single:
                    for item in batch:
                        await self._finish_async(*item)
                    return
                self._finish_batch_lat.record(time.monotonic() - _t0)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == COORDINATOR_FINISH_MAX_ATTEMPTS:
                    logger.warning(
                        f"CoordinatorDelegatingRouter finish batch "
                        f"({len(batch)} items) failed after {attempt} "
                        f"attempts: {e}")
                    return
                delay = COORDINATOR_FINISH_RETRY_DELAY_S * (2**min(
                    attempt - 1, 16))
                logger.warning(
                    f"CoordinatorDelegatingRouter finish batch attempt "
                    f"{attempt} failed: {e}; retrying")
                await asyncio.sleep(delay)

    async def _finish_async(self,
                            req_id: int,
                            success: bool,
                            turn_completed: Optional[bool] = None,
                            *,
                            context_admission: Optional[str] = None):
        """POST /finish with retries.

        A non-pooled finish only corrects a soft load counter and gives up after
        ``COORDINATOR_FINISH_MAX_ATTEMPTS``. A pooled one frees a seat, so it is retried
        with capped backoff until delivered, rejected as malformed (4xx), or past the
        coordinator's own expiry of the reservation.
        """
        payload = {"role": self._role, "req_id": req_id, "success": success}
        if turn_completed is not None:
            payload["turn_completed"] = turn_completed
        if context_admission is not None:
            payload["context_admission"] = context_admission
        if self._pooled_finish_window_s is None or not self._unix:
            await self._post_finish(payload)
            return
        finish = _PooledFinish(asyncio.Event())
        token = self.pooled_finish.set(finish)
        try:
            await self._post_finish(payload)
        finally:
            finish.release()
            self.pooled_finish.reset(token)

    async def _post_finish(self, payload: dict) -> None:
        _t0 = time.monotonic()
        give_up_at = (None if self._pooled_finish_window_s is None else _t0 +
                      self._pooled_finish_window_s)
        finish = self.pooled_finish.get()
        attempt = 0
        while True:
            attempt += 1
            timeout_s = min(self._request_timeout_s,
                            COORDINATOR_FINISH_TIMEOUT_S)
            timeout: float | aiohttp.ClientTimeout = timeout_s
            if finish is not None and give_up_at is not None:
                left = give_up_at - time.monotonic()
                if left <= 0:
                    return
                if timeout_s <= 0:
                    timeout_s = COORDINATOR_FINISH_TIMEOUT_S
                timeout = aiohttp.ClientTimeout(total=min(left, timeout_s),
                                                ceil_threshold=math.inf)
            status_error = False
            try:
                async with self.session.post(f"{self._coordinator_url}/finish",
                                             data=msgpack.packb(
                                                 payload, use_bin_type=True),
                                             headers=_MSGPACK_HEADERS,
                                             timeout=timeout) as resp:
                    if resp.status != 200:
                        status_error = True
                        if finish is not None:
                            finish.reserve()
                            finish.reuse_only = False
                        error = await self._read_finish_error(resp)
                        raise _CoordinatorFinishError(
                            resp.status,
                            f"coordinator /finish returned {resp.status}: {error}"
                        )
                    await self._drain_finish(resp)
                self._finish_lat.record(time.monotonic() - _t0)
                return
            except Exception as e:  # noqa: BLE001
                delay = COORDINATOR_FINISH_RETRY_DELAY_S * (2**min(
                    attempt - 1, 16))
                transport_error = not status_error and isinstance(
                    e, (aiohttp.ClientConnectionError, asyncio.TimeoutError))
                if give_up_at is None:
                    give_up = attempt == COORDINATOR_FINISH_MAX_ATTEMPTS
                else:
                    delay = min(delay,
                                COORDINATOR_POOLED_FINISH_MAX_RETRY_DELAY_S)
                    now = time.monotonic()
                    if finish is not None and finish.reuse_only and transport_error:
                        delay = min(delay, max(0.0, finish.retry_at - now))
                    give_up = (isinstance(e, _CoordinatorFinishError)
                               and 400 <= e.status < 500
                               and e.status != 401) or (now + delay
                                                        >= give_up_at)
                if give_up:
                    logger.warning(
                        f"CoordinatorDelegatingRouter finish failed after "
                        f"{attempt} attempts: {e}")
                    return
                if finish is not None:
                    finish.reserve()
                    finish.reuse_only = transport_error
                    finish.retry_at = time.monotonic() + delay
                if attempt < COORDINATOR_FINISH_MAX_ATTEMPTS or attempt % 100 == 0:
                    logger.warning(
                        f"CoordinatorDelegatingRouter finish attempt {attempt} "
                        f"failed: {e}; retrying")
                if finish is None or not transport_error:
                    await asyncio.sleep(delay)
                elif finish.idle is None or not finish.idle():
                    # Only a returned socket can shorten a transport retry.
                    finish.wake.clear()
                    try:
                        async with async_timeout.timeout(delay):
                            await finish.wake.wait()
                    except asyncio.TimeoutError:
                        pass

    async def close(self):
        if self._finish_workers:
            try:
                await asyncio.wait_for(
                    self._finish_queue.join(),
                    timeout=COORDINATOR_FINISH_DRAIN_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning(
                    "Timed out draining coordinator finish queue; "
                    "coordinator expiration will release remaining requests")
            for task in self._finish_workers:
                task.cancel()
            await asyncio.gather(*self._finish_workers, return_exceptions=True)
            self._finish_workers.clear()
        if self._session is not None:
            await self._session.close()
            self._session = None
        await self._local.close()


_BUILTIN_ROUTERS: MappingProxyType[str, type[Router]] = MappingProxyType({
    "round_robin":
    RoundRobinRouter,
    "load_balancing":
    LoadBalancingRouter,
    "kv_cache_aware":
    KvCacheAwareRouter,
    "conversation":
    ConversationRouter,
})
_CUSTOM_ROUTERS_LOCK = threading.RLock()
_CUSTOM_ROUTERS: dict[str, type[Router]] = {}


def _is_dunder_identifier(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _validate_custom_router_cls(router_cls: object, name: str) -> type[Router]:
    if (not isinstance(router_cls, type) or not issubclass(router_cls, Router)
            or router_cls is Router or inspect.isabstract(router_cls)):
        raise ValueError(
            f"Custom router {name!r} must be a concrete subclass of Router, "
            f"got {router_cls!r}")
    if router_cls.__module__ == __name__:
        raise ValueError(
            f"Built-in router class {router_cls.__name__!r} cannot be "
            "registered or loaded as a custom router; use one of "
            f"{sorted(BUILTIN_ROUTER_TYPES)} instead (use 'load_balancing' "
            "with max_requests_per_server for pooled routing)")
    return router_cls


def _accepts_kwarg(router_cls: type[Router], name: str) -> bool:
    try:
        params = inspect.signature(router_cls.__init__).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD or (
        p.name == name and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )) for p in params)


def register_router(
    name: str,
    router_cls: Optional[type[Router]] = None,
    *,
    overwrite: bool = False,
) -> Callable[[type[Router]], type[Router]] | type[Router]:
    """Register a custom :class:`Router` subclass for :func:`create_router`.

    Can be used directly (``register_router("my_router", MyRouter)``) or as a
    class decorator (``@register_router("my_router")``). Built-in router names
    are reserved and cannot be overwritten.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Custom router name must be a non-empty string")
    normalized = name.strip().lower()
    if ":" in normalized:
        raise ValueError(f"Custom router name {name!r} must not contain ':' "
                         "(reserved for module:Class plugin specs)")
    if normalized in BUILTIN_ROUTER_TYPES:
        raise ValueError(f"Cannot override built-in router type {normalized!r}")

    def _register(cls: type[Router]) -> type[Router]:
        validated = _validate_custom_router_cls(cls, name)
        with _CUSTOM_ROUTERS_LOCK:
            if normalized in _CUSTOM_ROUTERS and not overwrite:
                raise ValueError(
                    f"Custom router {normalized!r} is already registered; "
                    "pass overwrite=True to replace it")
            _CUSTOM_ROUTERS[normalized] = validated
        return validated

    if router_cls is not None:
        return _register(router_cls)
    return _register


def unregister_router(name: str) -> None:
    """Remove a previously registered custom router by name (no-op if absent)."""
    if not isinstance(name, str) or not name.strip():
        return
    with _CUSTOM_ROUTERS_LOCK:
        _CUSTOM_ROUTERS.pop(name.strip().lower(), None)


def get_registered_routers() -> dict[str, type[Router]]:
    """Return a shallow copy of the registered custom router classes."""
    with _CUSTOM_ROUTERS_LOCK:
        return dict(_CUSTOM_ROUTERS)


def _load_router_plugin(spec: str) -> type[Router]:
    """Load and validate an external ``module.path:ClassName`` router plugin."""
    module_path, sep, class_name = spec.partition(":")
    module_parts = module_path.split(".") if module_path else []
    if (not sep or not module_parts or not class_name or ":" in class_name
            or not all(part.isidentifier() and not _is_dunder_identifier(part)
                       for part in module_parts)
            or not class_name.isidentifier()
            or _is_dunder_identifier(class_name)):
        raise ValueError(
            f"Invalid custom router plugin spec {spec!r}; expected "
            "'package.module:ClassName'")
    if module_path == __name__:
        raise ValueError(
            f"Built-in router module {module_path!r} cannot be loaded as a "
            f"custom router plugin; use one of {sorted(BUILTIN_ROUTER_TYPES)} "
            "instead (use 'load_balancing' with max_requests_per_server for "
            "pooled routing)")
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:
        raise ValueError(
            f"Failed to import custom router module {module_path!r} "
            f"for {spec!r}: {exc}") from exc
    if not hasattr(module, class_name):
        raise ValueError(
            f"Custom router class {class_name!r} not found in module "
            f"{module_path!r}")
    return _validate_custom_router_cls(getattr(module, class_name), spec)


def create_router(
    router_config: Optional[RouterConfig],
    servers: Optional[List[str]],
    metadata_server_cfg: Optional[MetadataServerConfig] = None,
    metadata_server: Optional[JsonDictionary] = None,
    server_preparation_func: Optional[Callable[[str], Awaitable[None]]] = None,
    disagg_node_id: int = 0,
    require_context_cancellation: bool = False,
    context_auth_key: Optional[str] = None,
) -> Router:
    """Factory function to create built-in or registered custom router instances.

    Args:
        router_config: Router configuration specifying ``type`` (built-in name,
            registered custom name via :func:`register_router`, or external
            ``module.path:ClassName`` plugin spec) and ``args``.
        servers: List of server URLs.
        metadata_server_cfg: Optional metadata server configuration.
        metadata_server: Optional initialized metadata server mapping.
        server_preparation_func: Optional async preparation hook per server.
        disagg_node_id: Disaggregated orchestrator node index; forwarded when
            the router constructor accepts ``disagg_node_id`` or ``**kwargs``.

    Returns:
        Router: An instance of the requested router type.

    Raises:
        ValueError: If an unsupported or invalid router type/configuration is provided.
    """
    router_type = router_config.type if router_config else "round_robin"
    if not isinstance(router_type, str) or not router_type.strip():
        raise ValueError(f"Unsupported router type: {router_type!r}")
    router_type_stripped = router_type.strip()
    router_key = router_type_stripped.lower()
    with _CUSTOM_ROUTERS_LOCK:
        router_class = _BUILTIN_ROUTERS.get(router_key) or _CUSTOM_ROUTERS.get(
            router_key)
        custom_names = sorted(_CUSTOM_ROUTERS.keys())
    if router_class is None and ":" in router_type_stripped:
        router_class = _load_router_plugin(router_type_stripped)

    if router_class is None:
        supported = list(_BUILTIN_ROUTERS.keys()) + custom_names
        raise ValueError(
            f"Unsupported router type: {router_type}. "
            f"Supported types are: {supported} (or 'module.path:ClassName')")
    extra_args = dict(router_config.args) if router_config else {}
    if "require_context_cancellation" in extra_args or "context_auth_key" in extra_args:
        raise ValueError(
            "Context cancellation is configured by the coordinator")
    if "args" in extra_args:
        raise ValueError("Place router options directly under router, "
                         "without a nested args mapping")
    if not issubclass(router_class, ConversationRouter):
        for key in ("active_kv_ttl_s", "active_kv_inflight_weight"):
            if key in extra_args:
                raise ValueError(f"{key} requires the conversation router, "
                                 f"got {router_type}")
    if extra_args.get("max_requests_per_server") is not None:
        if router_class is not LoadBalancingRouter:
            raise ValueError("max_requests_per_server needs the load_balancing "
                             f"router, not {router_type}")
        router_class = PooledLoadBalancingRouter
    if _accepts_kwarg(router_class, "disagg_node_id"):
        extra_args["disagg_node_id"] = disagg_node_id
    elif disagg_node_id != 0 and issubclass(router_class, ConversationRouter):
        logger.warning(
            "Custom ConversationRouter %s does not accept disagg_node_id; "
            "ignoring disagg_node_id=%d", router_class.__name__, disagg_node_id)
    if require_context_cancellation:
        if not (_accepts_kwarg(router_class, "require_context_cancellation")
                and _accepts_kwarg(router_class, "context_auth_key")):
            raise ValueError(
                "The CTX router does not support logical context cancellation")
        extra_args["require_context_cancellation"] = True
        extra_args["context_auth_key"] = context_auth_key

    router = router_class(router_config.server_role if router_config else None,
                          servers,
                          metadata_server_cfg,
                          metadata_server,
                          server_preparation_func=server_preparation_func,
                          **extra_args)
    # Plugins can accept **kwargs without forwarding them to Router.
    if require_context_cancellation and not router.requires_context_cancellation:
        raise ValueError(
            "The CTX router does not support logical context cancellation")
    return router


def build_disagg_routers(
    ctx_router_config: Optional[RouterConfig],
    gen_router_config: Optional[RouterConfig],
    ctx_servers: Optional[List[str]],
    gen_servers: Optional[List[str]],
    metadata_server_cfg: Optional[MetadataServerConfig] = None,
    metadata_server: Optional[JsonDictionary] = None,
    server_preparation_func: Optional[Callable[[str], Awaitable[None]]] = None,
    disagg_node_id: int = 0,
    require_context_cancellation: bool = False,
    context_auth_key: Optional[str] = None,
) -> tuple[Router, Router]:
    """Build the ctx and gen routers for one disagg process.

    Each side is built independently via :func:`create_router`. Globally shared
    router types (load_balancing, conversation, kv_cache_aware) expose ``routing_key`` /
    ``get_next_server_by_key``; when this process is a delegating client, the
    caller (:class:`CoordinatorClient`) wraps those in a
    :class:`CoordinatorDelegatingRouter` so placement is delegated to the
    coordinator. Round-robin placement stays local.
    """
    ctx_router = create_router(
        ctx_router_config,
        ctx_servers,
        metadata_server_cfg,
        metadata_server,
        server_preparation_func,
        disagg_node_id,
        require_context_cancellation=require_context_cancellation,
        context_auth_key=context_auth_key)
    gen_router = create_router(gen_router_config, gen_servers,
                               metadata_server_cfg, metadata_server,
                               server_preparation_func, disagg_node_id)
    if isinstance(gen_router, PooledLoadBalancingRouter):
        gen_router.set_context_router(ctx_router)
    return ctx_router, gen_router
