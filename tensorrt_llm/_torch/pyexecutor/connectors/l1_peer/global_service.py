# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The cross-worker shared L1 (TRTLLM_KV_L1_GLOBAL=1 on top of TRTLLM_KV_L1_PEER=1): phase A's service, plus loads
from a rank of ANOTHER context worker that the frontend's hint names.

`L1GlobalService` subclasses `L1PeerService` and leaves its intra-worker path alone: every override handles the
cross-worker route of a request and hands everything else to phase A. With the switch off the executor builds phase
A's `L1PeerService` itself, so nothing here runs.

Threads (all daemons, all stopped and joined by `shutdown`):

* executor thread: `on_routed` (sends PINs for hinted requests placed on this rank), `offer` / `claim` / `unclaim` /
  `release_route` / `forget` / `peek` (the connector's reservation), `poll` (timeouts, the periodic line);
* `kv-l1-global-io` (`ZmqChannel`): every socket; replies update `GlobalRoutes`, requests go to the pin thread;
* `kv-l1-global-pin` (donor): holds, page lists and closes of the transient KV caches that pin pages for other
  workers -- the caches' one owning thread. The KV cache manager allows it: `KvCacheManager::createKvCache` and
  `KvCache::close` take the manager's exclusive API lock (kvCacheManager.cpp:191, kvCache.cpp:770),
  `getAggregatedPageIndices` the shared one (kvCache.cpp:3116), all under a released GIL (the nanobind wrappers,
  kvCacheManagerV2.cpp:2577, 1906, 2049) -- so this thread never holds the GIL while it waits for the lock the
  executor thread may hold while calling back into Python (priority callbacks take the GIL under the lock,
  kvCacheManagerV2.cpp:349-352). `num_committed_tokens` reads the cache's own field (kvCache.h:379); one thread
  drives each cache, as the manager's concurrency model requires (kvCacheManager.h:376-387);
* `kv-l1-global-ready` (donor): waits, in order, for the blocking-sync event recorded behind each hold on the KV
  cache stream, then sends READY;
* `kv-l1-global-import` (target): fetches a donor's FABRIC export and maps its pools on first use (lazily: mapping
  31 peers' 75 GiB pools would take 26-41 s), and unmaps a donor that went away (GONE), was replaced (another
  incarnation), keeps failing (cooldown) or idles -- a mapping keeps the donor's memory allocated;
* `kv-l1-global-load` (target): copies a claimed load once READY arrived, synchronizes, releases.

Nothing here blocks the executor except a reservation's bounded wait for a grant still in flight (once per route,
TRTLLM_KV_L1_GLOBAL_OFFER_WAIT_MS per routing round, only for hints worth TRTLLM_KV_L1_GLOBAL_WAIT_MIN_TOKENS) and,
on a donor, the scheduling gate (`hold_scheduling_gate`: held from the capacity plan through prepare_resources; the
executor waits at most for one hold in progress). A donor that is slow, declines, dies or vanishes fails the route
(the store's offer stands) or the load (the request restarts with the store offered again,
`MooncakeStoreConnectorWorker.reoffer_after_failed_load`).
"""

import ipaddress
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from tensorrt_llm.logger import logger

from .global_protocol import (
    DECLINE,
    EXPORT,
    EXPORTED,
    GONE,
    GRANT,
    PIN,
    PROTOCOL_VERSION,
    READY,
    RELEASE,
    DonorTable,
    GlobalPin,
    GlobalRoute,
    GlobalRoutes,
    GlobalStats,
    decode_tokens,
    encode_tokens,
    hint_of,
)
from .global_settings import GlobalSettings, allowed_networks, l1_global_enabled
from .protocol import BAD_PAGE_INDEX, PeerLoad, PeerLoadError, encode_pages
from .service import L1PeerService, _prompt_length, _routable, maybe_create_l1_peer_service

__all__ = ["L1GlobalService", "RemoteMaps", "StreamCapturing", "maybe_create_l1_global_service"]

_GIB = 1 << 30


class StreamCapturing(RuntimeError):
    """The KV cache stream is being captured into a CUDA graph: no event may be recorded on it from another thread."""


def _set_device(device: Optional[int]) -> None:
    if device is not None:
        import torch

        torch.cuda.set_device(device)  # a new thread starts on device 0


class _Remote:
    """One donor endpoint's mapping state."""

    __slots__ = (
        "state",
        "failures",
        "cooldown_until",
        "export",
        "incarnation",
        "refs",
        "unmap",
        "used",
    )

    def __init__(self):
        self.state = "new"  # new | importing | ready | failed | stale
        self.failures = 0
        self.cooldown_until = 0.0
        self.export: Optional[tuple] = None  # (version, payload, error) once EXPORTED arrived
        #: The donor process the current mapping belongs to (from its EXPORTED).
        self.incarnation = 0
        #: Loads reading through the mapping right now; it is unmapped only at zero.
        self.refs = 0
        #: Unmap the mapping once no load reads it (the donor went away, was replaced, keeps failing, or idles).
        self.unmap = False
        #: When a load last read through the mapping (or it was made).
        self.used = 0.0


class RemoteMaps:
    """Other workers' pools, mapped lazily (on a donor's first hint) by an importer thread.

    The mapping is phase A's `PeerFabric.import_peer` on a fabric of its own, keyed by the donor's endpoint, tagged
    with the donor process's incarnation; a load reads through it only while it is ready, of the incarnation that
    granted, and counted (`acquire` / `release`). A donor that fails to export or map, or times out `failures` times
    in a row, is skipped for `cooldown_s` and unmapped; so is one that said GONE or turned out to be a new process
    (`invalidate`) -- the next hint after the cooldown maps it again. Mappings keep the donor's physical memory
    allocated, so none outlives its use: the importer thread unmaps as soon as the last load let go.
    """

    def __init__(
        self,
        *,
        fabric,
        ask_export: Callable[[str], None],
        settings: GlobalSettings,
        stats: GlobalStats,
        clock: Callable[[], float] = time.monotonic,
        thread_init: Callable[[], None] = lambda: None,
        on_given_up: Callable[[str], None] = lambda endpoint: None,
    ):
        self._fabric = fabric
        self._ask = ask_export
        self._settings = settings
        self._stats = stats
        self._clock = clock
        self._thread_init = thread_init
        self._on_given_up = on_given_up
        self._cond = threading.Condition()
        self._peers: Dict[str, _Remote] = {}
        self._queue: deque = deque()
        self._thread: Optional[threading.Thread] = None
        self._stop = False

    def _wake_importer(self) -> None:
        """Under the lock: make sure the importer runs (imports and unmaps)."""
        if self._thread is None and not self._stop:
            self._thread = threading.Thread(
                target=self._main, name="kv-l1-global-import", daemon=True
            )
            self._thread.start()
        self._cond.notify_all()

    def usable(self, endpoint: str, now: float) -> str:
        """The donor's state: ready, cooldown, or importing (the first sight of a donor starts its import)."""
        with self._cond:
            peer = self._peers.setdefault(endpoint, _Remote())
            if peer.cooldown_until > now:
                return "cooldown"
            if peer.state == "ready":
                return "ready"
            if peer.state != "importing" and not self._stop:
                peer.state, peer.export = "importing", None
                self._queue.append(endpoint)
                self._wake_importer()
            return "importing"

    def ready(self, endpoint: str) -> bool:
        with self._cond:
            peer = self._peers.get(endpoint)
            return peer is not None and peer.state == "ready"

    def incarnation(self, endpoint: str) -> Optional[int]:
        """The incarnation of the donor process a ready mapping belongs to, else None."""
        with self._cond:
            peer = self._peers.get(endpoint)
            return peer.incarnation if peer is not None and peer.state == "ready" else None

    def acquire(self, endpoint: str, incarnation: int) -> bool:
        """Count a load that reads through the mapping; False when it is not (or no longer) that donor's."""
        with self._cond:
            peer = self._peers.get(endpoint)
            if peer is None or peer.state != "ready" or peer.incarnation != incarnation:
                return False
            peer.refs += 1
            peer.used = self._clock()
            return True

    def release(self, endpoint: str) -> None:
        with self._cond:
            peer = self._peers.get(endpoint)
            if peer is not None:
                peer.refs -= 1
                if peer.refs <= 0 and peer.unmap:
                    self._wake_importer()

    def on_exported(self, endpoint: str, version: int, payload, error: str) -> None:
        with self._cond:
            peer = self._peers.get(endpoint)
            if peer is not None and peer.state == "importing":
                peer.export = (version, payload, error)
                self._cond.notify_all()

    def invalidate(self, endpoint: str, why: str, incarnation: Optional[int] = None) -> bool:
        """Stop using a donor's mapping (it went away, or `incarnation` says a new process answers there) and unmap
        it once no load reads it. A donor that went away is also cooled down (no import of a dead endpoint).
        Returns whether a mapping was given up."""
        with self._cond:
            peer = self._peers.get(endpoint)
            if peer is None or peer.state != "ready":
                return False
            if incarnation is not None and incarnation == peer.incarnation:
                return False
            peer.state, peer.unmap = "stale", True
            if incarnation is None:
                peer.cooldown_until = self._clock() + self._settings.cooldown_s
            self._stats.add(f"invalidated_{why}")
            self._wake_importer()
        self._on_given_up(endpoint)
        return True

    def note_failure(self, endpoint: str, now: float) -> None:
        given_up = False
        with self._cond:
            peer = self._peers.setdefault(endpoint, _Remote())
            peer.failures += 1
            if peer.failures >= self._settings.failures:
                peer.failures = 0
                peer.cooldown_until = now + self._settings.cooldown_s
                self._stats.add("cooldowns")
                if peer.state == "ready":
                    peer.state, peer.unmap = "stale", True
                    self._wake_importer()
                given_up = True
        if given_up:
            self._on_given_up(endpoint)

    def note_success(self, endpoint: str) -> None:
        with self._cond:
            peer = self._peers.get(endpoint)
            if peer is not None:
                peer.failures = 0

    def plan(self, endpoint: str, pages, donor_pages):
        """Copies through the mapping; the caller holds a reference (`acquire`), so it cannot be unmapped meanwhile."""
        return self._fabric.plan(endpoint, pages, donor_pages)

    def describe(self) -> str:
        with self._cond:
            states: Dict[str, int] = {}
            for peer in self._peers.values():
                states[peer.state] = states.get(peer.state, 0) + 1
            cooling = sum(1 for p in self._peers.values() if p.cooldown_until > self._clock())
        mapped = ", ".join(f"{k} {v}" for k, v in sorted(states.items())) or "none"
        return f"donors {mapped}, cooling down {cooling}"

    def _main(self) -> None:
        try:
            self._thread_init()
        except Exception as exc:  # noqa: BLE001 - every import then fails; loads fall back
            logger.warning(f"kv-l1-global: the importer thread could not start: {exc}")
        while True:
            with self._cond:
                while not self._stop and not self._queue and not self._unmappable():
                    self._cond.wait(1.0)
                if self._stop:
                    return
                unmap = self._unmappable()
                endpoint = None if unmap else self._queue.popleft()
            if unmap:
                for stale in unmap:
                    self._unmap(stale)
            else:
                self._import(endpoint)

    def _unmappable(self) -> List[str]:
        """Under the lock: mappings marked for unmapping (or idle too long) that no load reads any more."""
        idle = self._settings.idle_unmap_s
        now = self._clock()
        out = []
        for ep, p in self._peers.items():
            if p.refs > 0 or ep not in self._fabric.peers:
                continue
            if not p.unmap and idle > 0 and p.state == "ready" and now - p.used > idle:
                # Unused for long (the frontend stopped naming it, or a GONE was lost): it holds the donor's
                # memory; the next hint maps it again.
                p.state, p.unmap = "stale", True
                self._stats.add("invalidated_idle")
            if p.unmap:
                out.append(ep)
        return out

    def _unmap(self, endpoint: str) -> None:
        with self._cond:
            peer = self._peers[endpoint]
            if peer.refs > 0 or not peer.unmap:
                return
            peer.unmap = False
            mapping = self._fabric.peers.pop(endpoint, None)
        if mapping is not None:
            for error in self._fabric._unmap(mapping):
                logger.warning(f"kv-l1-global: unmapping {endpoint}: {error}")
            self._stats.add("unmaps")

    def _import(self, endpoint: str) -> None:
        started = time.perf_counter()
        error = ""
        incarnation = 0
        try:
            # An old mapping of this endpoint (a replaced or departed process) goes first -- now, or once the last
            # load reading it lets go (this import then fails and is retried after the cooldown).
            with self._cond:
                if endpoint in self._fabric.peers:
                    self._peers[endpoint].unmap = True
            self._unmap(endpoint)
            if endpoint in self._fabric.peers:
                raise RuntimeError("a load still reads the previous mapping of this endpoint")
            self._ask(endpoint)
            deadline = self._clock() + self._settings.import_timeout_s
            while True:
                with self._cond:
                    peer = self._peers[endpoint]
                    left = deadline - self._clock()
                    if peer.export is not None or self._stop or left <= 0:
                        export = peer.export
                        break
                    self._cond.wait(min(left, 0.5))
                    unmap = [ep for ep in self._unmappable() if ep != endpoint]
                for stale in unmap:  # an unanswered EXPORT never holds up unmapping the others
                    self._unmap(stale)
            if export is None:
                error = "no export in time" if not self._stop else "shutdown"
            else:
                version, payload, why = export
                if version != PROTOCOL_VERSION or payload is None:
                    error = f"donor refused (version {version}, {why or 'no payload'})"
                else:
                    incarnation = int(payload.get("incarnation", 0))
                    self._fabric.import_peer(endpoint, payload)
        except Exception as exc:  # noqa: BLE001 - this donor is skipped for a while
            error = f"{type(exc).__name__}: {exc}"
        took = time.perf_counter() - started
        with self._cond:
            peer = self._peers[endpoint]
            peer.export = None
            if error:
                peer.state = "failed"
                peer.cooldown_until = self._clock() + self._settings.cooldown_s
            else:
                peer.state, peer.incarnation, peer.failures = "ready", incarnation, 0
                peer.used = self._clock()
        if error:
            self._stats.add("import_failures")
            logger.warning(
                f"kv-l1-global: mapping {endpoint}'s KV pools failed after {took:.2f}s: {error}"
            )
            self._on_given_up(endpoint)
        else:
            self._stats.add("imports")
            self._stats.sample("import_s", took)
            logger.info(f"kv-l1-global: mapped {endpoint}'s KV pools in {took:.2f}s")

    def stop(self, timeout_s: float = 30.0) -> bool:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
            return not thread.is_alive()
        return True

    def unmap_all(self) -> List[str]:
        with self._cond:
            for peer in self._peers.values():
                peer.state = "failed"
        return self._fabric.unmap_all()


class _LazyPin:
    """A PIN message the I/O thread builds when it sends it (`ZmqChannel` calls it)."""

    __slots__ = ("pin_id", "_request", "_limit", "_lora", "_salt", "_local")

    def __init__(self, pin_id: int, request, limit: Optional[int], lora, salt, local: int):
        self.pin_id = int(pin_id)
        self._request, self._limit, self._lora, self._salt, self._local = (
            request,
            limit,
            lora,
            salt,
            int(local),
        )

    def __call__(self) -> list:
        tokens = self._request.input_token_ids
        # Phase A's rule: the last prompt token is never in a block; a speculative claim cap cuts further. The
        # conversion runs in C (numpy): a 100k-token prompt holds the GIL ~1 ms, not tens.
        cut = self._limit if self._limit is not None else len(tokens) - 1
        salt = self._salt if isinstance(self._salt, str) else None
        lora = self._lora if isinstance(self._lora, int) else None
        return [PIN, self.pin_id, encode_tokens(tokens[: max(0, cut)]), lora, salt, self._local]


@dataclass
class _GlobalPendingLoad:
    peer_load: PeerLoad
    ready: object
    done: Callable[[Optional[BaseException]], None]
    deadline: float
    submitted: float


class L1GlobalService(L1PeerService):
    """Phase A's service plus cross-worker routes (see the module docstring). Built by phase A's `create`, then
    `start_global` (collective) turns the cross-worker part on -- on every rank or none."""

    def __init__(self, **kwargs):
        self._layout = kwargs.get("layout")
        super().__init__(**kwargs)
        self.global_on = False
        #: This worker's side-channel endpoints, by attention-DP rank (published in /server_info).
        self.endpoints: List[str] = []
        self.global_routes = GlobalRoutes(listener=self._wake_global_loader)
        self.gstats = GlobalStats(self._clock())
        self._tls = threading.local()
        #: Random per process start: a donor restarted on the same endpoint is told apart from its predecessor.
        self.incarnation = secrets.randbits(62) | 1
        #: Held by the executor thread from the capacity scheduler's plan through resource preparation
        #: (`hold_scheduling_gate`); the pin thread holds pages only outside it, so the capacity the scheduler
        #: planned is still there when it allocates. A plain lock: shutdown may release it from another thread.
        self._pin_gate = threading.Lock()
        self._gate_held = False
        #: Set by the first routing round: no pin is served during warm-up (its allocations, its graph captures).
        self._serving = False
        #: What is left of this iteration's bounded offer wait (reset at every routing round).
        self._wait_budget_s = 0.0

    # ---- start-up (collective over the worker's ranks) ----

    def start_global(
        self,
        settings: GlobalSettings,
        *,
        channel_factory: Callable[..., object],
        remote_fabric_factory: Callable[[], object],
        event_factory: Callable[[], object],
        host_resolver: Callable[[str], str],
        thread_init: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Bind this rank's side channel, export its pools for other workers, and agree with the worker's ranks.

        Collective (one allgather on phase A's private communicator): every rank leaves with the cross-worker part
        on, or every rank leaves it off (phase A keeps running). Never raises.
        """
        self._gsettings = settings
        self._event_factory = event_factory
        self._thread_init = thread_init or (lambda: _set_device(self._device))
        channel = None
        endpoint = None
        try:
            host = host_resolver(settings.host)
            self._allowed = allowed_networks(settings.allow, host)
            channel = channel_factory(
                host=host,
                port=settings.port + self.rank if settings.port else 0,
                on_request=self._on_request,
                on_reply=self._on_reply,
                on_send_failure=self._on_send_failure,
            )
            self._export = dict(self._fabric.export(), incarnation=self.incarnation)
            self._remote = RemoteMaps(
                fabric=remote_fabric_factory(),
                ask_export=lambda ep: self._gchannel.send(ep, [EXPORT, PROTOCOL_VERSION]),
                settings=settings,
                stats=self.gstats,
                clock=self._clock,
                thread_init=self._thread_init,
                on_given_up=lambda ep: self._gchannel.drop(ep),
            )
            endpoint = channel.endpoint
        except Exception as exc:  # noqa: BLE001 - this rank's vote
            logger.error(
                f"kv-l1-global rank {self.rank}: starting the cross-worker side channel failed: "
                f"{type(exc).__name__}: {exc}"
            )
        try:
            endpoints = self._channel.allgather(endpoint)
        except Exception as exc:  # noqa: BLE001 - phase A's channel is broken: stay phase A
            logger.error(f"kv-l1-global rank {self.rank}: endpoint allgather failed: {exc}")
            endpoints = [None]
        if any(ep is None for ep in endpoints):
            if channel is not None:
                channel.close()
            if self.rank == 0:
                bad = [r for r, ep in enumerate(endpoints) if ep is None]
                logger.warning(
                    f"kv-l1-global: off on every rank (rank(s) {bad} failed); intra-worker L1 stays on"
                )
            return False
        self._gchannel = channel
        self.endpoints = list(endpoints)
        self._own_endpoints = frozenset(self.endpoints)
        self._donor = DonorTable(settings.max_pin_bytes, settings.max_pins)
        #: Targets that mapped this rank's pools (EXPORT); told GONE at shutdown so they unmap them.
        self._exporters: set = set()
        self._donor_cond = threading.Condition()
        self._donor_queue: deque = deque()
        self._donor_stop = False
        self._ready_cond = threading.Condition()
        self._ready_queue: deque = deque()
        self._ready_stop = False
        self._gload_cond = threading.Condition()
        self._gpending: List[_GlobalPendingLoad] = []
        self._gloader: Optional[threading.Thread] = None
        self._gloader_stop = False
        self._first_global_load_logged = False
        channel.start()
        self._donor_thread = threading.Thread(
            target=self._donor_main, name="kv-l1-global-pin", daemon=True
        )
        self._ready_thread = threading.Thread(
            target=self._ready_main, name="kv-l1-global-ready", daemon=True
        )
        self._donor_thread.start()
        self._ready_thread.start()
        self.global_on = True
        logger.info(
            f"kv-l1-global rank {self.rank}/{self.world} on: side channel {channel.endpoint}; worker endpoints "
            f"{self.endpoints}; hints honoured for endpoints in "
            f"{'any network' if self._allowed is None else [str(n) for n in self._allowed]} "
            f"(TRTLLM_KV_L1_GLOBAL_ALLOW); {settings.describe()}"
        )
        return True

    def _gwarn(self, what: str, exc: BaseException) -> None:
        self.gstats.add("errors")
        count = self.gstats.totals.get("errors", 0)
        if count <= 10 or count % 1000 == 0:
            logger.warning(
                f"kv-l1-global rank {self.rank}: {what} failed ({count} so far): {type(exc).__name__}: {exc}"
            )

    # ---- routing (executor thread) ----

    def _hint_end(self, item, hint) -> int:
        """The hinted prefix as this request may claim it: whole blocks, at most the claim limit."""
        tpb = self.tokens_per_block
        # A text-based estimate can exceed the prompt; the last prompt token is never in a block.
        end = min(int(hint.tokens), _prompt_length(item.request) - 1)
        limit = self._claim_limit(item)
        if limit is not None:
            end = min(end, limit)
        return max(0, end) // tpb * tpb

    def reach(self, item, best: int, own: int) -> int:
        """Phase A's reach, or the hinted cross-worker prefix where a hint promises more (TRTLLM_KV_L1_GLOBAL_SCORE).

        Depends only on what every rank sees alike (the hint, the configuration, the worker's endpoints), so the
        router's placement stays identical on every rank.
        """
        reach = super().reach(item, best, own)
        if not self.global_on or not self._gsettings.score:
            return reach
        hint = hint_of(item)
        if hint is None or hint.endpoint in self._own_endpoints or not _routable(item):
            return reach
        end = self._hint_end(item, hint)
        if end - max(reach, int(best)) >= max(self._gsettings.min_tokens, self.tokens_per_block):
            return end
        return reach

    def on_routed(self, placement, match_len) -> None:
        super().on_routed(placement, match_len)
        if not self.global_on or self._closing:
            return
        self._serving = True
        self._wait_budget_s = self._gsettings.offer_wait_s
        try:
            self._route_global(placement.get(self.rank, ()), match_len)
        except Exception as exc:  # noqa: BLE001 - costs hits, never the step
            self._gwarn("cross-worker routing round", exc)

    def _route_global(self, items: Sequence[object], match_len) -> None:
        now = self._clock()
        tpb = self.tokens_per_block
        for item in items:
            hint = hint_of(item)
            if hint is None:
                continue
            self.gstats.add("hints")
            request_id = int(item.id)
            local = max(
                [int(match_len(r, request_id) or 0) for r in range(self.world)]
                + [self.requests.peek(request_id)]
            )
            local = local // tpb * tpb
            why = self._skip_reason(item, hint, local, now)
            if why:
                self.gstats.add(f"skip_{why}")
                continue
            route = GlobalRoute(request_id, hint.endpoint, int(hint.tokens), local, now)
            if not self.global_routes.expect(route):
                self.gstats.add("skip_duplicate")
                continue
            self._gchannel.send(hint.endpoint, self._pin_message(item, request_id, local))
            self.gstats.add("pins_sent")

    def _allowed_endpoint(self, endpoint: str) -> bool:
        if self._allowed is None:
            return True
        host = endpoint[len("tcp://") :].rsplit(":", 1)[0].strip("[]")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return False  # a host name: only with TRTLLM_KV_L1_GLOBAL_ALLOW=*
        return any(address in network for network in self._allowed)

    def _skip_reason(self, item, hint, local: int, now: float) -> str:
        if hint.endpoint in self._own_endpoints:
            return "own_worker"
        if not self._allowed_endpoint(hint.endpoint):
            return "not_allowed"
        if not _routable(item):
            return "not_routable"
        if type(item.request).__name__ == "LightExecutorRequest":
            # Under the light broadcast only the placed rank gets the prompt, after routing (the KV-cache-aware
            # router phase A needs turns it off; this keeps a misconfiguration from reading a missing prompt).
            return "no_prompt"
        if self._hint_end(item, hint) - local < max(
            self._gsettings.min_tokens, self.tokens_per_block
        ):
            return "below_local"
        if self.global_routes.inflight() >= self._gsettings.max_inflight:
            return "inflight_cap"
        state = self._remote.usable(hint.endpoint, now)
        # importing (first use of this donor: it is mapped in the background) or cooldown
        return "" if state == "ready" else state

    def _pin_message(self, item, request_id: int, local: int) -> "_LazyPin":
        """The PIN, built on the I/O thread: a 100k-token prompt is a few ms of list work kept off the executor."""
        request = item.request
        return _LazyPin(
            request_id,
            request,
            self._claim_limit(item) if self._holders.spec_tail else None,
            getattr(getattr(request, "lora_config", None), "task_id", None),
            getattr(request, "cache_salt", None),
            local,
        )

    # ---- replies (I/O thread) ----

    def _on_reply(self, endpoint: str, message: list) -> None:
        kind = message[0]
        now = self._clock()
        if kind == GRANT:
            _, pin_id, end, pages, lease_s, incarnation = message
            self.gstats.add("grants_in")
            route = self.global_routes.get(pin_id)
            if route is not None and route.endpoint == endpoint:
                self.gstats.sample("pin_rtt_ms", 1e3 * (now - route.sent_at))
            self._remote.note_success(endpoint)
            if self._remote.incarnation(endpoint) != incarnation:
                # Another process than the one mapped answers there (a restart): never read its pages through
                # the old mapping. Hand the pin back, fail the route, map the new process on a later hint.
                self._gchannel.send(endpoint, [RELEASE, pin_id])
                if route is not None and route.endpoint == endpoint:
                    if self.global_routes.on_decline(pin_id, "remapped"):
                        self.gstats.add("declined_remapped")
                self._remote.invalidate(endpoint, "remapped", incarnation)
                return
            if (
                route is None
                or route.endpoint != endpoint
                or not self.global_routes.on_grant(pin_id, end, pages, lease_s, now, incarnation)
            ):
                # Nobody here wants it any more (given up, expired, request gone): hand the pin straight back.
                self._gchannel.send(endpoint, [RELEASE, pin_id])
                self.gstats.add("released_unused")
        elif kind == DECLINE:
            _, pin_id, reason = message
            self._remote.note_success(endpoint)
            route = self.global_routes.get(pin_id)
            if (
                route is not None
                and route.endpoint == endpoint
                and self.global_routes.on_decline(pin_id, reason)
            ):
                self.gstats.add(f"declined_{reason}")
        elif kind == READY:
            route = self.global_routes.get(message[1])
            if (
                route is not None
                and route.endpoint == endpoint
                and self.global_routes.on_ready(message[1], now)
            ):
                self.gstats.add("ready_in")
        elif kind == EXPORTED:
            _, version, payload, error = message
            self._remote.on_exported(endpoint, version, payload, error)
        elif kind == GONE:
            # The donor shuts down: unmap its pools (they keep its HBM allocated) once no load reads them.
            self._remote.invalidate(endpoint, "gone")

    def _on_send_failure(self, endpoint: str, message) -> None:
        if isinstance(message, _LazyPin):
            pin_id = message.pin_id
        elif isinstance(message, list) and message and message[0] == PIN:
            pin_id = message[1]
        else:
            pin_id = None
        if pin_id is not None:
            route = self.global_routes.get(pin_id)
            if route is not None and route.endpoint == endpoint:
                self.global_routes.on_decline(pin_id, "send_failed")
                self.gstats.add("declined_send_failed")
        if pin_id is not None or (isinstance(message, list) and message and message[0] == EXPORT):
            self._remote.note_failure(endpoint, self._clock())
        else:
            # A RELEASE the donor's full queue refused: its lease frees the pin.
            self.gstats.add("release_send_failed")

    # ---- the target's connector (executor thread) ----

    def offer(self, request_id: int, local_end: int):
        if not self.global_on:
            return super().offer(request_id, local_end)
        self._tls.phase_a = True
        try:
            peer = super().offer(request_id, local_end)
        finally:
            self._tls.phase_a = False
        if self._closing:
            return peer
        try:
            taken = self._offer_global(request_id, int(local_end), peer)
        except Exception as exc:  # noqa: BLE001 - the reservation goes on with phase A's answer
            self._gwarn("offer", exc)
            taken = None
        return taken if taken is not None else peer

    def _offer_global(self, request_id: int, local_end: int, peer):
        route = self.global_routes.get(request_id)
        if route is None or not route.live or route.loading or local_end % self.tokens_per_block:
            return None
        other = max(local_end, peer[1] if peer is not None else 0)
        if not route.replied:
            settings = self._gsettings
            budget = min(settings.offer_wait_s, self._wait_budget_s)
            if (
                budget > 0
                and not route.waited
                and route.hint_tokens - other >= settings.wait_min_tokens
            ):
                # Once per route, and at most offer_wait_s per routing round across all routes: a slow donor costs
                # the lockstep one bounded wait, not one per pending pin per attempt.
                route.waited = True
                started = time.perf_counter()
                self.global_routes.wait_reply(request_id, budget)
                waited = time.perf_counter() - started
                self._wait_budget_s = max(0.0, self._wait_budget_s - waited)
                self.gstats.add("offer_waits")
                self.gstats.sample("offer_wait_ms", 1e3 * waited)
            if not route.replied:
                # Too late for this attempt; a later one (the request not admitted now) may still take the grant.
                self.gstats.add("offer_late")
                return None
        if not route.granted or not route.live:
            return None
        if route.end - other < max(self._gsettings.min_tokens, self.tokens_per_block):
            self.gstats.add("offer_shorter")
            self._release_global(request_id, "released_unused")
            return None
        window = min(self._gsettings.copy_window_s, route.lease_s - self._gsettings.lease_margin_s)
        if self._clock() - route.sent_at >= window:
            self._release_global(request_id, "released_unused")
            return None
        if peer is not None:
            # The other worker's prefix is longer than this worker's: phase A's route is of no use any more.
            super().release_route(request_id, "released_unused")
        self.global_routes.set_offered(request_id, True)
        self.gstats.add("offers")
        return route, route.end

    def peek(self, request_id: int) -> int:
        end = super().peek(request_id)
        if self.global_on:
            end = max(end, self.global_routes.granted_end(request_id))
        return end

    def claim(self, request_id: int) -> bool:
        if self.global_on and self.global_routes.claim(request_id):
            self.gstats.add("reserved")
            return True
        return super().claim(request_id)

    def unclaim(self, request_id: int) -> None:
        if self.global_on and self.global_routes.unclaim(request_id):
            return
        super().unclaim(request_id)

    def release_route(self, request_id: int, reason: Optional[str] = None) -> None:
        """Give the request's routes up (any thread). Inside phase A's own `offer` (a route its local match covers)
        only phase A's route is meant."""
        if self.global_on and not getattr(self._tls, "phase_a", False):
            self._release_global(request_id, None)
        super().release_route(request_id, reason)

    def forget(self, request_id: int) -> None:
        if self.global_on:
            endpoint = self.global_routes.forget(request_id)
            if endpoint is not None:
                self._gchannel.send(endpoint, [RELEASE, int(request_id)])
        super().forget(request_id)

    def _release_global(self, request_id: int, reason: Optional[str], loader: bool = False) -> None:
        endpoint = self.global_routes.release(request_id, loader=loader)
        if endpoint is not None:
            self._gchannel.send(endpoint, [RELEASE, int(request_id)])
            if reason:
                self.gstats.add(reason)

    # ---- housekeeping (executor thread) ----

    def poll(self, now: Optional[float] = None, close: bool = True) -> None:
        super().poll(now=now, close=close)
        if not self.global_on or self._closed:
            return
        now = self._clock() if now is None else now
        settings = self._gsettings
        try:
            for route, why in self.global_routes.expire(
                now, settings.grant_timeout_s, self.settings.route_ttl_s
            ):
                if why == "timeout":
                    self.gstats.add("timeouts")
                    self._remote.note_failure(route.endpoint, now)
                    self._release_global(route.request_id, None)
                else:
                    self._release_global(route.request_id, "released_unused")
            if self.gstats.due(now, settings.report_s):
                donor = self._donor
                logger.info(
                    f"kv-l1-global rank {self.rank} "
                    + self.gstats.report(
                        now,
                        f"routes held {len(self.global_routes)} (in flight {self.global_routes.inflight()}), "
                        f"{self._remote.describe()}, donor pins now {len(donor.pins)} "
                        f"({donor.pinned_bytes / _GIB:.2f} GiB, peak {donor.peak_bytes / _GIB:.2f} GiB)",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            self._gwarn("poll", exc)

    # ---- the target's loader (its own thread) ----

    def _wake_global_loader(self) -> None:
        cond = getattr(self, "_gload_cond", None)
        if cond is not None:
            with cond:
                cond.notify_all()

    def submit(
        self, peer_load: PeerLoad, ready, done: Callable[[Optional[BaseException]], None]
    ) -> None:
        if not self.global_on or not self.global_routes.claimed(peer_load.request_id):
            super().submit(peer_load, ready, done)
            return
        now = self._clock()
        with self._gload_cond:
            if self._gloader_stop:
                stopped = True
            else:
                stopped = False
                self._gpending.append(
                    _GlobalPendingLoad(
                        peer_load, ready, done, now + self._gsettings.ready_timeout_s, now
                    )
                )
                if self._gloader is None:
                    self._gloader = threading.Thread(
                        target=self._gload_main, name="kv-l1-global-load", daemon=True
                    )
                    self._gloader.start()
                self._gload_cond.notify_all()
        if stopped:
            self._release_global(peer_load.request_id, None)
            done(PeerLoadError("shutdown", "the shared L1 has stopped"))

    def _next_global_load(self) -> Optional[_GlobalPendingLoad]:
        while True:
            now = self._clock()
            for pending in self._gpending:
                if (
                    pending.peer_load.doomed
                    or self._closing
                    or now >= pending.deadline
                    or self.global_routes.loadable(pending.peer_load.request_id)
                ):
                    self._gpending.remove(pending)
                    return pending
            if self._gloader_stop and not self._gpending:
                return None
            wait_s = min((p.deadline for p in self._gpending), default=now + 1.0) - now
            self._gload_cond.wait(timeout=min(1.0, max(0.001, wait_s)))

    def _gload_main(self) -> None:
        stream = None
        startup_error = None
        try:
            self._thread_init()
            stream = (
                self._stream_factory() if self._stream_factory is not None else self._stream(None)
            )
        except Exception as exc:  # noqa: BLE001 - every load then fails (and restarts)
            self._gwarn("starting the cross-worker loader", exc)
            startup_error = exc
        while True:
            with self._gload_cond:
                pending = self._next_global_load()
            if pending is None:
                return
            error: Optional[BaseException] = None
            if startup_error is not None:
                error = PeerLoadError("loader", str(startup_error))
                self._release_global(pending.peer_load.request_id, None)
            else:
                try:
                    self._load_global(pending, stream)
                except BaseException as exc:  # noqa: BLE001 - reported to the connector, never raised here
                    error = exc
            try:
                pending.done(error)
            except Exception as exc:  # noqa: BLE001
                self._gwarn("reporting a cross-worker load", exc)

    def _load_global(self, pending: _GlobalPendingLoad, stream) -> int:
        """Copy one claimed cross-worker load into this rank's pages; returns the bytes copied. Always releases."""
        peer_load, ready = pending.peer_load, pending.ready
        request_id = peer_load.request_id
        handle = int(getattr(stream, "cuda_stream", stream))
        issued = False
        endpoint = None
        acquired = False
        try:
            route = self.global_routes.start_load(request_id)
            endpoint = route.endpoint
            if peer_load.doomed:
                raise PeerLoadError("doomed", peer_load.doomed)
            # Loadable or late: returns or raises at once.
            route = self.global_routes.wait_ready(request_id, 0.0)
            if route.end < peer_load.end:
                raise PeerLoadError(
                    "short_grant", f"granted up to {route.end}, the load needs {peer_load.end}"
                )
            if ready is not None:
                # This rank's pages' previous owner first, on this thread: the lease check below then runs right
                # before the copies start, not before an unbounded wait on the stream.
                synchronize = getattr(ready, "synchronize", None)
                if synchronize is not None:
                    synchronize()
                stream.wait_event(ready)
            window = min(
                self._gsettings.copy_window_s, route.lease_s - self._gsettings.lease_margin_s
            )
            if self._clock() - route.sent_at >= window:
                raise PeerLoadError(
                    "lease", f"the donor's lease ({route.lease_s:g}s) is too close to its end"
                )
            acquired = self._remote.acquire(endpoint, route.incarnation)
            if not acquired:
                raise PeerLoadError("remapped", f"{endpoint} is no longer the mapped donor process")
            dsts, srcs, sizes = self._remote.plan(endpoint, peer_load.pages, route.pages)
            copy_started = self._clock()
            issued = True
            path = self._copier.copy(dsts, srcs, sizes, handle)
            self._copier.synchronize(handle)
            issued = False
            done = self._clock()
            nbytes = int(sum(sizes))
            self.gstats.add("loads")
            self.gstats.add("load_tokens", peer_load.end - peer_load.start)
            self.gstats.add("load_bytes", nbytes)
            self.gstats.sample("ready_wait_ms", 1e3 * max(0.0, route.ready_at - route.granted_at))
            self.gstats.sample("copy_ms", 1e3 * (done - copy_started))
            self.gstats.sample("load_ms", 1e3 * (done - pending.submitted))
            if not self._first_global_load_logged:
                self._first_global_load_logged = True
                logger.info(
                    f"kv-l1-global rank {self.rank}: first cross-worker load: request {request_id}, tokens "
                    f"[{peer_load.start}, {peer_load.end}) from {endpoint}, {peer_load.num_pages} pages, {len(sizes)} "
                    f"copies ({path}), {nbytes / (1 << 20):.1f} MiB in {1e3 * (done - copy_started):.2f} ms; pin RTT "
                    f"{1e3 * (route.granted_at - route.sent_at):.2f} ms, READY after "
                    f"{1e3 * (route.ready_at - route.granted_at):.2f} ms"
                )
            return nbytes
        except PeerLoadError as exc:
            self.gstats.add(f"fail_{exc.reason}")
            if exc.reason == "ready_timeout" and endpoint is not None:
                self._remote.note_failure(endpoint, self._clock())
            raise
        except Exception:
            self.gstats.add("fail_copy_error")
            raise
        finally:
            if issued:
                # A copy may still be reading the donor's pages: the release waits for it.
                try:
                    self._copier.synchronize(handle)
                except Exception:  # noqa: BLE001 - a broken context does not copy any more either
                    pass
            if acquired:
                self._remote.release(endpoint)
            self._release_global(request_id, None, loader=True)

    # ---- the donor (pin thread and ready thread) ----

    def _on_request(self, identity: bytes, message: list) -> None:
        """A target's message (I/O thread): queued for the pin thread, which owns the holders."""
        with self._donor_cond:
            self._donor_queue.append((identity, message))
            self._donor_cond.notify()

    def _donor_main(self) -> None:
        try:
            self._thread_init()
        except Exception as exc:  # noqa: BLE001 - pins then fail and are declined
            self._gwarn("starting the pin thread", exc)
        #: PINs waiting for the executor's scheduling gate: (deadline, identity, message), in arrival order.
        deferred: List[tuple] = []
        while True:
            with self._donor_cond:
                if not self._donor_queue and not self._donor_stop:
                    deadlines = [pin.expires for pin in self._donor.pins.values()]
                    deadlines += [entry[0] for entry in deferred]
                    wait_s = (min(deadlines) - self._clock()) if deadlines else 1.0
                    if deferred:
                        wait_s = min(wait_s, 0.01)  # the gate's release also notifies
                    self._donor_cond.wait(timeout=min(1.0, max(0.001, wait_s)))
                stop = self._donor_stop
                items = list(self._donor_queue)
                self._donor_queue.clear()
            now = self._clock()
            budget = max(0.05, self._gsettings.grant_timeout_s / 2)
            for identity, message in items:
                if message[0] == PIN:
                    self.gstats.add("pin_requests")
                    try:
                        tokens = decode_tokens(message[2])  # once, outside the gate
                    except Exception as exc:  # noqa: BLE001
                        self._gwarn("decoding a PIN", exc)
                        self._decline_global(identity, message[1], "pin_error")
                        continue
                    deferred.append((now + budget, identity, message, tokens))
                    continue
                try:
                    self._donor_handle(identity, message)  # RELEASE / EXPORT: never behind a PIN
                except Exception as exc:  # noqa: BLE001 - one bad message must not drop the others
                    self._gwarn(f"handling {message[0]!r}", exc)
            still = []
            for entry in deferred:
                deadline, identity, message, tokens = entry
                try:
                    if stop or not self._donor_pin(identity, message, tokens, deadline <= now):
                        continue
                except Exception as exc:  # noqa: BLE001
                    self._gwarn("handling a PIN", exc)
                    continue
                still.append(entry)
            deferred = still
            for pin in self._donor.expired(self._clock()):
                # The target vanished or overran: it never copies this late (its copy window ends first).
                self.gstats.add("lease_expired")
                self._close(pin.holder)
            if stop:
                for _, identity, message, _ in deferred:
                    self._decline_global(identity, message[1], "shutdown")
                for pin in self._donor.take_all():
                    self._close(pin.holder)
                return

    def _decline_global(self, identity: bytes, pin_id: int, reason: str) -> None:
        self.gstats.add(f"decline_{reason}")
        self._gchannel.reply(identity, [DECLINE, pin_id, reason])

    def _donor_handle(self, identity: bytes, message: list) -> None:
        kind = message[0]
        if kind == RELEASE:
            pin = self._donor.release((identity, int(message[1])))
            self.gstats.add("releases_in")
            if pin is not None:
                self._close(pin.holder)
        elif kind == EXPORT:
            self.gstats.add("exports")
            self._exporters.add(identity)
            if int(message[1]) == PROTOCOL_VERSION:
                self._gchannel.reply(identity, [EXPORTED, PROTOCOL_VERSION, self._export, ""])
            else:
                self._gchannel.reply(
                    identity, [EXPORTED, PROTOCOL_VERSION, None, f"version {message[1]}"]
                )

    def _donor_pin(self, identity: bytes, message: list, tokens: List[int], last_try: bool) -> bool:
        """Pin, grant or decline one PIN. Returns True when it must wait for the scheduling gate (try again)."""
        _, pin_id, _blob, lora, salt, local_end = message
        key = (identity, int(pin_id))
        if self._closing or self._donor_stop:
            self._decline_global(identity, pin_id, "shutdown")
            return False
        if not self._serving:
            self._decline_global(identity, pin_id, "warming")
            return False
        if key in self._donor.pins:
            return False  # a duplicate: the first pin and its grant stand
        if self._donor.full():
            self._decline_global(identity, pin_id, "pin_cap")
            return False
        if not self._pin_gate.acquire(blocking=False):
            if not last_try:
                return True
            # The executor scheduled for longer than the target can wait: it falls back at once.
            self._decline_global(identity, pin_id, "busy")
            return False
        tpb = self.tokens_per_block
        started = time.perf_counter()
        holder = None
        try:
            try:
                holder = self._holders.create(tokens, lora, salt)
            finally:
                self._pin_gate.release()  # the hold is taken: the page lists need no gate
            end = min(len(tokens) // tpb * tpb, int(holder.num_committed_tokens) // tpb * tpb)
            if end - int(local_end) < tpb:
                self._close(holder)
                self._decline_global(identity, pin_id, "stale" if end < tpb else "short")
                return False
            pages = self._holders.pages(holder, end // tpb)
            nbytes = sum(
                sum(1 for p in row if p != BAD_PAGE_INDEX) * self._bytes_per_page.get(g, 0)
                for g, row in enumerate(pages)
            )
            if not self._donor.fits(nbytes):
                self._close(holder)
                self._decline_global(identity, pin_id, "pin_cap")
                return False
            try:
                event = self._event_factory()
            except StreamCapturing:
                self._close(holder)
                self._decline_global(identity, pin_id, "busy")
                return False
            now = self._clock()
            lease = self._gsettings.lease_s
            self._donor.add(GlobalPin(key, end, nbytes, holder, now, now + lease))
            holder = None
            self._gchannel.reply(
                identity,
                [GRANT, int(pin_id), end, list(encode_pages(pages)), lease, self.incarnation],
            )
            self.gstats.add("grants_out")
            with self._ready_cond:
                self._ready_queue.append((identity, int(pin_id), event))
                self._ready_cond.notify()
        except Exception as exc:  # noqa: BLE001 - a donor never fails over a pin
            self._gwarn(f"pinning {pin_id} for {identity!r}", exc)
            if holder is not None:
                self._close(holder)
            self._decline_global(identity, pin_id, "pin_error")
        finally:
            self.gstats.sample("hold_ms", 1e3 * (time.perf_counter() - started))
        return False

    def _ready_main(self) -> None:
        """READY for each grant once its event completed, in grant order (one stream: events complete in order)."""
        try:
            self._thread_init()
        except Exception as exc:  # noqa: BLE001
            self._gwarn("starting the ready thread", exc)
        while True:
            with self._ready_cond:
                while not self._ready_queue and not self._ready_stop:
                    self._ready_cond.wait(1.0)
                if self._ready_stop:
                    return
                identity, pin_id, event = self._ready_queue.popleft()
            try:
                wait = getattr(event, "synchronize", None)
                if wait is not None:
                    wait()  # a blocking-sync event: no spinning, no GIL held
                else:
                    while not event.query() and not self._ready_stop:
                        time.sleep(0.0005)
                self._gchannel.reply(identity, [READY, pin_id])
                self.gstats.add("ready_out")
            except Exception as exc:  # noqa: BLE001 - the target times out and falls back
                self._gwarn("waiting for a pin's event", exc)

    # ---- the executor's scheduling (executor thread) ----

    def hold_scheduling_gate(self, hold: bool) -> None:
        """Hold (True) or release (False) the gate the pin thread needs for a hold; idempotent, executor thread.

        `py_executor` holds it from the capacity scheduler's plan through `prepare_resources`: a pin turns evictable
        pages into held ones, and taken between the plan and the allocations it planned it could make one fail.
        Never held across the request fetch or an idle wait. The pin thread never blocks on it: a PIN waits in its
        queue (RELEASEs and EXPORTs go on) and is declined "busy" when the gate stays held too long; the executor
        waits at most for one hold in progress (a radix match, ~ms).
        """
        if hold:
            if not self._gate_held and self.global_on:
                self._pin_gate.acquire()
                self._gate_held = True
        elif self._gate_held:
            self._gate_held = False
            self._pin_gate.release()
            cond = getattr(self, "_donor_cond", None)
            if cond is not None:
                with cond:
                    cond.notify()

    # ---- shutdown ----

    def begin_shutdown(self) -> None:
        super().begin_shutdown()
        if self.global_on:
            self.global_routes.wake_all("shutdown")
            self._wake_global_loader()

    def shutdown(self, loaders_stopped: bool = True) -> None:
        """Stop the cross-worker part (loader, importer, pin and ready threads, side channel; pins closed, donors
        unmapped), then phase A's shutdown. Idempotent; never raises."""
        if self._closed:
            return
        if self.global_on:
            try:
                loaders_stopped = self._shutdown_global() and loaders_stopped
            except Exception as exc:  # noqa: BLE001 - shutdown never raises
                logger.warning(
                    f"kv-l1-global rank {self.rank}: shutdown: {type(exc).__name__}: {exc}"
                )
            finally:
                self.global_on = False
        super().shutdown(loaders_stopped=loaders_stopped)

    def _shutdown_global(self) -> bool:
        self.begin_shutdown()
        loader_stopped = True
        with self._gload_cond:
            self._gloader_stop = True
            self._gload_cond.notify_all()
        if self._gloader is not None:
            self._gloader.join(timeout=30.0)
            loader_stopped = not self._gloader.is_alive()
        importer_stopped = self._remote.stop()
        if self._gate_held:  # the executor stopped between its plan and prepare_resources
            self._gate_held = False
            self._pin_gate.release()
        for request_id in self.global_routes.live_endpoints():
            # A route whose copy may still run (the loader did not stop) is left to the donor's lease.
            endpoint = self.global_routes.release(request_id)
            if endpoint is not None:
                self._gchannel.send(endpoint, [RELEASE, int(request_id)])
        with self._donor_cond:
            self._donor_stop = True
            self._donor_cond.notify_all()
        self._donor_thread.join(timeout=30.0)
        if self._donor_thread.is_alive():
            logger.error(
                f"kv-l1-global rank {self.rank}: the pin thread did not stop; its pins stay open"
            )
        with self._ready_cond:
            self._ready_stop = True
            self._ready_cond.notify_all()
        self._ready_thread.join(timeout=5.0)
        for identity in self._exporters:
            # They map this rank's pools; told, they unmap them (a mapping keeps the memory allocated).
            self._gchannel.reply(identity, [GONE, self.incarnation])
        self._gchannel.close(timeout_s=5.0)
        if loader_stopped and importer_stopped:
            for error in self._remote.unmap_all():
                logger.warning(f"kv-l1-global rank {self.rank}: {error}")
        else:
            logger.error(
                f"kv-l1-global rank {self.rank}: a loader or importer is still running, so the other workers' "
                "pools stay mapped rather than unmapped under a copy"
            )
        logger.info(f"kv-l1-global rank {self.rank}: stopped ({self.gstats.totals})")
        return loader_stopped


def _blocking_event_factory(stream) -> Callable[[], object]:
    """Events on the KV cache stream for READY: blocking-sync (no spinning thread), never into a graph capture."""

    def make():
        import torch

        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                # Best effort only (it sees a capture of the KV cache stream itself, and checks before it
                # records). What keeps pins out of graph captures is that no pin is served before the first
                # routing round, after warm-up's captures: this assumes no capture during serving, as the
                # connectors' loader threads (side-stream copies, stream synchronizes) already do.
                raise StreamCapturing("the KV cache stream is capturing a CUDA graph")
        event = torch.cuda.Event(blocking=True)
        event.record(stream)
        return event

    return make


def maybe_create_l1_global_service(
    *, kv_cache_manager, layout, **kwargs
) -> Optional[L1PeerService]:
    """The executor's entry with TRTLLM_KV_L1_GLOBAL=1: phase A's start-up (same preconditions, same collectives) with
    this class, then the cross-worker part (one more allgather). Returns phase A's behaviour when the cross-worker part
    cannot start, None when phase A cannot."""
    # Malformed: every rank raises alike, before any collective.
    settings = GlobalSettings.from_env()
    service = maybe_create_l1_peer_service(
        kv_cache_manager=kv_cache_manager, layout=layout, service_cls=L1GlobalService, **kwargs
    )
    if service is None or not l1_global_enabled():
        return service
    from .fabric import CuDriver, PeerFabric
    from .global_channel import ZmqChannel, advertised_host

    fabric = service._fabric
    service.start_global(
        settings,
        channel_factory=ZmqChannel,
        remote_fabric_factory=lambda: PeerFabric(
            CuDriver(), fabric.device, layout, fabric.pools, read_only=service.settings.read_only
        ),
        event_factory=_blocking_event_factory(kv_cache_manager._stream),
        host_resolver=advertised_host,
    )
    return service
