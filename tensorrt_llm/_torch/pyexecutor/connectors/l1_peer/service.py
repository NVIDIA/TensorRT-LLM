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
"""The per-rank service of the intra-worker shared L1: who pins, who copies, and in which order things end.

Threads. Everything but the loads runs on the executor thread, the only thread that touches the KV cache manager and
MPI: `on_routed` (right after the attention-DP router placed a round), `poll` (from the connector's hooks, several
times per iteration), the reservation calls (`offer`, `claim`, `unclaim`, `release_route`, `forget`), `submit` and
shutdown. Submitted loads run on the service's own loader thread, which takes whichever load's grant (or decline)
arrived first, copies, and hands its release to the outbox the executor thread sends from.

Ordering (why no page is read after its reuse):
1. the donor pins right after routing, before its executor allocates anything: the transient KV cache `create_kv_cache`
   returns holds the matched pages, and a held page is not evictable at the last cache level (the GPU, the only level
   while a connector is attached);
2. its grant goes out only after an event recorded on the KV cache manager's stream behind the pin has completed, so
   the writes that produced committed pages (an earlier forward still on the GPU) are done;
3. the target copies on its loader stream after its own pages' release event, synchronizes, and only then releases;
4. the donor closes the pin on its executor thread when the release arrives. Nothing else closes a pin but shutdown.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

from .protocol import (
    BAD_PAGE_INDEX,
    DECLINE,
    GRANT,
    RELEASE,
    UNMAPPED,
    DonorPins,
    PeerLoad,
    PeerLoadError,
    PeerRequests,
    PeerStats,
    Pin,
    Route,
    compute_routes,
    decode_pages,
    encode_pages,
    mask_pages,
    peer_end,
)
from .settings import PeerSettings, l1_peer_enabled

__all__ = ["HolderFactory", "L1PeerService", "get_service", "maybe_create_l1_peer_service"]

_SERVICE: Optional["L1PeerService"] = None

_GIB = 1 << 30


def get_service() -> Optional["L1PeerService"]:
    """This process's service while it is live, else None (the feature is off, or failed to start, or stopped)."""
    service = _SERVICE
    return service if service is not None and service.enabled else None


def _set_service(service: Optional["L1PeerService"]) -> None:
    global _SERVICE
    _SERVICE = service


def _routable(item) -> bool:
    """Whether a queued request may take a peer prefix: text only, no adapter, no child requests."""
    request = getattr(item, "request", None)
    if request is None or getattr(item, "child_req_ids", None):
        return False
    if getattr(request, "lora_config", None) is not None:
        return False
    for name in ("multimodal_input", "multimodal_embedding", "py_multimodal_data", "mrope_config"):
        if getattr(request, name, None) is not None:
            return False
    return True


def _prompt_length(request) -> int:
    """The prompt length without materializing the token list where the request has a cheap accessor."""
    length = getattr(request, "num_input_tokens", None)
    return length if isinstance(length, int) else len(request.input_token_ids)


class HolderFactory:
    """How a donor pins pages: transient suspended KV caches on its own KV cache manager.

    `create_kv_cache(scope, tokens)` matches the radix tree and holds the matched pages (kvCache.cpp), allocating
    nothing; the page indices of a suspended cache are readable. The same transient-cache pattern as
    `KVCacheManagerV2.prefetch_for_context_tokens`, never registered in the manager's request map.
    """

    def __init__(
        self,
        impl,
        derive_salt: Callable[[Optional[str]], Optional[int]],
        stream,
        stale_range: Callable[[int, int], Tuple[int, int]],
        num_groups: int,
        tokens_per_block: int,
        spec_tail: int = 0,
    ):
        self._impl = impl
        self._derive_salt = derive_salt
        self._stream = stream
        self._stale_range = stale_range
        self.num_groups = int(num_groups)
        self.tokens_per_block = int(tokens_per_block)
        #: `KVCacheManagerV2._spec_recompute_tail`: >0 caps every claim at prompt - tail, <0 claims nothing.
        self.spec_tail = int(spec_tail or 0)

    @classmethod
    def from_manager(cls, manager) -> "HolderFactory":
        return cls(
            manager.impl,
            manager._derive_reuse_salt,
            manager._stream,
            manager._stale_block_range,
            len(manager.impl.layer_grouping),
            manager.tokens_per_block,
            getattr(manager, "_spec_recompute_tail", 0),
        )

    def create(self, tokens: Sequence[int], lora_task_id: Optional[int], cache_salt: Optional[str]):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReuseScope

        return self._impl.create_kv_cache(
            ReuseScope(lora_id=lora_task_id, salt=self._derive_salt(cache_salt)), tokens
        )

    def pages(self, holder, end_block: int) -> List[List[int]]:
        """The holder's page index per block of [0, end_block) per layer group, blocks out of the window masked."""
        history = end_block * self.tokens_per_block
        raw = [
            holder.get_aggregated_page_indices(g, valid_only=False) for g in range(self.num_groups)
        ]
        stale = [
            tuple(int(x) for x in self._stale_range(g, history)) for g in range(self.num_groups)
        ]
        return mask_pages(raw, end_block, stale)

    def record_event(self):
        """An event on the manager's stream, after everything queued there so far (the pages' producers)."""
        import torch

        event = torch.cuda.Event()
        event.record(self._stream)
        return event


@dataclass
class _PendingLoad:
    peer_load: PeerLoad
    ready: object
    done: Callable[[Optional[BaseException]], None]
    deadline: float


class L1PeerService:
    """One rank's side of the shared L1: its pins (donor), its routes (target), its mappings and its channel."""

    def __init__(
        self,
        *,
        channel,
        fabric,
        holders: HolderFactory,
        settings: PeerSettings,
        layout,
        copier,
        clock: Callable[[], float] = time.monotonic,
        device: Optional[int] = None,
        stream_factory: Optional[Callable[[], object]] = None,
    ):
        self._channel = channel
        self.rank = int(channel.rank)
        self.world = int(channel.size)
        self._fabric = fabric
        self._holders = holders
        self.settings = settings
        self._copier = copier
        self._clock = clock
        self.tokens_per_block = int(layout.tokens_per_block)
        self._bytes_per_page = {int(g.layer_group_id): int(g.bytes_per_page) for g in layout.groups}
        self.pins = DonorPins(settings.max_pin_bytes)
        #: The loader's condition: notified when a route resolves, a load is submitted, or shutdown begins.
        self._load_cond = threading.Condition()
        self._pending: List[_PendingLoad] = []
        self._loader: Optional[threading.Thread] = None
        self._loader_stop = False
        #: The CUDA device the loader thread binds (None: leave it), and how it makes its stream.
        self._device = device
        self._stream_factory = stream_factory
        self.requests = PeerRequests(listener=self._wake_loader)
        self.stats = PeerStats(clock())
        #: (destination, message) queued by any thread, sent by the executor thread at the next poll.
        self._outbox: deque = deque()
        #: Holders released by their targets, closed at the next poll that may touch the KV cache manager.
        self._to_close: List[object] = []
        self._unmapped_from: set = set()
        self._closing = False
        self._closed = False
        self.enabled = True
        self._first_load_logged = False
        self._local = threading.local()

    # ---- start-up (collective) ----

    @classmethod
    def create(
        cls,
        *,
        layout,
        pools,
        holders: HolderFactory,
        settings: PeerSettings,
        channel_factory: Callable[[], object],
        driver_factory: Callable[[], object],
        copier_factory: Callable[[bool], object],
        device: Optional[int] = None,
        prep_error: Optional[BaseException] = None,
        expected_rank: Optional[int] = None,
        expected_size: Optional[int] = None,
        stream_factory: Optional[Callable[[], object]] = None,
    ) -> Optional["L1PeerService"]:
        """Export this rank's pools, map every peer's, and agree that every rank succeeded.

        Collective over the worker's ranks (a communicator duplicate and two allgathers), so every rank must call it,
        and every rank leaves with the same answer: a service, or None (each failure logged where it happened). Every
        local failure -- `prep_error` (the caller's preparation failed), a channel whose rank or size is not the
        attention-DP group's (`expected_rank` / `expected_size`), the export, an import, the copy engine -- becomes
        this rank's vote in the allgathers rather than an exception that would leave the other ranks waiting.
        """
        from .fabric import PeerFabric

        channel = channel_factory()
        fabric = None
        payload = None
        try:
            if prep_error is not None:
                raise prep_error
            if (expected_rank is not None and channel.rank != expected_rank) or (
                expected_size is not None and channel.size != expected_size
            ):
                raise RuntimeError(
                    f"the private communicator is rank {channel.rank} of {channel.size}, the attention-DP group "
                    f"rank {expected_rank} of {expected_size}"
                )
            driver = driver_factory()
            if device is None:
                device = driver.ctx_device()
            fabric = PeerFabric(driver, device, layout, pools, read_only=settings.read_only)
            started = time.perf_counter()
            payload = fabric.export()
            payload["export_s"] = time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001 - every rank must still reach the allgather below
            logger.error(
                f"kv-l1-peer rank {channel.rank}: preparing or exporting the KV pools failed: "
                f"{type(exc).__name__}: {exc}"
            )
            payload = None
        gathered = channel.allgather(payload)
        bad = [rank for rank, item in enumerate(gathered) if item is None]
        ok = not bad
        copier = None
        if ok:
            rank = -1
            try:
                for rank, item in enumerate(gathered):
                    if rank != channel.rank:
                        fabric.import_peer(rank, item)
                rank = -1
                copier = copier_factory(settings.batched_copies)
            except Exception as exc:  # noqa: BLE001 - as above
                what = (
                    f"mapping rank {rank}'s KV pools" if rank >= 0 else "starting the copy engine"
                )
                logger.error(
                    f"kv-l1-peer rank {channel.rank}: {what} failed: {type(exc).__name__}: {exc}"
                )
                ok = False
        oks = channel.allgather(ok)
        if not all(oks):
            if fabric is not None:
                for error in fabric.unmap_all():
                    logger.warning(f"kv-l1-peer rank {channel.rank}: {error}")
            channel.close()
            if channel.rank == 0:
                failed = (
                    f"exporting failed on rank(s) {bad}"
                    if bad
                    else f"mapping the peers' pools failed on rank(s) {[r for r, o in enumerate(oks) if not o]}"
                )
                logger.warning(f"kv-l1-peer: off on every rank ({failed}; see each rank's error)")
            return None
        service = cls(
            channel=channel,
            fabric=fabric,
            holders=holders,
            settings=settings,
            layout=layout,
            copier=copier,
            device=fabric.device,
            stream_factory=stream_factory,
        )
        _set_service(service)
        logger.info(
            f"kv-l1-peer rank {channel.rank}/{channel.size} on (device {fabric.device}): exported "
            f"{fabric.export_stats.get('chunks')} chunks of {fabric.export_stats.get('pools')} pools in "
            f"{payload.get('export_s', 0.0):.2f}s; mapped {fabric.describe()}; {settings.describe()}"
        )
        return service

    # ---- routing (executor thread) ----

    def _claim_limit(self, item) -> Optional[int]:
        tail = self._holders.spec_tail
        if not tail:
            return None
        if tail < 0:
            return 0
        prompt = _prompt_length(item.request)
        return max(0, (prompt - tail) // self.tokens_per_block * self.tokens_per_block)

    def reach(self, item, best: int, own: int) -> int:
        """The match the router scores a rank with: the peer's end if a route would be made for it, else `own`.

        `KVCacheAwareADPRouter.peer_l1_reach`: the same rule as the routes (`protocol.peer_end`), so a request no
        route serves -- a LoRA or multimodal request, a gain under the minimum, a claim cap -- keeps its cache
        affinity instead of being scored as if any rank could load its prefix.
        """
        end = peer_end(
            item,
            int(best),
            int(own),
            self.tokens_per_block,
            self.settings.min_tokens,
            _routable,
            self._claim_limit,
        )
        return max(int(own), end)

    def on_routed(
        self, placement: Dict[int, Sequence[object]], match_len: Callable[[int, int], int]
    ) -> None:
        """A routing round is decided (identically on every rank): pin what this rank donates, expect what it gets.

        Called on every rank right after `route_requests`, before anything allocates. Pins first and polls after, so
        a release for a pin of this round can never be read before the pin exists. Never raises: a failure here costs
        peer hits (targets time out and fall back), never the step.
        """
        if self._closing:
            return
        started = time.perf_counter()
        placed = 0
        try:
            placed = sum(len(queued) for queued in placement.values())
            self._on_routed(placement, match_len)
        except Exception as exc:  # noqa: BLE001
            self._warn("routing round", exc)
        if placed:
            self.stats.add_phase("on_routed", time.perf_counter() - started, placed)

    def _warn(self, what: str, exc: BaseException) -> None:
        self.stats.add("errors")
        count = self.stats.totals.get("errors", 0)
        if count <= 10 or count % 1000 == 0:
            logger.warning(
                f"kv-l1-peer rank {self.rank}: {what} failed ({count} so far): {type(exc).__name__}: {exc}"
            )

    def _on_routed(
        self, placement: Dict[int, Sequence[object]], match_len: Callable[[int, int], int]
    ) -> None:
        now = self._clock()
        routes = compute_routes(
            placement,
            match_len,
            self.world,
            self.tokens_per_block,
            self.settings.min_tokens,
            routable=_routable,
            claim_limit=self._claim_limit,
        )
        if routes:
            items = {int(item.id): item for queued in placement.values() for item in queued}
            pinned = []
            for route in routes:
                if route.donor == self.rank:
                    self.stats.add("routes_out")
                    pin = self._pin(route, items[route.request_id], now)
                    if pin is not None:
                        pinned.append(pin.pin_id)
                elif route.target == self.rank:
                    self.stats.add("routes_in")
                    self.requests.expect(route, now)
            if pinned:
                self.pins.wait_for(self._holders.record_event(), pinned)
        self.poll(now=now)

    def _pin(self, route: Route, item, now: float) -> Optional[Pin]:
        """Pin the donor's match for `route`, or send its target a decline."""
        if route.request_id in self.pins.pins:
            return None  # routed twice: the first pin and its grant stand (a decline would strand that pin)
        if self.pins.released_early(route.request_id, now):
            return None
        request = item.request
        tokens = list(request.input_token_ids)
        tokens = tokens[: route.end] if self._holders.spec_tail else tokens[:-1]
        lora = getattr(request, "lora_config", None)
        started = time.perf_counter()
        holder = None
        try:
            holder = self._holders.create(
                tokens, getattr(lora, "task_id", None), getattr(request, "cache_salt", None)
            )
            tpb = self.tokens_per_block
            end = min(route.end, int(holder.num_committed_tokens) // tpb * tpb)
            if end - route.target_match < tpb:
                self._close(holder)
                return self._decline(route, "short_pin")
            pages = self._holders.pages(holder, end // tpb)
            nbytes = sum(
                (len(row) - row.count(BAD_PAGE_INDEX)) * self._bytes_per_page.get(g, 0)
                for g, row in enumerate(pages)
            )
            if not self.pins.fits(nbytes):
                self._close(holder)
                return self._decline(route, "pin_cap")
            pin = Pin(
                route.request_id,
                route.target,
                end,
                nbytes,
                holder,
                now,
                (GRANT, route.request_id, end, encode_pages(pages)),
            )
            self.pins.add(pin)
            return pin
        except Exception as exc:  # noqa: BLE001 - a donor never fails the executor over a pin
            logger.warning(
                f"kv-l1-peer rank {self.rank}: pinning request {route.request_id} for rank {route.target} failed: "
                f"{type(exc).__name__}: {exc}"
            )
            if holder is not None:
                self._close(holder)
            return self._decline(route, "pin_error")
        finally:
            self.stats.add_pin_time(time.perf_counter() - started)

    def _decline(self, route: Route, reason: str) -> None:
        self.stats.add(f"decline_{reason}")
        self._channel.send(route.target, (DECLINE, route.request_id, reason))
        return None

    def _close(self, holder) -> None:
        try:
            holder.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"kv-l1-peer rank {self.rank}: closing a pin failed: {type(exc).__name__}: {exc}"
            )

    # ---- messages (executor thread) ----

    def poll(self, now: Optional[float] = None, close: bool = True) -> None:
        """Send, receive and act on whatever is ready; never waits.

        `close=False` (from inside a KV cache manager call, the connector reservation) defers closing released pins
        to the next poll.
        """
        if self._closed:
            return
        started = time.perf_counter()
        try:
            self._poll(self._clock() if now is None else now, close)
        finally:
            self.stats.add_phase("poll", time.perf_counter() - started)

    def _poll(self, now: float, close: bool) -> None:
        channel = self._channel
        while self._outbox:
            dest, message = self._outbox[0]
            channel.send(
                dest, message
            )  # raises with the message still queued: a lost RELEASE leaks a pin
            self._outbox.popleft()
        for source, message in channel.receive():
            try:
                self._handle(source, message, now)
            except Exception as exc:  # noqa: BLE001 - one bad message must not drop the others (a lost RELEASE leaks)
                self._warn(f"handling {str(message)[:40]} from rank {source}", exc)
        for pin in self.pins.ready_grants():
            channel.send(pin.target, pin.grant)
            pin.grant = None
            self.stats.add("grants_out")
        if close and self._to_close:
            holders, self._to_close = self._to_close, []
            for holder in holders:
                self._close(holder)
        for request_id, donor in self.requests.expire(now, self.settings.route_ttl_s):
            channel.send(donor, (RELEASE, request_id))
            self.stats.add("released_unused")
        if self.stats.due(now, self.settings.report_s):
            logger.info(
                f"kv-l1-peer rank {self.rank} "
                + self.stats.report(
                    now,
                    len(self.pins.pins),
                    self.pins.pinned_bytes,
                    self.pins.peak_bytes,
                    len(self.requests),
                )
            )

    def _handle(self, source: int, message: tuple, now: float) -> None:
        kind = message[0]
        if kind == GRANT:
            _, pin_id, end, blobs = message
            self.stats.add("grants_in")
            if not self.requests.on_grant(pin_id, end, decode_pages(blobs)):
                # Nobody here wants it any more (given up, expired, request gone): hand the pin straight back.
                self._channel.send(source, (RELEASE, pin_id))
        elif kind == DECLINE:
            _, pin_id, reason = message
            self.stats.add("declines_in")
            self.requests.on_decline(pin_id, reason)
        elif kind == RELEASE:
            _, pin_id = message
            self.stats.add("releases_in")
            pin = self.pins.release(pin_id, now)
            if pin is not None:
                self._to_close.append(pin.holder)
        elif kind == UNMAPPED:
            self._unmapped_from.add(int(source))
        else:
            logger.warning(
                f"kv-l1-peer rank {self.rank}: unknown message {kind!r} from rank {source}"
            )

    # ---- the target's connector (executor thread) ----

    def offer(self, request_id: int, local_end: int) -> Optional[Tuple[Route, int]]:
        """(route, end) a reservation of `request_id` may load from its donor beyond `local_end`, or None.

        Reads the messages that already arrived first, so a decline known by now costs nothing: the store's offer
        stands. A route the local match already covers is released.
        """
        if self._closing or local_end % self.tokens_per_block:
            return None
        try:
            self.poll(close=False)
        except Exception as exc:  # noqa: BLE001 - the reservation goes on with what is known
            self._warn("poll", exc)
        route, end, why = self.requests.offer(request_id, local_end, self._clock())
        if why == "declined":
            self.stats.add("declined_early")
        elif why == "covered":
            self.release_route(request_id, "released_unused")
        return (route, end) if end else None

    def peek(self, request_id: int) -> int:
        """The end a live route of `request_id` reaches (0: none); no side effect (admission estimates)."""
        return self.requests.peek(request_id)

    def claim(self, request_id: int) -> bool:
        claimed = self.requests.claim(request_id, self._clock())
        if claimed:
            self.stats.add("reserved")
        return claimed

    def unclaim(self, request_id: int) -> None:
        self.requests.unclaim(request_id, self._clock())

    def release_route(self, request_id: int, reason: Optional[str] = None) -> None:
        """Give a route up (any thread): its RELEASE goes out with the next poll. Idempotent."""
        donor = self.requests.release(request_id)
        if donor is not None:
            self._outbox.append((donor, (RELEASE, int(request_id))))
        if reason is not None:
            self.stats.add(reason)

    def forget(self, request_id: int) -> None:
        """The request finished or was reset for good: release a route it never used and drop it."""
        donor = self.requests.forget(request_id)
        if donor is not None:
            self._outbox.append((donor, (RELEASE, int(request_id))))
            self.stats.add("released_unused")

    # ---- the target's loader (its own thread) ----

    def _wake_loader(self) -> None:
        with self._load_cond:
            self._load_cond.notify_all()

    def submit(
        self, peer_load: PeerLoad, ready, done: Callable[[Optional[BaseException]], None]
    ) -> None:
        """Queue a confirmed peer load (any thread); `done(None)` or `done(error)` is called on the loader thread.

        The service's own loader thread takes whichever pending load can go first -- its grant or decline arrived,
        its deadline passed, or shutdown began -- so a load waiting for a busy donor holds up neither other peer
        loads nor the connector's store loads (which have threads of their own).
        """
        with self._load_cond:
            if self._loader_stop:
                stopped = True
            else:
                stopped = False
                self._pending.append(
                    _PendingLoad(
                        peer_load, ready, done, self._clock() + self.settings.grant_timeout_s
                    )
                )
                if self._loader is None:
                    self._loader = threading.Thread(
                        target=self._loader_main, name=f"kv-l1-peer-load-{self.rank}", daemon=True
                    )
                    self._loader.start()
                self._load_cond.notify_all()
        if stopped:
            done(PeerLoadError("shutdown", "the shared L1 has stopped"))

    def _next_load(self) -> Optional[_PendingLoad]:
        """The next pending load that can go (under `_load_cond`), waiting for one; None once stopped and empty."""
        while True:
            now = self._clock()
            for pending in self._pending:
                if (
                    pending.peer_load.doomed
                    or self._closing
                    or now >= pending.deadline
                    or self.requests.resolved(pending.peer_load.request_id)
                ):
                    self._pending.remove(pending)
                    return pending
            if self._loader_stop and not self._pending:
                return None
            wait_s = min((p.deadline for p in self._pending), default=now + 1.0) - now
            self._load_cond.wait(timeout=min(1.0, max(0.001, wait_s)))

    def _loader_main(self) -> None:
        stream = None
        try:
            if self._device is not None:
                import torch

                torch.cuda.set_device(self._device)  # a new thread starts on device 0
            stream = (
                self._stream_factory() if self._stream_factory is not None else self._stream(None)
            )
        except Exception as exc:  # noqa: BLE001 - every load then fails (and restarts), nothing waits for good
            self._warn("starting the peer loader", exc)
            startup_error = exc
        else:
            startup_error = None
        while True:
            with self._load_cond:
                pending = self._next_load()
            if pending is None:
                return
            error: Optional[BaseException] = None
            if startup_error is not None:
                error = PeerLoadError("loader", str(startup_error))
                self.release_route(pending.peer_load.request_id)
            else:
                try:
                    # Resolved or late: the wait returns (or raises) at once.
                    self.load(pending.peer_load, pending.ready, stream, timeout_s=0.0)
                except BaseException as exc:  # noqa: BLE001 - reported to the connector, never raised here
                    error = exc
            try:
                pending.done(error)
            except Exception as exc:  # noqa: BLE001
                self._warn("reporting a peer load", exc)

    def _stream(self, stream):
        if stream is not None:
            return stream
        cached = getattr(self._local, "stream", None)
        if cached is None:
            import torch

            cached = self._local.stream = torch.cuda.Stream()
        return cached

    def load(self, peer_load: PeerLoad, ready, stream, timeout_s: Optional[float] = None) -> int:
        """Copy one confirmed peer load into this rank's pages; returns the bytes copied.

        Waits for the grant (bounded), orders the copies after `ready` (the pages' previous owner), synchronizes, and
        always releases the route, after any copy that was issued has finished. Raises PeerLoadError (or a CUDA
        error) when the load cannot complete; the caller restarts the request.
        """
        started = self._clock()
        stream = self._stream(stream)
        handle = int(getattr(stream, "cuda_stream", stream))
        issued = False
        try:
            self.requests.start_load(peer_load.request_id)
            if peer_load.doomed:
                raise PeerLoadError("doomed", peer_load.doomed)
            end, donor_pages = self.requests.wait(
                peer_load.request_id,
                self.settings.grant_timeout_s if timeout_s is None else timeout_s,
            )
            if end < peer_load.end:
                raise PeerLoadError(
                    "short_grant", f"granted up to {end}, the load needs {peer_load.end}"
                )
            dsts, srcs, sizes = self._fabric.plan(peer_load.donor, peer_load.pages, donor_pages)
            if ready is not None:
                stream.wait_event(ready)
            copy_started = self._clock()
            issued = True
            path = self._copier.copy(dsts, srcs, sizes, handle)
            self._copier.synchronize(handle)
            issued = False
            nbytes = int(sum(sizes))
            done = self._clock()
            self.stats.add_load(
                peer_load.end - peer_load.start,
                nbytes,
                1e3 * (done - started),
                1e3 * (done - copy_started),
            )
            if not self._first_load_logged:
                self._first_load_logged = True
                logger.info(
                    f"kv-l1-peer rank {self.rank}: first peer load: request {peer_load.request_id}, tokens "
                    f"[{peer_load.start}, {peer_load.end}) from rank {peer_load.donor}, {peer_load.num_pages} pages, "
                    f"{len(sizes)} copies ({path}), {nbytes / (1 << 20):.1f} MiB in "
                    f"{1e3 * (done - copy_started):.2f} ms"
                )
            return nbytes
        except PeerLoadError as exc:
            self.stats.add(f"fail_{exc.reason}")
            raise
        except Exception:
            self.stats.add("fail_copy_error")
            raise
        finally:
            if issued:
                # A copy may still be reading the donor's pages: the pin outlives it.
                try:
                    self._copier.synchronize(handle)
                except Exception:  # noqa: BLE001 - a broken context does not copy any more either
                    pass
            self.release_route(peer_load.request_id)

    # ---- shutdown ----

    def begin_shutdown(self) -> None:
        """Stop routing and wake every loader waiting for a grant (it fails at once)."""
        self._closing = True
        self.requests.wake_all("shutdown")
        self._wake_loader()

    def shutdown(self, loaders_stopped: bool = True) -> None:
        """Close every pin, unmap every peer, and wait (bounded) until every peer has unmapped this rank's pools.

        Runs after the executor thread joined (it stops this service's own loader first); before the KV cache
        manager frees its pools, which this rank's peers must no longer map by then. Idempotent; never raises.
        """
        if self._closed:
            return
        self.begin_shutdown()
        channel = self._channel
        try:
            # The loader fails what is pending at once (closing) and stops; nothing may copy past the unmap.
            with self._load_cond:
                self._loader_stop = True
                self._load_cond.notify_all()
            loader = self._loader
            if loader is not None:
                loader.join(timeout=30.0)
                if loader.is_alive():
                    loaders_stopped = False
            for pin in self.pins.take_all():
                self._close(pin.holder)
            holders, self._to_close = self._to_close, []
            for holder in holders:
                self._close(holder)
            unmapped = False
            if loaders_stopped:
                for error in self._fabric.unmap_all():
                    logger.warning(f"kv-l1-peer rank {self.rank}: {error}")
                unmapped = True
            else:
                logger.error(
                    f"kv-l1-peer rank {self.rank}: a loader thread is still running, so the peers' pools stay mapped "
                    "rather than unmapped under a copy"
                )
            peers = [rank for rank in range(self.world) if rank != self.rank]
            if unmapped:
                for rank in peers:
                    channel.send(rank, (UNMAPPED,))
            deadline = time.monotonic() + self.settings.shutdown_wait_s
            while True:
                for source, message in channel.receive():
                    if message and message[0] == UNMAPPED:
                        self._unmapped_from.add(int(source))
                missing = [rank for rank in peers if rank not in self._unmapped_from]
                if not missing or time.monotonic() >= deadline:
                    break
                time.sleep(0.002)
            if missing:
                logger.warning(
                    f"kv-l1-peer rank {self.rank}: rank(s) {missing} did not report unmapping this rank's KV pools "
                    f"within {self.settings.shutdown_wait_s:g}s; shutting down anyway"
                )
            channel.close(timeout_s=min(5.0, self.settings.shutdown_wait_s))
        except Exception as exc:  # noqa: BLE001 - shutdown never raises
            logger.warning(f"kv-l1-peer rank {self.rank}: shutdown: {type(exc).__name__}: {exc}")
        finally:
            self._closed = True
            self.enabled = False
            if _SERVICE is self:
                _set_service(None)
            logger.info(f"kv-l1-peer rank {self.rank}: stopped ({self.stats.totals})")


def maybe_create_l1_peer_service(
    *,
    kv_cache_manager,
    layout,
    connector_manager,
    adp_router,
    enable_attention_dp: bool,
    world_size: int,
    mpi_disabled: bool,
    rank: Optional[int] = None,
    service_cls: type = L1PeerService,
) -> Optional[L1PeerService]:
    """The executor's entry point, right after the connector registered `layout`. None unless TRTLLM_KV_L1_PEER=1.

    Every precondition is configuration, so every rank decides the same way before the collectives in `create`.
    On success the router scores with the worker-wide match and the connector worker gets the service.
    `service_cls`: the class `create` builds (`global_service.L1GlobalService` under TRTLLM_KV_L1_GLOBAL=1).
    """
    if not l1_peer_enabled():
        return None
    worker = getattr(connector_manager, "worker", None)
    reasons = []
    if not enable_attention_dp:
        reasons.append("attention DP is off")
    if world_size < 2:
        reasons.append("the worker has one rank")
    if mpi_disabled:
        reasons.append("MPI is disabled (TLLM_DISABLE_MPI)")
    if not getattr(adp_router, "needs_prefix_matches", False) or not hasattr(
        adp_router, "peer_l1_scoring"
    ):
        reasons.append(
            f"the attention-DP router is {type(adp_router).__name__}; set "
            "attention_dp_config.enable_kv_cache_aware_routing: true (with KV cache block reuse) so every rank's "
            "prefix match is gathered"
        )
    if getattr(connector_manager, "capacity_only", True) or not getattr(
        connector_manager, "prefix_reservations_enabled", False
    ):
        reasons.append("the KV connector moves no KV or has prefix reservations off")
    attach = getattr(worker, "attach_l1_peer", None)
    if attach is None:
        reasons.append(f"the KV connector worker {type(worker).__name__} cannot load from a peer")
    else:
        why = worker.l1_peer_unsupported_reason()
        if why:
            reasons.append(why)
    if reasons:
        logger.warning("TRTLLM_KV_L1_PEER=1 ignored: " + "; ".join(reasons))
        return None
    from .channel import MpiChannel
    from .fabric import CopyEngine, CuDriver, pools_from_kvcm

    settings = (
        PeerSettings.from_env()
    )  # the environment is every rank's: a malformed one fails them all alike
    pools = holders = prep_error = None
    try:
        pools = pools_from_kvcm(kv_cache_manager.impl)
        holders = HolderFactory.from_manager(kv_cache_manager)
    except Exception as exc:  # noqa: BLE001 - this rank's vote, inside the collective
        prep_error = exc
    service = service_cls.create(
        layout=layout,
        pools=pools,
        holders=holders,
        settings=settings,
        channel_factory=MpiChannel.duplicate_world,
        driver_factory=CuDriver,
        copier_factory=CopyEngine,
        prep_error=prep_error,
        expected_rank=rank,
        expected_size=world_size,
    )
    if service is None:
        return None
    adp_router.peer_l1_reach = service.reach
    # The router times its prefix probes and their allgather into this rank's 30 s line.
    adp_router.peer_l1_timer = service.stats.add_phase
    adp_router.peer_l1_scoring = True
    attach(service)
    return service
