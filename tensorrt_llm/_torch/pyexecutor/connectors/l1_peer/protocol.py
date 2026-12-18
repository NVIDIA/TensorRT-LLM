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
"""Routes, pins, grants and releases of the intra-worker shared L1. Pure Python: no CUDA, no MPI, no torch.

One request, one route, one pin id (the request id):

* every rank computes the same routes from the router's placement and its per-rank prefix matches (`compute_routes`);
* the donor pins the matched pages (`DonorPins`) and sends GRANT(pin, end, pages) once the writes that produced them
  have completed on its stream, or DECLINE(pin, reason) at once;
* the target keeps the route (`PeerRequests`), offers it to its connector reservation, and once the copy has
  synchronized (or the route is given up for any reason) sends RELEASE(pin); the donor closes the pin only then.

A donor never releases a pin on its own (no TTL): only the target knows when nothing reads the pages any more. The
target's own timeouts are safe because a route it gives up is never read again.
"""

import threading
import time
from array import array
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "BAD_PAGE_INDEX",
    "DECLINE",
    "GRANT",
    "RELEASE",
    "UNMAPPED",
    "DonorPins",
    "Pin",
    "PeerLoad",
    "PeerLoadError",
    "PeerRequests",
    "PeerStats",
    "Route",
    "compute_routes",
    "decode_pages",
    "encode_pages",
    "mask_pages",
]

#: `tensorrt_llm.runtime.kv_cache_manager_v2.BAD_PAGE_INDEX`, repeated so this module imports nothing native (a test
#: pins the two together).
BAD_PAGE_INDEX = -1

#: Message kinds (first element of every message tuple).
GRANT = "G"  # (GRANT, pin_id, end_tokens, pages per layer group as int32 bytes)
DECLINE = "D"  # (DECLINE, pin_id, reason)
RELEASE = "R"  # (RELEASE, pin_id)
UNMAPPED = "U"  # (UNMAPPED,) -- shutdown: the sender no longer maps any pool of the receiver


class PeerLoadError(RuntimeError):
    """A peer load that cannot complete; `reason` is the short tag the statistics count."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def encode_pages(pages_by_group: Sequence[Sequence[int]]) -> Tuple[bytes, ...]:
    """Page indices per layer group as int32 bytes: a grant of 100k tokens is ~25 KB rather than a pickled list."""
    return tuple(array("i", pages).tobytes() for pages in pages_by_group)


def decode_pages(blobs: Sequence[bytes]) -> List[array]:
    out = []
    for blob in blobs:
        pages = array("i")
        pages.frombytes(blob)
        out.append(pages)
    return out


def mask_pages(
    pages_by_group: Sequence[Sequence[int]], end_block: int, stale: Sequence[Tuple[int, int]]
) -> List[List[int]]:
    """The donor's page indices for blocks [0, end_block), with every block a group no longer reads masked.

    `stale[g]` is the half-open block range group g's window has passed at `end_block` (empty for full attention).
    A pin holds only the window at its end, so a page outside it is never offered, whatever the cache still reports.
    """
    out = []
    bad = array("i", [BAD_PAGE_INDEX])
    for group, pages in enumerate(pages_by_group):
        lo, hi = stale[group] if group < len(stale) else (0, 0)
        # Whole-row operations in C (the donor's executor thread pins long prompts: thousands of blocks per group).
        row = array("i", list(pages)[:end_block])
        if len(row) < end_block:
            row.extend(bad * (end_block - len(row)))
        lo, hi = max(0, lo), min(hi, end_block)
        if lo < hi:
            row[lo:hi] = bad * (hi - lo)
        out.append(row.tolist())
    return out


@dataclass(frozen=True)
class Route:
    """Where a request's prefix comes from, decided identically on every rank right after routing."""

    request_id: int
    #: The rank the router placed the request on.
    target: int
    #: The rank whose cache holds the longest match (lowest such rank on a tie).
    donor: int
    #: Donor match end in tokens, whole blocks, at most the claim limit.
    end: int
    #: The target's own match at routing, whole blocks.
    target_match: int


def peer_end(
    item,
    best: int,
    own: int,
    tokens_per_block: int,
    min_tokens: int,
    routable: Callable[[object], bool] = lambda item: True,
    claim_limit: Callable[[object], Optional[int]] = lambda item: None,
) -> int:
    """The end a peer load would give a rank whose own match is `own`, given the worker's longest `best`; 0 if none.

    The one rule both the router's scoring (`L1PeerService.reach`) and `compute_routes` apply, so a rank is scored
    with a peer's prefix exactly when a route would be made for it: whole blocks, at most the claim limit, a gain of
    at least max(min_tokens, one block) over the rank's own whole blocks, and a routable request.
    """
    tpb = max(1, int(tokens_per_block))
    if own >= best or best - own <= max(int(min_tokens), tpb) - tpb:
        return 0  # cheap and necessary (whole blocks gain at most best - own + tpb - 1): most stop here
    if not routable(item):
        return 0
    end = best // tpb * tpb
    limit = claim_limit(item)
    if limit is not None:
        end = min(end, max(0, int(limit)) // tpb * tpb)
    if end - own // tpb * tpb < max(int(min_tokens), tpb):
        return 0
    return end


def compute_routes(
    placement: Mapping[int, Sequence[object]],
    match_len: Callable[[int, int], int],
    num_ranks: int,
    tokens_per_block: int,
    min_tokens: int,
    routable: Callable[[object], bool] = lambda item: True,
    claim_limit: Callable[[object], Optional[int]] = lambda item: None,
) -> List[Route]:
    """Routes for the placed requests whose prefix a peer holds further than the target does.

    `placement` maps rank -> request queue items (anything with `.id`); `match_len(rank, request_id)` is that rank's
    probe. A target that matches as far as every other rank needs no route (no copy beats a copy). Pure function of
    its arguments, so every rank derives the same routes.
    """
    tpb = max(1, int(tokens_per_block))
    routes = []
    for target in sorted(placement):
        for item in placement[target]:
            request_id = int(item.id)
            matches = [int(match_len(rank, request_id) or 0) for rank in range(num_ranks)]
            best = max(matches) if matches else 0
            own = matches[target] if 0 <= target < len(matches) else 0
            end = peer_end(item, best, own, tpb, min_tokens, routable, claim_limit)
            if not end:
                continue
            donor = min(rank for rank in range(num_ranks) if matches[rank] == best)
            routes.append(Route(request_id, int(target), donor, end, own // tpb * tpb))
    return routes


# ---- donor side ----


@dataclass
class Pin:
    """Pages a donor holds for one target until that target releases them."""

    pin_id: int
    target: int
    #: Tokens the grant offers (whole blocks).
    end: int
    nbytes: int
    #: The transient suspended KV cache holding the pages; closed on release.
    holder: object
    created: float
    #: The grant, until it is sent (after the pin's event completed).
    grant: Optional[tuple] = None


class DonorPins:
    """The pins a donor holds, the cap on their bytes, and releases that arrived before their pin.

    Executor thread only (pins are created and closed on the thread that owns the KV cache manager).
    """

    #: Seconds a release for a pin not (yet) held is remembered.
    TOMBSTONE_S = 120.0

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self.pins: Dict[int, Pin] = {}
        self.pinned_bytes = 0
        self.peak_bytes = 0
        #: (event, pin ids) per pin round whose grants wait for the round's event.
        self._waiting: List[Tuple[object, List[int]]] = []
        #: Releases that named no held pin, by pin id -> arrival: a pin created afterwards would never be released.
        self._tombstones: Dict[int, float] = {}

    def fits(self, nbytes: int) -> bool:
        return self.pinned_bytes + int(nbytes) <= self.max_bytes

    def released_early(self, pin_id: int, now: float) -> bool:
        """Whether the target already gave this pin up (its release overtook the pin); forgets the tombstone."""
        for stale in [p for p, t in self._tombstones.items() if now - t > self.TOMBSTONE_S]:
            del self._tombstones[stale]
        return self._tombstones.pop(int(pin_id), None) is not None

    def add(self, pin: Pin) -> None:
        if pin.pin_id in self.pins:
            raise ValueError(f"pin {pin.pin_id} already held")
        self.pins[pin.pin_id] = pin
        self.pinned_bytes += pin.nbytes
        self.peak_bytes = max(self.peak_bytes, self.pinned_bytes)

    def wait_for(self, event: object, pin_ids: List[int]) -> None:
        """Send the grants of `pin_ids` once `event` (recorded after the pins, on the pages' stream) completed."""
        if pin_ids:
            self._waiting.append((event, list(pin_ids)))

    def ready_grants(self) -> List[Pin]:
        """Pins whose event completed and whose grant is still unsent (each returned once, in round order)."""
        ready: List[Pin] = []
        keep = []
        for event, pin_ids in self._waiting:
            if keep or not event.query():
                # Rounds complete in order on one stream; a later event cannot have completed before an earlier one.
                keep.append((event, pin_ids))
                continue
            for pin_id in pin_ids:
                pin = self.pins.get(pin_id)
                if pin is not None and pin.grant is not None:
                    ready.append(pin)
        self._waiting = keep
        return ready

    def release(self, pin_id: int, now: Optional[float] = None) -> Optional[Pin]:
        """Drop a pin (its target released it); the caller closes the holder.

        None for a pin not held: a duplicate, a declined pin, or one not created yet -- remembered (with `now`) so
        `released_early` refuses to create it later.
        """
        pin = self.pins.pop(int(pin_id), None)
        if pin is not None:
            self.pinned_bytes -= pin.nbytes
            pin.grant = None
        elif now is not None:
            self._tombstones[int(pin_id)] = now
        return pin

    def take_all(self) -> List[Pin]:
        """Every pin, for shutdown."""
        pins = list(self.pins.values())
        self.pins.clear()
        self._waiting.clear()
        self._tombstones.clear()
        self.pinned_bytes = 0
        return pins


# ---- target side ----


@dataclass
class _Expected:
    route: Route
    #: When the route was made; its TTL counts from here.
    routed_at: float
    event: threading.Event = field(default_factory=threading.Event)
    #: (end tokens, pages per group) once granted.
    grant: Optional[Tuple[int, List[array]]] = None
    declined: Optional[str] = None
    reserved: bool = False
    loading: bool = False
    released: bool = False
    #: Why the waiter was woken without a grant (shutdown).
    woken: Optional[str] = None


@dataclass
class PeerLoad:
    """One confirmed peer load: what the target's loader copies, in the target's own page indices."""

    request_id: int
    donor: int
    #: Tokens [start, end) the load fills (whole blocks).
    start: int
    end: int
    #: Per layer group, (block ordinal, page index on this rank) of every block the load writes.
    pages: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    #: Why this load cannot be served at all (it fails at once and its request restarts); "" when it can.
    doomed: str = ""

    @property
    def num_pages(self) -> int:
        return sum(len(entries) for entries in self.pages.values())


class PeerRequests:
    """The routes a target expects, their grants or declines, and which of them its connector took.

    Written by the executor thread (routing, messages, reservations) and read by loader threads (`wait`, `release`),
    so every method takes the lock; a waiter blocks on its route's event outside it. `listener` is called (outside
    the lock) whenever a route resolves -- granted, declined, released or woken -- so a loader waiting on several
    routes learns which one can go.

    A route's TTL runs from routing: offering, claiming or unclaiming it does not extend it, so a request the
    capacity scheduler keeps deferring cannot keep its donor's pages pinned for good.
    """

    def __init__(self, listener: Optional[Callable[[], None]] = None):
        self._lock = threading.Lock()
        self._routes: Dict[int, _Expected] = {}
        self._closing: Optional[str] = None
        self._listener = listener

    def _notify(self) -> None:
        if self._listener is not None:
            self._listener()

    def __len__(self) -> int:
        with self._lock:
            return len(self._routes)

    def expect(self, route: Route, now: float) -> None:
        with self._lock:
            old = self._routes.get(route.request_id)
            if old is not None and not old.released:
                return  # routed once already (a request is routed once; a duplicate keeps the first)
            self._routes[route.request_id] = _Expected(route, now)

    def get(self, request_id: int) -> Optional[Route]:
        with self._lock:
            entry = self._routes.get(int(request_id))
            return None if entry is None else entry.route

    def peek(self, request_id: int) -> int:
        """The end a live route of the request reaches (the grant's once known); 0 when none. No side effect."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None or entry.released or entry.declined is not None:
                return 0
            return entry.grant[0] if entry.grant is not None else entry.route.end

    def on_grant(self, pin_id: int, end: int, pages: List[array]) -> bool:
        """Record a grant. False when nobody wants it any more: the caller releases the pin right back."""
        with self._lock:
            entry = self._routes.get(int(pin_id))
            if entry is None or entry.released or entry.declined is not None:
                return False
            entry.grant = (int(end), pages)
            entry.event.set()
        self._notify()
        return True

    def on_decline(self, pin_id: int, reason: str) -> None:
        with self._lock:
            entry = self._routes.get(int(pin_id))
            if entry is None or entry.released:
                return
            entry.declined = str(reason)
            entry.event.set()
        self._notify()

    def resolved(self, request_id: int) -> bool:
        """Whether a wait on the route would return at once (granted, declined, released, woken, or no route)."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            return entry is None or entry.event.is_set()

    def offer(
        self, request_id: int, local_end: int, now: float
    ) -> Tuple[Optional[Route], int, str]:
        """(route, end, why) for a reservation beyond `local_end`: end > 0 when it may take the route.

        The end is the grant's if it already arrived (it may be shorter than the route's), else the route's. Otherwise
        end is 0 and why says why not: "none" (no route), "declined", "released", "loading", "covered" (the local
        match reaches as far; the caller releases it).
        """
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None:
                return None, 0, "none"
            if entry.declined is not None:
                return entry.route, 0, "declined"
            if entry.released:
                return entry.route, 0, "released"
            if entry.loading:
                return entry.route, 0, "loading"
            end = entry.grant[0] if entry.grant is not None else entry.route.end
            if end <= local_end:
                return entry.route, 0, "covered"
            return entry.route, end, ""

    def claim(self, request_id: int, now: float) -> bool:
        """A reservation took the route; it stays alive (no TTL) until loaded, unclaimed or released."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None or entry.released or entry.declined is not None:
                return False
            entry.reserved = True
            return True

    def unclaim(self, request_id: int, now: float) -> None:
        """The reservation was released before a load started: the route waits for another reservation, within
        what is left of its TTL (counted from routing)."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is not None and not entry.loading:
                entry.reserved = False

    def start_load(self, request_id: int) -> Route:
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None or entry.released:
                raise PeerLoadError("no_route", f"request {request_id} has no live route")
            entry.loading = True
            return entry.route

    def wait(self, request_id: int, timeout_s: float) -> Tuple[int, List[array]]:
        """Block (loader thread) until the route is granted; PeerLoadError when it is declined, released or late."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None:
                raise PeerLoadError("no_route", f"request {request_id} has no route")
            event = entry.event
        event.wait(max(0.0, float(timeout_s)))
        with self._lock:
            if entry.grant is not None and not entry.released:
                return entry.grant
            if entry.declined is not None:
                raise PeerLoadError("declined", entry.declined)
            if entry.woken is not None:
                raise PeerLoadError(entry.woken)
            if entry.released:
                raise PeerLoadError("released")
            raise PeerLoadError("timeout", f"no grant from rank {entry.route.donor} in time")

    def release(self, request_id: int) -> Optional[int]:
        """Give the route up (idempotent). Returns the donor to send RELEASE to, or None (nothing pinned for us)."""
        with self._lock:
            entry = self._routes.get(int(request_id))
            if entry is None or entry.released:
                return None
            entry.released = True
            entry.event.set()
            donor = None if entry.declined is not None else entry.route.donor
        self._notify()
        return donor

    def forget(self, request_id: int) -> Optional[int]:
        """The request is gone: release its route if still live and drop the entry. Returns the donor to notify."""
        donor = self.release(request_id)
        with self._lock:
            self._routes.pop(int(request_id), None)
        return donor

    def expire(self, now: float, ttl_s: float) -> List[Tuple[int, int]]:
        """Release live routes no reservation holds that were routed `ttl_s` ago: [(request id, donor)].

        Also drops released or declined entries that old, so a request that never reaches its owner's connector
        leaves nothing behind.
        """
        expired = []
        with self._lock:
            for request_id, entry in list(self._routes.items()):
                if now - entry.routed_at < ttl_s:
                    continue
                if entry.released or entry.declined is not None:
                    if not entry.loading or entry.released:
                        del self._routes[request_id]
                    continue
                if entry.reserved or entry.loading:
                    continue
                entry.released = True
                entry.event.set()
                expired.append((request_id, entry.route.donor))
                del self._routes[request_id]
        if expired:
            self._notify()
        return expired

    def wake_all(self, reason: str) -> None:
        """Fail every waiter now (shutdown); routes stay so their pins are still released."""
        with self._lock:
            self._closing = reason
            for entry in self._routes.values():
                if entry.grant is None:
                    entry.woken = reason
                entry.event.set()
        self._notify()

    def live_donors(self) -> Dict[int, int]:
        """request id -> donor of every route not yet released or declined (for shutdown)."""
        with self._lock:
            return {
                rid: entry.route.donor
                for rid, entry in self._routes.items()
                if not entry.released and entry.declined is None
            }


# ---- statistics ----


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


class PeerStats:
    """Counters for the periodic INFO line; thread-safe (loader threads add loads)."""

    MAX_SAMPLES = 4096

    def __init__(self, now: Optional[float] = None):
        self._lock = threading.Lock()
        self._since = time.monotonic() if now is None else now
        self.counts: Dict[str, int] = {}
        self.totals: Dict[str, int] = {}
        self._latency_ms: List[float] = []
        self._copy_ms: List[float] = []
        self._pin_s = 0.0
        self._pins_timed = 0
        self._pin_max_s = 0.0
        #: Executor-thread host time per phase: name -> [calls, items, total seconds, max seconds].
        self._phases: Dict[str, List[float]] = {}

    def add(self, key: str, value: int = 1) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + int(value)
            self.totals[key] = self.totals.get(key, 0) + int(value)

    def add_load(self, tokens: int, nbytes: int, latency_ms: float, copy_ms: float) -> None:
        with self._lock:
            for key, value in (("loads", 1), ("load_tokens", tokens), ("load_bytes", nbytes)):
                self.counts[key] = self.counts.get(key, 0) + int(value)
                self.totals[key] = self.totals.get(key, 0) + int(value)
            if len(self._latency_ms) < self.MAX_SAMPLES:
                self._latency_ms.append(float(latency_ms))
                self._copy_ms.append(float(copy_ms))

    def add_pin_time(self, seconds: float) -> None:
        with self._lock:
            self._pin_s += seconds
            self._pins_timed += 1
            self._pin_max_s = max(self._pin_max_s, seconds)

    def add_phase(self, name: str, seconds: float, items: int = 1) -> None:
        """Host time of one call of an executor-thread phase (`PHASES`), covering `items` (e.g. requests probed)."""
        with self._lock:
            entry = self._phases.get(name)
            if entry is None:
                entry = self._phases[name] = [0, 0, 0.0, 0.0]
            entry[0] += 1
            entry[1] += int(items)
            entry[2] += seconds
            entry[3] = max(entry[3], seconds)

    def due(self, now: float, interval_s: float) -> bool:
        return interval_s > 0 and now - self._since >= interval_s

    def report(self, now: float, pins: int, pinned_bytes: int, peak_bytes: int, routes: int) -> str:
        """The line since the last report, and a new interval."""
        with self._lock:
            c = dict(self.counts)
            latency, copy = self._latency_ms, self._copy_ms
            pin_ms = 1e3 * self._pin_s / max(1, self._pins_timed)
            pin_max_ms = 1e3 * self._pin_max_s
            phases = self._phases
            elapsed = now - self._since
            self.counts = {}
            self._latency_ms, self._copy_ms = [], []
            self._pin_s, self._pins_timed, self._pin_max_s = 0.0, 0, 0.0
            self._phases = {}
            self._since = now
        g = c.get
        fails = (
            ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("fail_") and v)
            or "none"
        )
        declined_sent = (
            ", ".join(
                f"{k[8:]} {v}" for k, v in sorted(c.items()) if k.startswith("decline_") and v
            )
            or "none"
        )
        gib = 1 << 30
        return (
            f"over {elapsed:.0f}s: as target: routes {g('routes_in', 0)}, reserved {g('reserved', 0)} (store longer "
            f"{g('store_longer', 0)}, declined before reserve {g('declined_early', 0)}, unused/expired "
            f"{g('released_unused', 0)}), peer loads {g('loads', 0)} ({g('load_tokens', 0)} peer-hit tokens, "
            f"{g('load_bytes', 0) / gib:.2f} GiB; latency p50 {_percentile(latency, 0.5):.2f} ms p99 "
            f"{_percentile(latency, 0.99):.2f} ms, copy p50 {_percentile(copy, 0.5):.2f} ms p99 "
            f"{_percentile(copy, 0.99):.2f} ms), failed [{fails}], grants received {g('grants_in', 0)}, declines "
            f"received {g('declines_in', 0)}, timeouts {g('fail_timeout', 0)}; as donor: routes {g('routes_out', 0)}, "
            f"grants {g('grants_out', 0)}, declines [{declined_sent}], releases {g('releases_in', 0)}, pin host "
            f"{pin_ms:.2f} ms each (max {pin_max_ms:.2f}); pins outstanding {pins} ({pinned_bytes / gib:.2f} GiB, peak "
            f"{peak_bytes / gib:.2f} GiB); routes held {routes}; executor host {_phase_summary(phases)}"
        )


#: Executor-thread phases `PeerStats.add_phase` times, in report order: the routing round of a fetch with new
#: requests (prefix probes, their allgather, placement and `on_routed`), its parts, and every message poll.
PHASES = (
    ("round", "routing round"),
    ("probe", "probes"),
    ("allgather", "match allgather"),
    ("on_routed", "on_routed"),
    ("poll", "polls"),
)


def _phase_summary(phases: Mapping[str, Sequence[float]]) -> str:
    """'<phase> <mean> ms mean, max <max> over <calls>' per timed phase (ms per call; probes also per request)."""
    parts = []
    for name, label in PHASES:
        entry = phases.get(name)
        if not entry or not entry[0]:
            continue
        calls, items, total, peak = entry
        part = f"{label} {1e3 * total / calls:.2f} ms mean, max {1e3 * peak:.2f} over {int(calls)}"
        if name == "probe":
            part += f" ({int(items)} requests, {1e3 * total / max(1, items):.2f} ms each)"
        parts.append(part)
    return "; ".join(parts) or "n/a"


def summarize_reasons(reasons: Iterable[str]) -> str:
    counts: Dict[str, int] = {}
    for reason in reasons:
        counts[reason] = counts.get(reason, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"
