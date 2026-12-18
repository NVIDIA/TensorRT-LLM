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
"""Hints, pins, grants and releases of the cross-worker shared L1. Pure Python: no CUDA, no ZMQ, no torch.

One request, one cross-worker route, one pin id (the request id), between a target rank T (where the request was
placed) and a donor rank D of another context worker (named by the frontend's hint):

* T, right after routing: PIN(pin, tokens, scope, local end) to D's side channel (`GlobalRoutes.expect`);
* D, on its pin thread: holds the longest cached match of the tokens in a transient suspended KV cache, and replies
  GRANT(pin, end, pages per layer group, lease, incarnation) at once -- or DECLINE(pin, reason) -- then READY(pin)
  once an event recorded on its KV cache stream behind the hold completed (the writes that produced the pages are
  done). The incarnation (random per process start, also in EXPORTED) tells T whether its mapping of D's pools is
  the process that granted: a donor restarted on the same endpoint is re-mapped, never read through a stale map;
* T's reservation takes the grant's exact end (waiting a bounded time for a grant still in flight); its loader copies
  only after READY, synchronizes, and sends RELEASE(pin); D closes the pin then -- or, if T vanished, when the lease
  ran out. T never starts a copy later than `copy_window_s` after its PIN, which ends before the lease does. A donor
shutting down sends GONE to every target that mapped it, so they unmap its pools (their mappings would otherwise keep
its HBM allocated).

Messages are plain lists (msgpack on the wire); every one is checked on receipt (`parse_*`), nothing is unpickled.
"""

import re
import threading
import time
from array import array
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .protocol import PeerLoadError, decode_pages

__all__ = [
    "DECLINE",
    "DECLINE_REASONS",
    "EXPORT",
    "EXPORTED",
    "GONE",
    "GRANT",
    "PIN",
    "PROTOCOL_VERSION",
    "READY",
    "RELEASE",
    "DonorTable",
    "GlobalPin",
    "GlobalRoute",
    "GlobalRoutes",
    "GlobalStats",
    "Hint",
    "decode_tokens",
    "encode_tokens",
    "hint_of",
    "parse_hint",
    "parse_reply",
    "parse_request",
]

#: 2: GRANT carries the donor's incarnation, GONE exists. Peers of another version refuse each other's exports, so
#: a target never maps (or loads from) a donor it could misread.
PROTOCOL_VERSION = 2

# Target -> donor.
PIN = "P"  # [PIN, pin_id, tokens int32 bytes, lora_task_id | None, cache_salt | None, local_end]
RELEASE = "R"  # [RELEASE, pin_id]
EXPORT = "E"  # [EXPORT, version]
# Donor -> target.
GRANT = "G"  # [GRANT, pin_id, end, [pages int32 bytes per layer group], lease_s, incarnation]
DECLINE = "D"  # [DECLINE, pin_id, reason]
READY = "Y"  # [READY, pin_id]
EXPORTED = "X"  # [EXPORTED, version, payload | None, error]; payload["incarnation"]
GONE = "Z"  # [GONE, incarnation] -- the donor is shutting down: unmap its pools

#: Why a donor declines (anything else a peer sends is counted as "other").
DECLINE_REASONS = frozenset(
    {
        "pin_cap",
        "stale",
        "short",
        "pin_error",
        "shutdown",
        "send_failed",
        "busy",
        "warming",
        "remapped",
    }
)

#: tcp://<host or IPv4 or [IPv6]>:<port>; the only endpoints a hint may name.
_ENDPOINT = re.compile(r"^tcp://(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9_.\-]+):(\d{1,5})$")


def valid_endpoint(endpoint) -> bool:
    if not isinstance(endpoint, str) or len(endpoint) > 255:
        return False
    match = _ENDPOINT.match(endpoint)
    return match is not None and 0 < int(match.group(2)) <= 65535


# ---- hints (frontend -> context executor, via SchedulingParams.kv_l1_hint) ----


@dataclass(frozen=True)
class Hint:
    """The frontend's best guess at the longest cached prefix of a request in another worker."""

    #: Side channel of the donor rank.
    endpoint: str
    #: Estimated prefix tokens the donor holds.
    tokens: int
    #: The donor worker (frontend's server name) and attention-DP rank, for logs only.
    worker: str = ""
    rank: int = -1


def parse_hint(obj) -> Optional[Hint]:
    """A Hint from the request's `kv_l1_hint` dict ({"ep", "t", "w"?, "r"?}), or None when absent or malformed."""
    if not isinstance(obj, dict):
        return None
    endpoint, tokens = obj.get("ep"), obj.get("t")
    if not valid_endpoint(endpoint) or isinstance(tokens, bool) or not isinstance(tokens, int):
        return None
    if tokens <= 0:
        return None
    worker, rank = obj.get("w", ""), obj.get("r", -1)
    return Hint(
        endpoint,
        int(tokens),
        worker if isinstance(worker, str) else "",
        rank if isinstance(rank, int) and not isinstance(rank, bool) else -1,
    )


def hint_of(item) -> Optional[Hint]:
    """The hint of a request queue item (its executor request's scheduling params), or None."""
    request = getattr(item, "request", None)
    params = getattr(request, "py_scheduling_params", None)
    return parse_hint(getattr(params, "kv_l1_hint", None))


def encode_tokens(tokens: Sequence[int]) -> bytes:
    import numpy as np

    return np.asarray(tokens, dtype=np.int32).tobytes()


def decode_tokens(blob: bytes) -> List[int]:
    import numpy as np

    return np.frombuffer(blob, dtype=np.int32).tolist()


# ---- message checks ----


def _int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _opt(value, kind) -> bool:
    return value is None or (isinstance(value, kind) and not isinstance(value, bool))


def parse_request(message) -> Optional[list]:
    """A target's message as a list, or None when it is not one this version understands."""
    if not isinstance(message, (list, tuple)) or not message:
        return None
    kind = message[0]
    if kind == PIN and len(message) == 6:
        _, pin_id, tokens, lora, salt, local_end = message
        if (
            _int(pin_id)
            and isinstance(tokens, bytes)
            and len(tokens) % 4 == 0
            and _opt(lora, int)
            and _opt(salt, str)
            and _int(local_end)
            and local_end >= 0
        ):
            return list(message)
    elif kind == RELEASE and len(message) == 2 and _int(message[1]):
        return list(message)
    elif kind == EXPORT and len(message) == 2 and _int(message[1]):
        return list(message)
    return None


def parse_reply(message) -> Optional[list]:
    """A donor's message as a list (GRANT pages decoded), or None when it is not one this version understands."""
    if not isinstance(message, (list, tuple)) or not message:
        return None
    kind = message[0]
    if kind == GRANT and len(message) == 6:
        _, pin_id, end, blobs, lease, incarnation = message
        if (
            _int(pin_id)
            and _int(end)
            and end > 0
            and isinstance(blobs, (list, tuple))
            and all(isinstance(b, bytes) and len(b) % 4 == 0 for b in blobs)
            and isinstance(lease, (int, float))
            and not isinstance(lease, bool)
            and lease > 0
            and _int(incarnation)
        ):
            return [GRANT, pin_id, end, decode_pages(blobs), float(lease), incarnation]
    elif kind == DECLINE and len(message) == 3 and _int(message[1]) and isinstance(message[2], str):
        reason = message[2] if message[2] in DECLINE_REASONS else "other"
        return [DECLINE, message[1], reason]
    elif kind in (READY, GONE) and len(message) == 2 and _int(message[1]):
        return list(message)
    elif kind == EXPORTED and len(message) == 4 and _int(message[1]):
        _, _version, payload, error = message
        if (payload is None or isinstance(payload, dict)) and isinstance(error, str):
            return list(message)
    return None


# ---- target side ----


@dataclass
class GlobalRoute:
    """A request's prefix as a rank of another worker holds it, from the pin request to the release."""

    request_id: int
    #: The donor rank's side channel.
    endpoint: str
    #: The frontend's estimate of the donor's prefix (tokens).
    hint_tokens: int
    #: What this worker already reaches (whole blocks) when the pin was asked; the donor declines below it.
    local_end: int
    #: When the PIN went out (this process's clock); the copy window and the grant timeout count from here.
    sent_at: float
    #: `protocol.Route.donor` for the connector's ledger and `PeerLoad.donor`: -1 = a rank of another worker.
    donor: int = -1
    end: int = 0
    pages: Optional[List[array]] = None
    granted_at: float = 0.0
    lease_s: float = 0.0
    #: The donor process's incarnation the grant came from (its pages are read through the mapping of that one).
    incarnation: int = 0
    ready: bool = False
    ready_at: float = 0.0
    declined: Optional[str] = None
    offered: bool = False
    claimed: bool = False
    loading: bool = False
    released: bool = False
    #: A reservation already waited for this route's grant once (it never waits twice).
    waited: bool = False
    #: Given up while its load was copying: the loader sends the RELEASE once the copy synchronized.
    release_requested: bool = False
    #: Why a waiter was woken without READY (shutdown).
    woken: Optional[str] = None

    @property
    def granted(self) -> bool:
        return self.pages is not None

    @property
    def replied(self) -> bool:
        return self.granted or self.declined is not None

    @property
    def live(self) -> bool:
        return not self.released and self.declined is None


class GlobalRoutes:
    """The cross-worker routes a target expects, their grants, declines and READYs, and which of them it took.

    Written by the side channel's I/O thread (replies), the executor thread (routing, reservations) and the loader
    (start, release), so every method takes the lock; waiters block on the condition. `listener` is called (outside
    the lock) whenever a route resolves, so a loader waiting on several routes learns which one can go.
    """

    def __init__(self, listener: Optional[Callable[[], None]] = None):
        self._cond = threading.Condition()
        self._routes: Dict[int, GlobalRoute] = {}
        self._listener = listener

    def _notify(self) -> None:
        if self._listener is not None:
            self._listener()

    def __len__(self) -> int:
        with self._cond:
            return len(self._routes)

    def expect(self, route: GlobalRoute) -> bool:
        """Record a route whose PIN goes out now; False when the request already has a live one."""
        with self._cond:
            old = self._routes.get(route.request_id)
            if old is not None and old.live:
                return False
            self._routes[route.request_id] = route
            return True

    def get(self, request_id: int) -> Optional[GlobalRoute]:
        with self._cond:
            return self._routes.get(int(request_id))

    def inflight(self) -> int:
        """PINs that have had no reply yet."""
        with self._cond:
            return sum(1 for r in self._routes.values() if r.live and not r.replied)

    # ---- replies (I/O thread) ----

    def on_grant(
        self,
        pin_id: int,
        end: int,
        pages: List[array],
        lease_s: float,
        now: float,
        incarnation: int = 0,
    ) -> bool:
        """Record a grant. False when nobody wants it any more: the caller releases the pin right back."""
        with self._cond:
            route = self._routes.get(int(pin_id))
            if route is None or not route.live or route.granted:
                return False
            route.end, route.lease_s, route.granted_at = int(end), float(lease_s), now
            route.incarnation = int(incarnation)
            # Last: `granted` reads it, and readers outside the lock must see the other fields first.
            route.pages = pages
            self._cond.notify_all()
        self._notify()
        return True

    def on_decline(self, pin_id: int, reason: str) -> Optional[GlobalRoute]:
        with self._cond:
            route = self._routes.get(int(pin_id))
            if route is None or not route.live:
                return None
            route.declined = str(reason)
            self._cond.notify_all()
        self._notify()
        return route

    def on_ready(self, pin_id: int, now: float) -> bool:
        with self._cond:
            route = self._routes.get(int(pin_id))
            if route is None or not route.live or not route.granted:
                return False
            route.ready, route.ready_at = True, now
            self._cond.notify_all()
        self._notify()
        return True

    # ---- the reservation (executor thread) ----

    def wait_reply(self, request_id: int, timeout_s: float) -> bool:
        """Block until the route's grant or decline arrived (or it was released); True when it has a reply."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while True:
                route = self._routes.get(int(request_id))
                if route is None or route.replied or route.released:
                    return route is not None and route.replied
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)

    def granted_end(self, request_id: int) -> int:
        """The grant's end of a live, unclaimed-or-claimed route; 0 when there is none (yet)."""
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is None or not route.live or not route.granted or route.loading:
                return 0
            return route.end

    def pending(self, request_id: int) -> Optional[GlobalRoute]:
        """The route when its PIN is still unanswered, else None."""
        with self._cond:
            route = self._routes.get(int(request_id))
            return route if route is not None and route.live and not route.replied else None

    def set_offered(self, request_id: int, offered: bool) -> None:
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is not None:
                route.offered = offered

    def claim(self, request_id: int) -> bool:
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is None or not route.live or not route.granted or not route.offered:
                return False
            route.claimed = True
            return True

    def unclaim(self, request_id: int) -> bool:
        """The reservation was released before the load started; True when this route was the claimed one."""
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is None or not route.claimed or route.loading:
                return False
            route.claimed = False
            route.offered = False
            return True

    def claimed(self, request_id: int) -> bool:
        with self._cond:
            route = self._routes.get(int(request_id))
            return route is not None and route.live and route.claimed

    # ---- the loader ----

    def loadable(self, request_id: int) -> bool:
        """Whether waiting for READY would return at once (ready, failed, released, woken, or no route)."""
        with self._cond:
            route = self._routes.get(int(request_id))
            return (
                route is None
                or route.ready
                or not route.live
                or route.woken is not None
                or not route.granted
            )

    def start_load(self, request_id: int) -> GlobalRoute:
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is None or route.released:
                raise PeerLoadError("no_route", f"request {request_id} has no live global route")
            if route.declined is not None:
                raise PeerLoadError("declined", route.declined)
            if not route.granted:
                raise PeerLoadError("no_grant", f"request {request_id} was never granted")
            route.loading = True
            return route

    def wait_ready(self, request_id: int, timeout_s: float) -> GlobalRoute:
        """Block (loader) until READY; PeerLoadError when the route failed, was released, woken or is late."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while True:
                route = self._routes.get(int(request_id))
                if route is None:
                    raise PeerLoadError("no_route", f"request {request_id} has no global route")
                if route.ready and route.live:
                    return route
                if route.declined is not None:
                    raise PeerLoadError("declined", route.declined)
                if route.woken is not None:
                    raise PeerLoadError(route.woken)
                if route.released:
                    raise PeerLoadError("released")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise PeerLoadError("ready_timeout", f"no READY from {route.endpoint} in time")
                self._cond.wait(left)

    # ---- giving routes up ----

    def release(self, request_id: int, loader: bool = False) -> Optional[str]:
        """Give the route up (idempotent). Returns the endpoint to send RELEASE to, or None (nothing pinned, or a
        copy is still reading the donor's pages: then the loader releases it, `loader=True`, once it synchronized)."""
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is None or route.released:
                return None
            if route.loading and not loader:
                route.release_requested = True
                return None
            route.released = True
            self._cond.notify_all()
            endpoint = None if route.declined is not None else route.endpoint
        self._notify()
        return endpoint

    def forget(self, request_id: int) -> Optional[str]:
        endpoint = self.release(request_id)
        with self._cond:
            route = self._routes.get(int(request_id))
            if route is not None and route.released:
                self._routes.pop(int(request_id), None)
        return endpoint

    def expire(
        self, now: float, grant_timeout_s: float, ttl_s: float
    ) -> List[Tuple[GlobalRoute, str]]:
        """Routes to give up now: [(route, why)] with why "timeout" (no reply in time) or "unused" (granted, not
        taken by a reservation within the TTL). Released or declined entries that old are dropped."""
        out = []
        with self._cond:
            for request_id, route in list(self._routes.items()):
                age = now - route.sent_at
                if not route.live:
                    # Released means no copy is running (a load's release waits for its copy); a declined route
                    # never loads.
                    if age >= ttl_s and (route.released or not route.loading):
                        del self._routes[request_id]
                    continue
                if not route.replied and age >= grant_timeout_s:
                    out.append((route, "timeout"))
                elif route.granted and not route.claimed and not route.loading and age >= ttl_s:
                    out.append((route, "unused"))
        return out

    def wake_all(self, reason: str) -> None:
        """Fail every waiter now (shutdown); routes stay so their pins are still released."""
        with self._cond:
            for route in self._routes.values():
                if not route.ready:
                    route.woken = reason
            self._cond.notify_all()
        self._notify()

    def live_endpoints(self) -> Dict[int, str]:
        with self._cond:
            return {rid: route.endpoint for rid, route in self._routes.items() if route.live}


# ---- donor side ----


@dataclass
class GlobalPin:
    """Pages a donor holds for a rank of another worker, until it releases them or the lease runs out."""

    #: (requester identity, pin id).
    key: Tuple[bytes, int]
    end: int
    nbytes: int
    holder: object
    created: float
    expires: float
    ready: bool = False


class DonorTable:
    """The pins a donor holds for other workers. Owned by the donor's pin thread (the holders' owning thread)."""

    def __init__(self, max_bytes: int, max_pins: int):
        self.max_bytes = int(max_bytes)
        self.max_pins = int(max_pins)
        self.pins: Dict[Tuple[bytes, int], GlobalPin] = {}
        self.pinned_bytes = 0
        self.peak_bytes = 0

    def full(self) -> bool:
        return len(self.pins) >= self.max_pins

    def fits(self, nbytes: int) -> bool:
        return self.pinned_bytes + int(nbytes) <= self.max_bytes and not self.full()

    def add(self, pin: GlobalPin) -> None:
        if pin.key in self.pins:
            raise ValueError(f"pin {pin.key} already held")
        self.pins[pin.key] = pin
        self.pinned_bytes += pin.nbytes
        self.peak_bytes = max(self.peak_bytes, self.pinned_bytes)

    def release(self, key: Tuple[bytes, int]) -> Optional[GlobalPin]:
        pin = self.pins.pop(key, None)
        if pin is not None:
            self.pinned_bytes -= pin.nbytes
        return pin

    def expired(self, now: float) -> List[GlobalPin]:
        """Pins whose lease ran out (their target vanished or overran), taken out of the table."""
        out = [pin for pin in self.pins.values() if now >= pin.expires]
        for pin in out:
            self.release(pin.key)
        return out

    def take_all(self) -> List[GlobalPin]:
        pins = list(self.pins.values())
        self.pins.clear()
        self.pinned_bytes = 0
        return pins


# ---- statistics ----


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


class GlobalStats:
    """Counters and latency samples for the periodic INFO line; thread-safe."""

    MAX_SAMPLES = 4096
    SERIES = (
        "pin_rtt_ms",
        "ready_wait_ms",
        "copy_ms",
        "load_ms",
        "offer_wait_ms",
        "hold_ms",
        "import_s",
    )

    def __init__(self, now: Optional[float] = None):
        self._lock = threading.Lock()
        self._since = time.monotonic() if now is None else now
        self.counts: Dict[str, int] = {}
        self.totals: Dict[str, int] = {}
        self._samples: Dict[str, List[float]] = {name: [] for name in self.SERIES}

    def add(self, key: str, value: int = 1) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + int(value)
            self.totals[key] = self.totals.get(key, 0) + int(value)

    def sample(self, series: str, value: float) -> None:
        with self._lock:
            samples = self._samples[series]
            if len(samples) < self.MAX_SAMPLES:
                samples.append(float(value))

    def due(self, now: float, interval_s: float) -> bool:
        return interval_s > 0 and now - self._since >= interval_s

    def report(self, now: float, gauges: str) -> str:
        """The line since the last report (then a new interval). `gauges`: the caller's current state."""
        with self._lock:
            c, samples = dict(self.counts), self._samples
            elapsed = now - self._since
            self.counts = {}
            self._samples = {name: [] for name in self.SERIES}
            self._since = now

        def tagged(prefix: str) -> str:
            n = len(prefix)
            return (
                ", ".join(
                    f"{k[n:]} {v}" for k, v in sorted(c.items()) if k.startswith(prefix) and v
                )
                or "none"
            )

        def dist(series: str, unit: str) -> str:
            s = samples[series]
            return f"p50 {_percentile(s, 0.5):.2f}{unit} p99 {_percentile(s, 0.99):.2f}{unit} (n {len(s)})"

        g = c.get
        gib = 1 << 30
        target = (
            f"as target: hints {g('hints', 0)} (skipped [{tagged('skip_')}]), pins sent "
            f"{g('pins_sent', 0)}, grants {g('grants_in', 0)}, declines [{tagged('declined_')}], "
            f"ready {g('ready_in', 0)}, offers taken {g('offers', 0)} (waited "
            f"{g('offer_waits', 0)}: {dist('offer_wait_ms', ' ms')}; grant late "
            f"{g('offer_late', 0)}, local/phase-A longer {g('offer_shorter', 0)}), loads "
            f"{g('loads', 0)} ({g('load_tokens', 0)} tokens, {g('load_bytes', 0) / gib:.2f} GiB; "
            f"pin RTT {dist('pin_rtt_ms', ' ms')}; ready wait {dist('ready_wait_ms', ' ms')}; "
            f"copy {dist('copy_ms', ' ms')}; total {dist('load_ms', ' ms')}), failed "
            f"[{tagged('fail_')}], released unused {g('released_unused', 0)}, timeouts "
            f"{g('timeouts', 0)}; lazy imports {g('imports', 0)} ({dist('import_s', ' s')}, "
            f"failed {g('import_failures', 0)})"
        )
        donor = (
            f"as donor: pins {g('pin_requests', 0)}, grants {g('grants_out', 0)}, declines "
            f"[{tagged('decline_')}], ready {g('ready_out', 0)}, releases {g('releases_in', 0)}, "
            f"lease expiries {g('lease_expired', 0)}, exports {g('exports', 0)}, hold "
            f"{dist('hold_ms', ' ms')}"
        )
        return (
            f"over {elapsed:.0f}s: {target}; {donor}; errors {g('errors', 0)}, bad messages "
            f"{g('bad_messages', 0)}; {gauges}"
        )
