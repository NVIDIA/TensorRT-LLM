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
"""Opt-in cross-instance prefix pull (``TLLM_KV_PREFIX_PULL=1``) between context servers.

A frontend that moves a conversation turn away from the context instance that served its previous
turn (the *owner*) attaches a prefix-source hint to the request it sends to the new instance (the
*reader*). The reader parks that request, pulls the conversation's committed prefix KV from the
owner over the KV transceiver, inserts the received blocks into its own reuse tree, and then
releases the request, which finds the prefix through its ordinary reuse match.

Protocol (all pool groups move together: full attention, the SWA window at the prefix end, and the
shared draft KV):

1. Reader rank 0 sends ``PREFIX_PULL`` (pull id, the request's tokens and cache salt, every reader
   rank's reply endpoint) to every owner rank.
2. The owner ranks agree that the pull arrived, then each claims the reusable prefix of those tokens
   in its own cache through the ordinary reuse match (host and store pages are onboarded by the
   cache manager, the claim is capped by the same recompute-tail and drafter-window rules as a local
   context request). The owner ranks agree on the claimed depth ``m`` (equal on every rank, or the
   pull is refused), publish a send of the first ``m`` tokens' blocks and reply ``PREFIX_DATA``.
3. The reader ranks agree on ``m``, allocate a generation-init destination for ``m`` tokens (a local
   reuse match first, so only the missing blocks move), and request the KV like a generation
   server does. The owner pushes; the transfer verifies the written byte coverage.
4. The reader ranks agree that every rank received a verified copy, commit the blocks to the reuse
   tree, close the destination and release the parked request. The owner ranks agree that the send
   completed and release their claim; with ``mode="move"`` the exported chain is demoted to
   evict-first (a block another request holds is never touched).

Ownership rules (checked in the tests):

* I1 -- an owner lease holds its claim (the cache's reference on every exported page) from the claim
  until the release decision; nothing frees or reuses a leased page.
* I2 -- only committed blocks are exported: the export depth is block aligned and never exceeds the
  depth every owner rank claimed.
* I3 -- the reader commits only after every rank reports a completed, write-verified receive.
* I4 -- every cache mutation (claim, allocation, commit, release) happens at a decision derived from
  the allgathered reports of all ranks of the instance, so the cache state stays identical across
  ranks and the schedulers stay in step.
* I5 -- every wait is bounded: a reader import times out after ``TLLM_KV_PREFIX_PULL_TIMEOUT_MS``;
  an owner lease whose transfer has not started after ``TLLM_KV_PREFIX_PULL_PIN_TTL_MS`` is
  aborted; a started transfer is bounded by the transceiver's own transfer timeout. Pages that a
  write may still reach are freed only when every rank reports its session quiet.

Knob off: the waiting queue factory returns the plain queue, no service is created, no message is
sent, no collective is issued and no request field is set.
"""

from __future__ import annotations

import enum
import os
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import msgpack
import numpy as np

PREFIX_PULL_ENV = "TLLM_KV_PREFIX_PULL"
PREFIX_PULL_TIMEOUT_ENV = "TLLM_KV_PREFIX_PULL_TIMEOUT_MS"
PREFIX_PULL_PIN_TTL_ENV = "TLLM_KV_PREFIX_PULL_PIN_TTL_MS"
_DEFAULT_TIMEOUT_MS = 2000.0
_DEFAULT_PIN_TTL_MS = 2000.0

# Pull ids live in the upper half of the global disagg id space ([2^62, 2^63)); the remaining bits
# carry a 22-bit tag of the reader instance and a 40-bit counter. A frontend id landing on an
# in-flight pull id of the same instance would need a 1-in-2^62 coincidence.
_PULL_ID_BASE = 1 << 62
_PULL_ID_TAG_BITS = 22
_PULL_ID_COUNTER_BITS = 40

MOVE = "move"
COPY = "copy"


class PrefixPullMessageType:
    """ZMQ frame tags; the transceiver's listeners dispatch on them."""

    PREFIX_PULL = b"PREFIX_PULL"
    PREFIX_DATA = b"PREFIX_DATA"


@dataclass(frozen=True)
class PrefixPullConfig:
    enabled: bool = False
    timeout_s: float = _DEFAULT_TIMEOUT_MS / 1000.0
    pin_ttl_s: float = _DEFAULT_PIN_TTL_MS / 1000.0

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> "PrefixPullConfig":
        env = os.environ if environ is None else environ
        enabled = env.get(PREFIX_PULL_ENV, "0") == "1"
        timeout_ms = float(env.get(PREFIX_PULL_TIMEOUT_ENV, _DEFAULT_TIMEOUT_MS))
        pin_ttl_ms = float(env.get(PREFIX_PULL_PIN_TTL_ENV, _DEFAULT_PIN_TTL_MS))
        if timeout_ms <= 0 or pin_ttl_ms <= 0:
            raise ValueError(
                f"{PREFIX_PULL_TIMEOUT_ENV} and {PREFIX_PULL_PIN_TTL_ENV} must be positive "
                f"(got {timeout_ms}, {pin_ttl_ms})"
            )
        return cls(enabled=enabled, timeout_s=timeout_ms / 1000.0, pin_ttl_s=pin_ttl_ms / 1000.0)


def prefix_pull_enabled() -> bool:
    return os.environ.get(PREFIX_PULL_ENV, "0") == "1"


@dataclass(frozen=True)
class PrefixSource:
    """The frontend's hint on a moved request (``SchedulingParams.prefix_source``)."""

    owner_ctx_endpoint: str
    num_tokens: int
    owner_dp_rank: Optional[int] = None
    mode: str = MOVE

    @classmethod
    def from_hint(cls, hint: Any) -> Optional["PrefixSource"]:
        """Parse the hint; None for a missing or malformed one (the request then runs unparked)."""
        if hint is None:
            return None
        get = hint.get if isinstance(hint, dict) else (lambda k, d=None: getattr(hint, k, d))
        endpoint = get("owner_ctx_endpoint")
        if isinstance(endpoint, list):
            endpoint = endpoint[0] if endpoint else None
        num_tokens = get("num_tokens")
        if not isinstance(endpoint, str) or not endpoint:
            return None
        if not isinstance(num_tokens, int) or isinstance(num_tokens, bool) or num_tokens <= 0:
            return None
        dp_rank = get("owner_dp_rank")
        if dp_rank is not None and (not isinstance(dp_rank, int) or dp_rank < 0):
            return None
        mode = get("mode", MOVE) or MOVE
        if mode not in (MOVE, COPY):
            return None
        return cls(
            owner_ctx_endpoint=endpoint, num_tokens=num_tokens, owner_dp_rank=dp_rank, mode=mode
        )


def make_pull_id(instance_name: str, counter: int) -> int:
    """A pull id that every rank of one reader instance derives identically."""
    tag = zlib.crc32(instance_name.encode("utf-8")) & ((1 << _PULL_ID_TAG_BITS) - 1)
    return (
        _PULL_ID_BASE
        | (tag << _PULL_ID_COUNTER_BITS)
        | (counter & ((1 << _PULL_ID_COUNTER_BITS) - 1))
    )


def is_pull_id(rid: int) -> bool:
    return isinstance(rid, int) and _PULL_ID_BASE <= rid < (1 << 63)


# ---------------------------------------------------------------------------------------------
# Wire messages
# ---------------------------------------------------------------------------------------------


@dataclass
class PrefixPullMsg:
    """Reader rank 0 -> every owner rank."""

    pull_id: int
    reader_instance: str
    reply_endpoints: List[str]
    tokens: np.ndarray  # int32, the parked request's prompt
    cache_salt: Any = None
    mode: str = MOVE

    def to_bytes(self) -> bytes:
        return msgpack.packb(
            {
                "pull_id": self.pull_id,
                "reader_instance": self.reader_instance,
                "reply_endpoints": list(self.reply_endpoints),
                "tokens": np.ascontiguousarray(self.tokens, dtype=np.int32).tobytes(),
                "cache_salt": self.cache_salt,
                "mode": self.mode,
            }
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "PrefixPullMsg":
        d = msgpack.unpackb(data, raw=False)
        d["tokens"] = np.frombuffer(d["tokens"], dtype=np.int32).copy()
        return cls(**d)


class PullStatus(enum.IntEnum):
    OK = 0
    REFUSED = 1


@dataclass
class PrefixDataMsg:
    """Owner rank -> every reader rank: the agreed export depth (or a refusal)."""

    pull_id: int
    owner_rank: int
    owner_world_size: int
    status: int
    num_tokens: int
    owner_dp_rank: int = 0

    def to_bytes(self) -> bytes:
        return msgpack.packb(
            {
                "pull_id": self.pull_id,
                "owner_rank": self.owner_rank,
                "owner_world_size": self.owner_world_size,
                "status": int(self.status),
                "num_tokens": self.num_tokens,
                "owner_dp_rank": self.owner_dp_rank,
            }
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "PrefixDataMsg":
        return cls(**msgpack.unpackb(data, raw=False))


# ---------------------------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------------------------


class PrefixPullCounters:
    """Monotonic counters plus import / export latency samples (seconds)."""

    _MAX_SAMPLES = 4096

    def __init__(self) -> None:
        self.values: Dict[str, int] = {}
        self.import_latency_s: deque = deque(maxlen=self._MAX_SAMPLES)
        self.export_latency_s: deque = deque(maxlen=self._MAX_SAMPLES)

    def add(self, name: str, value: int = 1) -> None:
        self.values[name] = self.values.get(name, 0) + int(value)

    def get(self, name: str) -> int:
        return self.values.get(name, 0)

    @staticmethod
    def _quantile(samples: Sequence[float], q: float) -> Optional[float]:
        if not samples:
            return None
        return float(np.quantile(np.asarray(samples, dtype=np.float64), q))

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(sorted(self.values.items()))
        for name, samples in (
            ("import", self.import_latency_s),
            ("export", self.export_latency_s),
        ):
            for q, tag in ((0.5, "p50"), (0.9, "p90")):
                v = self._quantile(list(samples), q)
                out[f"{name}_{tag}_ms"] = None if v is None else round(v * 1000.0, 2)
        return out


# ---------------------------------------------------------------------------------------------
# Lease / import records
# ---------------------------------------------------------------------------------------------


class LeaseState(enum.Enum):
    ARRIVED = "arrived"  # PULL received on this rank; nothing held
    CLAIMED = "claimed"  # claim held (I1); depth not yet agreed
    OFFERED = "offered"  # send published, PREFIX_DATA replied, waiting for the push to finish
    ABORTING = "aborting"  # cancelled; claim held until every rank reports its session quiet
    RELEASED = "released"  # claim released (terminal)


class ImportState(enum.Enum):
    REQUESTED = "requested"  # request parked; PULL sent by rank 0; waiting for PREFIX_DATA
    RECEIVING = "receiving"  # destination allocated (agreed), receive published or pending
    ABORTING = "aborting"  # aborted; destination held until every rank reports quiet
    DONE = "done"  # committed or freed (terminal)


class InvariantError(AssertionError):
    """A prefix-pull ownership invariant was violated."""


@dataclass
class OwnerLease:
    pull_id: int
    msg: PrefixPullMsg
    state: LeaseState = LeaseState.ARRIVED
    t_arrival: float = 0.0
    t_offer: Optional[float] = None
    claimed_tokens: int = 0  # local depth claimed (I2 upper bound)
    export_tokens: int = 0  # agreed depth sent
    handle: Any = None  # backend claim handle (holds the pages, I1)
    session: Any = None  # backend send session
    transfer_started: bool = False
    publish_failed: bool = False  # this rank could not open the send (reported as failed)


@dataclass
class ReaderImport:
    pull_id: int
    request_id: int
    tokens: np.ndarray
    source: PrefixSource
    cache_salt: Any = None
    state: ImportState = ImportState.REQUESTED
    t_start: float = 0.0
    local_tokens: int = 0  # reader's own reusable depth at registration
    pull_sent: bool = False
    replies: Dict[int, PrefixDataMsg] = field(default_factory=dict)
    agreed_tokens: int = 0
    handle: Any = None  # backend destination (allocated pages)
    receive_started: bool = False
    local_failed: bool = False
    abort_reason: Optional[str] = None
    orphaned: bool = False
    released: bool = False  # the parked request was handed back


# ---------------------------------------------------------------------------------------------
# Backend interface (real: TransceiverPrefixPullBackend; tests: in-memory fakes)
# ---------------------------------------------------------------------------------------------


class SessionPoll(enum.Enum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class PrefixPullBackend(Protocol):
    rank: int
    world_size: int
    tokens_per_block: int
    instance_name: str
    reply_endpoint: str

    def allgather(self, obj: Any) -> List[Any]: ...

    def now(self) -> float: ...

    # messaging (executor thread only)
    def send_pull(self, source: PrefixSource, msg: PrefixPullMsg) -> bool: ...

    def send_data(self, endpoints: Sequence[str], msg: PrefixDataMsg) -> None: ...

    def notify_owner_abort(self, imp: ReaderImport) -> None: ...

    # owner side
    def owner_claim(self, lease: OwnerLease) -> Tuple[Any, int]: ...

    def owner_publish(self, lease: OwnerLease, num_tokens: int) -> Any: ...

    def owner_poll(self, lease: OwnerLease) -> Tuple[SessionPoll, bool, bool]: ...

    def owner_cancel(self, lease: OwnerLease) -> None: ...

    def owner_release(self, lease: OwnerLease, demote: bool) -> Tuple[int, int]: ...

    def owner_holds(self, lease: OwnerLease) -> bool: ...

    # reader side
    def reader_probe(self, tokens: np.ndarray, cache_salt: Any) -> int: ...

    def reader_allocate(self, imp: ReaderImport, num_tokens: int) -> Any: ...

    def reader_try_start(self, imp: ReaderImport) -> bool: ...

    def reader_poll(self, imp: ReaderImport) -> Tuple[SessionPoll, bool, bool]: ...

    def reader_cancel(self, imp: ReaderImport) -> None: ...

    def reader_commit(self, imp: ReaderImport) -> int: ...

    def reader_free(self, imp: ReaderImport) -> None: ...


# ---------------------------------------------------------------------------------------------
# Rank reports and the pure decision function (I4)
# ---------------------------------------------------------------------------------------------


@dataclass
class RankReport:
    own_arrived: List[int] = field(default_factory=list)
    own_claimed: Dict[int, int] = field(default_factory=dict)  # pull id -> local claimed depth
    own_done: List[int] = field(default_factory=list)
    own_failed: List[int] = field(default_factory=list)
    own_quiet: List[int] = field(default_factory=list)
    imp_offer: Dict[int, int] = field(
        default_factory=dict
    )  # pull id -> offered depth (0 = refused)
    imp_done: List[int] = field(default_factory=list)  # completed and write-verified
    imp_failed: Dict[int, str] = field(default_factory=dict)  # pull id -> local reason
    imp_quiet: List[int] = field(default_factory=list)

    def to_wire(self) -> Tuple:
        return (
            sorted(self.own_arrived),
            sorted(self.own_claimed.items()),
            sorted(self.own_done),
            sorted(self.own_failed),
            sorted(self.own_quiet),
            sorted(self.imp_offer.items()),
            sorted(self.imp_done),
            sorted(self.imp_failed.items()),
            sorted(self.imp_quiet),
        )

    @classmethod
    def from_wire(cls, wire: Sequence) -> "RankReport":
        return cls(
            own_arrived=list(wire[0]),
            own_claimed=dict(wire[1]),
            own_done=list(wire[2]),
            own_failed=list(wire[3]),
            own_quiet=list(wire[4]),
            imp_offer=dict(wire[5]),
            imp_done=list(wire[6]),
            imp_failed=dict(wire[7]),
            imp_quiet=list(wire[8]),
        )


@dataclass
class Decisions:
    claim: List[int] = field(default_factory=list)
    offer: Dict[int, int] = field(default_factory=dict)  # pull id -> export depth (0 = refuse)
    owner_complete: List[int] = field(default_factory=list)
    owner_abort: List[int] = field(default_factory=list)
    owner_free: List[int] = field(default_factory=list)
    import_offer: Dict[int, int] = field(default_factory=dict)  # pull id -> agreed depth
    import_commit: List[int] = field(default_factory=list)
    import_abort: Dict[int, str] = field(default_factory=dict)  # pull id -> agreed reason
    import_free: List[int] = field(default_factory=list)


def _all(reports: Sequence[RankReport], pick: Callable[[RankReport], Iterable[int]]) -> set:
    sets = [set(pick(r)) for r in reports]
    return set.intersection(*sets) if sets else set()


def _any(reports: Sequence[RankReport], pick: Callable[[RankReport], Iterable[int]]) -> set:
    out: set = set()
    for r in reports:
        out.update(pick(r))
    return out


def decide(reports: Sequence[RankReport], tokens_per_block: int) -> Decisions:
    """Turn every rank's report into the decisions all ranks apply (pure, deterministic).

    Claim, offer, commit and completion need every rank (intersection); abort needs any rank
    (union); freeing an aborted lease or import needs every rank quiet.
    """
    d = Decisions()
    d.claim = sorted(_all(reports, lambda r: r.own_arrived))

    claimed = _all(reports, lambda r: r.own_claimed.keys())
    for pid in sorted(claimed):
        depths = {r.own_claimed[pid] for r in reports}
        depth = depths.pop() if len(depths) == 1 else 0
        # I2: only whole committed blocks leave.
        d.offer[pid] = (depth // tokens_per_block) * tokens_per_block

    failed = _any(reports, lambda r: r.own_failed)
    d.owner_abort = sorted(failed)
    d.owner_complete = sorted(_all(reports, lambda r: r.own_done) - failed)
    d.owner_free = sorted(_all(reports, lambda r: r.own_quiet))

    offered = _all(reports, lambda r: r.imp_offer.keys())
    for pid in sorted(offered):
        d.import_offer[pid] = min(r.imp_offer[pid] for r in reports)

    imp_failed = _any(reports, lambda r: r.imp_failed.keys())
    for pid in sorted(imp_failed):
        # One reason on every rank: the smallest any rank reported.
        d.import_abort[pid] = min(r.imp_failed[pid] for r in reports if pid in r.imp_failed)
    d.import_commit = sorted(_all(reports, lambda r: r.imp_done) - imp_failed)
    d.import_free = sorted(_all(reports, lambda r: r.imp_quiet))
    return d


# ---------------------------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------------------------


class PrefixPullService:
    """Owner and reader roles of one context instance rank; driven by ``tick()``.

    ``tick()`` runs on the executor thread at the same program point on every rank (the
    transceiver's context status poll). Listener threads only append to the inboxes.
    """

    def __init__(self, backend: PrefixPullBackend, config: PrefixPullConfig) -> None:
        self.backend = backend
        self.config = config
        self.counters = PrefixPullCounters()
        self.leases: Dict[int, OwnerLease] = {}
        self.imports: Dict[int, ReaderImport] = {}
        self._import_by_request: Dict[int, int] = {}
        self._pull_counter = 0
        self._inbox_lock = threading.Lock()
        self._pull_inbox: List[PrefixPullMsg] = []
        self._data_inbox: List[PrefixDataMsg] = []
        # (request id, outcome) of parked requests to hand back, in decision order.
        self._released: List[Tuple[int, str]] = []
        # Pulls any rank reported as arrived at the last tick; read from the allgathered reports,
        # so identical on every rank between ticks.
        self._agreed_arrived = 0
        self._last_log = 0.0

    # -- listener-thread entry points --------------------------------------------------------

    def on_pull_message(self, payload: bytes) -> None:
        msg = PrefixPullMsg.from_bytes(payload)
        with self._inbox_lock:
            self._pull_inbox.append(msg)

    def on_data_message(self, payload: bytes) -> None:
        msg = PrefixDataMsg.from_bytes(payload)
        with self._inbox_lock:
            self._data_inbox.append(msg)

    # -- waiting-queue entry points (executor thread, identical on every rank) ---------------

    def register_import(
        self,
        request_id: int,
        tokens: Sequence[int],
        cache_salt: Any,
        source: PrefixSource,
    ) -> Optional[int]:
        """Park-or-not decision for one queued request; returns its pull id when parked.

        Deterministic on every rank (identical inputs): the local reusable depth comes from the
        rank's own cache, which the decision rule (I4) keeps identical across ranks.
        """
        tpb = self.backend.tokens_per_block
        tokens_arr = np.asarray(tokens, dtype=np.int32)
        if tokens_arr.size < 2 * tpb or source.num_tokens < 2 * tpb:
            self.counters.add("skip_short")
            return None
        local = self.backend.reader_probe(tokens_arr, cache_salt)
        promised = min(source.num_tokens, int(tokens_arr.size) - 1)
        if promised <= local + tpb:
            self.counters.add("skip_local_hit")
            return None
        pull_id = make_pull_id(self.backend.instance_name, self._pull_counter)
        self._pull_counter += 1
        imp = ReaderImport(
            pull_id=pull_id,
            request_id=request_id,
            tokens=tokens_arr,
            source=source,
            cache_salt=cache_salt,
            t_start=self.backend.now(),
            local_tokens=local,
        )
        self.imports[pull_id] = imp
        self._import_by_request[request_id] = pull_id
        self.counters.add("imports_started")
        return pull_id

    def orphan_requests(self, request_ids: Iterable[int]) -> None:
        """Parked requests were cancelled: abort their imports (pages freed once quiet)."""
        for rid in sorted(request_ids):
            pid = self._import_by_request.get(rid)
            if pid is None:
                continue
            imp = self.imports[pid]
            imp.orphaned = True
            imp.released = True  # nothing to hand back
            self._abort_import(imp, "cancelled")

    def take_released(self) -> List[Tuple[int, str]]:
        out, self._released = self._released, []
        return out

    def num_background_work(self) -> int:
        """Work that needs further polls but holds no parked request: pulls any rank reported as
        arrived at the last tick, owner leases holding a claim, and aborted imports whose pages
        wait for quiet sessions.

        Identical on every rank between ticks (the executor reads it through the waiting queue's
        ``len()``, which every rank checks on its own to decide whether to stop): it counts only
        state that changes at decisions, never the rank-local inboxes or the rank-local expiry of
        an arrived pull.
        """
        leases = sum(
            1
            for x in self.leases.values()
            if x.state in (LeaseState.CLAIMED, LeaseState.OFFERED, LeaseState.ABORTING)
        )
        orphans = sum(
            1 for x in self.imports.values() if x.released and x.state != ImportState.DONE
        )
        return self._agreed_arrived + leases + orphans

    # -- the tick ------------------------------------------------------------------------------

    def tick(self) -> None:
        b = self.backend
        now = b.now()
        with self._inbox_lock:
            pulls, self._pull_inbox = self._pull_inbox, []
            replies, self._data_inbox = self._data_inbox, []
        for msg in pulls:
            if msg.pull_id in self.leases:
                continue
            self.leases[msg.pull_id] = OwnerLease(pull_id=msg.pull_id, msg=msg, t_arrival=now)
            self.counters.add("owner_pulls_received")
        for msg in replies:
            imp = self.imports.get(msg.pull_id)
            if imp is not None and imp.state == ImportState.REQUESTED:
                imp.replies[msg.owner_rank] = msg

        # Local actions only (no cache mutation): send pulls, start published receives.
        if b.rank == 0:
            for imp in self._sorted(self.imports):
                if imp.state == ImportState.REQUESTED and not imp.pull_sent:
                    imp.pull_sent = True
                    ok = b.send_pull(
                        imp.source,
                        PrefixPullMsg(
                            pull_id=imp.pull_id,
                            reader_instance=b.instance_name,
                            reply_endpoints=self._reply_endpoints(),
                            tokens=imp.tokens,
                            cache_salt=imp.cache_salt,
                            mode=imp.source.mode,
                        ),
                    )
                    if not ok:
                        imp.local_failed = True
                        imp.abort_reason = imp.abort_reason or "pull_send_failed"
                    else:
                        self.counters.add("pulls_sent")
        for imp in self._sorted(self.imports):
            if imp.state == ImportState.RECEIVING and not imp.receive_started:
                if imp.handle is not None and not imp.local_failed:
                    imp.receive_started = b.reader_try_start(imp)

        report = self._build_report(now)
        reports = [RankReport.from_wire(w) for w in b.allgather(report.to_wire())]
        self._agreed_arrived = len(_any(reports, lambda r: r.own_arrived))
        self._apply(decide(reports, b.tokens_per_block), now)
        self.check_invariants()
        self._gc()

    def _reply_endpoints(self) -> List[str]:
        return list(getattr(self.backend, "reply_endpoints", [self.backend.reply_endpoint]))

    @staticmethod
    def _sorted(table: Dict[int, Any]) -> List[Any]:
        return [table[k] for k in sorted(table)]

    def _build_report(self, now: float) -> RankReport:
        b = self.backend
        rep = RankReport()
        for lease in self._sorted(self.leases):
            if lease.state == LeaseState.ARRIVED:
                if now - lease.t_arrival > self.config.pin_ttl_s:
                    # A pull that never arrived everywhere expires without a claim.
                    lease.state = LeaseState.RELEASED
                    self.counters.add("owner_pull_expired")
                    continue
                rep.own_arrived.append(lease.pull_id)
            elif lease.state == LeaseState.CLAIMED:
                rep.own_claimed[lease.pull_id] = lease.claimed_tokens
            elif lease.publish_failed:
                # No send was opened on this rank: nothing can write, so it is quiet at once.
                if lease.state == LeaseState.OFFERED:
                    rep.own_failed.append(lease.pull_id)
                else:
                    rep.own_quiet.append(lease.pull_id)
            elif lease.state in (LeaseState.OFFERED, LeaseState.ABORTING):
                poll, started, quiet = b.owner_poll(lease)
                lease.transfer_started = lease.transfer_started or started
                if lease.state == LeaseState.OFFERED:
                    if poll == SessionPoll.DONE:
                        rep.own_done.append(lease.pull_id)
                    elif poll == SessionPoll.FAILED:
                        rep.own_failed.append(lease.pull_id)
                    elif (
                        not lease.transfer_started
                        and lease.t_offer is not None
                        and now - lease.t_offer > self.config.pin_ttl_s
                    ):
                        # I5: the pin TTL bounds only the wait for the reader's destination.
                        self.counters.add("owner_pin_ttl_expired")
                        rep.own_failed.append(lease.pull_id)
                elif quiet:
                    # Quiet counts only after the cancel: before it a write may still start.
                    rep.own_quiet.append(lease.pull_id)
        for imp in self._sorted(self.imports):
            timed_out = now - imp.t_start > self.config.timeout_s
            if imp.state == ImportState.REQUESTED:
                offer = self._local_offer(imp)
                if imp.local_failed or timed_out:
                    imp.abort_reason = imp.abort_reason or "timeout"
                    rep.imp_failed[imp.pull_id] = imp.abort_reason
                elif offer is not None:
                    rep.imp_offer[imp.pull_id] = offer
            elif imp.state == ImportState.RECEIVING:
                poll, verified = SessionPoll.PENDING, False
                if imp.receive_started:
                    poll, verified, _ = b.reader_poll(imp)
                if poll == SessionPoll.DONE and verified:
                    rep.imp_done.append(imp.pull_id)
                elif poll == SessionPoll.DONE or poll == SessionPoll.FAILED:
                    imp.abort_reason = imp.abort_reason or (
                        "unverified" if poll == SessionPoll.DONE else "transfer_failed"
                    )
                    rep.imp_failed[imp.pull_id] = imp.abort_reason
                elif imp.local_failed or timed_out:
                    imp.abort_reason = imp.abort_reason or (
                        "alloc_failed" if imp.local_failed else "timeout"
                    )
                    rep.imp_failed[imp.pull_id] = imp.abort_reason
            elif imp.state == ImportState.ABORTING:
                quiet = True
                if imp.receive_started:
                    _, _, quiet = b.reader_poll(imp)
                if quiet:
                    rep.imp_quiet.append(imp.pull_id)
        return rep

    def _local_offer(self, imp: ReaderImport) -> Optional[int]:
        """The depth this rank heard from every owner rank (0 = refused); None while incomplete."""
        if not imp.replies:
            return None
        world = next(iter(imp.replies.values())).owner_world_size
        if len(imp.replies) < world:
            return None
        statuses = {m.status for m in imp.replies.values()}
        depths = {m.num_tokens for m in imp.replies.values()}
        if statuses != {PullStatus.OK} or len(depths) != 1:
            return 0
        return depths.pop()

    # -- decisions (identical on every rank) -------------------------------------------------

    def _apply(self, d: Decisions, now: float) -> None:
        b = self.backend
        tpb = b.tokens_per_block
        for pid in d.claim:
            lease = self.leases.get(pid)
            if lease is None or lease.state != LeaseState.ARRIVED:
                continue
            handle, depth = b.owner_claim(lease)
            lease.handle = handle
            lease.claimed_tokens = (depth // tpb) * tpb if handle is not None else 0
            lease.state = LeaseState.CLAIMED
            self.counters.add("owner_claims")
        for pid, depth in d.offer.items():
            lease = self.leases.get(pid)
            if lease is None or lease.state != LeaseState.CLAIMED:
                continue
            if depth > lease.claimed_tokens or depth % tpb:
                raise InvariantError(
                    f"I2: export depth {depth} exceeds claim {lease.claimed_tokens} or is not "
                    f"block aligned (pull {pid})"
                )
            status = PullStatus.OK if depth >= tpb else PullStatus.REFUSED
            if status == PullStatus.OK:
                # Every rank leaves CLAIMED for OFFERED here, whether or not its own send opens:
                # a rank that released at once would never report its session quiet, and the
                # other ranks' abort would then wait for it forever. A failed open reports the
                # export failed instead, so every rank aborts and frees at the same decision.
                lease.session = b.owner_publish(lease, depth)
                lease.export_tokens = depth
                lease.state = LeaseState.OFFERED
                lease.t_offer = now
                if lease.session is None:
                    lease.publish_failed = True
                    status = PullStatus.REFUSED
                    self.counters.add("owner_publish_failed")
                else:
                    self.counters.add("owner_exports")
            else:
                # The depth is agreed, so every rank refuses and releases here alike.
                self._release_lease(lease, demote=False)
                self.counters.add("owner_refused")
            b.send_data(
                lease.msg.reply_endpoints,
                PrefixDataMsg(
                    pull_id=pid,
                    owner_rank=b.rank,
                    owner_world_size=b.world_size,
                    status=int(status),
                    num_tokens=lease.export_tokens if status == PullStatus.OK else 0,
                    owner_dp_rank=getattr(b, "dp_rank", 0),
                ),
            )
        for pid in d.owner_complete:
            lease = self.leases.get(pid)
            if lease is None or lease.state != LeaseState.OFFERED:
                continue
            self.counters.export_latency_s.append(now - lease.t_arrival)
            self.counters.add("owner_export_tokens", lease.export_tokens)
            self._release_lease(lease, demote=lease.msg.mode == MOVE)
        for pid in d.owner_abort:
            lease = self.leases.get(pid)
            if lease is None or lease.state != LeaseState.OFFERED:
                continue
            if not lease.publish_failed:
                b.owner_cancel(lease)
            lease.state = LeaseState.ABORTING
            self.counters.add("owner_aborts")
        for pid in d.owner_free:
            lease = self.leases.get(pid)
            if lease is not None and lease.state == LeaseState.ABORTING:
                self._release_lease(lease, demote=False)

        for pid, depth in d.import_offer.items():
            imp = self.imports.get(pid)
            if imp is None or imp.state != ImportState.REQUESTED:
                continue
            if depth <= imp.local_tokens + tpb or depth % tpb:
                self._abort_import(imp, "refused" if depth == 0 else "no_gain")
                continue
            imp.agreed_tokens = depth
            imp.handle = b.reader_allocate(imp, depth)
            imp.local_failed = imp.handle is None
            imp.state = ImportState.RECEIVING
        for pid, reason in d.import_abort.items():
            imp = self.imports.get(pid)
            if imp is None or imp.state not in (ImportState.REQUESTED, ImportState.RECEIVING):
                continue
            self._abort_import(imp, reason)
        for pid in d.import_commit:
            imp = self.imports.get(pid)
            if imp is None or imp.state != ImportState.RECEIVING:
                continue
            committed = b.reader_commit(imp)
            b.reader_free(imp)
            imp.handle = None
            imp.state = ImportState.DONE
            self.counters.add("imports_committed")
            self.counters.add("import_tokens", committed)
            self.counters.import_latency_s.append(now - imp.t_start)
            self._release_parked(imp, "committed")
        for pid in d.import_free:
            imp = self.imports.get(pid)
            if imp is None or imp.state != ImportState.ABORTING:
                continue
            if imp.handle is not None:
                b.reader_free(imp)
                imp.handle = None
            imp.state = ImportState.DONE

    def _release_lease(self, lease: OwnerLease, demote: bool) -> None:
        planned, demoted = 0, 0
        if lease.handle is not None:
            planned, demoted = self.backend.owner_release(lease, demote)
        lease.handle = None
        lease.session = None
        lease.state = LeaseState.RELEASED
        if demote:
            self.counters.add("owner_moved_blocks_planned", planned)
            self.counters.add("owner_moved_blocks_demoted", demoted)
        self.counters.add("owner_releases")

    def _abort_import(self, imp: ReaderImport, reason: str) -> None:
        if imp.state in (ImportState.ABORTING, ImportState.DONE):
            return
        if imp.state == ImportState.REQUESTED:
            # Nothing allocated: the owner releases on its own TTL or on our cancel.
            imp.state = ImportState.DONE
        else:
            if imp.receive_started:
                self.backend.reader_cancel(imp)
            imp.state = ImportState.ABORTING
        if imp.pull_sent:
            # Rank 0 sent the pull, so rank 0 tells the owner; the owner then releases at once
            # instead of waiting for its pin TTL.
            self.backend.notify_owner_abort(imp)
        imp.abort_reason = reason
        self.counters.add("imports_aborted")
        self.counters.add(f"imports_aborted_{reason}")
        self._release_parked(imp, f"aborted:{reason}")

    def _release_parked(self, imp: ReaderImport, outcome: str) -> None:
        if not imp.released:
            imp.released = True
            self._released.append((imp.request_id, outcome))

    def _gc(self) -> None:
        for pid in [p for p, lease in self.leases.items() if lease.state == LeaseState.RELEASED]:
            # Keep released leases briefly so a duplicate PULL is not re-admitted.
            if self.backend.now() - self.leases[pid].t_arrival > 4 * self.config.pin_ttl_s:
                del self.leases[pid]
        for pid in [p for p, imp in self.imports.items() if imp.state == ImportState.DONE]:
            imp = self.imports.pop(pid)
            if self._import_by_request.get(imp.request_id) == pid:
                del self._import_by_request[imp.request_id]

    # -- invariants --------------------------------------------------------------------------

    def check_invariants(self) -> None:
        tpb = self.backend.tokens_per_block
        for lease in self.leases.values():
            holds = lease.state in (LeaseState.CLAIMED, LeaseState.OFFERED, LeaseState.ABORTING)
            if holds and lease.handle is not None and not self.backend.owner_holds(lease):
                raise InvariantError(f"I1: lease {lease.pull_id} lost its claim")
            if lease.state == LeaseState.RELEASED and lease.handle is not None:
                raise InvariantError(f"I1: released lease {lease.pull_id} still holds a claim")
            if lease.state == LeaseState.OFFERED and (
                lease.export_tokens > lease.claimed_tokens or lease.export_tokens % tpb
            ):
                raise InvariantError(f"I2: lease {lease.pull_id} exports uncommitted blocks")
        for imp in self.imports.values():
            if imp.state == ImportState.DONE and imp.handle is not None:
                raise InvariantError(f"import {imp.pull_id} finished with pages still held")

    def stats_line(self) -> str:
        live_leases = sum(1 for x in self.leases.values() if x.state != LeaseState.RELEASED)
        live_imports = sum(1 for x in self.imports.values() if x.state != ImportState.DONE)
        snap = self.counters.snapshot()
        snap["leases_live"] = live_leases
        snap["imports_live"] = live_imports
        return "prefix_pull " + " ".join(f"{k}={v}" for k, v in snap.items())

    def maybe_log(self, log_fn: Callable[[str], None], period_s: float = 30.0) -> None:
        now = self.backend.now()
        if now - self._last_log >= period_s and (
            self.leases or self.imports or self.counters.values
        ):
            self._last_log = now
            log_fn(self.stats_line())


# ---------------------------------------------------------------------------------------------
# Process registry: the transceiver installs the service, the waiting queue finds it.
# ---------------------------------------------------------------------------------------------

_SERVICE: Optional[PrefixPullService] = None


def install_service(service: Optional[PrefixPullService]) -> None:
    global _SERVICE
    _SERVICE = service


def get_service() -> Optional[PrefixPullService]:
    return _SERVICE


# ---------------------------------------------------------------------------------------------
# Hold-until-imported waiting queue
# ---------------------------------------------------------------------------------------------


def _request_prefix_source(item: Any) -> Optional[PrefixSource]:
    request = getattr(item, "request", None)
    if request is None:
        return None
    params = getattr(request, "py_scheduling_params", None)
    return PrefixSource.from_hint(getattr(params, "prefix_source", None))


class HoldUntilImportedQueue:
    """Waiting-queue wrapper that parks requests while their prefix is imported.

    A parked request is not schedulable and holds no seat; it re-enters at the front of the inner
    queue (ahead of later arrivals of its priority) once its import commits or aborts. Parking and
    release follow the service's decisions, which are identical on every rank, so every rank's
    queue stays identical.

    ``len()`` also counts parked requests and the service's background work (owner leases,
    arrived pulls), so the executor keeps polling, which is what drives both roles; it stays
    identical on every rank (``PrefixPullService.num_background_work``); truthiness,
    ``peek_request`` and ``pop_request`` see only the schedulable inner queue. An executor that is
    already blocked waiting for requests polls again on its next arrival, so a pull that reaches a
    fully idle owner waits for that arrival (bounded by the reader's timeout).
    """

    def __init__(
        self,
        inner: Any,
        service_lookup: Callable[[], Optional[PrefixPullService]] = get_service,
    ) -> None:
        self._inner = inner
        self._service_lookup = service_lookup
        self._held: Dict[int, Any] = {}  # request id -> queue item, in park order

    @property
    def inner(self) -> Any:
        return self._inner

    def _sync(self) -> None:
        service = self._service_lookup()
        if service is None:
            return
        back = []
        for rid, outcome in service.take_released():
            item = self._held.pop(rid, None)
            if item is None:
                continue
            request = getattr(item, "request", None)
            if request is not None:
                request.py_prefix_pull_outcome = outcome
            back.append(item)
        if back:
            self._inner.prepend_requests(back)

    def _try_park(self, item: Any, service: Optional[PrefixPullService]) -> bool:
        if service is None:
            return False
        source = _request_prefix_source(item)
        if source is None:
            return False
        request = item.request
        if getattr(request, "multimodal_input", None) is not None:
            return False
        tokens = getattr(request, "input_token_ids", None)
        if tokens is None:
            return False
        pull_id = service.register_import(
            item.id, tokens, getattr(request, "cache_salt", None), source
        )
        if pull_id is None:
            return False
        self._held[item.id] = item
        return True

    def add_request(self, request: Any) -> None:
        self.add_requests([request])

    def add_requests(self, requests: Iterable[Any]) -> None:
        self._sync()
        service = self._service_lookup()
        passthrough = [item for item in requests if not self._try_park(item, service)]
        if passthrough:
            self._inner.add_requests(passthrough)

    def pop_request(self) -> Any:
        self._sync()
        return self._inner.pop_request()

    def peek_request(self) -> Any:
        self._sync()
        return self._inner.peek_request()

    def prepend_request(self, request: Any) -> None:
        self._inner.prepend_request(request)

    def prepend_requests(self, requests: Iterable[Any]) -> None:
        self._inner.prepend_requests(requests)

    def remove_by_ids(self, request_ids: set) -> None:
        self._sync()
        parked = [rid for rid in request_ids if rid in self._held]
        if parked:
            for rid in parked:
                del self._held[rid]
            service = self._service_lookup()
            if service is not None:
                service.orphan_requests(parked)
        self._inner.remove_by_ids(request_ids)

    def num_parked(self) -> int:
        self._sync()
        return len(self._held)

    def __bool__(self) -> bool:
        self._sync()
        return bool(self._inner)

    def __len__(self) -> int:
        self._sync()
        service = self._service_lookup()
        background = 0 if service is None else service.num_background_work()
        return len(self._inner) + len(self._held) + background

    def __iter__(self) -> Iterator[Any]:
        self._sync()
        yield from self._inner
        yield from list(self._held.values())


# ---------------------------------------------------------------------------------------------
# The transceiver backend (context servers; KVCacheManagerV2 + the native NIXL transceiver)
# ---------------------------------------------------------------------------------------------


def _make_pull_request(
    pull_id: int, tokens: np.ndarray, cache_salt: Any, generation_only: bool, params: Any
):
    """A request object the cache manager and the transceiver accept; never scheduled."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm.sampling_params import SamplingParams

    request_type = (
        LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
        if generation_only
        else LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    )
    req = LlmRequest(
        request_id=pull_id,
        max_new_tokens=1,
        input_tokens=[int(t) for t in tokens],
        sampling_config=SamplingParams()._get_sampling_config(),
        is_streaming=False,
        llm_request_type=request_type,
        cache_salt=cache_salt,
    )
    req.py_disaggregated_params = params
    return req


class TransceiverPrefixPullBackend:
    """``PrefixPullBackend`` over ``KvCacheTransceiverV2`` and ``KVCacheManagerV2``.

    Export: a context-only request object holds the claim (``prefix_export_claim``) and a send
    session publishes the first ``m`` tokens' blocks once the claim's onboarding copies finished;
    the owner pushes when the reader's destination arrives, exactly like a context-to-generation
    send. Import: a generation-only request object holds a generation-init destination
    (``prepare_disagg_gen_init``), received through the ordinary receive path, committed through
    the verified-range reuse admission, then freed so its blocks stay as reusable blocks.
    """

    def __init__(self, transceiver: Any) -> None:
        self._tx = transceiver
        self._mgr = transceiver._kv_cache_manager
        self._worker = transceiver._transfer_worker
        self._dist = transceiver._dist
        mapping = transceiver._mapping
        self.rank = int(mapping.rank)
        self.world_size = int(mapping.world_size)
        self.dp_rank = int(transceiver._dp_rank)
        self.tokens_per_block = int(self._mgr.tokens_per_block)
        self.instance_name = transceiver._instance_name
        self.reply_endpoint = self._worker.receiver_endpoint
        # Collective: every rank's reply endpoint, carried by the pulls rank 0 sends.
        self.reply_endpoints = list(self.allgather(self.reply_endpoint))
        self._owner_endpoints: Dict[int, List[str]] = {}  # pull id -> owner sender endpoints
        self._pending_send: Dict[int, int] = {}  # pull id -> export tokens awaiting onboarding
        self._import_ready: Dict[int, Any] = {}  # pull id -> receive-readiness event
        self._import_local: Dict[int, int] = {}  # pull id -> own matched depth at allocation
        self._recv_sessions: Dict[int, Any] = {}

    # -- plumbing ------------------------------------------------------------------------------

    def allgather(self, obj: Any) -> List[Any]:
        if self.world_size == 1:
            return [obj]
        return list(self._dist.allgather(obj))

    def now(self) -> float:
        return time.monotonic()

    def _params(self, pull_id: int, request_type: str, **kwargs: Any) -> Any:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams

        return DisaggregatedParams(
            request_type=request_type, ctx_request_id=pull_id, disagg_request_id=pull_id, **kwargs
        )

    def send_pull(self, source: PrefixSource, msg: PrefixPullMsg) -> bool:
        from tensorrt_llm.logger import logger

        try:
            params = self._params(
                msg.pull_id,
                "generation_only",
                ctx_info_endpoint=source.owner_ctx_endpoint,
                ctx_dp_rank=source.owner_dp_rank or 0,
            )
            endpoints = self._worker.resolve_peer_sender_endpoints(params)
            frames = [PrefixPullMessageType.PREFIX_PULL, msg.to_bytes()]
            for endpoint in endpoints:
                self._worker.send_control_message(endpoint, frames)
        except Exception as error:  # a refused or unreachable owner fails only this pull
            logger.warning(f"prefix_pull: PREFIX_PULL {msg.pull_id} not sent: {error!r}")
            return False
        self._owner_endpoints[msg.pull_id] = endpoints
        return True

    def send_data(self, endpoints: Sequence[str], msg: PrefixDataMsg) -> None:
        from tensorrt_llm.logger import logger

        frames = [PrefixPullMessageType.PREFIX_DATA, msg.to_bytes()]
        for endpoint in endpoints:
            try:
                self._worker.send_control_message(endpoint, frames)
            except Exception as error:  # the reader times out on a lost reply
                logger.warning(f"prefix_pull: PREFIX_DATA {msg.pull_id} to {endpoint}: {error!r}")

    def notify_owner_abort(self, imp: ReaderImport) -> None:
        from tensorrt_llm._torch.disaggregation.native.transfer import MessageType

        for endpoint in self._owner_endpoints.pop(imp.pull_id, []):
            try:
                self._worker.send_control_message(
                    endpoint, [MessageType.CANCEL_SESSION, str(imp.pull_id).encode("ascii")]
                )
            except Exception:  # the owner's pin TTL releases the claim anyway
                pass

    # -- owner ---------------------------------------------------------------------------------

    def owner_claim(self, lease: OwnerLease) -> Tuple[Any, int]:
        req = _make_pull_request(
            lease.pull_id,
            lease.msg.tokens,
            lease.msg.cache_salt,
            generation_only=False,
            params=self._params(lease.pull_id, "context_only", ctx_dp_rank=self.dp_rank),
        )
        depth = self._mgr.prefix_export_claim(req)
        if depth is None:
            return None, 0
        return req, depth

    def owner_publish(self, lease: OwnerLease, num_tokens: int) -> Any:
        from tensorrt_llm.logger import logger

        try:
            session = self._worker.create_tx_session(lease.handle, prompt_len=num_tokens)
        except Exception as error:  # fails this export only (the service aborts it on all ranks)
            logger.warning(f"prefix_pull: export {lease.pull_id} send not opened: {error!r}")
            return None
        self._pending_send[lease.pull_id] = num_tokens
        lease.session = session
        self._try_send(lease)
        return session

    def _try_send(self, lease: OwnerLease) -> None:
        from tensorrt_llm.logger import logger

        num_tokens = self._pending_send.get(lease.pull_id)
        if num_tokens is None or not self._mgr.prefix_export_ready(lease.handle):
            return
        del self._pending_send[lease.pull_id]
        try:
            self._tx._px_publish_export(lease.handle, lease.session, num_tokens)
        except Exception as error:  # fails this export only; the reader is told by the session
            logger.warning(f"prefix_pull: export {lease.pull_id} not published: {error!r}")
            lease.session.set_exception(f"prefix export publish failed: {error}")

    def owner_poll(self, lease: OwnerLease) -> Tuple[SessionPoll, bool, bool]:
        from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult

        self._try_send(lease)
        session = lease.session
        started = session.status != SessionStatus.INIT or (
            self._worker.has_all_peer_req_infos_for_send(lease.pull_id)
        )
        quiet = not session.has_transferring_tasks()
        if lease.pull_id in self._pending_send:
            return SessionPoll.PENDING, started, quiet
        result = session.wait_complete(blocking=False)
        if session.status in (SessionStatus.CANCELLED, SessionStatus.ERROR):
            return SessionPoll.FAILED, started, quiet
        if result == WaitResult.COMPLETED:
            return SessionPoll.DONE, started, quiet
        if result in (WaitResult.FAILED, WaitResult.TIMEOUT):
            return SessionPoll.FAILED, started, quiet
        deadline = getattr(session, "_deadline_monotonic_s", None)
        if deadline is not None and time.monotonic() > deadline:
            # The transfer's own overall timeout (I5 after the start); the pages stay held until
            # every rank reports the session quiet.
            return SessionPoll.FAILED, started, quiet
        return SessionPoll.PENDING, started, quiet

    def owner_cancel(self, lease: OwnerLease) -> None:
        self._pending_send.pop(lease.pull_id, None)
        if lease.session is not None:
            lease.session.cancel()

    def owner_release(self, lease: OwnerLease, demote: bool) -> Tuple[int, int]:
        from tensorrt_llm.logger import logger

        self._pending_send.pop(lease.pull_id, None)
        if lease.session is not None and lease.session.close() is False:
            # Pages a write may still read are never freed: keep the claim (leaked, logged).
            logger.error(f"prefix_pull: export {lease.pull_id} session refused to close")
            return 0, 0
        return self._mgr.prefix_export_release(lease.handle, demote)

    def owner_holds(self, lease: OwnerLease) -> bool:
        return lease.handle.py_request_id in self._mgr.kv_cache_map

    # -- reader --------------------------------------------------------------------------------

    def reader_probe(self, tokens: np.ndarray, cache_salt: Any) -> int:
        return int(self._mgr.probe_prefix_match_length(tokens.tolist(), None, cache_salt))

    def reader_allocate(self, imp: ReaderImport, num_tokens: int) -> Any:
        req = _make_pull_request(
            imp.pull_id,
            imp.tokens[:num_tokens],
            imp.cache_salt,
            generation_only=True,
            params=self._params(
                imp.pull_id,
                "generation_only",
                ctx_info_endpoint=imp.source.owner_ctx_endpoint,
                ctx_dp_rank=imp.source.owner_dp_rank or 0,
            ),
        )
        if not self._mgr.prepare_disagg_gen_init(req):
            self._mgr.free_resources(req)
            return None
        # The local match settled the cursor: the sender skips the whole blocks below it.
        self._import_local[imp.pull_id] = int(req.context_current_position)
        self._mgr.release_index_slot(imp.pull_id)
        self._import_ready[imp.pull_id] = self._mgr.take_disagg_receive_ready(req)
        return req

    def reader_try_start(self, imp: ReaderImport) -> bool:
        from tensorrt_llm.logger import logger

        ready = self._import_ready.get(imp.pull_id)
        if ready is not None and not ready.query():
            return False
        self._import_ready.pop(imp.pull_id, None)
        session, error = self._tx._px_start_receive(imp.handle)
        if session is not None:
            self._recv_sessions[imp.pull_id] = session
        if error is not None:
            logger.warning(f"prefix_pull: import {imp.pull_id} receive failed: {error!r}")
            imp.local_failed = True
            imp.abort_reason = imp.abort_reason or "receive_publish_failed"
        return session is not None

    def reader_poll(self, imp: ReaderImport) -> Tuple[SessionPoll, bool, bool]:
        from tensorrt_llm._torch.disaggregation.base.transfer import WaitResult

        session = self._recv_sessions.get(imp.pull_id)
        if session is None:
            return SessionPoll.FAILED, False, True
        quiet = not session.has_transferring_tasks()
        result = session.wait_complete(blocking=False)
        if result == WaitResult.COMPLETED:
            return SessionPoll.DONE, bool(session.kv_write_verified()), quiet
        if result == WaitResult.FAILED:
            return SessionPoll.FAILED, False, quiet
        return SessionPoll.PENDING, False, quiet

    def reader_cancel(self, imp: ReaderImport) -> None:
        session = self._recv_sessions.get(imp.pull_id)
        if session is not None:
            session.cancel()

    def reader_commit(self, imp: ReaderImport) -> int:
        req = imp.handle
        # Every rank reported a completed, write-verified receive (I3); the verified-range
        # admission reads the flag, and the commit runs to the prompt end like a generation
        # request's.
        req.py_kv_transfer_verified = True
        local = min(imp.local_tokens, self._import_local.pop(imp.pull_id, imp.local_tokens))
        req.context_current_position = req.prompt_len
        self._tx.commit_blocks_for_reuse(req)
        # A window-bounded drafter context: the guard here has no notes of the owner's unwritten
        # draft rows, so mark every imported block the owner's capped claim did not vouch for.
        self._mgr.prefix_import_mark_unvouched(req, local, int(imp.tokens.size))
        kv_cache = self._mgr.kv_cache_map.get(req.py_request_id)
        return 0 if kv_cache is None else int(kv_cache.num_committed_tokens)

    def reader_free(self, imp: ReaderImport) -> None:
        from tensorrt_llm.logger import logger

        self._import_ready.pop(imp.pull_id, None)
        self._import_local.pop(imp.pull_id, None)
        session = self._recv_sessions.pop(imp.pull_id, None)
        if session is not None and session.close() is False:
            logger.error(f"prefix_pull: import {imp.pull_id} session refused to close")
            return
        if imp.handle is not None:
            self._mgr.free_resources(imp.handle)
