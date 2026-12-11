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
"""KV round trip records, states and wire messages.

Context side: one ``AwayRecord`` per request, rank-local, keyed by the request's unique id. Generation side:
one ``GenReturnRecord`` per request and rank. Wire messages are ``struct``-packed with a version byte first;
the message type itself is the first frame (``native/transfer.py:MessageType``).
"""

import dataclasses
import enum
import hashlib
import struct
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

WIRE_VERSION = 1

# Core-owned message types (first frame). native/transfer.py:MessageType carries the same values.
MSG_READY = b"KV_ROUND_TRIP_RETURN_READY"  # generation -> context: the request is parked, take the pages back
MSG_ANSWER = b"KV_ROUND_TRIP_RETURN_ANSWER"  # context -> generation: Answer for one context rank
MSG_ABORT = b"KV_ROUND_TRIP_RETURN_ABORT"  # generation -> context: no answer before the deadline
MSG_FENCED = b"KV_ROUND_TRIP_RETURN_FENCED"  # context -> generation: nothing can still touch the generation pages
MSG_DROP = (
    b"KV_ROUND_TRIP_RETURN_DROP"  # generation -> context: the pages are freed without a return
)


class CtxState(enum.Enum):
    PLANNED = "planned"  # committed chain planned at context end; nothing released
    RELEASE_PENDING = "release_pending"  # PP follower: waits for the first rank's release ordinal
    RELEASING = "releasing"  # the executor is releasing under the record lock
    AWAY = "away"  # FA pages released; the generation side holds the only copy
    RETURNING = "returning"  # the first READY arrived; a destination is filled
    LANDED = "landed"
    PARTIAL = "partial"  # some ordinals landed, the rest were abandoned
    DROPPED = "dropped"
    CANCELLED = "cancelled"


CTX_TERMINAL = frozenset({CtxState.LANDED, CtxState.PARTIAL, CtxState.DROPPED, CtxState.CANCELLED})


class GenState(enum.Enum):
    TRACKED = "tracked"  # receiving or decoding; the context side may have released its copy
    READY_SENT = "ready_sent"  # parked at decode end; waits for an answer from every context rank
    # Freed outside the park path; waits for FENCED from every context rank, or (a transport that proves the
    # return quiesced) for the answer deadline.
    DROP_SENT = "drop_sent"
    ABORT_SENT = "abort_sent"  # the answer deadline passed; waits for FENCED, or as DROP_SENT
    RESOLVED = "resolved"  # every context rank answered; closed at the next agreed step
    CLOSED = "closed"


class Answer(enum.IntEnum):
    """Context rank -> generation rank, per request: "you no longer need to keep my share"."""

    NONE = 0  # nothing away on this rank (or the record was cancelled or orphaned)
    DONE = 1  # copy complete and every reader of the generation pages quiesced
    DROPPED = 2  # no copy started, or the copy failed and quiesced
    FENCED = 3  # answer to DROP / ABORT: nothing can still touch the generation pages


class CtxStatus(enum.IntEnum):
    """Transport -> context core through ``ctx_poll``."""

    DONE = 1  # bytes complete and every writer / reader quiesced
    FAILED = 2  # reported only once quiesced


class Lookup(enum.Enum):
    NONE = "none"  # answer NONE
    BUSY = "busy"  # re-present later (release in progress)
    REJECT = "reject"  # answer DROPPED (the generation pages are not the ones this rank released)


@dataclasses.dataclass(frozen=True)
class GenPeer:
    """Context-side snapshot of one generation rank of the forward overlap (taken before the send session
    is retired)."""

    instance_name: str
    instance_rank: int
    endpoint: str
    fa_table: (
        np.ndarray
    )  # generation page index per block ordinal of the FA layer group (-1 = none)
    fa_digest: int
    round_trip_return: Optional[str]
    # The generation server runs attention data parallelism (one rank per request, no TP agreement).
    attention_dp: bool = False


@dataclasses.dataclass(frozen=True)
class CtxPeer:
    """Generation-side snapshot of one context rank of the forward overlap."""

    instance_name: str
    instance_rank: int
    endpoint: str


@dataclasses.dataclass
class AwayRecord:
    """Context side, rank-local. Every field is guarded by ``lock`` after the record is published."""

    rid: int
    gen_instance: str
    tag: int
    handle: Any  # ChainAwayHandle
    n_prompt_tokens: int
    n_prompt_blocks: int
    last_block_valid: int
    idle_drop_from_block: Optional[int] = None
    # The idle child-chain demotion's key of the chain (TLLM_KV_SUBAGENT_IDLE_DROP_S), when it tracks it.
    idle_drop_key: Optional[str] = None
    # The conversation family of the request (``family.family_key``): the admission skips the probe of a
    # waiting request whose family has no live record.
    family: Optional[str] = None
    # dup_keep: the prompt's prefix keys (``dup_keep.prefix_keys``), matched against the requests
    # waiting at this context server at the release.
    dup_keys: Optional[Tuple[int, int, int]] = None
    send_completed: bool = False
    gen_peers: Dict[int, GenPeer] = dataclasses.field(default_factory=dict)
    # First block ordinal from which every generation peer holds a page for every prompt block (its own cached
    # prefix is not in the receive, so the context side keeps those blocks).
    gen_valid_from: int = 0
    state: CtxState = CtxState.PLANNED
    b0: int = -1
    num_away_blocks: int = 0
    release_result: Optional[Dict[str, Any]] = None
    away_ordinals: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    agreed_state: Optional[CtxState] = (
        None  # tensor-parallel context: the state every rank agreed on
    )
    dest: Any = None  # ReturnDestination shared by every generation rank of the overlap
    # The transport reported ``dest`` through ctx_poll (DONE or FAILED): no copy writes it any more.
    dest_reported: bool = False
    ready_ranks: set = dataclasses.field(default_factory=set)
    wait_dest: bool = False
    wait_dest_ordinals: Optional[np.ndarray] = None
    # The executor re-read the handle's away ordinals for this return's destination (once per return).
    away_refreshed: bool = False
    # The lowest away ordinal that refresh found detached from the tree (None: none was).
    refresh_attached_end: Optional[int] = None
    # Context clock time at which the earliest generation deadline a READY announced passes (0: none).
    gen_deadline_at: float = 0.0
    # gen rank -> (reason, reply endpoint) of a DROP or ABORT still to be fenced
    gen_dropped: Dict[int, Tuple[str, str]] = dataclasses.field(default_factory=dict)
    fenced_ranks: set = dataclasses.field(default_factory=set)
    abort_issued: bool = False  # the returns are being stopped (ABORT, DROP, digest REJECT)
    # A generation rank of the record is gone (``KvRoundTripCtxCore.ctx_peer_gone``): nothing will return the chain.
    gen_gone: bool = False
    done_reported: bool = False  # the transport reported DONE: every writer of ``dest`` completed
    detail: str = ""
    t_release: float = 0.0
    t_ready: float = 0.0
    # Context clock time of the latest READY lookup that handed out a view (the reuse bound starts there).
    t_view: float = 0.0
    t_done: float = 0.0
    it_release: int = -1
    worker_slots: int = 0  # slots of ``dest`` a transport thread allocated (worker_alloc)
    # dest_wait_ms: when the executor rung first found no destination, and its retries since.
    t_wait_dest: float = 0.0
    dest_waits: int = 0
    lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    @property
    def terminal(self) -> bool:
        return self.state in CTX_TERMINAL


@dataclasses.dataclass(frozen=True)
class AwayView:
    """What a transport needs to serve one READY on this context rank."""

    rid: int
    ordinals: np.ndarray
    n_prompt_blocks: int
    last_block_valid: int
    gen_peer: Optional[GenPeer]
    num_writers: int = 1  # generation ranks that fill the shared destination of this context rank
    # Every generation rank whose share this context rank expects (the forward overlap's ranks).
    expected_gen_ranks: Tuple[int, ...] = ()


@dataclasses.dataclass
class GenReturnRecord:
    """Generation side, per rank."""

    rid: int
    ctx_peers: Tuple[CtxPeer, ...]
    n_prompt_tokens: int
    n_prompt_blocks: int
    gen_instance: str
    gen_rank: int
    state: GenState = GenState.TRACKED
    verified: bool = False
    # The cache was suspended, or its prompt pages no longer sit at fa_page_indices: never verified again.
    pages_moved: bool = False
    kv_cache: Any = None  # the parked _KVCache (closed by the core)
    fa_page_indices: Optional[np.ndarray] = None
    fa_digest: int = 0
    answers: Dict[int, Answer] = dataclasses.field(
        default_factory=dict
    )  # ctx instance rank -> answer
    reason: str = ""
    t_sent: float = 0.0
    t_resolved: float = 0.0
    # Counted ``unexpected_quarantine`` (still open past the reuse bound).
    timed_out: bool = False
    # READY left before the request's cache was freed (its last iteration); the cache is parked at the free.
    early: bool = False
    # Early READY only: no later decode step writes the last prompt block (``gen_early_ready``).
    last_block_stable: bool = False
    # A context rank fenced the record while a READY was out (its process ended): the transport's flows of the
    # READY were stopped, since no context rank will serve them.
    flows_stopped: bool = False


@dataclasses.dataclass
class ReturnRequest:
    """Generation -> transport, built at decode end."""

    rid: int
    gen_instance: str
    gen_rank: int
    n_prompt_tokens: int
    n_prompt_blocks: int
    last_block_valid: int
    fa_page_indices: np.ndarray
    fa_digest: int
    ctx_peers: Tuple[CtxPeer, ...]
    reason: str
    # Milliseconds the generation rank still waits for this READY's answers before it aborts the return (0:
    # not announced). Carried in the READY so the context rank stops waiting for a destination in time.
    deadline_ms: int = 0
    # The READY leaves before the request's last decode step (``GenReturnRecord.early``): that step may still
    # write the last prompt block, unless ``last_block_stable``.
    early: bool = False
    last_block_stable: bool = False


@dataclasses.dataclass
class ReturnMeta:
    """Context side, one per (request, generation rank, destination): copy src -> dst."""

    rid: int
    gen_rank: int
    ordinals: np.ndarray
    src_ptrs: np.ndarray  # generation-side addresses (translate through the peer's imported pools)
    dst_ptrs: np.ndarray  # context-side GPU addresses
    sizes: np.ndarray
    gen_device_id: int


def last_block_valid(n_prompt_tokens: int, tokens_per_block: int) -> int:
    """Valid tokens in the last prompt block (``tokens_per_block`` when the prompt fills it)."""
    if n_prompt_tokens <= 0:
        return 0
    rem = n_prompt_tokens % tokens_per_block
    return tokens_per_block if rem == 0 else rem


def held_from(table: Optional[np.ndarray], n_blocks: int) -> int:
    """First ordinal from which ``table`` holds a page (>= 0) for every block up to ``n_blocks``.

    ``n_blocks`` when the last block has no page or the table is shorter than ``n_blocks``.
    """
    if table is None or n_blocks <= 0:
        return max(0, n_blocks)
    t = np.asarray(table, dtype=np.int64)[:n_blocks]
    if t.size < n_blocks:
        return n_blocks
    missing = np.flatnonzero(t < 0)
    return 0 if missing.size == 0 else int(missing[-1]) + 1


def table_digest(table: Optional[np.ndarray]) -> int:
    """A 64-bit digest of one page-index table (both sides compute it the same way)."""
    if table is None:
        return 0
    data = np.ascontiguousarray(np.asarray(table, dtype=np.int64)).tobytes()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


# ---- wire messages --------------------------------------------------------------------------------------


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


def _unpack_str(data: bytes, pos: int) -> Tuple[str, int]:
    (n,) = struct.unpack_from("<H", data, pos)
    pos += 2
    return data[pos : pos + n].decode("utf-8"), pos + n


_READY = struct.Struct(
    "<BQiqiQ"
)  # version, rid, gen_rank, n_prompt_tokens, last_block_valid, fa_digest
# Optional READY trailer after the transport tail: the generation deadline in ms, then a marker. A peer that
# predates it reads the trailer as part of the tail, which every transport reads from its start only.
_READY_EXT = struct.Struct("<IQ")
_READY_EXT_MARK = 0x4B31_4445_4144_4C4E
_ANSWER = struct.Struct("<BQiB")  # version, rid, ctx_rank, answer
_RANKED = struct.Struct("<BQi")  # version, rid, rank (ABORT: gen rank; FENCED: ctx rank)
_DROP = struct.Struct("<BQiB")  # version, rid, gen_rank, reason code

DROP_REASONS = ("unverified", "cancelled", "timeout", "shutdown", "error", "other")


def _check_version(data: bytes) -> None:
    if not data or data[0] != WIRE_VERSION:
        raise ValueError(
            f"KV round trip message version {data[0] if data else None}, expected {WIRE_VERSION}"
        )


def pack_ready(
    rid: int,
    gen_rank: int,
    n_prompt_tokens: int,
    lbv: int,
    fa_digest: int,
    gen_instance: str,
    reply_endpoint: str,
    tail: bytes = b"",
    deadline_ms: int = 0,
) -> bytes:
    """A READY; ``deadline_ms`` > 0 appends the generation deadline trailer after ``tail``."""
    ext = (
        _READY_EXT.pack(min(int(deadline_ms), 0xFFFFFFFF), _READY_EXT_MARK)
        if deadline_ms > 0
        else b""
    )
    return (
        _READY.pack(WIRE_VERSION, rid, gen_rank, n_prompt_tokens, lbv, fa_digest)
        + _pack_str(gen_instance)
        + _pack_str(reply_endpoint)
        + tail
        + ext
    )


def unpack_ready(data: bytes) -> Dict[str, Any]:
    """A READY's fields; ``tail`` excludes the deadline trailer, and ``deadline_ms`` is 0 without one."""
    _check_version(data)
    _, rid, gen_rank, n_prompt_tokens, lbv, fa_digest = _READY.unpack_from(data, 0)
    gen_instance, pos = _unpack_str(data, _READY.size)
    reply_endpoint, pos = _unpack_str(data, pos)
    end = len(data)
    deadline_ms = 0
    if end - pos >= _READY_EXT.size:
        ms, mark = _READY_EXT.unpack_from(data, end - _READY_EXT.size)
        if mark == _READY_EXT_MARK:
            deadline_ms = int(ms)
            end -= _READY_EXT.size
    return dict(
        rid=rid,
        gen_rank=gen_rank,
        n_prompt_tokens=n_prompt_tokens,
        last_block_valid=lbv,
        fa_digest=fa_digest,
        gen_instance=gen_instance,
        reply_endpoint=reply_endpoint,
        tail=data[pos:end],
        deadline_ms=deadline_ms,
    )


def pack_answer(rid: int, ctx_rank: int, answer: Answer) -> bytes:
    return _ANSWER.pack(WIRE_VERSION, rid, ctx_rank, int(answer))


def unpack_answer(data: bytes) -> Tuple[int, int, Answer]:
    _check_version(data)
    _, rid, ctx_rank, answer = _ANSWER.unpack_from(data, 0)
    return rid, ctx_rank, Answer(answer)


def pack_ranked(rid: int, rank: int, gen_instance: str = "", reply_endpoint: str = "") -> bytes:
    """ABORT (generation rank) and FENCED (context rank)."""
    return (
        _RANKED.pack(WIRE_VERSION, rid, rank) + _pack_str(gen_instance) + _pack_str(reply_endpoint)
    )


def unpack_ranked(data: bytes) -> Tuple[int, int, str, str]:
    _check_version(data)
    _, rid, rank = _RANKED.unpack_from(data, 0)
    gen_instance, pos = _unpack_str(data, _RANKED.size)
    reply_endpoint, _ = _unpack_str(data, pos)
    return rid, rank, gen_instance, reply_endpoint


def pack_drop(
    rid: int, gen_rank: int, reason: str, gen_instance: str = "", reply_endpoint: str = ""
) -> bytes:
    code = DROP_REASONS.index(reason) if reason in DROP_REASONS else len(DROP_REASONS) - 1
    return (
        _DROP.pack(WIRE_VERSION, rid, gen_rank, code)
        + _pack_str(gen_instance)
        + _pack_str(reply_endpoint)
    )


def unpack_drop(data: bytes) -> Tuple[int, int, str, str, str]:
    _check_version(data)
    _, rid, gen_rank, code = _DROP.unpack_from(data, 0)
    gen_instance, pos = _unpack_str(data, _DROP.size)
    reply_endpoint, _ = _unpack_str(data, pos)
    reason = DROP_REASONS[code] if code < len(DROP_REASONS) else "other"
    return rid, gen_rank, reason, gen_instance, reply_endpoint


def unserved_fence(msg_type: bytes, payload: bytes, ctx_rank: int) -> Optional[Tuple[str, bytes]]:
    """The FENCED that a context rank without KV round trip sends for a generation rank's READY, DROP or ABORT.

    Such a rank holds no record and no copy of the request's generation pages, so the generation rank may
    close the cache at once. Returns ``(reply endpoint, FENCED payload)``, or None for any other message type
    or a message without a reply endpoint.

    Raises:
        ValueError: the payload has another wire version.
        struct.error: the payload is truncated.
    """
    if msg_type == MSG_READY:
        ready = unpack_ready(payload)
        rid, reply = ready["rid"], ready["reply_endpoint"]
    elif msg_type == MSG_DROP:
        rid, _, _, _, reply = unpack_drop(payload)
    elif msg_type == MSG_ABORT:
        rid, _, _, reply = unpack_ranked(payload)
    else:
        return None
    if not reply:
        return None
    return reply, pack_ranked(rid, int(ctx_rank))


def sorted_unique(values: Sequence[int]) -> np.ndarray:
    return np.unique(np.asarray(values, dtype=np.int64))
