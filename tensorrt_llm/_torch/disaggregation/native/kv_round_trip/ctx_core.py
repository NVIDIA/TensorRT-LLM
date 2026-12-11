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
"""The KV round trip context core of one rank: its state, the thread-safe calls of the transports and listeners, the
per-iteration step, reset and shutdown, and the summary line. The rest of its methods are grouped by
responsibility in the mixins it inherits (``ctx_release``, ``ctx_group``, ``ctx_budget``, ``ctx_land``,
``ctx_admission``); every one of them runs on this object, under the same record locks and the same
``_worker_lock``."""

import collections
import itertools
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from .config import DEST_WAIT_COPY_MARGIN_MS, KvRoundTripConfig
from .core_common import (
    EXIT_POLL_S,
    EXIT_WAIT_MARGIN_S,
    _debug,
    _debug_logging,
    _empty_pp_report,
    _Hold,
    _log,
    _NullWire,
    _ordinals,
    _Orphan,
)
from .ctx_admission import CtxAdmissionMixin
from .ctx_budget import CtxBudgetMixin
from .ctx_group import CtxGroupMixin
from .ctx_land import CtxLandMixin
from .ctx_release import CtxReleaseMixin
from .ledger import CtxLedger
from .records import (
    MSG_ABORT,
    MSG_DROP,
    AwayRecord,
    AwayView,
    CtxState,
    CtxStatus,
    Lookup,
    unpack_drop,
    unpack_ranked,
)


class KvRoundTripCtxCore(
    CtxReleaseMixin, CtxGroupMixin, CtxBudgetMixin, CtxLandMixin, CtxAdmissionMixin
):
    """Context-server KV round trip core of one rank.

    ``kv`` is the KVCacheManagerV2 adapter (``tokens_per_block``, ``reserve``, ``plan(kv_cache, tag)``,
    ``probe_away(req)``, ``has_room_for_context_tokens(n)``); ``transport`` is a ``ReturnTransport``;
    ``wire`` sends core messages to generation endpoints (``ctx_to_gen(endpoint, type, payload)``).
    ``release_check(rec)`` returns None when the return of ``rec`` can rewrite every page it releases, else
    the reason the rank keeps its copy (counted as ``cancelled_<reason>``). ``dup_keep(rec)`` returns the deepest
    full prompt block count (the chain's own, or one less) at which a request waiting at this context server
    shares the chain's prefix, 0 when none does (``dup_keep``); the first rank of a pipeline (or a
    rank without one) keeps its whole copy when that depth reaches beyond the release's first ordinal.
    ``idle_drop_reattach(rec)`` hands a landed chain tracked by the idle child-chain demotion back to its tracker
    (``keep_away_tail`` ``idle_drop``) and returns the outcome (``absorbed``, ``demoted``,
    ``untracked``, ``none``, ``off``, ``error``). ``log`` writes the summary lines and warnings; ``debug``
    (default: the TensorRT-LLM logger's debug level, when it is on) gets one line per dropped return, land
    with a dropped follower, land that skipped detached blocks, and refresh that found detached blocks.
    """

    def __init__(
        self,
        config: KvRoundTripConfig,
        kv: Any,
        transport: Any,
        wire: Any = None,
        *,
        instance_name: str = "",
        instance_rank: int = 0,
        pp_rank: int = 0,
        pp_size: int = 1,
        tp_size: int = 1,
        tp_allgather: Optional[Callable[[Any], List[Any]]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        meta_builder: Optional[Callable[[AwayRecord, int, Any], Any]] = None,
        idle_drop_reattach: Optional[Callable[[AwayRecord], str]] = None,
        release_check: Optional[Callable[[AwayRecord], Optional[str]]] = None,
        dup_keep: Optional[Callable[[AwayRecord], int]] = None,
        log: Callable[[str], None] = _log,
        debug: Optional[Callable[[str], None]] = None,
    ):
        if tp_size > 1 and pp_size > 1:
            raise ValueError(
                "KV round trip supports a pipeline-only or a tensor-only context server, not both"
            )
        if tp_size > 1 and tp_allgather is None:
            raise ValueError("a tensor-parallel context core needs tp_allgather")
        self.config = config
        self.kv = kv
        self.transport = transport
        self.wire = wire if wire is not None else _NullWire()
        self.instance_name = instance_name
        self.instance_rank = instance_rank
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.tp_size = tp_size
        self._tp_allgather = tp_allgather
        self._clock = clock
        self._sleep = sleep
        self._meta_builder = meta_builder
        self._idle_drop_reattach = idle_drop_reattach
        self._release_check = release_check
        self._dup_keep = dup_keep
        self._log = log
        self._debug = debug if debug is not None else (_debug if _debug_logging() else None)
        self.ledger = CtxLedger()
        self.iteration = 0
        self.stats: collections.Counter = collections.Counter()
        self._tags = itertools.count(1)
        self._done: Dict[int, Any] = {}  # rid -> dest, copies complete, waiting to land
        self._done_first_it: Dict[int, int] = {}
        self._failed: Dict[int, Tuple[Any, str]] = {}  # rid -> (dest, detail), quiesced
        self._orphans: Dict[int, _Orphan] = {}  # dropped record -> what waits for its transport
        # Destinations the reuse bound gave back before the transport reported them: id(dest) -> (rid, dest)
        # (the object is kept, so the id is not reused); their later report is ignored. An entry goes once the
        # transport reports it or holds nothing of its request any more.
        self._timer_released: Dict[int, Tuple[int, Any]] = {}
        self._wait_dest: Set[int] = set()
        self._holds: Dict[int, _Hold] = {}  # request id -> hold
        self._held_once: Set[Tuple[int, int]] = set()  # (request id, record rid) already held
        # request id -> a no-hold decision: the ledger away epoch it was made at, or (epoch, record rid) for a
        # miss that holds once that record's return is under way (see ``_memo_current``)
        self._probe_memo: Dict[int, Union[int, Tuple[int, int]]] = {}
        # request id -> (away-missed tokens counted, record keys its probes met); see ``_count_away_miss``
        self._away_missed: Dict[int, Tuple[int, Set[int]]] = {}
        # Pipeline parallelism: the first rank's decisions and the followers' reports.
        self._pp_release_out: List[Tuple[int, int, int]] = []  # rank 0: (rid, b0, plan blocks)
        self._pp_release_in: Dict[int, Tuple[int, int]] = {}  # follower: rid -> (b0, plan blocks)
        self._pp_report: Dict[str, Any] = _empty_pp_report()
        self._group: Dict[
            int, Dict[int, Any]
        ] = {}  # rank 0: rid -> {stage: b0 | "landed" | "dropped"}, while rank 0 holds the record
        self._recent_finalized: "collections.OrderedDict[int, None]" = collections.OrderedDict()
        self._follower_gpu_used = 0
        # keep_away_tail ``touch``: the first rank's land outcomes for the followers (rid, first
        # released ordinal, plan blocks; ordinal -1: no land, forget the chain), and a follower's handles of the
        # chains it kept or landed, waiting for that outcome (rid -> (handle, park time)), and the rids whose
        # outcome arrived while nothing was parked for them (a later park would never be answered).
        self._pp_touch_out: List[Tuple[int, int, int]] = []
        self._touch_parked: "collections.OrderedDict[int, Tuple[Any, float]]" = (
            collections.OrderedDict()
        )
        self._touch_answered: "collections.OrderedDict[int, None]" = collections.OrderedDict()
        # Requests the probe time budget held in the last admission pass (probed in this one without it).
        self._budget_deferred: Set[int] = set()
        # Transport-thread allocations (worker_alloc): only without tensor parallelism, where every
        # rank schedules on its own state; the budget's unused part is charged to the admission room.
        self.worker_alloc = bool(config.worker_alloc) and tp_size == 1
        self._worker_lock = threading.Lock()
        self._worker_used = 0
        self._worker_dests: Dict[int, Tuple[Any, int]] = {}  # id(dest) -> (dest, slots charged)
        # Pipeline follower: destinations of the executor's GPU rung, charged to its GPU return budget until they
        # leave the core (id(dest) -> (dest, slots)).
        self._follower_dests: Dict[int, Tuple[Any, int]] = {}
        # dest_wait_ms: wall-clock bounded, so only where every rank decides on its own state.
        self.dest_wait_on = int(config.dest_wait_ms) > 0 and tp_size == 1
        gen_default = KvRoundTripConfig.__dataclass_fields__["gen_deadline_ms"].default
        if self.dest_wait_on and int(config.dest_wait_ms) >= gen_default:
            self._log(
                f"[kv-round-trip] dest_wait_ms={config.dest_wait_ms} is not below the generation side's "
                f"gen_deadline_ms={gen_default}: a return waits at most until "
                f"{DEST_WAIT_COPY_MARGIN_MS} ms before the deadline its READY announces, and a generation "
                "server that announces none aborts returns still waiting"
            )
        self._last_log = clock()
        self._shut = False
        self.transport.bind(self, None)

    # ---- small helpers ----
    @property
    def tokens_per_block(self) -> int:
        return int(self.kv.tokens_per_block)

    @property
    def is_pp_follower(self) -> bool:
        return self.pp_size > 1 and self.pp_rank > 0

    @property
    def is_pp_leader(self) -> bool:
        return self.pp_size > 1 and self.pp_rank == 0

    def _view_state(self, rec: AwayRecord) -> CtxState:
        if self.tp_size > 1 and rec.agreed_state is not None:
            return rec.agreed_state
        return rec.state

    # ------------------------------------------------------------------------------------------------------
    # Thread-safe API for transports and listeners
    # ------------------------------------------------------------------------------------------------------

    def ctx_away_lookup(
        self, gen_instance: str, rid: int, gen_rank: int, fa_digest: int, gen_deadline_ms: int = 0
    ):
        """Transport thread: the READY of ``gen_rank`` for ``rid``. ``gen_deadline_ms``: the milliseconds that
        generation rank still waits for its answer (0: not announced); a return waiting for a destination stops
        waiting in time for the earliest such deadline (``_keep_waiting``)."""
        rec = self.ledger.get(rid)
        if rec is None:
            self.stats["ready_no_record"] += 1
            return Lookup.NONE
        post = None
        with rec.lock:
            st = rec.state
            if gen_instance and rec.gen_instance and gen_instance != rec.gen_instance:
                return Lookup.NONE
            if st in (CtxState.PLANNED, CtxState.RELEASE_PENDING):
                # The return raced the release: keep this rank's copy, the generation side frees its own.
                rec.state = CtxState.CANCELLED
                rec.detail = "ready_before_release"
                post = ("cancelled", rid)
                result = Lookup.NONE
            elif st is CtxState.RELEASING:
                return Lookup.BUSY
            elif rec.terminal or gen_rank in rec.gen_dropped:
                return Lookup.NONE
            elif rec.abort_issued or rec.gen_dropped:
                # Another generation rank dropped or aborted, or a digest was rejected: the returns of this
                # record are being stopped, so no writer may start on its destination.
                self.stats["ready_after_stop"] += 1
                return Lookup.REJECT
            else:
                peer = rec.gen_peers.get(gen_rank)
                if peer is None:
                    return Lookup.NONE
                if fa_digest and peer.fa_digest and fa_digest != peer.fa_digest:
                    rec.detail = "digest_mismatch"
                    rec.abort_issued = True
                    post = ("reject", rid)
                    result = Lookup.REJECT
                else:
                    if st is CtxState.AWAY:
                        rec.state = CtxState.RETURNING
                        rec.t_ready = self._clock()
                    # Every writer that can store into the record's destination got a view no later than this.
                    rec.t_view = self._clock()
                    if gen_deadline_ms > 0:
                        at = self._clock() + gen_deadline_ms / 1e3
                        if not rec.gen_deadline_at or at < rec.gen_deadline_at:
                            rec.gen_deadline_at = at
                    rec.ready_ranks.add(gen_rank)
                    result = AwayView(
                        rid=rid,
                        ordinals=rec.away_ordinals,
                        n_prompt_blocks=rec.n_prompt_blocks,
                        last_block_valid=rec.last_block_valid,
                        gen_peer=peer,
                        num_writers=len(rec.gen_peers),
                        expected_gen_ranks=tuple(sorted(rec.gen_peers)),
                    )
        if post is not None:
            self.ledger.post(*post)
        self.ledger.bump()
        return result

    def ctx_transport_error(self, rid: int, detail: str) -> None:
        """Transport thread: serving a READY of ``rid`` failed and its writer was answered DROPPED without a
        destination held. The chain is abandoned once nothing of the request is in flight."""
        self.ledger.post("transport_error", rid, detail)

    def ctx_peer_gone(self, gen_instance: str, gen_rank: int, reason: str) -> None:
        """Transport thread: generation rank ``gen_rank`` of ``gen_instance`` is gone (``reason``: silent, a
        restart, a new session, a goodbye). Its records end at the next step as misses; a destination one of them
        handed out is reused only once the transport reports it or the reuse bound passes, never at the
        verdict (a write of the old process may still land)."""
        self.ledger.post("peer_gone", gen_instance, int(gen_rank), reason)

    def ctx_request_destination(self, rid: int, ordinals: Sequence[int]) -> None:
        rec = self.ledger.get(rid)
        if rec is None:
            return
        with rec.lock:
            if rec.dest is not None or rec.wait_dest:
                return
            rec.wait_dest = True
            rec.wait_dest_ordinals = _ordinals(ordinals)
        self.ledger.post("wait_dest", rid)

    def ctx_build_return_meta(self, rid: int, gen_rank: int, dest: Any):
        if self._meta_builder is None:
            raise NotImplementedError("this context core has no return-meta builder")
        rec = self.ledger.get(rid)
        if rec is None:
            raise KeyError(rid)
        return self._meta_builder(rec, gen_rank, dest)

    def on_message(self, msg_type: bytes, payload: bytes) -> bool:
        """Listener thread: a core message from a generation rank. Returns whether it was consumed."""
        if msg_type == MSG_DROP:
            rid, gen_rank, reason, _gen_instance, reply = unpack_drop(payload)
            self.ledger.post("gen_drop", rid, gen_rank, reason, reply)
            return True
        if msg_type == MSG_ABORT:
            rid, gen_rank, _gen_instance, reply = unpack_ranked(payload)
            self.ledger.post("gen_drop", rid, gen_rank, "abort", reply)
            return True
        return False

    # ------------------------------------------------------------------------------------------------------
    # Executor thread: the KV round trip step
    # ------------------------------------------------------------------------------------------------------

    def ctx_step(self) -> None:
        """Once per iteration, before the scheduler pass (and, on a pipeline follower, before its admission
        snapshot)."""
        if self._shut:
            return
        self.iteration += 1
        t0 = time.perf_counter()
        self._handle_events(self.ledger.drain_events())
        for rid, status, dest, detail in self._take_reports():
            if status == CtxStatus.DONE:
                rec = self.ledger.get(rid)
                if rec is not None and not rec.t_done:
                    rec.t_done = self._clock()
                if rid in self._done:
                    if dest is not self._done[rid]:
                        self._give_back(dest)  # a second report: keep the first destination
                    continue
                self._done[rid] = dest
                self._done_first_it.setdefault(rid, self.iteration)
            else:
                old_dest, old_detail = self._failed.get(rid, (None, ""))
                if old_dest is None and (dest is not None or rid not in self._failed):
                    # The first reason stands, except that an unfenced report always names the destination unfenced.
                    keep = old_detail and detail != "unfenced"
                    self._failed[rid] = (dest, old_detail if keep else (detail or "failed"))
                elif dest is not None and dest is not old_dest:
                    self._release_dest(dest, detail)
        self._settle_orphans()
        self._expire_dests()
        self._expire_parked()
        ttl = self._expire()
        land, abandon, alloc = self._agree(ttl)
        budget = self.config.land_budget_pages
        for rid in land:
            rec = self.ledger.get(rid)
            if rec is None:
                self._give_back(self._done.pop(rid, None))
                continue
            if budget <= 0:
                break
            dest = self._done.pop(rid)
            self._done_first_it.pop(rid, None)
            if self.config.group_drop and self.is_pp_leader and self._follower_dropped(rid):
                # A copy the stages cannot reuse together: it goes back instead of landing.
                self._abandon(rec, "group_dropped", dest)
                continue
            budget -= max(1, int(getattr(dest, "num_slots", 1)))
            self._land(rec, dest)
        for rid, detail in abandon:
            rec = self.ledger.get(rid)
            dest, fdetail = self._failed.pop(rid, (None, detail))
            if rec is None:
                self._release_dest(dest, fdetail)
                continue
            self._abandon(rec, fdetail if fdetail else detail, dest)
        for rid in alloc:
            rec = self.ledger.get(rid)
            if rec is not None:
                self._fallback(rec)
            else:
                self.transport.ctx_reject(rid, "no_record")
        self._fence_drops()
        self._expire_holds()
        reserve = self.kv.reserve
        if reserve is not None:
            self.stats["refilled_slots"] += max(0, int(reserve.refill()))
        dt = (time.perf_counter() - t0) * 1e3
        self.stats["step_ms_max_x1000"] = max(self.stats["step_ms_max_x1000"], int(dt * 1000))
        self._maybe_log()

    # ------------------------------------------------------------------------------------------------------
    # Accounting, reset, shutdown
    # ------------------------------------------------------------------------------------------------------

    def has_inflight(self) -> bool:
        return len(self.ledger) > 0 or bool(self._orphans)

    def reset(self, final: bool = False) -> None:
        """Before the reuse state is cleared: stop every return and drop every record.

        Destinations the transport already reported go back first. A destination still handed out to the
        transport waits as an orphan until the transport lets go of it, or until its reuse bound (the timer
        runs on in ``ctx_step`` whatever the transport does). At shutdown (``final``) one still held stays out
        of use (``orphans_at_exit``). At shutdown every generation rank of a dropped record is also sent FENCED
        once nothing of the request is in flight here, so that it closes its cache instead of waiting for an
        answer from a process that is gone; then the transport tells its generation peers that this process is
        leaving (``ctx_gone``), and the orphans are waited for at most W + 1 s (their writers stop issuing at the
        write window W) before what is still held is left out of use.
        """
        for rid in sorted(self._done):
            self._give_back(self._done.pop(rid))
        self._done_first_it.clear()
        for rid in sorted(self._failed):
            dest, detail = self._failed.pop(rid)
            self._release_dest(dest, detail)
        for rec in self.ledger.records():
            self.transport.ctx_abort(rec.rid)
        unfenced = set()
        for rid, status, dest, detail in self._take_reports():
            if status == CtxStatus.DONE:
                self._give_back(dest)
            else:
                self._release_dest(dest, detail)
                if detail == "unfenced":
                    unfenced.add(rid)
        for rec in self.ledger.records():
            self._abandon(rec, "unfenced" if rec.rid in unfenced else "reset", fence_all=final)
        if final:
            self.transport.ctx_gone()
            self._exit_wait(self.config.gen_deadline_ms / 1e3 + EXIT_WAIT_MARGIN_S)
            self._settle_orphans(final=True)
        self._wait_dest.clear()
        self._pp_release_out.clear()
        self._pp_release_in.clear()
        self._pp_report = _empty_pp_report()
        self._group.clear()
        self._budget_deferred.clear()
        self._holds.clear()
        self._probe_memo.clear()
        self._away_missed.clear()
        self._held_once.clear()
        self._pp_touch_out.clear()
        for rid in list(self._touch_parked):
            self._drop_parked(rid)
        self._touch_answered.clear()

    def _exit_wait(self, wait_s: float) -> None:
        """Shutdown: take the transport's reports and settle the orphans until none is left or ``wait_s``
        passed (``exit_wait_ms``)."""
        t0 = self._clock()
        while self._orphans and self._clock() - t0 < wait_s:
            self._sleep(EXIT_POLL_S)
            self._take_reports()
            self._settle_orphans()
        self.stats["exit_wait_ms"] += int((self._clock() - t0) * 1e3)

    def shutdown(self) -> None:
        """Process end: drop every record with its exit fences, announce the exit, wait for the orphans (bounded,
        ``reset(final=True)``), then log the final summary line."""
        if self._shut:
            return
        self.reset(final=True)
        self._shut = True
        self._log(self.summary_line("final"))

    def summary_line(self, tag: str = "") -> str:
        """The ``[kv-round-trip-ctx]`` line: the hand-offs and their outcomes, the holds and misses at admission, what
        is kept out of reuse, and the return path's own summary counters (``ReturnTransport.summary_fields``)."""
        s = self.stats
        reserve = self.kv.reserve
        rs = reserve.stats() if reserve is not None else {}
        share = s["released_tokens"] / s["prompt_tokens"] if s["prompt_tokens"] else 0.0
        cancelled = sum(v for k, v in s.items() if k.startswith("cancelled_"))
        fields = [
            f"[kv-round-trip-ctx]{'[' + tag + ']' if tag else ''} rank={self.instance_rank} "
            f"pp={self.pp_rank}/{self.pp_size}",
            f"it={self.iteration} records={len(self.ledger)}",
            f"plans={s['plans']} released_reqs={s['released_reqs']} released_tokens={s['released_tokens']}",
            f"release_share={share:.3f} cancelled={cancelled} ready_before_release={s['ready_before_release']}",
            f"kept_dup_waiting={s['kept_dup_waiting']}",
            f"landed={s['returns_landed']} partial={s['returns_partial']} dropped={s['returns_dropped']}",
            f"dropped_orphan={s['dropped_orphan']}",
            f"holds_return={s['holds_return']} away_miss_tokens={s['away_miss_tokens']}",
            f"away_miss_requests={s['away_miss_requests']}",
            f"transport_errors={s['transport_errors']} ctx_role_failed={s['ctx_role_failed']}",
            f"orphans={len(self._orphans)} orphans_timer_released={s['orphans_timer_released']}",
            f"dest_timeouts={s['dest_timeouts']} timer_released_slots={s['timer_released_slots']}",
            f"reports_after_timer={s['reports_after_timer']} orphans_at_exit={s['orphans_at_exit']}",
            f"exit_wait_ms={s['exit_wait_ms']}",
            f"gen_gone_records={s['gen_gone_records']} exit_fences={s['exit_fences']}",
            f"reserve_owned={rs.get('owned', 0)} reserve_free={rs.get('free', 0)}",
        ]
        transport_fields = getattr(self.transport, "summary_fields", None)
        if transport_fields is not None:
            fields.append(transport_fields("ctx"))
        return " ".join(fields)

    def _maybe_log(self) -> None:
        if self.config.log_s <= 0:
            return
        now = self._clock()
        if now - self._last_log >= self.config.log_s:
            self._last_log = now
            self._log(self.summary_line())
