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
"""The KV round trip generation core of one rank, and the answer helper of the registered transports."""

import collections
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np

from .config import KvRoundTripConfig
from .core_common import EXIT_POLL_S, EXIT_WAIT_MARGIN_S, _log, _log_error, _NullWire
from .ledger import GenLedger
from .records import (
    MSG_ABORT,
    MSG_ANSWER,
    MSG_DROP,
    MSG_FENCED,
    Answer,
    CtxPeer,
    GenReturnRecord,
    GenState,
    ReturnRequest,
    last_block_valid,
    pack_answer,
    pack_drop,
    pack_ranked,
    table_digest,
    unpack_answer,
    unpack_ranked,
)


class KvRoundTripGenCore:
    """Generation-server KV round trip core of one rank.

    ``wire.gen_to_ctx(ctx_peer, type, payload)`` sends a core message to a context rank. ``agree(resolved)``
    returns the rids every rank that closes caches in lockstep resolved (the tensor-parallel group; identity for
    one rank or attention DP). ``close(kv_cache)`` closes one parked cache.
    """

    def __init__(
        self,
        config: KvRoundTripConfig,
        transport: Any,
        wire: Any = None,
        *,
        instance_name: str = "",
        instance_rank: int = 0,
        reply_endpoint: str = "",
        tokens_per_block: int = 32,
        slot_bytes: int = 0,
        agree: Optional[Callable[[List[int]], Set[int]]] = None,
        close: Callable[[Any], None] = lambda kv_cache: kv_cache.close(),
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = _log,
        log_error: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self.transport = transport
        self.wire = wire if wire is not None else _NullWire()
        self.instance_name = instance_name
        self.instance_rank = instance_rank
        self.reply_endpoint = reply_endpoint
        self.tokens_per_block = tokens_per_block
        # Bytes of one full-attention page on this rank (held-memory accounting only; 0 = unknown).
        self.slot_bytes = int(slot_bytes)
        self._agree = agree if agree is not None else (lambda r: set(r))
        self._close = close
        self._clock = clock
        self._sleep = sleep
        self._log = log
        self._log_error = log_error or (_log_error if log is _log else log)
        self.ledger = GenLedger()
        self.stats: collections.Counter = collections.Counter()
        self._last_log = clock()
        self.iteration = 0
        self._shut = False
        # Shutdown started (``drain``): no READY is announced any more.
        self._draining = False
        self.transport.bind(None, self)

    # ---- executor thread ----
    def gen_track(
        self,
        rid: int,
        ctx_peers: Sequence[CtxPeer],
        n_prompt_tokens: int,
        fa_table: Optional[np.ndarray],
    ) -> GenReturnRecord:
        """The receive opted into KV round trip (its request info carries ``round_trip_return``): from now until the
        cache is closed the context side may hold no copy of the chain, so every free goes through this core."""
        rec = GenReturnRecord(
            rid=rid,
            ctx_peers=tuple(ctx_peers),
            n_prompt_tokens=int(n_prompt_tokens),
            n_prompt_blocks=-(-int(n_prompt_tokens) // self.tokens_per_block),
            gen_instance=self.instance_name,
            gen_rank=self.instance_rank,
            fa_page_indices=None
            if fa_table is None
            else np.asarray(fa_table, dtype=np.int64).copy(),
            fa_digest=table_digest(fa_table),
        )
        self.ledger.add(rec)
        self.stats["tracked"] += 1
        return rec

    def is_tracked(self, rid: int) -> bool:
        return self.ledger.get(rid) is not None

    def gen_mark_verified(self, rid: int, verified: bool) -> None:
        rec = self.ledger.get(rid)
        if rec is None:
            return
        rec.verified = bool(verified) and not rec.pages_moved

    def gen_note_suspend(self, rid: int) -> bool:
        """Before a tracked request's cache is suspended: suspend / resume rewrite its page indices, so the
        context side's table of the receive no longer names its prompt pages; its free drops the chain.

        Returns False when the pages must stay (a READY went out since ``gen_holds``): the caller does not
        suspend.
        """
        rec = self.ledger.get(rid)
        if rec is None:
            return True
        if rec.state in (GenState.READY_SENT, GenState.ABORT_SENT):
            self.stats["suspend_refused_late"] += 1
            return False
        if rec.state is not GenState.TRACKED:
            return True
        rec.pages_moved = True
        rec.verified = False
        self.stats["suspended_tracked"] += 1
        return True

    def _pages_unchanged(
        self, rec: GenReturnRecord, read_pages: Optional[Callable[[], Optional[np.ndarray]]]
    ) -> bool:
        """Whether the prompt pages still sit where the receive put them (the pages the context side reads).

        ``read_pages()`` returns the cache's current full-attention page indices by block ordinal, or None
        when they cannot be read (counted as moved). Ordinals the receive did not fill (-1) are not compared.
        Without ``read_pages`` nothing is checked.
        """
        if read_pages is None or rec.fa_page_indices is None:
            return True
        want = np.asarray(rec.fa_page_indices, dtype=np.int64)
        got = read_pages()
        if got is not None:
            got = np.asarray(got, dtype=np.int64)[: want.size]
            filled = want >= 0
            if got.size == want.size and np.array_equal(want[filled], got[filled]):
                return True
        self.stats["pages_moved"] += 1
        rec.pages_moved = True
        rec.verified = False
        return False

    def gen_free(
        self,
        rid: int,
        kv_cache: Any,
        reason: str = "finished",
        read_pages: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> bool:
        """Instead of closing a tracked request's cache: park it and return the chain (a verified receive
        whose prompt pages did not move, see ``_pages_unchanged``), or drop it and wait for every context
        rank's fence. Returns False for an untracked request (the caller closes as usual)."""
        rec = self.ledger.get(rid)
        if rec is None:
            return False
        if rec.early and rec.kv_cache is None and rec.state is not GenState.TRACKED:
            # READY left at the request's last iteration: park the cache now; the answers (maybe all in)
            # decide the close at the next step. Its prompt pages are unchanged whatever the free reason.
            rec.kv_cache = kv_cache
            self.stats["parked"] += 1
            self.stats["parked_early"] += 1
            return True
        if rec.state is not GenState.TRACKED:
            return False
        rec.kv_cache = kv_cache
        rec.t_sent = self._clock()
        rec.reason = reason
        returnable = reason in ("finished", "cancelled") and not self._draining
        # Context ranks that answered before any READY fenced the record when their process ended
        # (``KvRoundTripCtxCore.reset(final=True)``): nothing is returned to them, and they are not sent a DROP.
        answered = dict(rec.answers)
        peers_ready = self._peers_ready(rec)
        if (
            returnable
            and not answered
            and peers_ready
            and rec.verified
            and self._pages_unchanged(rec, read_pages)
        ):
            self.stats["parked"] += 1
            self._send_ready(rec, reason)
        else:
            rec.state = GenState.DROP_SENT
            if answered:
                drop_reason = "ctx_gone"
            elif self._draining:
                drop_reason = "shutdown"
            elif not returnable:
                drop_reason = reason
            elif not peers_ready:
                drop_reason = "no_peer"
            else:
                drop_reason = "pages_moved" if rec.pages_moved else "unverified"
            for peer in rec.ctx_peers:
                if peer.instance_rank in answered:
                    continue
                self.wire.gen_to_ctx(
                    peer,
                    MSG_DROP,
                    pack_drop(
                        rid,
                        self.instance_rank,
                        drop_reason,
                        self.instance_name,
                        self.reply_endpoint,
                    ),
                )
            self.stats[f"drops_{drop_reason}"] += 1
        return True

    def _gen_inflight(self, rid: int) -> bool:
        """Whether a copy of the return may still read the request's generation pages; True when the
        transport cannot tell (``ReturnTransport.gen_inflight``)."""
        inflight = getattr(self.transport, "gen_inflight", None)
        return inflight is None or bool(inflight(rid))

    def _unanswered_close(self, rec: GenReturnRecord, now: float) -> bool:
        """Whether a dropped or aborted record whose context ranks did not all answer may close without them.

        Only once the answer deadline passed since the DROP or ABORT, and only when the transport proves that
        nothing of the return still reads the pages: the context side then holds no reader of them, so its
        fence would only confirm that. A context instance that exited never answers.
        """
        if now - rec.t_sent <= self.config.gen_deadline_ms / 1e3:
            return False
        return not self._gen_inflight(rec.rid)

    def _peers_ready(self, rec: GenReturnRecord) -> bool:
        """Whether the transport can serve a READY to every context rank of the record. A transport that
        connects to context ranks itself (return path) cannot before their information arrived; the return is then
        dropped with a DROP to every context rank, so their records end now rather than at the away TTL."""
        ready = getattr(self.transport, "gen_peers_ready", None)
        return ready is None or bool(ready(rec.ctx_peers))

    def _send_ready(self, rec: GenReturnRecord, reason: str) -> None:
        rec.state = GenState.READY_SENT
        req = ReturnRequest(
            rid=rec.rid,
            gen_instance=self.instance_name,
            gen_rank=self.instance_rank,
            n_prompt_tokens=rec.n_prompt_tokens,
            n_prompt_blocks=rec.n_prompt_blocks,
            last_block_valid=last_block_valid(rec.n_prompt_tokens, self.tokens_per_block),
            fa_page_indices=rec.fa_page_indices
            if rec.fa_page_indices is not None
            else np.zeros(0, np.int64),
            fa_digest=rec.fa_digest,
            ctx_peers=rec.ctx_peers,
            reason=reason,
            # ``t_sent`` was just set: the whole deadline is left.
            deadline_ms=int(self.config.gen_deadline_ms),
            early=rec.early,
            last_block_stable=rec.last_block_stable,
        )
        self.transport.gen_submit(req)

    def gen_early_ready(
        self,
        rid: int,
        read_pages: Optional[Callable[[], Optional[np.ndarray]]] = None,
        num_tokens: Optional[int] = None,
    ) -> bool:
        """The request finishes at the next iteration: announce its return now, so the context side copies the
        prompt pages while the last iteration runs and the free at the request's end can close the cache at the
        next step. Only a verified receive whose prompt pages did not move announces (``read_pages`` as in
        ``gen_free``); the free parks the cache (``gen_free``).

        The prompt tokens are not written any more (decode writes only after the prompt), and once the READY is
        out the cache is not suspended (``gen_holds``). A decode step may still write the last prompt block's
        slots past the prompt, unless the block is stable (``last_block_stable``): the prompt fills it, or the
        first position a later step can write is past the block's end. That position is ``num_tokens`` (the
        request's current length, prompt plus generated tokens) less one for the target layers; a drafter that
        writes the cache of accepted tokens one step later trails by at most the tokens of one step, which the
        margin of one block covers. ``num_tokens`` None: not known, not stable.
        """
        rec = self.ledger.get(rid)
        if (
            self._draining
            or rec is None
            or rec.state is not GenState.TRACKED
            or not rec.verified
            or rec.answers
        ):
            return False
        if not self._peers_ready(rec) or not self._pages_unchanged(rec, read_pages):
            return False
        rec.early = True
        end = rec.n_prompt_blocks * self.tokens_per_block
        rec.last_block_stable = rec.n_prompt_tokens == end or (
            num_tokens is not None and int(num_tokens) - 1 - self.tokens_per_block >= end
        )
        rec.t_sent = self._clock()
        rec.reason = "finished"
        self.stats["ready_early"] += 1
        self._send_ready(rec, "finished")
        return True

    def gen_holds(self, rid: int) -> bool:
        """Whether the request's prompt pages must stay where they are: a READY is out and not every context
        rank answered. Such a cache must not be suspended or moved to another tier."""
        rec = self.ledger.get(rid)
        return rec is not None and rec.state in (GenState.READY_SENT, GenState.ABORT_SENT)

    # ---- any thread ----
    def gen_answer(self, rid: int, ctx_rank: int, answer: Answer) -> None:
        if not self.ledger.answer(rid, int(ctx_rank), Answer(answer)):
            self.stats["answers_unknown"] += 1
            return
        self.stats[f"answers_{Answer(answer).name.lower()}"] += 1

    def on_message(self, msg_type: bytes, payload: bytes) -> bool:
        if msg_type == MSG_ANSWER:
            rid, ctx_rank, answer = unpack_answer(payload)
            self.gen_answer(rid, ctx_rank, answer)
            return True
        if msg_type == MSG_FENCED:
            rid, ctx_rank, _, _ = unpack_ranked(payload)
            self.gen_answer(rid, ctx_rank, Answer.FENCED)
            return True
        return False

    # ---- executor thread, every iteration, every rank ----
    def gen_step(self, advance: bool = True) -> List[int]:
        """Resolve, agree and close. Returns the rids closed at this step. ``advance``: this is the first step
        of an executor iteration (the iteration counter moves on)."""
        if advance:
            self.iteration += 1
        now = self._clock()
        resolved: List[int] = []
        unanswered: Set[int] = set()
        for rec in self.ledger.records():
            if rec.state is GenState.CLOSED:
                continue
            if rec.state is GenState.TRACKED:
                continue
            ranks = [p.instance_rank for p in rec.ctx_peers]
            answers = dict(rec.answers)
            if rec.state is GenState.READY_SENT:
                if all(r in answers for r in ranks):
                    if not rec.flows_stopped and any(a is Answer.FENCED for a in answers.values()):
                        # A context rank fenced the record instead of serving the READY (its process ended):
                        # it holds no destination, so the flows still waiting for it are stopped.
                        rec.flows_stopped = True
                        self.transport.gen_abort(rec.rid)
                        self.stats["ready_fenced"] += 1
                    if rec.kv_cache is not None:
                        resolved.append(rec.rid)
                    # else: an early READY whose request has not been freed yet; it closes after its park.
                elif now - rec.t_sent > self.config.gen_deadline_ms / 1e3:
                    self._abort(rec, now, answers)
            else:
                # DROP_SENT: every rank fences; ABORT_SENT: an earlier answer or a fence per rank.
                if rec.state is GenState.DROP_SENT:
                    ok = all(answers.get(r) is Answer.FENCED for r in ranks)
                else:
                    ok = all(r in answers for r in ranks)
                if ok:
                    if rec.kv_cache is not None or not rec.early:
                        resolved.append(rec.rid)
                elif self._unanswered_close(rec, now):
                    if rec.kv_cache is not None or not rec.early:
                        unanswered.add(rec.rid)
                        resolved.append(rec.rid)
                elif now - rec.t_sent > self.config.reuse_after_s and not rec.timed_out:
                    self._unexpected_quarantine(rec, now)
        close = self._agree(resolved)
        closed = []
        for rid in sorted(close):
            rec = self.ledger.remove(rid)
            if rec is None:
                continue
            kv_cache, rec.kv_cache = rec.kv_cache, None
            if kv_cache is not None:
                self._close(kv_cache)
            rec.state = GenState.CLOSED
            closed.append(rid)
            self.stats["closed"] += 1
            if rid in unanswered:
                self.stats["closed_unanswered"] += 1
            self.stats["park_ms_sum"] += int((now - rec.t_sent) * 1e3)
        self._maybe_log()
        return closed

    def _abort(self, rec: GenReturnRecord, now: float, answers: Dict[int, Answer]) -> None:
        """A READY not answered by every context rank: stop its flows and send ABORT to the ranks that did not
        answer; the record then waits for their answer or fence (ABORT_SENT)."""
        rec.state = GenState.ABORT_SENT
        rec.t_sent = now
        self.transport.gen_abort(rec.rid)
        for peer in rec.ctx_peers:
            if peer.instance_rank not in answers:
                self.wire.gen_to_ctx(
                    peer,
                    MSG_ABORT,
                    pack_ranked(
                        rec.rid, self.instance_rank, self.instance_name, self.reply_endpoint
                    ),
                )
        self.stats["aborts"] += 1

    def drain(self) -> None:
        """Process end, before the transports stop: no READY is announced any more, every READY still out is
        aborted, and the return flows are waited for at most W + 1 s (a writer issues nothing past the write
        window W). ``drain_aborts`` counts the aborted READYs, ``drain_inflight`` the records whose flows were
        still in flight when the wait ended (the transport's own exit drain then bounds them)."""
        if self._draining:
            return
        self._draining = True
        now = self._clock()
        out = []
        for rec in self.ledger.records():
            if rec.state is GenState.TRACKED or rec.state is GenState.CLOSED:
                continue
            out.append(rec)
            answers = dict(rec.answers)
            ranks = [p.instance_rank for p in rec.ctx_peers]
            if rec.state is GenState.READY_SENT and not all(r in answers for r in ranks):
                self._abort(rec, now, answers)
                self.stats["drain_aborts"] += 1

        def open_(rec: GenReturnRecord) -> bool:
            # Not answered by every context rank, and a flow of it may still run.
            answers = dict(rec.answers)
            return not all(
                p.instance_rank in answers for p in rec.ctx_peers
            ) and self._gen_inflight(rec.rid)

        wait_s = self.config.gen_deadline_ms / 1e3 + EXIT_WAIT_MARGIN_S
        t0 = self._clock()
        while self._clock() - t0 < wait_s and any(open_(r) for r in out):
            self._sleep(EXIT_POLL_S)
        self.stats["drain_inflight"] += sum(1 for r in out if open_(r))
        self.stats["drain_wait_ms"] += int((self._clock() - t0) * 1e3)

    def _unexpected_quarantine(self, rec: GenReturnRecord, now: float) -> None:
        """A dropped or aborted record still open past the reuse bound: its context ranks never answered and
        the transport still reports a copy in flight (or cannot tell). That cannot happen with a transport whose
        writer bounds its copies; the pages stay parked (never reused) until they resolve or the process ends.
        Counted once per record and logged at ERROR."""
        rec.timed_out = True
        self.stats["unexpected_quarantine"] += 1
        self.stats["unexpected_quarantine_blocks"] += rec.n_prompt_blocks
        n = self.stats["unexpected_quarantine"]
        if n <= 8 or n & (n - 1) == 0:
            self._log_error(
                f"[kv-round-trip-gen] rank={self.instance_rank} rid={rec.rid}: no context answer and a return copy "
                f"still in flight {now - rec.t_sent:.0f} s after the {rec.state.value}; its pages stay parked "
                f"(unexpected_quarantine={n})"
            )

    def num_parked(self) -> int:
        return sum(1 for r in self.ledger.records() if r.kv_cache is not None)

    def shutdown(self) -> None:
        """Process end, after the transports stopped: close every parked cache and forget every record (a
        tracked record's cache is still closed by the caller's normal path)."""
        self._shut = True
        self._log(self.summary_line("final"))
        caches = [rec.kv_cache for rec in self.ledger.records() if rec.kv_cache is not None]
        for rec in self.ledger.records():
            rec.kv_cache = None
            self.ledger.remove(rec.rid)
        for kv_cache in caches:
            try:
                self._close(kv_cache)
            except (RuntimeError, ValueError) as e:
                self._log(f"[kv-round-trip-gen] closing a parked cache at shutdown failed: {e!r}")

    def summary_line(self, tag: str = "") -> str:
        """The ``[kv-round-trip-gen]`` line: the tracked receives and how they closed, the answers, aborts and fence
        timeouts, the drops by reason, and the return path's own summary counters."""
        s = self.stats
        transport_fields = getattr(self.transport, "summary_fields", None)
        return " ".join(
            [
                f"[kv-round-trip-gen]{'[' + tag + ']' if tag else ''} rank={self.instance_rank} it={self.iteration}",
                f"tracked={s['tracked']} parked={s['parked']} parked_now={self.num_parked()} closed={s['closed']}",
                f"answers_none={s['answers_none']} answers_done={s['answers_done']}",
                f"answers_dropped={s['answers_dropped']} answers_fenced={s['answers_fenced']}",
                f"aborts={s['aborts']} unexpected_quarantine={s['unexpected_quarantine']}",
                f"drain_aborts={s['drain_aborts']} drain_inflight={s['drain_inflight']}",
                f"unexpected_quarantine_gb={s['unexpected_quarantine_blocks'] * self.slot_bytes / 1e9:.3f}",
                f"closed_unanswered={s['closed_unanswered']} drops_ctx_gone={s['drops_ctx_gone']}",
                f"ready_early={s['ready_early']} ready_fenced={s['ready_fenced']}",
                f"drops_pages_moved={s['drops_pages_moved']} drops_unverified={s['drops_unverified']}",
                f"drops_no_peer={s['drops_no_peer']} untracked_ctx_off={s['untracked_ctx_off']}",
                f"untracked_peers_not_ready={s['untracked_peers_not_ready']}",
                f"park_ms_mean={(s['park_ms_sum'] / s['closed']) if s['closed'] else 0:.1f}",
            ]
            + ([transport_fields("gen")] if transport_fields is not None else [])
        )

    def _maybe_log(self) -> None:
        if self.config.log_s <= 0:
            return
        now = self._clock()
        if now - self._last_log >= self.config.log_s:
            self._last_log = now
            self._log(self.summary_line())


def ctx_answer(wire: Any, endpoint: str, rid: int, ctx_rank: int, answer: Answer) -> None:
    """Helper for registered transports: send one KV_ROUND_TRIP_RETURN_ANSWER."""
    wire.ctx_to_gen(endpoint, MSG_ANSWER, pack_answer(rid, ctx_rank, answer))
