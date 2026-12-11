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
"""``KvRoundTripCtxCore`` methods of the executor step that take the transport's reports and end a return: land,
give back, abandon, orphans and the reuse bound, fences, and the events posted by other threads."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core_common import _min_end, _Orphan
from .records import MSG_FENCED, AwayRecord, CtxState, CtxStatus, pack_ranked


class CtxLandMixin:
    """Reports, lands, abandons, orphans and fences of ``KvRoundTripCtxCore`` (see ``ctx_core``); state lives on the
    core."""

    def _take_reports(self) -> List[Tuple[int, CtxStatus, Any, str]]:
        """Poll the transport and return the reports of live records, marking their destinations reported.

        A reported destination is quiesced: the destination of a record that is gone is released here, and an
        orphan's destination is no longer waited for.
        """
        out = []
        for rid, status, dest, detail in self.transport.ctx_poll():
            if dest is not None and self._timer_released.get(id(dest), (None, None))[1] is dest:
                # The reuse bound already gave this destination back: the report changes nothing.
                del self._timer_released[id(dest)]
                self.stats["reports_after_timer"] += 1
                orphan = self._orphans.get(rid)
                if orphan is not None and orphan.dest is dest:
                    orphan.dest = None
                continue
            orphan = self._orphans.get(rid)
            if orphan is not None:
                if dest is not None and dest is orphan.dest:
                    orphan.dest = None
                if detail == "unfenced":
                    orphan.withhold_fences = True
            rec = self.ledger.get(rid)
            if rec is None:
                if status == CtxStatus.DONE:
                    self._give_back(dest)
                else:
                    self._release_dest(dest, detail)
                self.stats["reports_after_drop"] += 1
                continue
            with rec.lock:
                if dest is not None and dest is rec.dest:
                    rec.dest_reported = True
                if status == CtxStatus.DONE:
                    rec.done_reported = True
            out.append((rid, status, dest, detail))
        return out

    def _reuse_bound(self, rec: AwayRecord, fallback: float) -> float:
        """Clock time after which no writer of ``rec``'s destination can store into it (its last view, or
        ``fallback`` for a record that never had one, plus ``reuse_after_s``)."""
        return (rec.t_view or fallback) + self.config.reuse_after_s

    def _settle_orphans(self, final: bool = False) -> None:
        """Release what dropped records left behind once their transport lets go of the request, or at the
        reuse bound whatever the transport does (it may have stopped, or its writer be gone). ``final``
        (the process ends): an orphan the transport still holds is left as it is (counted
        ``orphans_at_exit``): the process does not wait for the bound."""
        now = self._clock()
        for rid in sorted(self._orphans):
            orphan = self._orphans[rid]
            if not self.transport.ctx_inflight(rid):
                self._give_back(orphan.dest)
                self._send_fences(rid, orphan.fences, orphan.withhold_fences)
                del self._orphans[rid]
                self.stats["orphans_settled"] += 1
            elif now >= orphan.t_bound:
                self._timer_release(rid, orphan.dest)
                self._send_fences(rid, orphan.fences, False)
                del self._orphans[rid]
                self.stats["orphans_timer_released"] += 1
            elif final:
                self.stats["orphans_at_exit"] += 1
                self.stats["fences_withheld"] += len(orphan.fences)
                del self._orphans[rid]
        for key, (rid, _dest) in list(self._timer_released.items()):
            if final or not self.transport.ctx_inflight(rid):
                # Nothing of the request is held by the transport any more: no report of it can follow.
                del self._timer_released[key]

    def _timer_release(self, rid: int, dest: Any) -> None:
        """The reuse bound passed for a destination the transport has not reported: it goes back now, and the
        transport's later report of it is ignored."""
        if dest is None:
            return
        self.stats["timer_released_slots"] += int(getattr(dest, "num_slots", 0))
        self._timer_released[id(dest)] = (rid, dest)
        self._give_back(dest)

    def _expire_dests(self) -> None:
        """A live record whose destination the transport has not reported by the reuse bound (its engine
        stopped, or its group never completes): the record is abandoned (``dest_timeout``); its destination
        then goes back through the orphan timer, which has already passed."""
        now = self._clock()
        for rec in self.ledger.records():
            with rec.lock:
                due = (
                    rec.dest is not None
                    and not rec.dest_reported
                    and not rec.terminal
                    and now >= self._reuse_bound(rec, now)
                )
                if due:
                    rec.abort_issued = True
            if due and rec.rid not in self._failed:
                self.stats["dest_timeouts"] += 1
                self._failed[rec.rid] = (None, "dest_timeout")

    def _send_fences(self, rid: int, fences: Sequence[Tuple[int, str]], withhold: bool) -> None:
        if withhold:
            # The transport could not prove its writers stopped reading the generation pages: no fence; the
            # generation side closes once its own engine proves nothing is in flight.
            self.stats["fences_withheld"] += len(fences)
            return
        for _gen_rank, reply in fences:
            self.wire.ctx_to_gen(reply, MSG_FENCED, pack_ranked(rid, self.instance_rank))
            self.stats["fenced"] += 1

    def _handle_events(self, events: List[Tuple[Any, ...]]) -> None:
        for ev in events:
            kind = ev[0]
            if kind == "wait_dest":
                self._wait_dest.add(ev[1])
            elif kind == "cancelled":
                rec = self.ledger.get(ev[1])
                if rec is not None:
                    self.stats["ready_before_release"] += 1
                    self._finish_cancelled(rec, "ready_before_release")
            elif kind == "reject":
                rec = self.ledger.get(ev[1])
                if rec is not None:
                    self.stats["digest_rejects"] += 1
                    self.transport.ctx_abort(ev[1])
                    self._failed.setdefault(ev[1], (None, "digest_mismatch"))
            elif kind == "transport_error":
                rec = self.ledger.get(ev[1])
                if rec is not None:
                    self.stats["transport_errors"] += 1
                    with rec.lock:
                        rec.abort_issued = True
                    self.transport.ctx_abort(ev[1])
                    self._failed.setdefault(ev[1], (None, ev[2]))
            elif kind == "gen_drop":
                _, rid, gen_rank, reason, reply = ev
                rec = self.ledger.get(rid)
                if rec is None:
                    # Nothing of this request can touch the generation pages here.
                    self.wire.ctx_to_gen(reply, MSG_FENCED, pack_ranked(rid, self.instance_rank))
                    self.stats["fenced_unknown"] += 1
                    continue
                with rec.lock:
                    rec.gen_dropped[gen_rank] = (reason, reply)
                    issue_abort = not rec.abort_issued and not rec.done_reported
                    rec.abort_issued = rec.abort_issued or issue_abort
                self.stats[f"gen_{'abort' if reason == 'abort' else 'drop'}"] += 1
                if issue_abort:
                    self.transport.ctx_abort(rid)
            elif kind == "peer_gone":
                self._on_peer_gone(*ev[1:])

    def _on_peer_gone(self, gen_instance: str, gen_rank: int, reason: str) -> None:
        """Every record of a generation rank that is gone ends as a miss: one away or returning is abandoned
        (its destination, if handed out, waits as an orphan for the transport's report or the reuse bound); one
        not released yet keeps its copy. A record whose copy already completed still lands."""
        self.stats[f"peer_gone_{reason}"] += 1
        for rec in self.ledger.records():
            with rec.lock:
                if rec.terminal or gen_rank not in rec.gen_peers:
                    continue
                if gen_instance and rec.gen_instance and rec.gen_instance != gen_instance:
                    continue
                rec.gen_gone = True
                if rec.done_reported or rec.rid in self._done:
                    continue
                if rec.state not in (CtxState.AWAY, CtxState.RETURNING):
                    continue  # kept at the release (``_do_release``)
                rec.abort_issued = True
            self.stats["gen_gone_records"] += 1
            self.transport.ctx_abort(rec.rid)
            self._failed.setdefault(rec.rid, (None, "gen_gone"))

    def _expire(self) -> List[int]:
        """AWAY records older than the TTL (the generation side was lost)."""
        now = self._clock()
        out = []
        for rec in self.ledger.records():
            with rec.lock:
                if rec.state is CtxState.AWAY and now - rec.t_release > self.config.away_ttl_s:
                    out.append(rec.rid)
        return out

    def _land(self, rec: AwayRecord, dest: Any) -> None:
        if self.is_pp_leader and not self._followers_settled(rec.rid):
            # The bound of ``_agree`` passed with some follower still away.
            self.stats["land_bound_unsettled"] += 1
        self._worker_settle(dest)
        lbv = rec.last_block_valid if rec.handle.num_blocks == rec.n_prompt_blocks else -1
        res = rec.handle.land(dest, None, lbv, self.kv.reserve)
        landed = int(res.get("landed", 0))
        self.stats["landed_blocks"] += landed
        self.stats["land_skipped_orphan"] += int(res.get("skipped_orphan", 0))
        self.stats["land_skipped_not_away"] += int(res.get("skipped_not_away", 0))
        self.stats["land_skipped_last_block"] += int(res.get("skipped_last_block", 0))
        self.stats["land_refreshed_window_pages"] += int(res.get("refreshed_pages", 0))
        # A follower's GPU-rung share of this destination was freed by ``_worker_settle`` above: the land moves
        # the slots out of the destination, so its ``num_slots`` reads 0 from here on.
        if int(res.get("still_away", 0)) > 0:
            rec.handle.abandon()
            final, key = CtxState.PARTIAL, "returns_partial"
        elif landed == 0:
            final, key = CtxState.DROPPED, "dropped_orphan"
        else:
            final, key = CtxState.LANDED, "returns_landed"
        with rec.lock:
            held = rec.dest if rec.dest is not dest and not rec.dest_reported else None
            rec.state = final
            rec.dest = None
        if held is not None:
            # Not the destination the transport reported complete: reused only once it lets go of it.
            now = self._clock()
            self._orphans[rec.rid] = _Orphan(
                rec, held, [], now, t_bound=self._reuse_bound(rec, now)
            )
            self.stats["orphaned_dests"] += 1
        self.stats[key] += 1
        if self.is_pp_follower:
            self._pp_report["terminal"][rec.rid] = (
                "landed" if final is not CtxState.DROPPED else "dropped"
            )
        if self.is_pp_leader:
            self._note_dropped_followers(rec, landed)
        attached_end = _min_end(
            rec.refresh_attached_end, self._attached_end(rec, rec.away_ordinals, res)
        )
        self._after_chain_landed(rec, landed > 0, attached_end)
        self._finalize(rec)

    def _note_dropped_followers(
        self, rec: AwayRecord, landed: int, view: Optional[Dict[int, Any]] = None
    ) -> None:
        """First rank: this land leaves the followers that dropped the chain without it (counted; a debug
        line). ``view``: the group view taken before a land that finalized the record."""
        if view is None:
            view = self._group.get(rec.rid, {})
        stages = sorted(st for st, v in view.items() if st > 0 and v == "dropped")
        if not stages or landed <= 0:
            return
        self.stats["land_with_dropped_follower"] += 1
        self.stats["land_with_dropped_follower_blocks"] += landed
        if self._debug is not None:
            self._debug(
                f"[kv-round-trip-land-dropped-follower] rank={self.instance_rank} rid={rec.rid} "
                f"landed_blocks={landed} away_blocks={rec.num_away_blocks} b0={rec.b0} "
                f"dropped_stages={','.join(str(st) for st in stages)} "
                f"n={self.stats['land_with_dropped_follower']}"
            )

    def _after_chain_landed(
        self, rec: AwayRecord, landed: bool, attached_end: Optional[int] = None
    ) -> None:
        """``keep_away_tail`` after a record's return landed (``landed``: some block of it
        landed): ``idle_drop`` re-attaches the idle child-chain demotion, ``touch`` parks a follower's handle for the
        first rank's outcome, and the first rank sends that outcome.

        ``attached_end``: an upper bound of the end of this rank's attached prefix (``_attached_end``, and the
        destination refresh's ``refresh_attached_end``; None: no block was found detached); the first rank's
        outcome then covers only the blocks below it."""
        if landed and self._idle_drop_reattach is not None and rec.idle_drop_from_block is not None:
            outcome = self._idle_drop_reattach(rec)
            self.stats[f"idle_drop_reattach_{outcome}"] += 1
            if outcome in ("absorbed", "demoted"):
                self.stats["idle_drop_reattached"] += 1
        if not self.config.group_touch_on:
            return
        if self.is_pp_follower and landed:
            # The first rank lands last: age this copy again from its land.
            self._park_for_touch(rec)
        if self.is_pp_leader:
            plan_blocks = int((rec.release_result or {}).get("plan_blocks", rec.n_prompt_blocks))
            if landed and attached_end is not None and attached_end < plan_blocks:
                self.stats["touch_trimmed"] += 1
                self.stats["touch_trimmed_blocks"] += plan_blocks - attached_end
                plan_blocks = attached_end
            self._pp_touch_out.append((rec.rid, rec.b0 if landed else -1, plan_blocks))

    def _attached_end(self, rec: AwayRecord, away: Any, result: Dict[str, Any]) -> Optional[int]:
        """An upper bound of the end of this rank's attached prefix after a land, or None when the land skipped
        no block as detached.

        ``away``: the away ordinals of the land's destination. ``land`` skips as orphans the destination's away
        ordinals at or past the handle's attached prefix, so they are the highest ``skipped_orphan`` of them,
        and the lowest of those is at or past the attached end. The attached prefix can end lower, at a block
        that is in the released range but not in the destination (one a commit of another request shared), so
        the result is a bound, not the exact end. A ``[kv-round-trip-land-orphan]`` debug line per such land."""
        orphans = int(result.get("skipped_orphan", 0))
        if orphans <= 0:
            return None
        end = None
        ords = np.sort(np.asarray(away if away is not None else (), dtype=np.int64))
        if orphans <= ords.size:
            end = int(ords[ords.size - orphans])
        if self._debug is not None:
            idle_drop_from = (
                rec.idle_drop_from_block if rec.idle_drop_from_block is not None else -1
            )
            self._debug(
                f"[kv-round-trip-land-orphan] rank={self.instance_rank} pp={self.pp_rank}/{self.pp_size} rid={rec.rid} "
                f"state={rec.state.value} skipped_orphan={orphans} "
                f"attached_end={end if end is not None else -1} b0={rec.b0} "
                f"away_blocks={rec.num_away_blocks} prompt_blocks={rec.n_prompt_blocks} "
                f"landed={int(result.get('landed', 0))} "
                f"idle_drop_from_block={idle_drop_from} it_release={rec.it_release} it={self.iteration}"
            )
        return end

    def _release_dest(self, dest: Any, detail: str) -> None:
        """A destination nothing writes any more goes back to the reserve. A transport reports one only once
        no store of it can land (``unfenced``: past its writers' lifetime bound), so every detail is reused
        at once."""
        self._worker_settle(dest)
        reserve = self.kv.reserve
        if dest is None or reserve is None or int(getattr(dest, "num_slots", 0)) == 0:
            return
        if detail == "unfenced":
            self.stats["unfenced_slots"] += int(dest.num_slots)
        reserve.give_back(dest)

    def _give_back(self, dest: Any) -> None:
        self._release_dest(dest, "")

    def _abandon(
        self, rec: AwayRecord, detail: str, dest: Any = None, *, fence_all: bool = False
    ) -> None:
        """Drop a record. ``dest`` is a destination the transport reported for it (quiesced).

        The record goes terminal under its lock before anything is released, so no transport thread can take
        its destination from then on. The destination it had handed out is reused only once it was reported
        or the transport reports nothing in flight; otherwise it waits as an orphan, with the fences still
        owed to the generation ranks that dropped. ``fence_all`` (the process ends) owes a fence to every
        generation rank of the record, so that each one closes its cache instead of waiting for an answer.
        """
        with rec.lock:
            terminal = rec.terminal
        if terminal:
            # Cancelled (or landed) but not finalized yet: no destination was handed out for it.
            if rec.state is CtxState.CANCELLED:
                self._finish_cancelled(rec, rec.detail or "cancelled")
            else:
                self._finalize(rec)
            return
        with rec.lock:
            state = rec.state
            held, reported = rec.dest, rec.dest_reported
            rec.dest = None
            rec.state = CtxState.DROPPED
            rec.detail = detail
            fences = [
                (g, reply) for g, (_, reply) in rec.gen_dropped.items() if g not in rec.fenced_ranks
            ]
            if fence_all:
                exit_fences = [
                    (g, peer.endpoint)
                    for g, peer in sorted(rec.gen_peers.items())
                    if peer.endpoint and g not in rec.fenced_ranks and g not in rec.gen_dropped
                ]
                fences += exit_fences
                self.stats["exit_fences"] += len(exit_fences)
            rec.fenced_ranks.update(g for g, _ in fences)
        self._release_dest(dest, detail)
        # A destination that was reported belongs to whoever took the report (``_done`` / ``_failed``).
        handed_out = held if held is not None and held is not dest and not reported else None
        if state in (CtxState.AWAY, CtxState.RETURNING):
            rec.handle.abandon()
        elif state in (CtxState.PLANNED, CtxState.RELEASE_PENDING):
            try:
                rec.handle.release()
            except (RuntimeError, ValueError):
                pass
        self.stats["returns_dropped"] += 1
        self.stats[f"dropped_{detail}"] += 1
        if self._debug is not None and detail != "reset":
            self._debug(self._drop_event(rec, detail, state))
        if self.is_pp_follower:
            self._pp_report["terminal"][rec.rid] = "dropped"
        if self.is_pp_leader and self.config.group_touch_on:
            self._pp_touch_out.append((rec.rid, -1, 0))
        self._finalize(rec)
        withhold = detail == "unfenced"
        if handed_out is None and not fences:
            return
        if not self.transport.ctx_inflight(rec.rid):
            self._give_back(handed_out)
            self._send_fences(rec.rid, fences, withhold)
            return
        if handed_out is not None:
            self.transport.ctx_abort(rec.rid)
            self.stats["orphaned_dests"] += 1
        now = self._clock()
        self._orphans[rec.rid] = _Orphan(
            rec, handed_out, fences, now, withhold, t_bound=self._reuse_bound(rec, now)
        )

    def _drop_event(self, rec: AwayRecord, detail: str, state: CtxState) -> str:
        """The per-drop ``[kv-round-trip-drop]`` debug line: the record and every destination budget of this rank at the
        drop."""
        reserve = self.kv.reserve
        rs = reserve.stats() if reserve is not None else {}
        with self._worker_lock:
            worker_used = self._worker_used
        return (
            f"[kv-round-trip-drop] rank={self.instance_rank} pp={self.pp_rank}/{self.pp_size} rid={rec.rid} "
            f"reason={detail} state={state.value} blocks={rec.num_away_blocks} "
            f"prompt_blocks={rec.n_prompt_blocks} b0={rec.b0} reserve_free={rs.get('free', 0)} "
            f"reserve_owned={rs.get('owned', 0)} worker_used={worker_used} "
            f"worker_budget={self._worker_budget() if self.worker_alloc else 0} "
            f"follower_gpu_used={self._follower_gpu_used} "
            f"follower_gpu_budget={self._follower_budget() if self.is_pp_follower else 0} "
            + (
                f"waited_ms={(self._clock() - rec.t_wait_dest) * 1e3 if rec.t_wait_dest else 0:.0f} "
                f"dest_waits={rec.dest_waits} "
                if self.dest_wait_on
                else ""
            )
            + f"n={self.stats['returns_dropped']}"
        )

    def _fence_drops(self) -> None:
        """Answer FENCED to every generation rank that dropped or aborted, once nothing of the request can
        still read its pages on this rank; then the record is abandoned unless its copy already completed."""
        for rec in self.ledger.records():
            with rec.lock:
                pending = [
                    (g, rep) for g, (_, rep) in rec.gen_dropped.items() if g not in rec.fenced_ranks
                ]
                if not pending:
                    continue
            if self.transport.ctx_inflight(rec.rid):
                continue
            if self._failed.get(rec.rid, (None, ""))[1] != "unfenced":
                with rec.lock:
                    rec.fenced_ranks.update(g for g, _ in pending)
                self._send_fences(rec.rid, pending, False)
            if rec.rid in self._done:
                continue  # the bytes are complete: land at this step's land pass or the next
            if rec.rid not in self._failed:
                self._failed[rec.rid] = (None, "gen_dropped")
