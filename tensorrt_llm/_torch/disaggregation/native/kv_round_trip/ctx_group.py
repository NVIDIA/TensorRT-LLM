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
"""``KvRoundTripCtxCore`` methods that coordinate the ranks of one context server: the pipeline report, decision and
``touch`` of the followers, and the per-step agreement of lands, abandons and fallback allocations."""

import collections
from typing import Any, Dict, List, Optional, Set, Tuple

from .core_common import _empty_pp_report, _handle_state
from .records import AwayRecord, CtxState

# keep_away_tail ``touch``: follower handles parked for the first rank's land outcome, and the
# rids whose outcome came first.
_MAX_TOUCH_PARKED = 65536
_MAX_TOUCH_ANSWERED = 65536


class CtxGroupMixin:
    """Pipeline and tensor-parallel coordination of ``KvRoundTripCtxCore`` (see ``ctx_core``); state lives on the
    core."""

    # ------------------------------------------------------------------------------------------------------
    # Pipeline parallelism: lagged report (followers) and decision (first rank)
    # ------------------------------------------------------------------------------------------------------

    def pp_report(self) -> Dict[str, Any]:
        """Follower: what changed since the last report (released ordinals, terminal records)."""
        out, self._pp_report = self._pp_report, _empty_pp_report()
        return out

    def pp_accept_report(self, stage: int, report: Optional[Dict[str, Any]]) -> None:
        """First rank: merge one follower report into the group view.

        Only a record this rank still holds has a group view; a report about any other rid is counted and
        ignored (``late_follower_report`` for a rid finalized here, ``unknown_follower_report`` otherwise)."""
        if not report:
            return
        for rid, b0 in report.get("released", {}).items():
            view = self._group_view(int(rid))
            if view is not None:
                view[stage] = int(b0)
        for rid, state in report.get("terminal", {}).items():
            view = self._group_view(int(rid))
            if view is not None:
                view[stage] = state

    def _group_view(self, rid: int) -> Optional[Dict[int, Any]]:
        view = self._group.get(rid)
        if view is not None:
            return view
        if self.ledger.get(rid) is not None:
            view = self._group[rid] = {}
            return view
        late = rid in self._recent_finalized
        self.stats["late_follower_report" if late else "unknown_follower_report"] += 1
        return None

    def pp_decision(self) -> Dict[str, Any]:
        """First rank: the release ordinals every follower applies next iteration."""
        release, self._pp_release_out = self._pp_release_out, []
        out: Dict[str, Any] = {"release": release}
        if self._pp_touch_out:
            out["touch"], self._pp_touch_out = self._pp_touch_out, []
        return out

    def pp_apply(self, decision: Optional[Dict[str, Any]]) -> None:
        """Follower: apply the first rank's decision (every follower in the same iteration)."""
        if not decision:
            return
        for rid, b0, plan_blocks in decision.get("release", ()):
            rec = self.ledger.get(rid)
            if rec is None:
                # Nothing planned on this stage (or already cancelled): the first rank must not wait for it.
                self._pp_report["released"][rid] = -1
                if int(b0) < 0 and rid in self._touch_parked:
                    # The first rank kept its copy too: every stage ages the chain from its prefill.
                    self._drop_parked(rid)
                    self.stats["touch_forgot"] += 1
                continue
            with rec.lock:
                state = rec.state
            if state is CtxState.RELEASE_PENDING:
                self._apply_release_decision(rec, int(b0), int(plan_blocks))
            elif state is CtxState.PLANNED:
                # This stage has not closed the request's cache yet: apply at its release.
                self._pp_release_in[rid] = (int(b0), int(plan_blocks))
        for rid, b0, plan_blocks in decision.get("touch", ()):
            self._apply_touch(int(rid), int(b0), int(plan_blocks))

    # ------------------------------------------------------------------------------------------------------
    # keep_away_tail ``touch``: every stage ages a chain from the first rank's land
    # ------------------------------------------------------------------------------------------------------

    def _park_for_touch(self, rec: AwayRecord) -> None:
        """Follower: keep the handle of a chain this stage kept or landed until the first rank's outcome.

        A chain whose outcome already arrived is not parked: no touch or forget follows for it.
        """
        old = self._touch_parked.pop(rec.rid, None)
        if old is not None:
            self._release_parked(old[0])
        if rec.rid in self._touch_answered:
            del self._touch_answered[rec.rid]
            self._release_parked(rec.handle)
            self.stats["touch_park_answered"] += 1
            return
        self._touch_parked[rec.rid] = (rec.handle, self._clock())
        self.stats["touch_parked"] += 1
        while len(self._touch_parked) > _MAX_TOUCH_PARKED:
            _, (handle, _t) = self._touch_parked.popitem(last=False)
            self._release_parked(handle)
            self.stats["touch_park_capped"] += 1

    def _note_touch_answered(self, rid: int) -> None:
        self._touch_answered[rid] = None
        self._touch_answered.move_to_end(rid)
        while len(self._touch_answered) > _MAX_TOUCH_ANSWERED:
            self._touch_answered.popitem(last=False)

    def _expire_parked(self) -> None:
        """Follower: give up the parked handles older than the away TTL (their outcome never came)."""
        if not self._touch_parked:
            return
        limit = self._clock() - self.config.away_ttl_s
        while self._touch_parked:
            rid, (handle, t_park) = next(iter(self._touch_parked.items()))
            if t_park > limit:
                break
            del self._touch_parked[rid]
            self._release_parked(handle)
            self.stats["touch_park_expired"] += 1

    @staticmethod
    def _release_parked(handle: Any) -> None:
        try:
            if _handle_state(handle) == 0:  # PLANNED: give the plan up without touching a page
                handle.release()
        except (RuntimeError, ValueError):
            pass

    def _drop_parked(self, rid: int) -> None:
        parked = self._touch_parked.pop(rid, None)
        if parked is not None:
            self._release_parked(parked[0])

    def _apply_touch(self, rid: int, b0: int, plan_blocks: int) -> None:
        """Follower: the first rank landed ``rid`` from ordinal ``b0`` (-1: it did not land it)."""
        parked = self._touch_parked.pop(rid, None)
        if parked is None:
            # Still away here (the first rank landed at its bound), or never planned on this stage: its own land
            # makes it most recently used.
            self.stats["touch_live" if self.ledger.get(rid) is not None else "touch_missing"] += 1
            self._note_touch_answered(rid)
            return
        handle, _t_park = parked
        if b0 < 0:
            self._release_parked(handle)
            self.stats["touch_forgot"] += 1
            return
        try:
            res = handle.touch(b0, plan_blocks)
        except (AttributeError, RuntimeError, ValueError) as e:
            # AttributeError: a ChainAwayHandle built without ``touch``. Nothing refuses such a build at
            # start-up, so this is the only guard: the touch is counted as an error and the plan released.
            self.stats["touch_errors"] += 1
            if self.stats["touch_errors"] == 1:
                self._log(f"[kv-round-trip] ChainAwayHandle.touch failed: {e!r}")
            res = {}
        self._release_parked(handle)
        self.stats["touch_applied"] += 1
        self.stats["touch_fa_pages"] += int(res.get("touched_pages", 0))
        self.stats["touch_window_pages"] += int(res.get("refreshed_pages", 0))

    def _followers_settled(self, rid: int) -> bool:
        """First rank: every follower reported its release, and every follower that released landed or
        dropped."""
        view = self._group.get(rid, {})
        for stage in range(1, self.pp_size):
            v = view.get(stage)
            if v is None:
                return False
            if isinstance(v, int) and v >= 0:
                return False
        return True

    def _agree(self, ttl: List[int]) -> Tuple[List[int], List[Tuple[int, str]], List[int]]:
        """The lands, abandons and fallback allocations of this step, in rid order.

        Tensor-parallel: one allgather; a request lands only when its copy is complete on every rank, is
        abandoned on every rank when it failed or expired on any rank (each rank waits for its own writers to
        quiesce first), and every rank allocates for the union of the waiting requests.
        """
        done = sorted(self._done)
        failed = sorted(self._failed)
        wait = sorted(self._wait_dest)
        if self.tp_size <= 1:
            land = done
            if self.is_pp_leader:
                # The first rank lands last: until every follower landed, its marks keep the chain RETURNING,
                # so a request racing the return is held rather than reserved at a shallower depth.
                bound = 2 * max(1, self.config.hold_iters)
                land = [
                    rid
                    for rid in done
                    if self._followers_settled(rid)
                    or (
                        self.iteration - self._done_first_it.get(rid, 0) >= bound
                        and self._land_wall_bound_passed(rid)
                    )
                ]
            abandon = [(rid, self._failed[rid][1]) for rid in failed] + [
                (rid, "ttl") for rid in ttl
            ]
            self._wait_dest.clear()
            return land, abandon, wait
        local = {"done": done, "failed": failed + ttl, "wait": wait, "ready": self._ready_seen()}
        gathered = self._tp_allgather(local)
        n = len(gathered)
        counts: collections.Counter = collections.Counter()
        failed_any: Set[int] = set()
        wait_any: Set[int] = set()
        ready_counts: collections.Counter = collections.Counter()
        for g in gathered:
            counts.update(set(g["done"]))
            failed_any.update(g["failed"])
            wait_any.update(g["wait"])
            ready_counts.update(set(g["ready"]))
        land = sorted(rid for rid, c in counts.items() if c == n and rid not in failed_any)
        abandon = []
        for rid in sorted(failed_any):
            if rid in self._done:
                # Complete here, failed elsewhere: abandon everywhere, this rank's copy goes back unused.
                self._failed[rid] = (self._done.pop(rid), "peer_rank_failed")
            if self.transport.ctx_inflight(rid):
                continue  # this rank's writers have not quiesced yet; abandoned at a later step
            abandon.append((rid, self._failed.get(rid, (None, "peer_rank_failed"))[1]))
        for rid, c in ready_counts.items():
            rec = self.ledger.get(rid)
            if rec is not None and c == n:
                rec.agreed_state = CtxState.RETURNING
        self._wait_dest -= wait_any
        return land, abandon, sorted(wait_any)

    def _land_wall_bound_passed(self, rid: int) -> bool:
        """First rank, dest_wait_ms: a land with unsettled followers also waits until a follower
        that waits for its destination is done waiting (its READY came with this rank's), plus a margin for
        the lagged report."""
        if not self.dest_wait_on:
            return True
        rec = self.ledger.get(rid)
        if rec is None or not rec.t_done:
            return True
        if self._clock() - rec.t_done >= (self.config.dest_wait_ms + 500) / 1e3:
            return True
        self.stats["land_wall_waits"] += 1
        return False

    def _follower_dropped(self, rid: int) -> bool:
        """First rank: some follower reported the record dropped."""
        view = self._group.get(rid, {})
        return any(st > 0 and v == "dropped" for st, v in view.items())

    def _ready_seen(self) -> List[int]:
        out = []
        for rec in self.ledger.records():
            with rec.lock:
                if rec.state is CtxState.RETURNING and rec.agreed_state is not CtxState.RETURNING:
                    out.append(rec.rid)
        return out
