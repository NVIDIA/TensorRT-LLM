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
"""``KvRoundTripCtxCore`` methods of the executor thread that plan, snapshot and release a chain, and that end a
record (``_finish_cancelled``, ``_finalize``)."""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .core_common import _handle_state
from .records import AwayRecord, CtxState, GenPeer, held_from, last_block_valid

# Pipeline first rank: rids finalized lately, so a follower report that arrives after the finalize is told apart
# from one about a rid this rank never tracked.
_MAX_RECENT_FINALIZED = 65536


class CtxReleaseMixin:
    """Plan, snapshot and release of ``KvRoundTripCtxCore`` (see ``ctx_core``); state lives on the core."""

    # ------------------------------------------------------------------------------------------------------
    # Executor thread: plan, snapshot, release
    # ------------------------------------------------------------------------------------------------------

    def ctx_plan(
        self,
        rid: int,
        kv_cache: Any,
        n_prompt_tokens: int,
        *,
        gen_instance: str = "",
        idle_drop_from_block: Optional[int] = None,
        idle_drop_key: Optional[str] = None,
        family: Optional[str] = None,
        dup_keys: Optional[Tuple[int, int, int]] = None,
    ) -> Optional[AwayRecord]:
        """Context end of a context-only request: plan the chain (no page is touched)."""
        if self._shut:
            return None
        tag = next(self._tags)
        handle = self.kv.plan(kv_cache, tag)
        self.stats["plans"] += 1
        if handle is None:
            self.stats["plan_none"] += 1
            return None
        tpb = self.tokens_per_block
        self.stats["planned_blocks"] += -(-int(n_prompt_tokens) // tpb)
        rec = AwayRecord(
            rid=rid,
            gen_instance=gen_instance,
            tag=tag,
            handle=handle,
            n_prompt_tokens=int(n_prompt_tokens),
            n_prompt_blocks=-(-int(n_prompt_tokens) // tpb),
            last_block_valid=last_block_valid(int(n_prompt_tokens), tpb),
            idle_drop_from_block=idle_drop_from_block,
            idle_drop_key=idle_drop_key,
            family=family,
            dup_keys=dup_keys,
        )
        self.ledger.add(rec)
        return rec

    def ctx_note_idle_drop(self, rid: int, from_block: int) -> None:
        rec = self.ledger.get(rid)
        if rec is not None:
            rec.idle_drop_from_block = from_block

    def ctx_snapshot(self, rid: int, peers: Dict[int, GenPeer]) -> None:
        """The send completed in the consensus: keep the generation peers before the session is retired.

        This is the only place ``send_completed`` is set, so a send that a timeout path marks complete in the
        request state is never released.
        """
        rec = self.ledger.get(rid)
        if rec is None:
            return
        opted = bool(peers) and all(
            p.round_trip_return == self.config.return_path for p in peers.values()
        )
        valid_from = max(
            (held_from(p.fa_table, rec.n_prompt_blocks) for p in peers.values()), default=0
        )
        with rec.lock:
            if rec.state is not CtxState.PLANNED:
                return
            rec.gen_peers = dict(peers)
            rec.gen_valid_from = valid_from
            if opted:
                rec.send_completed = True
                if not rec.gen_instance:
                    rec.gen_instance = next(iter(peers.values())).instance_name
        if not opted:
            self.stats["peer_off"] += 1

    def ctx_release(self, rid: int) -> None:
        """After the request's cache closed: release (first rank / tensor parallel) or wait for the first
        rank's ordinal (pipeline follower)."""
        rec = self.ledger.get(rid)
        if rec is None:
            return
        with rec.lock:
            planned = rec.state is CtxState.PLANNED
            ok = planned and rec.send_completed
        if not ok:
            if planned:
                self.stats["plan_released"] += 1
                self._finish_cancelled(rec, "not_sent")
            return
        if self.is_pp_follower:
            with rec.lock:
                if rec.state is CtxState.PLANNED:
                    rec.state = CtxState.RELEASE_PENDING
            pending = self._pp_release_in.pop(rid, None)
            if pending is not None:
                self._apply_release_decision(rec, *pending)
            return
        self._do_release(rec, 0, -1)

    def _do_release(self, rec: AwayRecord, min_ordinal: int, end_ordinal: int) -> None:
        with rec.lock:
            if rec.state is CtxState.CANCELLED:
                cancelled = True
            elif rec.state in (CtxState.PLANNED, CtxState.RELEASE_PENDING):
                rec.state = CtxState.RELEASING
                cancelled = False
            else:
                return
        if cancelled:
            self._finish_cancelled(rec, rec.detail or "cancelled")
            return
        if not self._return_path_up():
            # No READY could be served on this rank: a released chain would come back as a drop only.
            self._keep_copy(rec, "no_return_path")
            return
        if rec.gen_gone:
            # A generation rank of the record is gone: nothing would return the chain.
            self._keep_copy(rec, "gen_gone")
            return
        if rec.gen_valid_from > min_ordinal:
            # Blocks the generation side did not receive (its own cached prefix) stay here: the return could
            # never refill them.
            self.stats["release_kept_gen_prefix_blocks"] += rec.gen_valid_from - min_ordinal
            min_ordinal = rec.gen_valid_from
        if min_ordinal >= rec.n_prompt_blocks:
            self.stats["released_none_gen_prefix"] += 1
            self._keep_copy(rec, "gen_holds_no_suffix")
            return
        # Upper bound of the release: the blocks from min_ordinal to the plan's end (shared and held blocks,
        # known only after the release, can only lower it).
        end = rec.n_prompt_blocks if end_ordinal < 0 else end_ordinal
        end = min(end, int(getattr(rec.handle, "num_blocks", end)))
        if self._dup_keep is not None and not self.is_pp_follower and rec.dup_keys is not None:
            # A waiting request with (nearly) this prompt would find the moved blocks away and prefill them again.
            # A pipeline follower applies the first rank's decision, which already includes this keep.
            depth = self._dup_keep(rec)
            self.stats["dup_checks"] += 1
            if depth > min_ordinal:
                self.stats["kept_dup_waiting"] += 1
                self._keep_copy(rec, "dup_waiting")
                return
        cap = self.release_cap_slots()
        if cap is not None and end - min_ordinal > cap:
            # Its return would not fit any destination this rank can obtain without the executor's GPU rung.
            self.stats["too_big_blocks"] += end - min_ordinal
            self._keep_copy(rec, "too_big")
            return
        detail = self._release_check(rec) if self._release_check is not None else None
        if detail is not None:
            self._keep_copy(rec, detail)
            return
        reserve = self.kv.reserve if self.config.reserve_feed else None
        result = rec.handle.away(
            min_ordinal, end_ordinal, reserve, self.config.relax_partial_leaves
        )
        b0 = int(result["first_away_ordinal"])
        ords = (
            np.asarray(rec.handle.away_ordinals(), dtype=np.int64)
            if b0 >= 0
            else np.zeros(0, np.int64)
        )
        with rec.lock:
            rec.release_result = result
            rec.b0 = b0
            rec.num_away_blocks = int(ords.size)
            rec.away_ordinals = ords
            rec.t_release = self._clock()
            rec.it_release = self.iteration
            rec.state = CtxState.AWAY if b0 >= 0 else CtxState.CANCELLED
            if b0 < 0:
                rec.detail = "nothing_releasable"
        # Only a release that moved blocks can turn a memoized admission probe into a hold.
        if b0 >= 0:
            self.ledger.bump_away()
        else:
            self.ledger.bump()
        self.stats["released_reqs" if b0 >= 0 else "released_none"] += 1
        self.stats["released_blocks"] += int(ords.size)
        self.stats["released_tokens"] += int(ords.size) * self.tokens_per_block
        self.stats["prompt_tokens"] += rec.n_prompt_tokens
        self.stats["slots_to_reserve"] += int(result.get("slots_to_reserve", 0))
        self.stats["ignored_partial_leaf"] += int(result.get("ignored_partial_leaf_siblings", 0))
        for level, n in enumerate(result.get("away_pages_by_level", ())):
            self.stats[f"released_pages_l{level}"] += int(n)
        if self.is_pp_leader:
            self._pp_release_out.append((rec.rid, b0, int(result["plan_blocks"])))
            self._group[rec.rid] = {0: b0}
        if self.is_pp_follower:
            self._pp_report["released"][rec.rid] = b0
        if b0 < 0:
            self._finalize(rec)

    def _keep_copy(self, rec: AwayRecord, detail: str) -> None:
        """Release nothing of a RELEASING record; on the first rank of a pipeline, the followers keep theirs."""
        self._finish_cancelled(rec, detail)
        if self.is_pp_leader:
            self._pp_release_out.append((rec.rid, -1, rec.n_prompt_blocks))
        if self.is_pp_follower:
            self._pp_report["released"][rec.rid] = -1

    def _apply_release_decision(self, rec: AwayRecord, b0: int, plan_blocks: int) -> None:
        if b0 < 0:
            self._finish_cancelled(rec, "leader_released_nothing")
            if self.is_pp_follower:
                self._pp_report["released"][rec.rid] = -1
            return
        # Never above the first rank's plan: it cannot see a tail block only this stage committed.
        self._do_release(rec, b0, plan_blocks)

    def _finish_cancelled(self, rec: AwayRecord, detail: str) -> None:
        with rec.lock:
            rec.state = CtxState.CANCELLED
            rec.detail = detail
        if (
            self.is_pp_follower
            and self.config.group_touch_on
            and detail == "ready_before_release"
            and _handle_state(rec.handle) == 0
        ):
            # The first rank may still move and land this chain: keep the plan until its outcome arrives.
            self._park_for_touch(rec)
        else:
            try:
                if _handle_state(rec.handle) == 0:  # PLANNED
                    rec.handle.release()
            except (RuntimeError, ValueError):
                pass
        self.stats[f"cancelled_{detail}"] += 1
        if self.is_pp_follower:
            self._pp_report["terminal"][rec.rid] = "cancelled"
        if self.is_pp_leader and self.config.group_touch_on:
            self._pp_touch_out.append((rec.rid, -1, 0))
        self._finalize(rec)

    def _finalize(self, rec: AwayRecord) -> None:
        self.ledger.remove(rec.rid)
        self._pp_release_in.pop(rec.rid, None)
        if self.is_pp_leader:
            self._group.pop(rec.rid, None)
            self._recent_finalized[rec.rid] = None
            self._recent_finalized.move_to_end(rec.rid)
            while len(self._recent_finalized) > _MAX_RECENT_FINALIZED:
                self._recent_finalized.popitem(last=False)
        # Destinations the transport reported and nothing consumed go back here (they are quiesced).
        self._give_back(self._done.pop(rec.rid, None))
        self._done_first_it.pop(rec.rid, None)
        dest, detail = self._failed.pop(rec.rid, (None, ""))
        self._release_dest(dest, detail)
        self._wait_dest.discard(rec.rid)
