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
"""``KvRoundTripCtxCore`` methods that obtain a return's destination: the release cap and budgets, the transport's
take and worker allocation, the executor's fallback rung with ``dest_wait_ms``, and the reserve deficit."""

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEST_WAIT_COPY_MARGIN_MS
from .core_common import GPU_LEVEL
from .records import AwayRecord, CtxState


class CtxBudgetMixin:
    """Destination budgets and the destination ladder of ``KvRoundTripCtxCore`` (see ``ctx_core``); state lives on
    the core."""

    def release_cap_slots(self) -> Optional[int]:
        """The largest release of this rank in slots, or None when it is not capped (``release_cap``)."""
        return self.config.release_cap_slots(
            self._slot_bytes(),
            pp_follower=self.is_pp_follower,
            worker_alloc=self.worker_alloc,
            pool_slots=self._pool_slots(),
        )

    def _slot_bytes(self) -> int:
        return int(getattr(self.kv, "slot_bytes", 0) or 0)

    def _pool_slots(self) -> int:
        """The full-attention GPU pool's slot count, which caps the KV round trip budgets (0 = unknown: no cap)."""
        return int(getattr(self.kv, "pool_slots", 0) or 0)

    def _worker_budget(self) -> int:
        return self.config.worker_alloc_slots(self._slot_bytes(), self._pool_slots())

    def _follower_budget(self) -> int:
        return self.config.follower_gpu_slots(self._slot_bytes(), self._pool_slots())

    def _return_path_up(self) -> bool:
        """Whether the transport can serve this rank's returns (``ReturnTransport.ctx_available``)."""
        available = getattr(self.transport, "ctx_available", None)
        return available is None or bool(available())

    def ctx_take_destination(
        self, rid: int, ordinals: Sequence[int], require_ready: bool, prefer_runs: bool
    ):
        rec = self.ledger.get(rid)
        reserve = self.kv.reserve
        if rec is None or reserve is None:
            return None
        with rec.lock:
            if rec.terminal or rec.abort_issued or rec.gen_dropped or rec.dest_reported:
                # Stopping, dropped, or every writer already reported: nothing may write a destination.
                self.stats["take_refused"] += 1
                return None
            if rec.dest is not None:
                return rec.dest
            if rec.state is not CtxState.RETURNING:
                return None
            dest = reserve.take([int(o) for o in ordinals], bool(require_ready), bool(prefer_runs))
            if dest is None:
                self.stats["take_misses"] += 1
                if not self.worker_alloc or require_ready:
                    return None
            else:
                rec.dest = dest
                self.stats["takes"] += 1
                return dest
        return self._worker_allocate(rec, [int(o) for o in ordinals])

    def _worker_allocate(self, rec: AwayRecord, ords: List[int], over_budget_key: str = ""):
        """Transport thread, reserve miss, worker_alloc: allocate the destination on GPU under the
        manager lock, within the budget the admission room keeps free for it. ``over_budget_key`` names the
        counter of a refusal for the budget (default ``worker_alloc_over_budget``)."""
        n = len(ords)
        budget = self._worker_budget()
        over_key = over_budget_key or "worker_alloc_over_budget"
        with self._worker_lock:
            if n == 0 or self._worker_used + n > budget:
                self.stats[over_key] += 1
                return None
            self._worker_used += n
        try:
            dest = rec.handle.prepare_return(GPU_LEVEL, ords)
        except (RuntimeError, ValueError) as e:
            self.stats["worker_alloc_errors"] += 1
            self._log(f"[kv-round-trip] rid={rec.rid}: worker allocation failed: {e!r}")
            dest = None
        except BaseException:
            # Surfaced to the transport thread's own guard; the budget share is not held by anything.
            self.stats["worker_alloc_errors"] += 1
            self._worker_charge_back(n)
            raise
        if dest is None:
            self._worker_charge_back(n)
            self.stats["worker_alloc_misses"] += 1
            return None
        with rec.lock:
            ok = (
                rec.dest is None
                and rec.state is CtxState.RETURNING
                and not (rec.terminal or rec.abort_issued or rec.gen_dropped or rec.dest_reported)
            )
            if ok:
                rec.dest = dest
                rec.worker_slots = n
                with self._worker_lock:
                    self._worker_dests[id(dest)] = (dest, n)
        if not ok:
            # Raced with another destination or the record is stopping: no writer has seen this one.
            reserve = self.kv.reserve
            if reserve is not None:
                reserve.give_back(dest)
            self._worker_charge_back(n)
            self.stats["worker_alloc_raced"] += 1
            return None
        self.stats["worker_allocs"] += 1
        self.stats["worker_alloc_slots"] += n
        return dest

    def _worker_charge_back(self, n: int) -> None:
        with self._worker_lock:
            self._worker_used = max(0, self._worker_used - n)

    def _worker_settle(self, dest: Any) -> None:
        """A destination leaves the core (landed or given back): free its share of the budget."""
        if dest is None:
            return
        if self._follower_dests:
            entry = self._follower_dests.pop(id(dest), None)
            if entry is not None:
                with self._worker_lock:
                    self._follower_gpu_used = max(0, self._follower_gpu_used - entry[1])
        if not self.worker_alloc:
            return
        with self._worker_lock:
            entry = self._worker_dests.pop(id(dest), None)
            if entry is not None:
                self._worker_used = max(0, self._worker_used - entry[1])

    def _fallback(self, rec: AwayRecord) -> None:
        """The executor rung of the destination ladder: a GPU allocation when this rank may allocate there.

        The allocation runs without the record lock (it may evict); the destination is installed only if the
        record still has none and is not stopping, otherwise it goes straight back (no writer has seen it).
        With dest_wait_ms the rung first tries the reserve and the worker budget again, and a
        return none of the rungs serves waits for the next iteration until its deadline instead of being
        dropped; a destination a transport take installed meanwhile starts the writers parked apart from it.
        """
        with rec.lock:
            ords = rec.wait_dest_ordinals
            if rec.dest is not None or ords is None:
                unpark = self._take_unpark_locked(rec)
            else:
                unpark = None
            stopping = rec.terminal or rec.abort_issued or bool(rec.gen_dropped)
        if unpark is not None:
            if unpark:
                self._unpark(rec)
            return
        if stopping:
            self.transport.ctx_reject(rec.rid, "stopping")
            return
        ords = self._refresh_away(rec, ords)
        if ords is None:
            # A commit refilled every away block since the release: nothing is left to return.
            self.transport.ctx_reject(rec.rid, "refilled")
            self._abandon(rec, "refilled")
            return
        n = int(len(ords))
        dest = None
        budget_slots = 0
        if self.dest_wait_on and n > 0:
            # dest_wait_ms: the transport's rungs again first (the reserve refills every
            # iteration, and the worker budget frees as other returns land).
            dest, rung = self._wait_take(rec, [int(o) for o in ords])
            if dest is not None:
                self._note_dest_served(rec, rung)
                self.transport.ctx_destination_ready(rec.rid, dest)
                return
        if self.is_pp_follower:
            # A follower promised its free and evictable slots to the first rank: it allocates on GPU only
            # within the budget its admission snapshot charges.
            budget = self._follower_budget()
            with self._worker_lock:
                gpu_ok = self._follower_gpu_used + n <= budget
        elif self.config.fa_room_rung:
            gpu_ok = self._fa_room(n)
        else:
            gpu_ok = bool(self.kv.has_room_for_context_tokens(n * self.tokens_per_block))
        if gpu_ok:
            dest = rec.handle.prepare_return(GPU_LEVEL, [int(o) for o in ords])
            if dest is not None:
                self.stats["fallback_gpu"] += 1
                if self.config.fa_room_rung and not self.is_pp_follower:
                    self.stats["fa_room_gpu"] += 1
                if self.is_pp_follower:
                    with self._worker_lock:
                        self._follower_gpu_used += n
                    budget_slots = n
        with rec.lock:
            raced = rec.dest is not None
            stopping = rec.terminal or rec.abort_issued or bool(rec.gen_dropped)
            install = dest is not None and not raced and not stopping
            if install:
                rec.dest = dest
                rec.wait_dest = False
            unpark = raced and self._take_unpark_locked(rec)
        if install:
            self._note_dest_served(rec, "gpu")
            if budget_slots:
                self._follower_dests[id(dest)] = (dest, budget_slots)
            self.transport.ctx_destination_ready(rec.rid, dest)
            return
        if dest is not None:
            # A transport take installed a destination meanwhile, or the record is stopping.
            self._give_back(dest)
            with self._worker_lock:
                self._follower_gpu_used = max(0, self._follower_gpu_used - budget_slots)
            self.stats["fallback_raced" if raced else "fallback_stopping"] += 1
        if raced:
            # The destination the transport took serves this request (writers parked apart from that take
            # start on it with dest_wait_ms).
            if unpark:
                self._unpark(rec)
            return
        if stopping:
            self.transport.ctx_reject(rec.rid, "stopping")
            return
        if self._keep_waiting(rec):
            return
        self.transport.ctx_reject(rec.rid, "no_dest")
        self._abandon(rec, "no_dest")

    def _refresh_away(self, rec: AwayRecord, ords: np.ndarray) -> Optional[np.ndarray]:
        """Executor, before the first destination the executor takes for a return: ``ords`` without the blocks
        the handle no longer reports away (a commit of another request on the same tokens refilled their pages
        since the release, or an ancestor dropped and detached them from the tree), so neither the destination
        nor the copy is sized for them. The record's ``away_ordinals`` and wait set follow, so later views and
        takes use the same set. Returns None when no block is away any more.

        The handle reports only the away blocks of its attached prefix, so a dropped ordinal above the highest
        one it still reports was detached: a commit of another request refills a chain from its start, never
        past an away block it left away. The lowest such ordinal is kept as ``refresh_attached_end`` (an upper
        bound of the attached end, used by the land's touch trim) and those blocks count as
        ``dest_refreshed_orphan_blocks``, not as refills. When the handle reports no block at all, refills and
        detached blocks cannot be told apart, and every dropped ordinal counts as refilled.

        ``ChainAwayHandle.away_ordinals`` takes the tree's exclusive lock, so it is read here, once per return,
        and never on a transport thread.
        """
        with rec.lock:
            if rec.away_refreshed:
                return ords
            rec.away_refreshed = True
        current = np.asarray(rec.handle.away_ordinals(), dtype=np.int64)
        keep = np.isin(ords, current)
        if keep.all():
            return ords
        ords = np.asarray(ords, dtype=np.int64)
        fresh = ords[keep]
        dropped = ords[~keep]
        detached = dropped[dropped > current.max()] if current.size else dropped[:0]
        self.stats["dest_refreshed"] += 1
        self.stats["dest_refreshed_blocks"] += int(dropped.size - detached.size)
        self.stats["dest_refreshed_orphan_blocks"] += int(detached.size)
        if detached.size and self._debug is not None:
            self._debug(
                f"[kv-round-trip-refresh-orphan] rank={self.instance_rank} pp={self.pp_rank}/{self.pp_size} "
                f"rid={rec.rid} detached={int(detached.size)} attached_end={int(detached.min())} "
                f"refilled={int(dropped.size - detached.size)} b0={rec.b0} away_blocks={rec.num_away_blocks} "
                f"it_release={rec.it_release} it={self.iteration}"
            )
        with rec.lock:
            rec.away_ordinals = rec.away_ordinals[np.isin(rec.away_ordinals, current)]
            if detached.size:
                rec.refresh_attached_end = int(detached.min())
            if rec.wait_dest_ordinals is not None:
                rec.wait_dest_ordinals = fresh
        if fresh.size == 0:
            self.stats["dest_refilled_whole"] += 1
            return None
        return fresh

    # ---- dest_wait_ms / fa_room_rung ----

    def _take_unpark_locked(self, rec: AwayRecord) -> bool:
        """Under ``rec.lock``, a record that waited and now has a destination a transport take installed:
        whether its parked writers still need to be started on it (once; never after the transport reported
        the destination)."""
        if not (self.dest_wait_on and rec.wait_dest and rec.dest is not None):
            return False
        if rec.dest_reported or rec.terminal or rec.abort_issued or rec.gen_dropped:
            return False
        rec.wait_dest = False
        return True

    def _unpark(self, rec: AwayRecord) -> None:
        if self.transport.ctx_unpark(rec.rid):
            self.stats["dest_wait_unparked"] += 1
        self._note_dest_served(rec, "take")

    def _wait_take(self, rec: AwayRecord, ords: List[int]) -> Tuple[Any, str]:
        """Executor rung with dest_wait_ms: the reserve, then the worker-allocation budget.
        Returns the installed destination and its rung, or ``(None, "")``."""
        reserve = self.kv.reserve
        if reserve is not None:
            with rec.lock:
                ok = (
                    rec.dest is None
                    and rec.state is CtxState.RETURNING
                    and not (
                        rec.terminal or rec.abort_issued or rec.gen_dropped or rec.dest_reported
                    )
                )
                dest = reserve.take(ords, False, True) if ok else None
                if dest is not None:
                    rec.dest = dest
                    rec.wait_dest = False
            if dest is not None:
                self.stats["dest_rung_reserve"] += 1
                return dest, "reserve"
        if self.worker_alloc:
            dest = self._worker_allocate(rec, ords, "dest_rung_worker_over_budget")
            if dest is not None:
                with rec.lock:
                    rec.wait_dest = False
                self.stats["dest_rung_worker"] += 1
                return dest, "worker"
        return None, ""

    def _note_dest_served(self, rec: AwayRecord, rung: str) -> None:
        """A return that waited (dest_wait_ms) got its destination from ``rung``."""
        if rec.t_wait_dest:
            self.stats[f"dest_wait_served_{rung}"] += 1

    def _keep_waiting(self, rec: AwayRecord) -> bool:
        """dest_wait_ms: keep a return without a destination in the wait set until its deadline
        (counted from its first READY, the generation side's own start); False once it has to be dropped."""
        if not self.dest_wait_on:
            return False
        now = self._clock()
        capped = False
        with rec.lock:
            start = rec.t_ready or rec.t_wait_dest or now
            waited = bool(rec.t_wait_dest)
            keep = rec.state is CtxState.RETURNING and now - start < self.config.dest_wait_ms / 1e3
            if keep and rec.gen_deadline_at:
                # The generation side aborts at its deadline: a destination found later could not be copied.
                capped = now >= rec.gen_deadline_at - DEST_WAIT_COPY_MARGIN_MS / 1e3
                keep = not capped
            if keep:
                if not waited:
                    rec.t_wait_dest = now
                rec.dest_waits += 1
        if not keep:
            if capped:
                self.stats["dest_wait_gen_capped"] += 1
            if waited:
                self.stats["dest_wait_expired"] += 1
            return False
        self.stats["dest_wait_retries"] += 1
        if not waited:
            self.stats["dest_wait_started"] += 1
        self._wait_dest.add(rec.rid)
        return True

    def _fa_room(self, n: int) -> bool:
        """The first rank's GPU rung with fa_room_rung: room for ``n`` slots of the full-attention
        pool group (free or evictable, less what the KV round trip budgets keep for the admission room)."""
        probe = getattr(self.kv, "has_fa_room_slots", None)
        if probe is None:
            return bool(self.kv.has_room_for_context_tokens(n * self.tokens_per_block))
        ok = bool(probe(n))
        if not ok:
            self.stats["fa_room_refused"] += 1
        return ok

    def reserve_deficit_slots(self) -> int:
        """Slots the next reserve refill may take, plus the unused part of every budget an allocation outside the
        admission view draws from (worker, follower GPU): the admission snapshot subtracts them from the FA pool
        group's room."""
        reserve = self.kv.reserve
        deficit = int(reserve.deficit) if reserve is not None else 0
        if self.worker_alloc:
            budget = self._worker_budget()
            with self._worker_lock:
                deficit += max(0, budget - self._worker_used)
        if self.is_pp_follower:
            budget = self._follower_budget()
            deficit += max(0, budget - self._follower_gpu_used)
        return deficit
