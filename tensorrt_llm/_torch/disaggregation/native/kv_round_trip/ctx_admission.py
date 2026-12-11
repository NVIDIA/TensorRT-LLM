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
"""``KvRoundTripCtxCore`` admission: the probes of waiting requests and the holds that wait for a chain's return."""

import time
from typing import Any, Callable, Dict, Iterable, Optional, Set, Tuple, Union

from .core_common import _Hold
from .family import family_key
from .records import AwayRecord, CtxState


class CtxAdmissionMixin:
    """Admission probes and holds of ``KvRoundTripCtxCore`` (see ``ctx_core``); state lives on the core."""

    # ------------------------------------------------------------------------------------------------------
    # Admission (first rank of a pipeline, every rank of a tensor-parallel server)
    # ------------------------------------------------------------------------------------------------------

    def admission(
        self,
        waiting: Iterable[Any],
        probe: Callable[[Any], Tuple[int, int, int, int]],
        agreed: Optional[Callable[[int], bool]] = None,
    ) -> Set[int]:
        """Request ids to keep out of this iteration's reservations and scheduling.

        A request whose match would reach deeper with the away blocks present waits for the chain's return
        (``_hold_kind``): the conversation's next turn while the chain is away or returning, and any request
        that gains at least ``return_hold_gain_tokens`` while the chain is returning. Holds count iterations,
        so every rank of a tensor-parallel server decides the same; a request is held at most once per record.
        ``probe(req)`` returns ``(real, virtual, first_away, tag)``. A held request is only left out of this
        iteration: the requests behind it are scheduled as usual.

        A probe walks the whole prompt, so its cost is bounded twice. A decision that holds nothing is
        memoized until blocks next become away (the ledger's away epoch). The one other change that can turn
        it into a hold is a return getting under way: a miss that would gain ``return_hold_gain_tokens`` from
        a chain still away is memoized only while that record's (agreed) state stays away. Only the first
        ``probe_head`` waiting requests that are not held are probed; one further back is probed
        once it reaches the head. A request scheduled from beyond the head while its chain is returning is an
        away miss (a re-prefill), never wrong KV.

        With the family prefilter (``probe_prefilter``, or any probe time budget) a request whose
        conversation family has no live record on this rank is skipped without a probe and does not count
        toward the head: it cannot meet an away block of its own family. A request without a family is probed,
        and so is every request of a pass in which a live record has no family.

        With ``probe_budget_us`` the pass also stops probing the requests the prefilter let through
        once it has spent that much host time (after at least one probe). A request it did not reach is held
        for this pass (never admitted unprobed while its chain may be returning) and is probed in the next pass
        without the bound. Only a context server without tensor parallelism bounds by time: there one rank
        decides.

        ``agreed(request_id)`` (the first rank of a pipeline with the PP stage agreement) tells whether the
        agreement has proposed or confirmed a reuse depth for the request. Such a request is never held by the
        time budget: it is probed whatever the pass spent (``probe_budget_agreed``), since leaving it out of the
        agreement for one pass would end its agreement. A return hold of an agreed request is
        counted (``round_trip_held_agreed``); the executor then drops its agreement on every stage.
        """
        t0 = time.perf_counter()
        held: Set[int] = set()
        version = self.ledger.away_epoch
        head = int(self.config.probe_head)
        budget_s = self.config.probe_budget_us * 1e-6 if self.tp_size == 1 else 0.0
        families: Optional[Dict[Optional[str], int]] = None
        if self.probe_prefilter_on:
            families = self.ledger.families()
            if families.get(None):
                # A live record without a family may be met by any request: probe them all.
                families = None
                self.stats["probe_prefilter_unknown"] += 1
        deferred_prev, deferred = self._budget_deferred, set()
        budget_hit = False
        candidates = 0
        probes = 0
        seen: Set[int] = set()
        for req in waiting:
            req_id = req.py_request_id
            seen.add(req_id)
            hold = self._holds.get(req_id)
            if hold is not None:
                verdict = self._hold_step(req_id, hold)
                if verdict == "hold":
                    held.add(req_id)
                    if agreed is not None and agreed(req_id):
                        self.stats["round_trip_held_agreed"] += 1
                    continue
                if verdict != "reprobe":
                    continue
                version = self.ledger.away_epoch
            if families is not None:
                fam = family_key(req)
                if fam is not None and fam not in families:
                    self.stats["probe_prefiltered"] += 1
                    continue
            candidates += 1
            if head > 0 and candidates > head:
                self.stats["probe_skipped_tail"] += 1
                continue
            if self._memo_current(self._probe_memo.get(req_id), version):
                continue
            if req_id in deferred_prev:
                # Held by the budget in the last pass: probed now whatever this pass spent.
                self.stats["probe_budget_exempt"] += 1
            elif budget_hit or (
                budget_s > 0.0 and probes > 0 and time.perf_counter() - t0 >= budget_s
            ):
                if agreed is not None and agreed(req_id):
                    # Its stage agreement is under way: probed now whatever this pass spent.
                    self.stats["probe_budget_agreed"] += 1
                else:
                    budget_hit = True
                    self.stats["probe_budget_skipped"] += 1
                    deferred.add(req_id)
                    held.add(req_id)
                    continue
            probes += 1
            real, virtual, first_away, tag = probe(req)
            if first_away < 0 or virtual <= real:
                self._probe_memo[req_id] = version
                continue
            self.stats["probes_with_away"] += 1
            rec = self.ledger.by_tag(int(tag))
            if rec is None or (req_id, rec.rid) in self._held_once:
                key = rec.rid if rec is not None else ~int(tag)
                self._count_away_miss(req_id, key, virtual - real)
                self._probe_memo[req_id] = version
                continue
            kind = self._hold_kind(rec, real, virtual)
            if kind is None:
                self._count_away_miss(req_id, rec.rid, virtual - real)
                gain = virtual - real >= self.config.return_hold_gain_tokens
                self._probe_memo[req_id] = (version, rec.rid) if gain else version
                continue
            self._holds[req_id] = _Hold(
                kind, rec.rid, self.iteration, max(1, self.config.hold_iters)
            )
            self._held_once.add((req_id, rec.rid))
            self.stats[f"holds_{kind}"] += 1
            held.add(req_id)
            if agreed is not None and agreed(req_id):
                self.stats["round_trip_held_agreed"] += 1
        # A request that is no longer waiting was scheduled or left: forget its memo and holds.
        for req_id in [k for k in self._probe_memo if k not in seen]:
            del self._probe_memo[req_id]
        for req_id in [k for k in self._away_missed if k not in seen]:
            del self._away_missed[req_id]
        for req_id in [k for k in self._holds if k not in seen]:
            del self._holds[req_id]
        if len(self._held_once) > 4 * max(1, len(seen)) + 1024:
            self._held_once = {k for k in self._held_once if k[0] in seen}
        self._budget_deferred = deferred
        self.stats["probes"] += probes
        if budget_hit:
            self.stats["probe_budget_hits"] += 1
        self.stats["admission_passes"] += 1
        return held

    def _count_away_miss(self, req_id: int, key: int, tokens: int) -> None:
        """A probe found ``tokens`` of the request's match away from its first away block onward, that block
        on record ``key`` (a record rid, or the complement of the tag when no record has it), and nothing
        holds the request.

        ``away_miss_tokens`` counts each waiting request once, at the largest such miss any of its probes
        found, whatever record its first away block was on: the miss spans every away block from the first
        one, so two probes that met the same gap under two records count it once. It estimates the prompt
        tokens recomputed because of away blocks; it is not a measurement. It is an upper bound for a request
        whose chain lands while the request still waits (a land re-probes nothing, so the count stays), and
        it leaves out a request scheduled without a probe (beyond ``probe_head``).
        ``away_miss_requests`` counts the requests, ``away_miss_pairs`` the distinct (request, record) pairs,
        and ``away_miss_reprobes`` a further probe of a pair already met (the away epoch moved while the
        request waited).
        """
        entry = self._away_missed.get(req_id)
        if entry is None:
            entry = (0, set())
            self.stats["away_miss_requests"] += 1
        counted, keys = entry
        if key in keys:
            self.stats["away_miss_reprobes"] += 1
        else:
            keys.add(key)
            self.stats["away_miss_pairs"] += 1
        if tokens > counted:
            self.stats["away_miss_tokens"] += tokens - counted
            counted = tokens
        self._away_missed[req_id] = (counted, keys)

    def _memo_current(self, memo: Optional[Union[int, Tuple[int, int]]], epoch: int) -> bool:
        """Whether a memoized no-hold decision still stands at away epoch ``epoch``.

        A plain epoch stands until the epoch moves. ``(epoch, rid)`` is a miss with enough gain on a chain that
        was away: it stands only while record ``rid`` is still away in this rank's view (the agreed state under
        tensor parallelism, so every rank re-probes in the same pass), since a return under way holds it.
        """
        if memo is None:
            return False
        if isinstance(memo, int):
            return memo == epoch
        memo_epoch, rid = memo
        if memo_epoch != epoch:
            return False
        rec = self.ledger.get(rid)
        return rec is not None and self._view_state(rec) is CtxState.AWAY

    @property
    def probe_prefilter_on(self) -> bool:
        """The admission's family prefilter: the ``probe_prefilter`` constant, or implied by a probe time budget
        (``probe_budget_us`` > 0, TP 1), which is how the defaults turn it on."""
        budget = self.config.probe_budget_us > 0 and self.tp_size == 1
        return bool(self.config.probe_prefilter) or budget

    def _hold_kind(self, rec: AwayRecord, real: int, virtual: int) -> Optional[str]:
        """How a request whose match runs into ``rec``'s away blocks waits, or None (a miss).

        The conversation's next turn (its match reaches the chain's last full block) waits for the return
        while the chain is away or returning. Any other request waits only once the return is under way and
        only when it gains at least ``return_hold_gain_tokens``; while the owner still decodes it is a miss.
        """
        state = self._view_state(rec)
        next_turn = virtual >= (rec.n_prompt_blocks - 1) * self.tokens_per_block
        gain = virtual - real >= self.config.return_hold_gain_tokens
        if state is CtxState.RETURNING and (next_turn or gain):
            return "return"
        if state is CtxState.AWAY and next_turn:
            return "return"
        return None

    def _hold_step(self, req_id: int, hold: _Hold) -> str:
        """One admission pass of a held request: ``hold`` (still held), ``reprobe`` (released, probe it in
        this pass) or ``released`` (released, not probed in this pass)."""
        rec = self.ledger.get(hold.rid)
        expired = self.iteration - hold.start >= hold.bound
        if rec is None or expired:
            self._end_hold(req_id)
            self.stats["holds_ended" if rec is None else "holds_expired"] += 1
            return "released"
        return "hold"

    def _end_hold(self, req_id: int) -> None:
        self._holds.pop(req_id, None)
        self._probe_memo.pop(req_id, None)

    def has_holds(self) -> bool:
        """Whether a request is held: the admission pass must run to end the hold even with no record left."""
        return bool(self._holds)

    def forget_request(self, req_id: int) -> None:
        self._holds.pop(req_id, None)
        self._probe_memo.pop(req_id, None)
        self._away_missed.pop(req_id, None)
        self._held_once = {k for k in self._held_once if k[0] != req_id}

    def _expire_holds(self) -> None:
        for req_id, hold in list(self._holds.items()):
            if self.iteration - hold.start >= hold.bound:
                self._holds.pop(req_id)
                self.stats["holds_expired"] += 1
