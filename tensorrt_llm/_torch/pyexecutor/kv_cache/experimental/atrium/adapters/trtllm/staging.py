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
"""Land at enqueue (``TRTLLM_ATRIUM_STAGE_GIB``): a ctx request still queued in the executor starts its landing early,
within a staging budget, where the request's GPU is known at enqueue (``caps.stages_at_enqueue``) or predicted by the
engine (``caps.stages_predicted``: attention DP, the hooks' ``ctx_stage`` / ``ctx_unstage`` on the predicted rank).
Mixed into ``AtriumRank``; ``stage_requests`` / ``unstage_requests`` serve the hooks.
"""

import collections
import time
from typing import Optional

import numpy as np

from ...service import protocol as P

from .rankstate import CtxReq


def stage_requests(rank, executor, requests, fields, predicted: bool) -> None:
    """The hooks' entry (``fields``: connector._enqueue_fields): ``on_enqueue`` (predicted False) stages where the
    request's GPU is known at enqueue (a server's ingress is its rank 0, the one GPU of a one-GPU server), and on an
    attention-TP context member starts the leader's lookups instead (tpctx.on_enqueue: the lookup only); ``ctx_stage``
    (predicted True) where the engine hands each queued request to the rank it predicts its balancer binds it to."""
    caps, tpctx = rank.cfg.caps, (None if predicted else rank.tpctx)
    if rank.role != "ctx" or not (rank.stage_budget or tpctx is not None):
        return
    if tpctx is not None:
        rank.lockstep.wake()  # (a paced idle loop takes the request in at once: lockstep.py _pace)
    if tpctx is None and caps is not None and not (caps.stages_predicted if predicted else caps.stages_at_enqueue):
        return
    for req in requests:
        f = fields(req, executor)
        if f is not None:
            (rank.exec_stage if tpctx is None else tpctx.on_enqueue)(*f)


def unstage_requests(rank, executor, requests, fields) -> None:
    """``ctx_unstage``: queued requests ``ctx_stage`` gave this rank that the balancer bound to another rank; what was
    staged for them goes (as for a cancelled request)."""
    if rank.role != "ctx" or not rank.stage_budget:
        return
    for req in requests:
        f = fields(req, executor)
        if f is not None:
            rank.exec_unstage(f[0])


class Staging:
    """Land at enqueue of ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ land at enqueue
    def exec_stage(self, ref: str, tokens: np.ndarray, prompt_len: int, scope, salt,
                   expect_gen: bool) -> bool:
        """ctx (the engine's enqueue): a request entered the executor's queue; its landing may start now, in queue
        order, within the staging budget (the pool thread: _pump_stage). False when staging is off."""
        if not self.stage_budget or self.degraded or not self.ready or int(prompt_len) <= self.tpb:
            return False
        with self._cv:
            if ref in self._staged or ref in self._ctx_by_ref:
                return False
            self._stage_q.append((str(ref), tokens, int(prompt_len), scope, salt, bool(expect_gen), time.monotonic()))
        self.counters["stage_enqueued"] += 1
        self.ch.wake()
        return True

    def exec_unstage(self, ref: str) -> None:
        """ctx: a queued request was cancelled before the executor took it in: its staged landing is released."""
        with self._cv:
            self._stage_q = collections.deque(x for x in self._stage_q if x[0] != ref)
            st = self._staged.get(ref)
        if st is not None:
            self._queue_job(("unstage", st, "cancel"))

    def _stage_bind(self, rid: int, ref: str, tokens, prompt_len: int, salt) -> bool:
        """(executor, exec_admit) The request is active now: its staged landing becomes its own (True), or it was
        not staged (still queued for staging: it leaves the staging queue)."""
        with self._cv:
            st = self._staged.get(ref)
            if st is None:
                n = len(self._stage_q)
                self._stage_q = collections.deque(x for x in self._stage_q if x[0] != ref)
                if len(self._stage_q) != n:
                    self.counters["stage_activated_unstaged"] += 1
                return False
            same = (st.prompt_len == prompt_len and st.salt == salt
                    and np.array_equal(np.asarray(st.tokens[:prompt_len]), np.asarray(tokens[:prompt_len])))
            if not same or st.freed:
                return False  # (its staged landing goes: _pump_stage sees it unbound past its TTL; computed anew)
            del self._staged[ref]
            st.rid, st.staged = rid, False
            st.seen_t = time.monotonic()
            self._ctx[rid] = st
            self._jobs.append(("active", st))  # (after its ADMIT: both go out on the pool thread, in order)
            self._cv.notify_all()
        self.ch.wake()
        self.counters["stage_used"] += 1
        return True

    def _job_active(self, st: CtxReq) -> None:
        """(pool thread) A staged request is active: the directory may make lookups wait for its prefill now."""
        self.ch.send({"t": P.ACTIVE, "req": st.ref})

    def _stage_need(self, prompt_len: int, st: Optional[CtxReq] = None) -> int:
        """Staging bytes a request counts: its landing's FA bytes once planned, its prompt's until then."""
        if st is not None and st.planned:
            return int(st.land_need or (self._land_bytes(st.q) if st.rs is not None or st.state != "ready" else 0))
        return self._land_bytes((int(prompt_len) - 1) // self.tpb)

    def _pump_stage(self, now: float) -> None:
        """(pool thread) Staged requests never activated within stage_ttl_s are released; then the staging queue
        is admitted in order while the budget allows."""
        with self._cv:
            stale = [st for st in self._staged.values() if now - st.t0 > self.stage_ttl_s]
            while self._stage_q and now - self._stage_q[0][6] > self.stage_ttl_s:
                self._stage_q.popleft()
                self.counters["stage_expired_queued"] += 1
        for st in stale:
            self._unstage(st, "ttl")
        if now < self._stage_hold_until:
            return
        while True:
            with self._cv:
                if not self._stage_q:
                    return
                used = sum(self._stage_need(st.prompt_len, st) for st in self._staged.values())
                ref, tokens, plen, scope, salt, expect_gen, t_enq = self._stage_q[0]
                if used + self._stage_need(plen) > self.stage_budget:
                    self.counters["stage_full"] += 1
                    return  # (in order: the head waits, the ones behind it wait with it)
                self._stage_q.popleft()
                self._stage_ids -= 1
                st = CtxReq(self._stage_ids, ref, tokens, plen, (plen - 1) // self.tpb, scope, salt, expect_gen,
                            t0=t_enq)
                st.snap_lo = max(0, st.k - self.win_blocks)
                st.staged = True
                self._staged[ref] = st
                self._ctx_by_ref[ref] = st
            self.counters["stage_started"] += 1
            self._job_admit(st)

    def _unstage(self, st: CtxReq, why: str) -> None:
        """(pool thread) A staged request's landing is released: its receive cache closes, the directory forgets
        the request (CTX_FREE). Under pressure it goes back to the front of the staging queue, to land again."""
        with self._cv:
            if self._staged.get(st.ref) is not st:
                return  # (activated meanwhile: its landing is the request's now)
            del self._staged[st.ref]
            st.freed = True
        self._job_abandon(st)
        self.counters[f"stage_released_{why}"] += 1
        if why == "pressure":
            with self._cv:
                self._stage_q.appendleft((st.ref, st.tokens, st.prompt_len, st.scope, st.salt, st.expect_gen, st.t0))

    def _job_unstage(self, st: CtxReq, why: str) -> None:
        self._unstage(st, why)

    def _job_unstage_pressure(self, need: int) -> None:
        """(pool thread) The scheduler is short of pages: staged landings go, the newest first, until ``need`` bytes
        are free again (all of them when ``need`` is 0); no staging for stage_backoff_s."""
        with self._cv:
            sts = sorted(self._staged.values(), key=lambda s: s.t0, reverse=True)
        freed = 0
        for st in sts:
            if need and freed >= need:
                break
            freed += self._stage_need(st.prompt_len, st)
            self._unstage(st, "pressure")
        self._stage_hold_until = time.monotonic() + self.stage_backoff_s
        self.counters["stage_pressure"] += 1

    def _stage_pressure(self, need: int) -> bool:
        """(executor) Staged landings hold pages the scheduler lacks: they go (on the pool thread). True: some do."""
        if not self._staged:
            return False
        self._jobs.append(("unstage_pressure", int(need)))
        return True
