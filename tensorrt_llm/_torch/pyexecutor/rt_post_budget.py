# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgeted post-launch slot of the overlap executor (default off).

After the forward launch the executor thread has until the previous step's GPU work ends (the wait that follows) to
do host work for free. Admitting a request (fetch: prompt-token list + LlmRequest build; gen-init KV allocation) and
closing a finished request's cache cost O(tokens) each; at 100K-1M tokens one of them alone can exceed that slack, the
GPU then idles at the step boundary, and in lockstep (a shared expert-parallel MoE) every executor of the domain waits.

``TRTLLM_RT_POST_BUDGET_US=<B>`` holds that work to an estimated B us per iteration and moves the rest to later
iterations:
* new generation-only requests (no children) are staged: their prompt-token list and their LlmRequest are built in
  separate iterations when both do not fit, and they are activated in FIFO order; the lists are freed in chunks;
* the gen-init KV allocation of a request activated in this slot, or beyond the budget, waits for a later slot (the
  scheduler skips the request until then: ``KVCacheManagerV2`` gate); one the scheduler's gen-init headroom gate
  refuses is left to the scheduling pass;
* deferred cache closes run last with the budget left (after 8 iterations at the latest).
The fetch and the gen-init allocation of new requests run in the post-launch slot (the scheduler then takes the
requests fetched there), as long as the loop keeps stepping. Estimates are per token (GB300): getter 7.4 ns,
LlmRequest build 8, allocation 16, close 25, list free 10. Every decision depends only on token counts and the
iteration counter, the same on every rank of the instance, so collectives stay aligned.
``TRTLLM_RT_POST_BUDGET_AB_ITERS=<N>``: on in even blocks of N iterations, off in odd ones (in-run A/B).

Hooks (one line each): executor ``__init__`` (create), the post-launch
slot (``post_slot`` instead of the closes / preadmit when ``on()``), the scheduling-path fetch (``take_new``), the
pop capacity (``staged_count``), the request merge (``stage``), ``KVCacheManagerV2.prepare_disagg_gen_init`` and
``free_resources`` (``kvm._rt_gate`` / ``kvm._rt_forget``).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

from tensorrt_llm.logger import logger

NS = {"get": 7.4, "build": 8.0, "build_fast": 1.0, "prep": 16.0, "close": 25.0, "free": 10.0}
# TRTLLM_RT_POST_SAME_SLOT_PREP=1 (default off): a generation request built in this slot takes its
# gen-init KV allocation in the same slot when it fits the budget (one iteration earlier for every admitted
# generation request). _AB_ITERS=<N>: on in even blocks of N iterations only (in-run A/B).
_SAME_SLOT = os.environ.get("TRTLLM_RT_POST_SAME_SLOT_PREP", "") == "1"
_SAME_SLOT_AB = int(os.environ.get("TRTLLM_RT_POST_SAME_SLOT_PREP_AB_ITERS", "0") or 0)


class RtPostBudget:
    def __init__(self, ex, budget_us: float):
        self.ex = ex
        self.budget = budget_us
        self.ab_iters = int(os.environ.get("TRTLLM_RT_POST_BUDGET_AB_ITERS", "0") or 0)
        self.stage_q: List[list] = []  # [RequestQueueItem, token list or None, tokens]
        self.free_q: List[list] = []
        self.new: list = []  # LlmRequests activated in post-launch slots, for the scheduler
        self.in_post = False
        self.bypass = False
        self.spent = 0.0
        self.close_wait = 0
        self.preadmitted = set()
        self.deferred = set()
        self.act_it = {}  # request id -> iteration its LlmRequest was built in a post-launch slot
        # slots, staged, activated, getter steps, build steps, free chunks, gen-init deferred, closes held
        self.stats = [0] * 8
        self._gated = None

    @staticmethod
    def create(ex) -> Optional["RtPostBudget"]:
        b = float(os.environ.get("TRTLLM_RT_POST_BUDGET_US", "0") or 0)
        if b <= 0:
            return None
        if getattr(ex, "enable_attention_dp", False) or getattr(ex.dist, "pp_size", 1) > 1:
            logger.warning(
                "[rt_post] TRTLLM_RT_POST_BUDGET_US needs TP without attention DP or PP: off"
            )
            return None
        logger.info(f"[rt_post] budgeted post-launch slot on: {b:.0f} us per iteration")
        return RtPostBudget(ex, b)

    # ---- state ----
    def on(self) -> bool:
        if self.ab_iters > 0 and (self.ex.iter_counter // self.ab_iters) % 2 == 1:
            return False
        return True

    def owns_fetch(self) -> bool:
        """The post-launch slot fetched this iteration's new requests (the loop keeps stepping)."""
        ex = self.ex
        return self.on() and (getattr(ex, "_always_step", False) or bool(ex.active_requests))

    def staged_count(self) -> int:
        return len(self.stage_q)

    def take_new(self) -> list:
        """Requests activated in post-launch slots (and, on a base with TRTLLM_RT_PREADMIT, the ones its own
        post-launch fetch left in ``_rt_new_requests`` before an A/B switch), for the scheduler."""
        out, self.new = self.new, []
        legacy = getattr(self.ex, "_rt_new_requests", None)
        if legacy:
            out = list(legacy) + out
            legacy.clear()
        return out

    def _fits(self, kind: str, n: int) -> bool:
        return self.spent <= 0 or self.spent + NS[kind] * n / 1e3 <= self.budget

    def _charge(self, kind: str, n: int) -> None:
        self.spent += NS[kind] * n / 1e3

    def _mark(self, name: str, **kw) -> None:
        hs = getattr(self.ex, "_rt_hs", None)
        if hs is not None and hasattr(hs, "post_mark"):
            hs.post_mark(name, **kw)

    # ---- the post-launch slot ----
    def post_slot(self, can_queue: bool) -> None:
        self.spent = 0.0
        self.stats[0] += 1
        self._install_gate()
        if can_queue and (getattr(self.ex, "_always_step", False) or self.ex.active_requests):
            self.in_post = True
            try:
                self.new.extend(self.ex._fetch_and_activate_new_requests())
                self._mark("fetch", new=len(self.new))
                self._prepare()
            finally:
                self.in_post = False
        if getattr(self.ex, "_kv_defer_close_armed", False):
            self._closes()
        after = getattr(self.ex, "_kv_pool_after_launch", None)
        if after is not None:
            after()
        self._free()
        st = self.stats
        if st[0] in (1, 1000) or st[0] % 20000 == 0:
            logger.info(
                f"[rt_post] budget {self.budget:.0f} us: slots {st[0]} staged {st[1]} "
                f"activated {st[2]} getter steps "
                f"{st[3]} build steps {st[4]} free chunks {st[5]} gen-init deferred "
                f"{st[6]} closes held {st[7]}"
            )

    def stage(self, new_requests: list) -> Tuple[list, list]:
        """At the request merge: returns (items for the stock merge now, LlmRequests built from staged items)."""
        if not self.in_post and not self.stage_q:
            return new_requests, []
        from tensorrt_llm.bindings.executor import RequestType

        from .llm_request import executor_request_to_llm_request

        now = []
        for it in new_requests:
            req = getattr(it, "request", None)
            if (
                req is not None
                and not getattr(it, "child_req_ids", None)
                and req.request_type == RequestType.REQUEST_TYPE_GENERATION_ONLY
            ):
                n = getattr(req, "num_input_tokens", None)
                self.stage_q.append([it, None, int(n) if n is not None else -1])
                self.stats[1] += 1
            else:
                now.append(it)
        excl = self.ex._should_exclude_last_generation_logits()
        fast = bool(getattr(self.ex, "_fast_request_build", False))  # int32 build: no token list
        budgeted = self.in_post
        ready = []
        while self.stage_q:
            ent = self.stage_q[0]
            it, toks, n = ent
            if fast:
                if budgeted and not self._fits("build_fast", max(n, 0)):
                    break
                req = executor_request_to_llm_request(
                    it.id, it.request, it.child_req_ids, excl, fast_input_tokens=True
                )
                if budgeted:
                    self._charge("build_fast", max(n, 0))
                    self.act_it[req.py_request_id] = self.ex.iter_counter
                self.stage_q.pop(0)
                self.stats[2] += 1
                ready.append(req)
                continue
            if toks is None:
                if budgeted and n >= 0 and not self._fits("get", n):
                    break
                ent[1] = toks = it.request.input_token_ids
                if (
                    n < 0
                ):  # binding without num_input_tokens: the list gives it (the same on every rank)
                    ent[2] = n = len(toks)
                self.stats[3] += 1
                if budgeted:
                    self._charge("get", n)
            if budgeted and not self._fits("build", n):
                break
            req = executor_request_to_llm_request(
                it.id, it.request, it.child_req_ids, excl, input_token_ids=toks
            )
            self.stats[4] += 1
            if budgeted:
                self._charge("build", n)
                self.act_it[req.py_request_id] = self.ex.iter_counter
            self.stage_q.pop(0)
            self.free_q.append(toks)
            self.stats[2] += 1
            ready.append(req)
        if not budgeted:
            for lst in self.free_q:
                lst.clear()
            self.free_q = []
        if budgeted:
            self._mark(
                "stage",
                staged=len(self.stage_q),
                stage_isl=[e[2] for e in self.stage_q],
                est_us=round(self.spent),
            )
        return now, ready

    def _prepare(self) -> None:
        """Gen-init KV allocation of active requests (the preadmit loop) within the budget."""
        ex = self.ex
        kvm = ex.kv_cache_manager
        prepare = getattr(kvm, "prepare_disagg_gen_init", None)
        kv_map = getattr(kvm, "kv_cache_map", None)
        if prepare is None or kv_map is None:
            return
        blocked = False
        prep = []
        # the scheduling pass's gen-init headroom gate (None: off), built at the first allocation
        gate, gated = None, False
        for req in ex.active_requests:
            if not (
                req.is_disagg_generation_init_state
                and not getattr(req, "is_dummy", False)
                and req.py_request_id not in kv_map
            ):
                continue
            rid = req.py_request_id
            n = int(getattr(req, "prompt_len", 0) or 0)
            same_slot = _SAME_SLOT and (
                _SAME_SLOT_AB <= 0 or (ex.iter_counter // _SAME_SLOT_AB) % 2 == 0
            )
            if (
                blocked
                or (self.act_it.get(rid) == ex.iter_counter and not same_slot)
                or not self._fits("prep", n)
            ):
                if rid not in self.deferred:
                    self.stats[6] += 1
                self.deferred.add(rid)
                blocked = True  # FIFO: later requests wait too
                continue
            self.deferred.discard(rid)
            if not gated:
                build = getattr(getattr(ex, "scheduler", None), "_gen_init_headroom", None)
                gate = build(ex.active_requests) if build is not None else None
                gated = True
            if gate is not None:
                from .scheduler.scheduler_v2 import gen_init_tokens

                tokens, draft = gen_init_tokens(kvm, req)
                if gate.refusal(req, tokens, draft) is not None:
                    continue  # not allocated here: the scheduling pass applies the gate again and holds it
            self.bypass = True
            try:
                ok = prepare(req)
            finally:
                self.bypass = False
            if not ok:
                break
            if gate is not None:
                gate.commit(req, tokens, draft)
            self.preadmitted.add(rid)
            self.act_it.pop(rid, None)
            self._charge("prep", n)
            prep.append(n)
        self._mark("prepare", prepared=len(prep), prep_isl=prep)

    def _closes(self) -> None:
        kvm = self.ex.kv_cache_manager
        pending = getattr(kvm, "_deferred_closes", ())
        if not pending:
            self.close_wait = 0
            self._mark("close")
            return
        self.close_wait += 1
        caps = [int(kvc.capacity) for _rid, kvc in pending]
        room = int((self.budget - self.spent) * 1e3 / NS["close"])
        forced = self.spent <= 0 or self.close_wait >= 8
        if not forced and caps[0] > room:
            self.stats[7] += 1
            self._mark("close", close_held=len(pending))
            return
        k, used = 0, 0
        while k < len(caps) and (k == 0 or used + caps[k] <= room):
            used += caps[k]
            k += 1
        # close the first k with the manager's own flush (its body differs across bases)
        rest = pending[k:]
        kvm._deferred_closes = pending[:k]
        kvm.flush_deferred_closes()
        kvm._deferred_closes = (*rest, *getattr(kvm, "_deferred_closes", ()))
        if not kvm._deferred_closes:
            self.close_wait = 0
        self._charge("close", used)
        self._mark("close", closes=k, close_cap=caps[:k], close_left=len(caps) - k)

    def _free(self) -> None:
        backlog = sum(len(x) for x in self.free_q)
        while self.free_q:
            room = int((self.budget - self.spent) * 1e3 / NS["free"])
            big = backlog > 4_000_000
            if room < 16384 and not big:
                break
            lst = self.free_q[0]
            k = min(len(lst), max(room, 65536) if big else room, 262144)
            del lst[len(lst) - k :]
            backlog -= k
            self._charge("free", k)
            self.stats[5] += 1
            if not lst:
                self.free_q.pop(0)
            if not big and self.spent >= self.budget:
                break

    # ---- KV manager gate ----
    def _install_gate(self) -> None:
        kvm = self.ex.kv_cache_manager
        if self._gated is kvm:
            return
        me = self

        def gate(req):
            """prepare_disagg_gen_init: True when the post-launch slot allocated it, False while it waits for a slot."""
            if me.bypass:
                return None
            rid = req.py_request_id
            if rid in me.preadmitted:
                me.preadmitted.discard(rid)
                if rid in kvm.kv_cache_map:
                    return True
                return None
            if rid in me.deferred and me.on():
                return False
            me.deferred.discard(rid)
            return None

        def forget(rid):
            me.preadmitted.discard(rid)
            me.deferred.discard(rid)
            me.act_it.pop(rid, None)

        kvm._rt_gate = gate
        kvm._rt_forget = forget
        self._gated = kvm
