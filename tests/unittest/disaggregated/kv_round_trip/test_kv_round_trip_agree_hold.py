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
"""KV round trip admission holds and the PP stage agreement on CPU (no torch, no GPU, no native bindings).

The KV round trip admission's probe time budget never holds a request the stage agreement proposed or confirmed
(``agreed``), and a request the KV round trip admission does hold for longer is dropped from the agreement on every
stage (``PPStageAgreement.drop_held``) rather than forgotten on the first rank only. ``pp_stage_agree.py``
needs only the standard library, so it is loaded from its file here.
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState

TPB = 32
N_BLOCKS = 6
N_PROMPT = TPB * N_BLOCKS - 5


def _load_pp_stage_agree():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(
        here, "..", "..", "..", "..", "tensorrt_llm", "_torch", "pyexecutor", "pp_stage_agree.py"
    )
    spec = importlib.util.spec_from_file_location(
        "round_trip_test_pp_stage_agree", os.path.abspath(path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A = _load_pp_stage_agree()


# ---- KV round trip admission: the probe budget and agreed requests ----


class _FakeTime:
    def __init__(self):
        self.t = 0.0

    def perf_counter(self):
        return self.t


def _away_ctx(**config_kwargs):
    p = F.make_pair(config_kwargs=config_kwargs)
    ctx = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    ctx.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ctx_snapshot(7, {0: F.gen_peer(0, table)})
    ctx.ctx_release(7)
    assert ctx.ledger.get(7).state is CtxState.AWAY
    return p, ctx


def test_budget_never_holds_an_agreed_request(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_budget_us=1000, probe_head=0)
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        fake.t += 600e-6
        return (0, 0, -1, 0)

    waiting = [SimpleNamespace(py_request_id=i) for i in range(6)]
    agreed_ids = {3, 5}
    # After two probes the budget is spent: 2 and 4 are held for this pass; 3 and 5 are agreed and
    # probed anyway.
    assert ctx.admission(waiting, probe, agreed_ids.__contains__) == {2, 4}
    assert probed == [0, 1, 3, 5]
    assert ctx.stats["probe_budget_skipped"] == 2 and ctx.stats["probe_budget_agreed"] == 2
    assert ctx.stats["probe_budget_hits"] == 1 and ctx.stats["round_trip_held_agreed"] == 0


def test_without_agreed_the_budget_holds_as_before(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_budget_us=1000, probe_head=0)

    def probe(req):
        fake.t += 600e-6
        return (0, 0, -1, 0)

    waiting = [SimpleNamespace(py_request_id=i) for i in range(6)]
    assert ctx.admission(waiting, probe) == {2, 3, 4, 5}
    assert ctx.stats["probe_budget_agreed"] == 0


def test_a_return_hold_of_an_agreed_request_is_counted(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_budget_us=1000, probe_head=0)
    tag = ctx.ledger.get(7).tag
    next_turn = (N_BLOCKS - 1) * TPB

    def probe(req):
        fake.t += 2e-3
        if req.py_request_id == 1:
            return (0, next_turn, 0, tag)
        return (0, 0, -1, 0)

    waiting = [SimpleNamespace(py_request_id=i) for i in (1, 2)]
    agreed_ids = {1}
    assert ctx.admission(waiting, probe, agreed_ids.__contains__) == {1, 2}
    assert ctx.stats["holds_return"] == 1 and ctx.stats["round_trip_held_agreed"] == 1
    # A later pass of the same hold while the request is still agreed counts it again.
    assert ctx.admission(waiting, probe, agreed_ids.__contains__) == {1}
    assert ctx.stats["holds_return"] == 1 and ctx.stats["round_trip_held_agreed"] == 2
    # The executor dropped 1's agreement: later passes of the same hold no longer count it.
    agreed_ids.clear()
    assert ctx.admission(waiting, probe, agreed_ids.__contains__) == {1}
    assert ctx.stats["round_trip_held_agreed"] == 2


# ---- PP stage agreement: a request the KV round trip holds is dropped on every stage ----


def _req(rid, prompt_len=6 * TPB + 10):
    return SimpleNamespace(
        py_request_id=rid,
        prompt_len=prompt_len,
        is_context_init_state=True,
        is_first_context_chunk=True,
        is_dummy_request=False,
        is_attention_dp_dummy=False,
    )


class _Stage:
    """One stage: its agreement, its own requests and a pool where every prefix is ``prefix`` tokens."""

    def __init__(self, pp_rank, n, prefix=2 * TPB, max_reserved=A.DEFAULT_MAX_RESERVED):
        self.agreement = A.PPStageAgreement(pp_rank, 2, 1, True, max_reserved=max_reserved)
        self.reqs = {rid: _req(rid) for rid in range(n)}
        self.prefix = prefix
        self.num_released = 0

    def reserve(self, req, cap):
        depth = self.prefix if cap is None else min(self.prefix, cap)
        A.set_reserved_depth(req, depth)
        return depth

    def release(self, req):
        if A.reserved_depth(req) is not None:
            self.num_released += 1
        A.set_reserved_depth(req, None)

    def reserved(self):
        return {rid for rid, req in self.reqs.items() if A.reserved_depth(req) is not None}


class _Pair:
    """The first rank and one follower, exchanging the schedule message and the lagged reports."""

    def __init__(self, n, drop_held=True, **stage_kwargs):
        self.leader = _Stage(0, n, **stage_kwargs)
        self.follower = _Stage(1, n, **stage_kwargs)
        self.drop_held = drop_held
        self.reports = {}

    def tick(self, round_trip_held=frozenset()):
        lead = self.leader.agreement
        due = lead.reports_due()
        if due is not None:
            lead.accept(1, self.reports.pop(due), due)
        if round_trip_held and self.drop_held:
            for rid in lead.drop_held(round_trip_held):
                self.leader.release(self.leader.reqs[rid])
        held = lead.step(
            [r for rid, r in self.leader.reqs.items() if rid not in round_trip_held],
            self.leader.reserve,
            lambda req: A.reserved_depth(req) is not None,
        )
        proposals = lead.take_proposals()
        lead.advance()
        fol = self.follower.agreement
        fol.answer_proposals(
            proposals,
            self.follower.reqs,
            self.follower.reserve,
            self.follower.release,
            lambda req: self.follower.prefix,
        )
        self.reports[fol.iteration] = fol.build_report()
        fol.advance()
        return held

    def agreed(self):
        return {rid for rid in self.leader.reqs if self.leader.agreement.holds(rid)}


def test_confirmed_request_held_by_round_trip_is_dropped_on_every_stage():
    pair = _Pair(3)
    pair.tick()
    assert pair.tick() == set()  # every depth confirmed
    assert pair.agreed() == {0, 1, 2}
    pair.tick(round_trip_held={1})
    lead = pair.leader.agreement
    assert not lead.holds(1) and lead.confirmed_depth(1) is None
    assert lead.num_dropped_held == 1
    # No stage keeps a reservation the first rank no longer counts.
    assert pair.leader.reserved() == pair.agreed() == {0, 2}
    assert pair.follower.reserved() == {0, 2}
    # Later holds of the same request drop nothing more.
    pair.tick(round_trip_held={1})
    assert lead.num_dropped_held == 1 and pair.follower.reserved() == {0, 2}
    # Once no longer held it is agreed again from scratch.
    pair.tick()
    assert pair.tick() == set()
    assert pair.agreed() == pair.leader.reserved() == pair.follower.reserved() == {0, 1, 2}


def test_proposed_request_held_by_round_trip_before_its_answers_is_dropped():
    pair = _Pair(2)
    pair.tick()  # proposals out, answers due next iteration
    assert pair.follower.reserved() == {0, 1}
    pair.tick(round_trip_held={0})
    lead = pair.leader.agreement
    assert not lead.holds(0) and lead.holds(1)
    assert lead.confirmed_depth(1) == 2 * TPB
    assert pair.follower.reserved() == pair.leader.reserved() == {1}


def test_stage_reservations_match_the_agreement_every_iteration():
    """KV round trip holds that come and go from one iteration to the next keep both stages' reservations in step.

    After each iteration the reservations on both stages are exactly the requests the first rank has proposed
    or confirmed, and the first rank never counts more than ``max_reserved`` of them.
    """
    pair = _Pair(5, max_reserved=3)
    pattern = [frozenset(), frozenset({2}), frozenset(), frozenset({1, 2}), frozenset({0})] * 4
    for round_trip_held in pattern:
        pair.tick(round_trip_held)
        agreed = pair.agreed()
        assert len(agreed) <= 3
        assert pair.leader.reserved() == agreed, (round_trip_held, agreed)
        assert pair.follower.reserved() == agreed, (round_trip_held, agreed)


def test_without_the_drop_the_step_forgets_and_the_follower_keeps_its_reservation():
    """The gap ``drop_held`` closes.

    ``step`` alone forgets a request left out of its waiting list and sends nothing, so the follower (and this
    rank) keep a reservation the agreement no longer counts.
    """
    pair = _Pair(2, drop_held=False)
    pair.tick()
    pair.tick()
    pair.tick(round_trip_held={1})
    assert not pair.leader.agreement.holds(1)
    assert 1 in pair.follower.reserved() and 1 in pair.leader.reserved()
