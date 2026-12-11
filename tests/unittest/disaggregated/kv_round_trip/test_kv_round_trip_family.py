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
"""KV round trip family key, block digests and time-bound admission probe on CPU fakes.

Covers ``family_key`` and ``KvRoundTripConfig.probe_budget_us`` (no GPU, no native bindings).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

family = F.round_trip_module("family")
CtxState = F.records.CtxState

TPB = 32
N_BLOCKS = 6
N_PROMPT = TPB * N_BLOCKS - 5  # 5 full blocks and a partial last block


def _tokens(n, seed=0):
    return np.random.default_rng(seed).integers(0, 200_000, size=n, dtype=np.int32)


def _fork(base, at_token, n, seed):
    """``n`` tokens equal to ``base`` up to ``at_token``, different after it."""
    out = _tokens(n, seed)
    out[:at_token] = base[:at_token]
    if at_token < n:
        out[at_token] = base[at_token] + 1 if at_token < base.size else out[at_token]
    return out


def _llm_req(rid, tokens, parent=None, conv=None, **kw):
    """The LlmRequest surface the family code reads."""
    toks = np.asarray(tokens, dtype=np.int32)
    return SimpleNamespace(
        py_request_id=rid,
        prompt_len=int(toks.size),
        get_tokens_view=lambda beam, _t=toks: _t,
        py_subagent_affinity_id=parent,
        py_conversation_params=None if conv is None else SimpleNamespace(conversation_id=conv),
        **kw,
    )


def _queued_req(tokens, parent=None, conv=None):
    """A queued executor request: parent id in its scheduling parameters, a list of input tokens."""
    return SimpleNamespace(
        input_token_ids=[int(t) for t in tokens],
        py_scheduling_params=SimpleNamespace(subagent_affinity_id=parent),
        py_conversation_params=None if conv is None else SimpleNamespace(conversation_id=conv),
    )


# ---- knobs ----


# ---- family key and digests ----


def test_family_key_prefers_the_parent_session_id():
    t = _tokens(8)
    assert family.family_key(_llm_req(1, t, parent="root", conv="sub-1")) == "root"
    assert family.family_key(_llm_req(1, t, parent="  ", conv="main")) == "main"
    assert family.family_key(_llm_req(1, t)) is None
    assert family.family_key(_queued_req(t, parent="root", conv="sub-2")) == "root"
    assert family.family_key(_queued_req(t, conv="main")) == "main"
    assert family.family_key(_llm_req(1, t, conv="main", is_dummy_request=True)) is None
    assert family.family_key(_llm_req(1, t, conv="main", multimodal_hashes=[[1]])) is None


def test_digests_cover_full_blocks_and_find_the_fork():
    base = _tokens(N_PROMPT)
    d = family.block_digests(base, N_PROMPT, TPB)
    assert d.dtype == np.uint64 and d.size == N_PROMPT // TPB
    # A list and an int64 array give the digests of the int32 view.
    assert np.array_equal(d, family.block_digests([int(x) for x in base], N_PROMPT, TPB))
    assert np.array_equal(d, family.block_digests(base.astype(np.int64), N_PROMPT, TPB))
    for at in (0, 1, TPB - 1, TPB, 3 * TPB + 7, N_PROMPT):
        other = family.block_digests(_fork(base, at, N_PROMPT + 64, 5), N_PROMPT + 64, TPB)
        n = min(at // TPB, d.size)
        assert np.array_equal(d[:n], other[:n]) and (n == d.size or d[n] != other[n])
    assert family.block_digests(base, TPB - 1, TPB).size == 0
    # Odd block sizes take the widening path.
    odd = family.block_digests(base, 99, 33)
    assert odd.size == 3 and np.array_equal(odd, family.block_digests(base, 99, 33))


def test_prompt_tokens_reads_each_request_form():
    t = _tokens(70)
    toks, n = family.prompt_tokens(_llm_req(1, t))
    assert n == 70 and np.array_equal(np.asarray(toks), t)
    toks, n = family.prompt_tokens(_queued_req(t))
    assert n == 70 and list(toks) == [int(x) for x in t]
    assert family.prompt_tokens(SimpleNamespace()) == (None, 0)


# ---- time-bound admission probe ----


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


def test_budget_stops_probing_and_later_passes_reach_the_rest(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_budget_us=1000, probe_head=0)
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        fake.t += 600e-6
        return (0, 0, -1, 0)  # nothing away on its path

    waiting = [SimpleNamespace(py_request_id=i) for i in range(6)]
    # The requests (and the record) have no family, so the prefilter lets every request through.
    # 600 us < 1000 us after one probe, 1200 us after two: the other four are held for this pass.
    assert ctx.admission(waiting, probe) == {2, 3, 4, 5}
    assert probed == [0, 1]
    assert ctx.stats["probe_budget_hits"] == 1 and ctx.stats["probe_budget_skipped"] == 4
    # The memoized head costs nothing; the four held ones are probed now, past the budget.
    assert ctx.admission(waiting, probe) == set()
    assert probed[2:] == [2, 3, 4, 5] and ctx.stats["probe_budget_exempt"] == 4
    assert ctx.admission(waiting, probe) == set()
    assert probed[6:] == []  # every decision memoized
    assert ctx.stats["probe_budget_hits"] == 1 and ctx.stats["probe_budget_skipped"] == 4
    assert ctx.probe_prefilter_on is True
    assert ctx.stats["probe_prefilter_unknown"] == 3


def test_a_slow_first_probe_still_runs(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_budget_us=100, probe_head=0)
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        fake.t += 1.0
        return (0, 0, -1, 0)

    ctx.admission([SimpleNamespace(py_request_id=i) for i in range(3)], probe)
    assert probed == [0]


def test_held_requests_stay_held_past_the_budget(monkeypatch):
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

    waiting = [SimpleNamespace(py_request_id=i) for i in (1, 2, 3)]
    # 1 is return-held; 2 and 3 are held for this pass by the budget.
    assert ctx.admission(waiting, probe) == {1, 2, 3}
    assert ctx.stats["holds_return"] == 1 and ctx.stats["probe_budget_skipped"] == 2
    # The hold is honoured before the budget is looked at; 2 and 3 are probed now and admitted.
    assert ctx.admission(waiting, probe) == {1}
    assert ctx.stats["probe_budget_exempt"] == 2


def _fam_req(i, conv):
    return SimpleNamespace(
        py_request_id=i, py_conversation_params=SimpleNamespace(conversation_id=conv)
    )


def _family_away_ctx(**config_kwargs):
    p = F.make_pair(config_kwargs=config_kwargs)
    ctx = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    ctx.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen", family="A")
    ctx.ctx_snapshot(7, {0: F.gen_peer(0, table)})
    ctx.ctx_release(7)
    assert ctx.ledger.get(7).state is CtxState.AWAY
    return p, ctx


def test_prefilter_is_off_without_a_budget_and_on_with_the_default_one():
    p = F.make_pair()
    assert p.ctx[0].probe_prefilter_on is False
    cfg = F.config.KvRoundTripConfig(return_path="loopback")
    assert cfg.probe_prefilter is False and cfg.probe_budget_us == 2000
    q = F.make_pair(config_kwargs={"probe_budget_us": cfg.probe_budget_us})
    assert q.ctx[0].probe_prefilter_on is True


def test_prefilter_skips_families_without_a_live_record():
    p, ctx = _family_away_ctx(probe_prefilter=True, probe_head=1)
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        return (0, 0, -1, 0)

    # 1 and 2 are of another family, 3 has no family, 4 is of the record's family. The head of one counts
    # only what the prefilter lets through.
    waiting = [
        _fam_req(1, "B"),
        _fam_req(2, "C"),
        SimpleNamespace(py_request_id=3),
        _fam_req(4, "A"),
    ]
    assert ctx.admission(waiting, probe) == set()
    assert probed == [3] and ctx.stats["probe_prefiltered"] == 2
    assert ctx.stats["probe_skipped_tail"] == 1
    # The record leaves: nothing of family A is live any more, so its member is not probed either.
    ctx.ledger.remove(7)
    assert ctx.ledger.families() == {}
    ctx.admission([_fam_req(4, "A")], probe)
    assert probed == [3] and ctx.stats["probe_prefiltered"] == 3


def test_prefilter_probes_everyone_while_a_live_record_has_no_family():
    p, ctx = _family_away_ctx(probe_prefilter=True, probe_head=0)
    ctx.ctx_plan(8, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")  # no family
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        return (0, 0, -1, 0)

    ctx.admission([_fam_req(1, "B"), _fam_req(2, "A")], probe)
    assert probed == [1, 2] and ctx.stats["probe_prefilter_unknown"] == 1


def test_budget_never_admits_the_next_turn_unprobed(monkeypatch):
    """A budget that probes one request per pass holds the chain's next turn behind it, never admits it.

    2.5 ms per probe and a 2000 us budget: the next turn must not be scheduled unprobed while its chain may
    be returning.
    """
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _family_away_ctx(probe_budget_us=2000, probe_head=0)
    tag = ctx.ledger.get(7).tag
    next_turn = (N_BLOCKS - 1) * TPB
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        fake.t += 2.5e-3
        if req.py_request_id == 3:
            return (0, next_turn, 0, tag)
        return (0, 0, -1, 0)

    # 1, 2 and 3 are family members (3 is the chain's next turn); 10 and 11 are of other families.
    waiting = [
        _fam_req(10, "B"),
        _fam_req(1, "A"),
        _fam_req(2, "A"),
        _fam_req(11, "C"),
        _fam_req(3, "A"),
    ]
    assert ctx.admission(waiting, probe) == {2, 3}
    assert probed == [1] and ctx.stats["probe_prefiltered"] == 2
    assert ctx.stats["probe_budget_skipped"] == 2 and ctx.stats["holds_return"] == 0
    # The next pass probes both past the budget: the next turn is now return-held.
    assert ctx.admission(waiting, probe) == {3}
    assert probed[1:] == [2, 3] and ctx.stats["holds_return"] == 1
    assert ctx.stats["probe_budget_exempt"] == 2
    # 10 and 11 were never probed.
    assert 10 not in probed and 11 not in probed


def test_no_budget_probes_every_candidate(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(F.round_trip_module("ctx_admission"), "time", fake)
    p, ctx = _away_ctx(probe_head=0)
    probed = []

    def probe(req):
        probed.append(req.py_request_id)
        fake.t += 1.0
        return (0, 0, -1, 0)

    ctx.admission([SimpleNamespace(py_request_id=i) for i in range(5)], probe)
    assert probed == [0, 1, 2, 3, 4] and ctx.stats["probe_budget_hits"] == 0


# ---- runtime wiring ----


def _runtime_pair(monkeypatch):
    import test_kv_round_trip_runtime as R

    monkeypatch.setattr(R.runtime, "_unique_rid", lambda req: req.rid)
    monkeypatch.setattr(R.runtime, "_free_reason", lambda req: req.reason)
    cfg = F.cfg(
        return_path="loopback",
        reserve_mb=1,
        release_cap=1,
    )
    net = R._Net()
    lb = F.transport.LoopbackTransport()
    ctx = R._runtime(0, "ctx-ep-0", net, lb, cfg)
    gen = R._runtime(1, "gen-ep-1", net, lb, cfg)
    net.listeners["ctx-ep-0"] = ctx.worker.attached[0]
    net.listeners["gen-ep-1"] = gen.worker.attached[1]
    return R, SimpleNamespace(ctx=ctx, gen=gen, net=net, lb=lb, cfg=cfg)


def _hand_off(R, p, creq):
    """Plan, snapshot and release ``creq`` through the runtime hooks (the flow of test_kv_round_trip_runtime._start)."""
    rid = creq.rid
    p.ctx.rt.on_context_done(creq, R._Cache(p.ctx.kv, N_BLOCKS))
    greq = R._gen_req(rid)
    p.gen.rt.gen_note_prompt(rid, greq)
    receiver_req = SimpleNamespace(
        unique_rid=rid, block_ids_per_layer_groups=[R.TABLE, R.TABLE + 1000]
    )
    peer_infos = SimpleNamespace(
        instance_name="inst0", sender_endpoints={0: "ctx-ep-0"}, round_trip_return="loopback"
    )
    got = p.gen.rt.on_dispatch(None, receiver_req, peer_infos, [0])
    info = SimpleNamespace(
        instance_name="inst1",
        instance_rank=1,
        block_ids_per_layer_groups=[R.TABLE, R.TABLE + 1000],
        round_trip_return=got,
    )
    p.ctx.worker.snapshots[rid] = [(info, "gen-ep-1")]
    p.ctx.rt.ctx_send_completed(rid)
    p.ctx.rt.on_ctx_closed(creq)
    return p.ctx.rt.ctx.ledger.get(rid)


def _ctx_llm_req(rid, tokens, **kw):
    req = _llm_req(rid, tokens, **kw)
    req.rid = rid
    req.is_context_only_request = True
    req.is_dummy_request = False
    return req


def test_runtime_plans_the_family_of_every_record(monkeypatch):
    """The admission prefilter counts the live records per family."""
    R, p = _runtime_pair(monkeypatch)
    rec = _hand_off(R, p, _ctx_llm_req(7, _tokens(N_PROMPT), parent="root", conv="sub-1"))
    assert rec.family == "root"
    assert p.ctx.rt.ctx.ledger.families() == {"root": 1}
