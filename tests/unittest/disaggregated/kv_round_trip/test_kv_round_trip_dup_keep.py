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
"""KV round trip duplicate-aware keep at the release (``KvRoundTripConfig.dup_keep``) on CPU fakes."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
import test_kv_round_trip_runtime as R  # noqa: E402

pytestmark = pytest.mark.cpu_only

dup = F.round_trip_module("dup_keep")
runtime = R.runtime
CtxState = F.records.CtxState

TPB = 32
N_BLOCKS = 6
N_PROMPT = TPB * N_BLOCKS - 5  # 5 full blocks and a partial last block


def _tokens(n, seed=0):
    return np.random.default_rng(seed).integers(0, 200_000, size=n, dtype=np.int32)


def _llm_req(rid, tokens, **kw):
    toks = np.asarray(tokens, dtype=np.int32)
    return SimpleNamespace(
        py_request_id=rid,
        prompt_len=int(toks.size),
        get_tokens_view=lambda beam, _t=toks: _t,
        **kw,
    )


def _queued_req(tokens):
    return SimpleNamespace(input_token_ids=[int(t) for t in tokens])


# ---- knob ----


# ---- keys and the index ----


def test_prefix_keys_match_equal_prefixes_at_both_depths():
    base = _tokens(N_PROMPT)
    n, key, key_less = dup.keys_of(_llm_req(1, base), TPB)
    assert n == N_PROMPT // TPB
    # The same prompt as a queued request (a list of tokens) gives the same keys.
    assert dup.keys_of(_queued_req(base), TPB) == (n, key, key_less)
    # One full block shorter: its own key is the chain's key one block less.
    shorter = dup.keys_of(_llm_req(2, base[: (n - 1) * TPB]), TPB)
    assert shorter[0] == n - 1 and shorter[1] == key_less
    # One full block longer: its key one block less is the chain's own key.
    longer = dup.keys_of(_llm_req(3, np.concatenate([base[: n * TPB], _tokens(TPB, 9)])), TPB)
    assert longer[0] == n + 1 and longer[2] == key
    # A different token in any full block changes both keys; the partial last block is not keyed.
    for at in (0, TPB + 3, (n - 1) * TPB):
        other = base.copy()
        other[at] += 1
        o = dup.keys_of(_llm_req(4, other), TPB)
        assert o[1] != key and (at >= (n - 1) * TPB or o[2] != key_less)
    tail = base.copy()
    tail[-1] += 1
    assert dup.keys_of(_llm_req(5, tail), TPB) == (n, key, key_less)
    # Block order matters: the keys are position-weighted.
    swapped = base.copy()
    swapped[:TPB], swapped[TPB : 2 * TPB] = base[TPB : 2 * TPB], base[:TPB]
    assert dup.keys_of(_llm_req(6, swapped), TPB)[1] != key
    assert dup.keys_of(SimpleNamespace(), TPB) == (0, 0, 0)


def test_match_depth_finds_same_one_shorter_and_one_longer_prompts():
    base = _tokens(N_PROMPT)
    n = N_PROMPT // TPB
    rec_keys = dup.keys_of(_llm_req(7, base), TPB)
    cases = [
        ([(10, _llm_req(10, base))], n),
        ([(11, _queued_req(base))], n),
        ([(12, _llm_req(12, base[: (n - 1) * TPB + 3]))], n - 1),
        ([(13, _llm_req(13, np.concatenate([base[: n * TPB], _tokens(40, 3)])))], n),
        ([(14, _llm_req(14, base[: (n - 2) * TPB]))], 0),  # two blocks short: not near the end
        ([(15, _llm_req(15, _tokens(N_PROMPT, 5)))], 0),
        ([], 0),
    ]
    for waiting, want in cases:
        dk = dup.DupKeep(TPB, lambda w=waiting: iter(w))
        assert dk.match_depth(rec_keys, 1) == want, waiting
    assert dup.DupKeep(TPB, lambda: iter(())).match_depth(None, 1) == 0
    # Dummy and multimodal requests are never keyed.
    for kw in ({"is_dummy_request": True}, {"multimodal_hashes": [[1]]}):
        dk = dup.DupKeep(TPB, lambda kw=kw: iter([(16, _llm_req(16, base, **kw))]))
        assert dk.match_depth(rec_keys, 1) == 0
        assert dk.keys_for(16, _llm_req(16, base, **kw)) is None


def test_probe_cost_is_bounded():
    base = _tokens(N_PROMPT)
    rec_keys = dup.keys_of(_llm_req(7, base), TPB)
    calls = []
    waiting = [(i, _llm_req(i, _tokens(N_PROMPT, 100 + i))) for i in range(8)]

    def source():
        calls.append(1)
        return iter(list(waiting))

    dk = dup.DupKeep(TPB, source)
    # Many releases in one iteration: one index build, each waiting request keyed once.
    for _ in range(50):
        assert dk.match_depth(rec_keys, 1) == 0
    assert len(calls) == 1 and dk.stats["keyed"] == 8 and dk.stats["builds"] == 1
    # Later iterations reuse the keys of requests that stay waiting.
    dk.match_depth(rec_keys, 2)
    assert len(calls) == 2 and dk.stats["keyed"] == 8
    # A request that left is forgotten; a new one is keyed once.
    waiting[:] = waiting[:2] + [(20, _llm_req(20, base))]
    assert dk.match_depth(rec_keys, 3) == N_PROMPT // TPB
    assert set(dk._keys) == {0, 1, 20} and dk.stats["keyed"] == 9

    # The scan stops at scan_max waiting requests per build.
    many = [(i, _llm_req(i, _tokens(N_PROMPT, 200 + i))) for i in range(10)] + [
        (99, _llm_req(99, base))
    ]
    dk = dup.DupKeep(TPB, lambda: iter(many), scan_max=10)
    assert dk.match_depth(rec_keys, 1) == 0
    assert dk.stats["scan_capped"] == 1 and dk.stats["indexed"] == 10 and dk.stats["keyed"] == 10

    # New keys per build are bounded in prompt tokens (at least one request per build).
    dk = dup.DupKeep(TPB, lambda: iter(many), digest_tokens=3 * N_PROMPT)
    dk.match_depth(rec_keys, 1)
    assert dk.stats["keyed"] == 3 and dk.stats["digest_deferred"] == 8
    keyed = [dk.stats["keyed"]]
    for it in range(2, 6):
        dk.match_depth(rec_keys, it)
        keyed.append(dk.stats["keyed"])
    assert keyed == [3, 6, 9, 11, 11]  # the duplicate (last) is found once its turn comes
    assert dk.match_depth(rec_keys, 6) == N_PROMPT // TPB
    big = dup.DupKeep(TPB, lambda: iter([(1, _llm_req(1, base))]), digest_tokens=1)
    assert big.match_depth(rec_keys, 1) == N_PROMPT // TPB  # one request per build always


class _CopyingRequest:
    """A queued executor request whose ``input_token_ids`` builds a new list on each read, as the binding does."""

    def __init__(self, tokens, with_count=True, **attrs):
        self._tokens = [int(t) for t in tokens]
        self.reads = 0
        if with_count:
            self.num_input_tokens = len(self._tokens)
        for name, value in attrs.items():
            setattr(self, name, value)

    @property
    def input_token_ids(self):
        self.reads += 1
        return list(self._tokens)


@pytest.mark.parametrize("with_count", [True, False])
def test_a_queued_prompt_is_read_at_most_once(with_count):
    base = _tokens(N_PROMPT)
    rec_keys = dup.keys_of(_llm_req(7, base), TPB)
    queued = [_CopyingRequest(_tokens(N_PROMPT, 300 + i), with_count) for i in range(6)]
    queued.append(_CopyingRequest(base, with_count))
    waiting = [(100 + i, q) for i, q in enumerate(queued)]
    # Two queued prompts' worth of copied tokens per build; zero-copy requests are not charged to it.
    views = [(i, _llm_req(i, _tokens(N_PROMPT, 400 + i))) for i in range(4)]
    dk = dup.DupKeep(TPB, lambda: iter(views + waiting), copy_tokens=2 * N_PROMPT)
    depths = [dk.match_depth(rec_keys, it) for it in range(1, 6)]
    # The duplicate, last in the queue, is found once its turn comes.
    assert depths[-1] == N_PROMPT // TPB
    assert all(q.reads <= 1 for q in queued)
    assert sum(q.reads for q in queued) == dk.stats["copied"] == len(queued)
    assert dk.stats["keyed"] == len(queued) + len(views)
    assert dk.stats["digest_deferred"] > 0
    if with_count:
        assert dk.stats["copied_tokens"] == len(queued) * N_PROMPT
    # Later builds read nothing.
    dk.match_depth(rec_keys, 6)
    assert sum(q.reads for q in queued) == len(queued)


def test_lora_task_and_cache_salt_split_the_match():
    base = _tokens(N_PROMPT)
    n = N_PROMPT // TPB

    def depth(rec_kw, waiting_req):
        rec_keys = dup.keys_of(_llm_req(7, base, **rec_kw), TPB)
        return dup.DupKeep(TPB, lambda: iter([(10, waiting_req)])).match_depth(rec_keys, 1)

    assert depth({}, _llm_req(10, base)) == n
    assert depth({"lora_task_id": 3}, _llm_req(10, base)) == 0
    assert depth({"lora_task_id": 3}, _llm_req(10, base, lora_task_id=3)) == n
    assert depth({"lora_task_id": 3}, _llm_req(10, base, lora_task_id=4)) == 0
    assert depth({"cache_salt": "a"}, _llm_req(10, base, cache_salt="b")) == 0
    assert depth({"cache_salt": "a"}, _llm_req(10, base, cache_salt="a")) == n
    # A queued request names its LoRA task through lora_config.
    lora = SimpleNamespace(task_id=3)
    queued = _CopyingRequest(base, lora_config=lora, cache_salt="a")
    assert depth({"lora_task_id": 3, "cache_salt": "a"}, queued) == n
    assert depth({}, _CopyingRequest(base, lora_config=lora)) == 0
    # The tag is in both depths: one block shorter with the same tag still matches.
    shorter = _llm_req(10, base[: (n - 1) * TPB], lora_task_id=3)
    assert depth({"lora_task_id": 3}, shorter) == n - 1


def test_queued_multimodal_and_prompt_tuning_requests_are_not_keyed():
    base = _tokens(N_PROMPT)
    rec_keys = dup.keys_of(_llm_req(7, base), TPB)
    for kw in ({"multimodal_input": object()}, {"prompt_tuning_config": object()}):
        req = _CopyingRequest(base, **kw)
        dk = dup.DupKeep(TPB, lambda req=req: iter([(10, req)]))
        assert dk.match_depth(rec_keys, 1) == 0 and dk.match_depth(rec_keys, 2) == 0
        assert req.reads == 0 and dk.keys_for(10, req) is None
    assert not dup.eligible(_llm_req(1, base, prompt_embedding_table=object()))


def test_waiting_first_chunk_and_the_executor_source():
    base = _tokens(64)

    def act(rid, init=True, first=True, **kw):
        return _llm_req(rid, base, is_context_init_state=init, is_first_context_chunk=first, **kw)

    executor = SimpleNamespace(
        active_requests=[
            act(1),
            act(2, first=False),  # prefilling
            act(3, init=False),  # context done (transmission, or generation)
            act(4, is_dummy_request=True),
            act(5, is_attention_dp_dummy=True),
        ],
        waiting_queue=[
            SimpleNamespace(id=6, request=_queued_req(base)),
            SimpleNamespace(id=7, request=None),
        ],
    )
    assert [rid for rid, _ in runtime._waiting_requests(executor)] == [1, 6]


# ---- release through the context core ----


def _bind(ctx, waiting, iteration=None):
    """The runtime's binding: match the record's keys against ``waiting`` (``(id, req)`` pairs)."""
    dk = dup.DupKeep(TPB, lambda: iter(list(waiting)))
    it = iteration if iteration is not None else [0]
    ctx._dup_keep = lambda rec: dk.match_depth(rec.dup_keys, it[0])
    return dk


def _plan(ctx, rid, tokens, table=None):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100 if table is None else table
    ctx.ctx_plan(
        rid,
        F.kv_cache(N_BLOCKS),
        N_PROMPT,
        gen_instance="gen",
        dup_keys=dup.keys_of(_llm_req(rid, tokens), TPB),
    )
    ctx.ctx_snapshot(rid, {0: F.gen_peer(0, table)})


def test_a_queued_duplicate_keeps_the_copy_and_is_admitted_as_a_hit():
    p = F.make_pair()
    ctx = p.ctx[0]
    base = _tokens(N_PROMPT)
    waiting = [(30, _llm_req(30, base))]
    _bind(ctx, waiting)
    _plan(ctx, 7, base)
    ctx.ctx_release(7)
    assert ctx.ledger.get(7) is None  # nothing is away
    assert p.kv[0].handles[1].calls == []  # never released
    assert ctx.stats["kept_dup_waiting"] == 1 and ctx.stats["cancelled_dup_waiting"] == 1
    assert ctx.stats["released_reqs"] == 0 and ctx.stats["dup_checks"] == 1
    assert "kept_dup_waiting=1" in ctx.summary_line()
    # The duplicate meets no away chain: it is admitted at once, no hold and no away miss.
    p.kv[0].probe_result = lambda req: (N_PROMPT, N_PROMPT, -1, 0)
    assert ctx.admission([SimpleNamespace(py_request_id=30)], p.kv[0].probe_away) == set()
    assert ctx.stats["holds_return"] == 0 and ctx.stats["away_miss_tokens"] == 0


def test_without_the_check_the_duplicate_meets_the_chain_away():
    """The behaviour the keep replaces: the chain moves and the waiting duplicate is return-held."""
    p = F.make_pair(config_kwargs={"dup_keep": False})
    ctx = p.ctx[0]
    base = _tokens(N_PROMPT)
    _plan(ctx, 7, base)
    ctx.ctx_release(7)
    rec = ctx.ledger.get(7)
    assert rec.state is CtxState.AWAY and rec.b0 == 0
    p.kv[0].probe_result = lambda req: (0, (N_BLOCKS - 1) * TPB, 0, rec.tag)
    assert ctx.admission([SimpleNamespace(py_request_id=30)], p.kv[0].probe_away) == {30}
    assert ctx.stats["holds_return"] == 1 and ctx.stats["kept_dup_waiting"] == 0
    assert "kept_dup_waiting=0" in ctx.summary_line()


def _release_decisions(waiting, tokens, dup_on=True):
    p = F.make_pair(config_kwargs={"dup_keep": dup_on})
    ctx = p.ctx[0]
    if dup_on:
        _bind(ctx, waiting)
    _plan(ctx, 7, tokens)
    ctx.ctx_release(7)
    rec = ctx.ledger.get(7)
    handle = p.kv[0].handles[1]
    stats = {k: v for k, v in ctx.stats.items() if not k.startswith("dup_")}
    return (
        None if rec is None else (rec.state, rec.b0, list(rec.away_ordinals)),
        list(handle.calls),
        stats,
    )


def test_no_waiting_match_releases_exactly_as_without_the_check():
    base = _tokens(N_PROMPT)
    others = [
        (40, _llm_req(40, _tokens(N_PROMPT, 1))),
        (41, _llm_req(41, base[: (N_PROMPT // TPB - 2) * TPB])),
        (42, _queued_req(_tokens(300, 2))),
    ]
    for waiting in ([], others):
        on = _release_decisions(waiting, base, dup_on=True)
        off = _release_decisions(waiting, base, dup_on=False)
        assert on == off
        assert on[0][0] is CtxState.AWAY and on[0][1] == 0
        assert on[2].get("kept_dup_waiting", 0) == 0


def test_a_match_below_the_first_released_ordinal_does_not_keep():
    """A waiting request one full block shorter does not keep a release that starts above it.

    The generation side holds blocks 0-4 itself, so the release moves only block 5, which the waiting request
    (4 full blocks) does not read.
    """
    p = F.make_pair()
    ctx = p.ctx[0]
    base = _tokens(N_PROMPT)
    n = N_PROMPT // TPB
    _bind(ctx, [(50, _llm_req(50, base[: (n - 1) * TPB]))])
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    table[:n] = -1
    _plan(ctx, 7, base, table)
    ctx.ctx_release(7)
    rec = ctx.ledger.get(7)
    assert rec is not None and rec.state is CtxState.AWAY and rec.b0 == n
    assert ctx.stats["kept_dup_waiting"] == 0 and ctx.stats["dup_checks"] == 1


def test_a_record_without_keys_skips_the_check():
    p = F.make_pair()
    ctx = p.ctx[0]
    calls = []
    ctx._dup_keep = lambda rec: calls.append(rec.rid) or N_BLOCKS
    ctx.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ctx_snapshot(7, {0: F.gen_peer(0, np.arange(N_BLOCKS, dtype=np.int64) + 100)})
    ctx.ctx_release(7)
    assert calls == [] and ctx.ledger.get(7).state is CtxState.AWAY


# ---- pipeline: the first rank decides, every stage applies ----


def _pp_run(waiting_leader, waiting_followers, follower_first):
    """A 4-stage pipeline releasing one chain.

    ``follower_first``: the followers close the request's cache before the first rank's decision arrives
    (lagged), else after it.
    """
    p = F.make_pair(n_ctx=4, pp=True)
    base = _tokens(N_PROMPT)
    leader, followers = p.ctx[0], p.ctx[1:]
    checks = {}
    for c in p.ctx:
        waiting = waiting_leader(base) if c is leader else waiting_followers(base)
        dk = _bind(c, waiting)
        checks[c.pp_rank] = dk
        _plan(c, 7, base)
    leader.ctx_release(7)
    decision = leader.pp_decision()
    for f in followers:
        if follower_first:
            f.ctx_release(7)
            f.pp_apply(decision)
        else:
            f.pp_apply(decision)
            f.ctx_release(7)
    return p, checks


@pytest.mark.parametrize("follower_first", [True, False])
def test_pipeline_keep_on_the_first_rank_keeps_every_stage(follower_first):
    p, checks = _pp_run(lambda base: [(30, _llm_req(30, base))], lambda base: [], follower_first)
    leader, followers = p.ctx[0], p.ctx[1:]
    assert leader.stats["kept_dup_waiting"] == 1
    for f, kv in zip(followers, p.kv[1:]):
        assert f.ledger.get(7) is None
        assert f.stats["cancelled_leader_released_nothing"] == 1 and f.stats["dup_checks"] == 0
        assert kv.handles[1].calls == []
    for rank in (1, 2, 3):
        assert checks[rank].stats["builds"] == 0  # a follower never probes


@pytest.mark.parametrize("follower_first", [True, False])
def test_pipeline_followers_seeing_a_duplicate_still_release_with_the_first_rank(follower_first):
    p, _ = _pp_run(lambda base: [], lambda base: [(30, _llm_req(30, base))], follower_first)
    b0s = []
    for c in p.ctx:
        rec = c.ledger.get(7)
        assert rec is not None and rec.state is CtxState.AWAY
        assert c.stats["kept_dup_waiting"] == 0
        b0s.append(rec.b0)
    assert b0s == [0, 0, 0, 0]


# ---- runtime wiring ----


@pytest.fixture
def ctx_rt(monkeypatch):
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)

    def make(**kw):
        cfg = F.cfg(return_path="loopback", reserve_mb=1, release_cap=1, **kw)
        return R._runtime(0, "ctx-ep-0", R._Net(), F.transport.LoopbackTransport(), cfg)

    return make


def _ctx_done_and_close(c, rid, tokens):
    req = SimpleNamespace(
        rid=rid,
        py_request_id=rid,
        is_context_only_request=True,
        is_dummy_request=False,
        prompt_len=int(tokens.size),
        get_tokens_view=lambda beam, _t=tokens: _t,
    )
    c.rt.on_context_done(req, R._Cache(c.kv, N_BLOCKS))
    info = SimpleNamespace(
        instance_name="inst1",
        instance_rank=1,
        block_ids_per_layer_groups=[R.TABLE, R.TABLE + 1000],
        round_trip_return="loopback",
    )
    c.worker.snapshots[rid] = [(info, "gen-ep-1")]
    c.rt.ctx_send_completed(rid)
    c.rt.on_ctx_closed(req)


def test_runtime_keeps_for_a_bound_waiting_duplicate(ctx_rt):
    c = ctx_rt()
    assert c.rt.dup is not None
    base = _tokens(N_PROMPT)
    c.rt.bind_waiting_requests(lambda: iter([(30, _llm_req(30, base))]))
    _ctx_done_and_close(c, 7, base)
    s = c.rt.ctx.stats
    assert c.rt.ctx.ledger.get(7) is None and s["kept_dup_waiting"] == 1
    assert s["dup_builds"] == 1 and s["dup_keyed"] == 2  # the record at plan, the waiting duplicate
    assert s["dup_indexed"] == 1 and "kept_dup_waiting=1" in c.rt.ctx.summary_line()


def test_runtime_with_the_knob_off_builds_nothing_and_releases(ctx_rt):
    c = ctx_rt(dup_keep=False)
    assert c.rt.dup is None and c.rt.ctx._dup_keep is None
    base = _tokens(N_PROMPT)
    c.rt.bind_waiting_requests(lambda: iter([(30, _llm_req(30, base))]))
    _ctx_done_and_close(c, 7, base)
    rec = c.rt.ctx.ledger.get(7)
    assert rec.state is CtxState.AWAY and rec.dup_keys is None
    assert not any(k.startswith("dup_") for k in c.rt.ctx.stats)
