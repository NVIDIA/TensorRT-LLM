# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming's ctx push on TensorRT-LLM ranks (prefixstream.py ``_ps_push``, core/staging.py, the service's
``_route_stage_push``) against the real service, with the engine's seams faked (the world of
test_trtllm_prefix_stream.py, its ctx engines telling each release); the switches-on replay set runs these scenarios.

A prefix whose main copy no host -> host move can stage (between two host daemons' nodes, on a gen's or a ctx's GPU) is
pushed from the ctx's own pages into the gen node's host: STAGED ok, the verdict says yes, and the gen lands it on rung
1, its bytes verified. Off, the staging stops there as before. A push that fails, or whose pages the engine gave back
while it ran (a release at receive, the request's end), ends STAGED not ok, and the ctx keeps its prefix."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
import fake_prefix_stream as fps  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from test_trtllm_prefix_stream import S, first_turn, ps_k, world  # noqa: E402


def pushed(d, mods, first, ctx=0, gen=None, rank_hint=None, server_id=None, seed=51, push=True, **kw):
    """Turn 1 by ``first`` (it leaves the prompt where the scenario wants it), turn 2 on ctx ``ctx`` toward node1
    (``rank_hint``, ``server_id``: the router's hints), its prefix landed on the ctx; with ctx push its STAGE named the
    request's pages. Returns (rid, ref, cache, landed, request, verdict, tokens)."""
    conv = toks(seed, 41)
    first(conv)
    conv2 = conv + toks(seed + 100, 18)
    r0 = d.ctx(ctx)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, server_id=server_id,
                                               rank_hint=rank_hint, **kw)
    return rid, ref, c, m, req, yes, conv2


def lands_rung_1(d, mods, r0, g, rid, ref, c, k, conv2, yes, rank_hint=None):
    """The gen lands [0, k) from the staged copy (rung 1), its bytes verified; then the request ends."""
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=k, released=bool(yes),
                                                rank_hint=rank_hint)
    assert state == S.DONE_STAGED and kout == k and d.svc.counters["gen_land_rung1"] == 1
    d.verify_cache(g.be.k, gc, conv2, k)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("push", [True, False])
def test_ctx_push_stages_between_two_host_daemons_nodes(push):
    """Host daemons on node1 and node2 (their gens keep no host arena): turn 1 decodes on node1 and spills into its
    daemons' arenas; turn 2 is staged toward node2 (the hints name rank 2). No daemon moves bytes: with ctx push the
    ctx writes its own pages into node2's daemon arena (over the NIC), STAGED ok, the verdict says yes, and the node2
    gen lands rung 1; off, nothing is staged, the verdict says no and nothing is released."""
    d, mods = world(gen_nodes=2, server="srv-a", hostd_hosts=("node1", "node2"), hostd_bytes=16384, hook=True,
                    push=push)
    r0, g = d.ctx(0), d.gen(2)
    assert r0._ps_push_on is push and d.svc.parts[r0.cfg.name].declares(P.CAP_STAGE_CTX_PUSH) is (True if push else None)
    rid, ref, c, m, req, yes, conv2 = pushed(d, mods, lambda conv: first_turn(d, conv), server_id="srv-a",
                                             rank_hint=2)
    k = ps_k(req, m, conv2)
    core = d.svc.core.counters
    assert core["stage_source_passive"] == 1 and d.svc._ps[ref]["host"] == "node2"
    if not push:
        assert yes is False and r0.counters["ps_staged_not_ok"] == 1 and all(s >= 0 for s in c.fa[:k])
        assert core["stage_moves_ctx_push"] == 0 and r0.counters["ps_push_started"] == 0
        return
    assert core["stage_moves_ctx_push"] == 1 and r0.counters["ps_push_done"] == 1
    assert r0.counters["move_bytes_nic_host_gen"] + r0.counters["move_bytes_nic_host_remote"] > 0
    assert yes is True and r0.counters["ps_staged_ok"] == 1 and r0._ctx[rid].ps_staged >= k
    assert all(s < 0 for s in c.fa[:k])  # (released at prefill end, after the push ended)
    lands_rung_1(d, mods, r0, g, rid, ref, c, k, conv2, yes, rank_hint=2)


def test_ctx_push_stages_a_prefix_resting_on_a_gens_gpu():
    """Generation VRAM pool: turn 1's prompt rests in gen 0's HBM. Turn 2's prefix has no host main copy: the ctx
    pushes its pages into node1's host, and gen 1 lands them on rung 1."""
    d, mods = world(gen_pool=True, hook=True, push=True)
    r0, g = d.ctx(0), d.gen(1)
    rid, ref, c, m, req, yes, conv2 = pushed(d, mods, lambda conv: first_turn(d, conv))
    k = ps_k(req, m, conv2)
    core = d.svc.core.counters
    assert core["stage_source_gpu"] >= 1 and core["stage_moves_ctx_push"] >= 1 and core["stage_moves_main"] == 0
    assert yes is True and r0.counters["ps_push_done"] >= 1 and r0.counters["ps_push_spoiled"] == 0
    lands_rung_1(d, mods, r0, g, rid, ref, c, k, conv2, yes)


def test_ctx_push_stages_a_prefix_resting_on_another_ctx_gpu():
    """Turn 1 is computed on ctx 1 and never handed off: its prompt rests on ctx 1's GPU. Turn 2 lands it on ctx 0,
    whose STAGE has no host main copy to read: ctx 0 pushes its own pages, and gen 0 lands them on rung 1."""
    d, mods = world(hook=True, push=True)
    r1 = d.ctx(1)

    def first(conv):
        rid1, ref1, c1, m1 = d.ctx_request(r1, conv, expect_gen=False)
        d.ctx_free(r1, rid1, c1)

    rid, ref, c, m, req, yes, conv2 = pushed(d, mods, first)
    r0 = d.ctx(0)
    k = ps_k(req, m, conv2)
    core = d.svc.core.counters
    assert core["stage_source_gpu"] >= 1 and core["stage_moves_ctx_push"] >= 1
    assert yes is True and r0.counters["ps_push_done"] >= 1
    lands_rung_1(d, mods, r0, d.gen(0), rid, ref, c, k, conv2, yes)


def _push_writes(rank, hold=False, fail=False):
    """``rank``'s NIC writes out of its GPU from now on: each held in flight (``hold``: until ``release()``), or failed
    at its post (``fail``). Returns release()."""
    be = rank.be
    nic = be.nic_transfer
    held = []

    def n(op, local_store, local_slots, arena, remote_slots, stripe=None):
        if op == "write" and local_store == be.gpu_store():
            if fail:
                raise RuntimeError("NIXL_ERR_BACKEND: the write could not be posted")
            e = nic(op, local_store, local_slots, arena, remote_slots, stripe=stripe)
            if hold:
                be.events[e] = 1 << 60
                held.append(e)
            return e
        return nic(op, local_store, local_slots, arena, remote_slots, stripe=stripe)

    be.nic_transfer = n

    def release():
        for e in held:
            be.events[e] = 0

    return release


def test_a_failed_push_ends_staged_not_ok_and_the_ctx_keeps_its_prefix():
    d, mods = world(gen_pool=True, hook=True, push=True)
    r0 = d.ctx(0)
    _push_writes(r0, fail=True)
    rid, ref, c, m, req, yes, conv2 = pushed(d, mods, lambda conv: first_turn(d, conv))
    k = ps_k(req, m, conv2)
    assert d.svc.core.counters["stage_moves_ctx_push"] >= 1 and r0.counters["move_failed"] >= 1
    assert yes is False and r0.counters["ps_staged_not_ok"] == 1 and r0.counters["ps_released"] == 0
    assert all(s >= 0 for s in c.fa[:k]) and d.svc.counters["release_verdicts_yes"] == 0  # (no release)
    d.svc.core.check()


@pytest.mark.parametrize("released_by", ["receive", "end"])
def test_a_push_in_flight_keeps_the_ctx_prefix_and_fails_when_its_pages_go_meanwhile(released_by):
    """The push's write is still in flight at prefill end: STAGED has not come, the verdict says no and the engine
    keeps [0, k). Its pages then go back to the engine before the write ended (a release at receive, its hook; or the
    request's end, its cache freed): the push's DONE is not ok, STAGED not ok, and nothing is staged from it."""
    d, mods = world(gen_pool=True, hook=True, push=True)
    r0 = d.ctx(0)
    release = _push_writes(r0, hold=True)
    rid, ref, c, m, req, yes, conv2 = pushed(d, mods, lambda conv: first_turn(d, conv))
    k = ps_k(req, m, conv2)
    st = r0._ctx[rid]
    assert r0.counters["ps_push_started"] >= 1 and r0._ps_pushes and st.ps_staged == 0
    assert yes is False and all(s >= 0 for s in c.fa[:k])  # (the verdict read no STAGED: nothing released)
    if released_by == "receive":
        fps.release(r0.be.k, c, k, r0, req)  # (every receiver left [0, k) out: the engine's hook)
    else:
        r0.exec_adopt(rid, None)  # (its cache freed: no take-over)
    assert st.ps_spoiled
    release()
    d.pump()
    assert r0.counters["ps_push_spoiled"] >= 1 and r0.counters["ps_push_done"] == 0 and not r0._ps_pushes
    assert d.svc.counters["staged_failed"] == 1 and st.ps_staged == 0
    assert ref not in d.svc.core.grants or not d.svc.core.grants[ref].staged_bytes
    d.svc.core.check()
