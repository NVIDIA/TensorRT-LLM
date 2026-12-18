# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming in the service (atrium/service/prefixstream.py), with fake ranks that declare prefix_release (the
ctx ranks) and gen_prefix_landing (the gens); the switches-on replay set runs these scenarios.

The world: ctx0 and ctx1 on host a (each with a host arena), gen0 on host b with two host daemons (hd1 on NUMA node 1,
hd0 on NUMA node 0), gen1 on host c with a host arena of its own. A conversation's first 8 blocks rest in ctx0's arena,
blocks [8, 12) in ctx1's (both computed on host a and demoted there); request "r" on ctx0 resumes at block 12 and
computes 4 more.

- STAGE: one staging move per source arena into hd0's arena (NUMA node 0), none for blocks gen0's node holds already;
  STAGED once they ended (ok, k), or failed; a gen node whose gens do not all declare the capability is refused at
  once;
- RELEASE: the two-copy grant opens; eviction and demotion skip both copies while it is open; its deadline ends it;
  the ctx's working copy of the released blocks goes without an order;
- GEN_ADMIT -> GEN_PLAN: the staged copy (rung 1, to a gen on that node) then the main copy (rung 2), with the owners'
  boots where the gen declares owner_boot; a retry attaches to the open grant;
- LANDED from the gen settles the grant for each rung; Directory.check() holds after every step."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import PB, World, hello, hostd_hello, keys_of  # noqa: E402

CTX = {P.CAP_PREFIX_RELEASE: True}
#: a ctx that also pushes a piece no host main copy can be staged from (stage_ctx_push)
CTX_PUSH = {P.CAP_PREFIX_RELEASE: True, P.CAP_STAGE_CTX_PUSH: True}
GEN = {P.CAP_GEN_PREFIX_LANDING: True}
KEYS = keys_of(1, 16)
#: the slots of request "r"'s pages on ctx0's GPU its STAGE names (ctx push)
CTX_SLOTS = np.arange(3000, 3016)


def world(ctx_caps=CTX, gen_caps=GEN, gen1_caps=GEN, places=None, addrs=None, node_d=False, **svc):
    """``places``: {gen name: (server, adp_rank, numa)} its hello declares (platform); ``addrs``: {gen name: its node's
    identities} its hello declares (platform host_addrs); ``node_d``: a fourth node, host d, with gen2 and a host
    daemon hd2 (passive, as host b)."""
    hellos = [hello("ctx0", "ctx", "a", 0, arena_slots=60, caps=ctx_caps),
              hello("ctx1", "ctx", "a", 1, arena_slots=60, caps=ctx_caps),
              hello("gen0", "gen", "b", 0, caps=gen_caps),
              hostd_hello("hd1", "b", numa=1, size=400 * PB, base=1 << 41),
              hostd_hello("hd0", "b", numa=0, size=200 * PB, base=1 << 40),
              hello("gen1", "gen", "c", 0, arena_slots=60, caps=gen1_caps)]
    if node_d:
        hellos += [hello("gen2", "gen", "d", 0, caps=gen_caps),
                   hostd_hello("hd2", "d", numa=0, size=200 * PB, base=1 << 42)]
    for h in hellos:
        if h["name"] in (places or {}):
            server, rank, numa = places[h["name"]]
            h["platform"] = {"server": server, "adp_rank": rank, "host": h["host"], "numa": numa}
        if h["name"] in (addrs or {}):
            h["platform"] = {**h.get("platform", {}), "host_addrs": addrs[h["name"]]}
    return World(hellos, **{"host_timeout_s": 0.0, **svc})  # (the daemons send no heartbeat here)


def moves_in(out):
    return [(n, mv) for n, m in out if m.get("t") == P.ORDERS for mv in m.get("moves", ())]


def done(w, out, ok=lambda mv: True):
    """Every move ordered in ``out`` ends (DONE; ``ok(move)``), and every move those ends order. Returns what was sent."""
    sent, pending = [], list(out)
    while pending:
        nxt = []
        for name, mv in moves_in(pending):
            nxt += w.send(name, {"t": P.DONE, "id": mv["id"], "ok": bool(ok(mv))})
        sent += nxt
        pending = nxt
    return sent


def rest_on_host_a(w, n, ctx, req):
    """Blocks of the conversation up to n computed on ctx and demoted into its own arena on host a."""
    k = keys_of(1, n)
    plan = w.admit(ctx, req, k)
    if plan["q"]:
        w.landed(ctx, req)
    w.prefill(ctx, req, n, np.arange(1000, 1000 + n))
    w.ctx_free(ctx, req, expect_gen=False)
    done(w, w.free(ctx, 0.0))


def resumed(w, staged_first=False):
    """Request "r" on ctx0 resumes at block 12 from host a (its plan landed); with ``staged_first`` a turn decoded
    on gen0 left blocks [0, 4) in gen0's node's host first."""
    if staged_first:
        w.turn("ctx1", "gen0", "t0", keys_of(1, 4))
        done(w, w.sent)
    rest_on_host_a(w, 8, "ctx0", "t1")
    rest_on_host_a(w, 12, "ctx1", "t2")
    plan = w.admit("ctx0", "r", KEYS)
    assert plan["q"] == 12
    w.landed("ctx0", "r")
    w.core.check()
    return plan


def stage(w, b=12, gen_node="b", ok=lambda mv: True, slots=None):
    """STAGE of request "r" from ctx0 (``slots``: its pages it names, ctx push), its moves ended (``ok``)."""
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": gen_node, "a": 0, "b": b,
                          **({"ctx_slots": P.pack(slots[:b])} if slots is not None else {})})
    w.core.check()
    sent = done(w, out, ok)
    w.core.check()
    staged = w.to("ctx0", P.STAGED, out + sent)
    return out, staged


def arena_of(w, owner):
    return next(a.idx for a in w.svc.arenas if a.owner.name == owner)


def held(w, node_host, a=0, b=12):
    """Per block of [a, b) of the conversation: (copies at the host of node_host's node, leases on them)."""
    svc = w.svc
    st = w.core.ls[svc.host_locs[next(p.node for p in svc.parts.values() if p.host == node_host and p.arena)]]
    run = w.core.index[P.key_list(KEYS)[b - 1]]
    out = []
    for i in range(a, b):
        cs = [c for r in (run, *([run.parent] if run.parent else ())) for c in r.ext if c.loc is st and c.a <= i < c.b]
        out.append((len(cs), sum(c.leases for c in cs)))
    return out


def test_one_staging_move_per_source_arena_into_the_numa_0_daemon():
    w = world()
    resumed(w)
    out, staged = stage(w)
    moves = moves_in(out)
    hd0 = arena_of(w, "hd0")
    # one move of the directory, written by each source arena's owner into hd0's arena (its node's host is passive)
    assert sorted((n, mv["op"], mv["reason"]) for n, mv in moves) == [("ctx0", "write", "stage"),
                                                                       ("ctx1", "write", "stage")]
    assert all(set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {hd0} for _, mv in moves)
    assert sorted(len(P.unpack(mv["src_slots"])) for _, mv in moves) == [4, 8]
    assert w.svc.counters["stage_moves"] == 1 and w.svc.counters["move_stage_sent"] == 1
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 12}] and w.svc.counters["staged_ok"] == 1
    g = w.core.grants["r"]
    assert g.staged_bytes == 12 * PB and held(w, "b") == [(1, 1)] * 12  # (staged, held by the grant)
    assert all(c.staged for r in w.core.lru_runs for c in r.ext if c.loc is g.dst)
    # a repeated STAGE moves nothing again: it is answered as before
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12})
    assert moves_in(out) == [] and w.to("ctx0", P.STAGED, out) == staged
    assert w.svc.counters["stage_repeated"] == 1 and w.svc.counters["staged_ok"] == 1
    w.core.check()


def test_blocks_already_on_the_gen_node_are_not_moved():
    w = world()
    resumed(w, staged_first=True)
    out, staged = stage(w)
    moves = moves_in(out)
    assert {mv["reason"] for _, mv in moves} == {"stage"}
    assert sum(len(P.unpack(mv["src_slots"])) for _, mv in moves) == 8  # (blocks [0, 4) rest in gen0's node)
    assert staged[-1]["ok"] and staged[-1]["k"] == 12
    g = w.core.grants["r"]
    assert g.staged_bytes == 8 * PB and w.svc.counters["stage_blocks_there"] == 4


def test_staging_stops_at_a_main_copy_resting_on_a_gpu():
    # partial: [0, 8) rest on host a, [8, 12) on ctx1's GPU (at rest there, not demoted): [0, 8) is staged
    w = world()
    rest_on_host_a(w, 8, "ctx0", "t1")
    w.admit("ctx1", "t2", keys_of(1, 12))
    w.landed("ctx1", "t2")
    w.prefill("ctx1", "t2", 12, np.arange(1000, 1012))
    w.ctx_free("ctx1", "t2", expect_gen=False)
    assert w.admit("ctx0", "r", KEYS)["q"] == 12
    w.landed("ctx0", "r")
    out, staged = stage(w)
    assert [len(P.unpack(mv["src_slots"])) for _, mv in moves_in(out)] == [8]
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 8}]
    w.core.check()
    # absent: the whole prefix rests on a GPU: nothing is staged
    w = world()
    w.admit("ctx1", "t0", keys_of(1, 12))
    w.prefill("ctx1", "t0", 12, np.arange(1000, 1012))
    w.ctx_free("ctx1", "t0", expect_gen=False)
    assert w.admit("ctx0", "r", KEYS)["q"] == 12
    w.landed("ctx0", "r")
    out, staged = stage(w)
    assert moves_in(out) == [] and staged == [{"t": P.STAGED, "req": "r", "ok": False, "k": 0}]
    w.core.check()


def test_a_failed_staging_move_reports_staged_not_ok():
    w = world()
    resumed(w)
    out, staged = stage(w, ok=lambda mv: mv["reason"] != "stage")
    assert staged == [{"t": P.STAGED, "req": "r", "ok": False, "k": 0}]
    assert w.svc.counters["staged_failed"] == 1 and w.core.grants["r"].failed
    assert held(w, "b") == [(0, 0)] * 12


def test_a_gen_node_whose_gens_do_not_declare_the_capability_is_refused_at_once():
    w = world(gen_caps=None)
    resumed(w)
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12})
    assert w.to("ctx0", P.STAGED, out) == [{"t": P.STAGED, "req": "r", "ok": False, "k": 0}]
    assert moves_in(out) == [] and w.svc.counters["stage_refused_gen"] == 1 and not w.core.grants
    w.core.check()


def test_without_the_capabilities_no_message_of_the_flow_is_answered():
    w = world(ctx_caps=None, gen_caps=None, gen1_caps=None)
    resumed(w)
    for name, msg in (("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12}),
                      ("ctx0", {"t": P.RELEASE, "req": "r", "k": 12}),
                      ("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})):
        assert w.send(name, msg) == []
    assert w.svc.counters["prefix_stream_undeclared"] == 3 and not w.core.grants and not w.svc._ps
    w.core.check()


def released(w, k=12):
    w.prefill("ctx0", "r", 16, np.arange(2000, 2016))
    return w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": k})


def test_a_release_opens_the_two_copy_grant_and_drops_the_ctx_copy_without_an_order():
    w = world()
    resumed(w)
    stage(w)
    ctx0 = w.core.ls[w.loc("ctx0")]
    run = w.core.index[P.key_list(KEYS)[0]]
    assert any(c.loc is ctx0 and c.a < 12 for c in run.ext)
    out = released(w)
    assert [m for m in w.to("ctx0", P.ORDERS, out) if m.get("drops")] == []
    assert not any(c.loc is ctx0 and c.a < 12 for c in run.ext)  # (its engine released those pages)
    g = w.core.grants["r"]
    assert g.released and g.deadline == w.t + w.core.pc.gen_land_deadline_s
    assert w.svc.counters["release_verdicts_yes"] == 1 and w.svc.counters["gen_land_grants_open"] == 1
    assert held(w, "b") == [(1, 1)] * 12 and held(w, "a") == [(1, 1)] * 12  # (both copies, each leased)
    w.core.check()
    # every host short of room: the grant's copies stay
    for st in [w.core.ls[loc] for loc in w.svc.host_locs.values()]:
        w.svc._route(w.core.report_free(st.loc, 0.0, now=w.t), [])
        w.core.check()
    assert held(w, "b") == [(1, 1)] * 12 and held(w, "a") == [(1, 1)] * 12
    # the deadline ends it: the staged copy goes (its slots back to hd0), the main copy is the policy's again
    hd0 = w.svc.arenas[arena_of(w, "hd0")]
    free0 = hd0.alloc[w.svc.fa_lg].free
    w.tick(w.core.pc.gen_land_deadline_s + 1.0)
    assert "r" not in w.core.grants and w.svc.counters["gen_land_grants_expired"] == 1
    assert w.svc.counters["staged_wasted_bytes"] == 12 * PB and not w.svc._ps
    assert held(w, "b") == [(0, 0)] * 12 and hd0.alloc[w.svc.fa_lg].free == free0 + 12
    w.core.check()


def test_a_verdict_no_is_counted_and_the_gen_lands_under_a_grant_it_opens():
    w = world()
    resumed(w)
    stage(w)
    released(w, k=0)
    assert w.svc.counters["release_verdicts_no"] == 1 and w.core.grants["r"].deadline is None
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    (plan,) = w.to("gen0", P.GEN_PLAN, out)
    assert plan["k"] == 12 and [s["rung"] for s in plan["sources"]] == [1, 2]
    assert w.svc.counters["gen_land_grants_open"] == 1 and not w.core.grants["r"].released
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})  # (release at receive: k = 0, the ctx has it all)
    assert "r" not in w.core.grants and w.svc.counters["staged_wasted_bytes"] == 12 * PB
    w.core.check()


def test_gen_admit_answers_the_staged_copy_then_the_main_copy_with_the_owners_boots():
    w = world(gen_caps={**GEN, P.CAP_OWNER_BOOT: True})
    resumed(w)
    stage(w)
    released(w)
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    (plan,) = w.to("gen0", P.GEN_PLAN, out)
    svc = w.svc
    host_b, host_a = (svc.host_locs[svc.parts[n].node].id for n in ("hd0", "ctx0"))
    assert plan["req"] == "r" and plan["k"] == 12
    (r1, r2) = plan["sources"]
    assert r1["rung"] == 1 and [(x["src"], x["a"], x["b"]) for x in r1["loads"]] == [(host_b, 0, 12)]
    assert set(P.split_global_slot(P.unpack(r1["loads"][0]["slots"]))[0].tolist()) == {arena_of(w, "hd0")}
    assert r1["loads"][0]["boots"] == {"hd0": "hd0-1"}
    assert r2["rung"] == 2 and [(x["src"], x["a"], x["b"]) for x in r2["loads"]] == [(host_a, 0, 12)]
    assert r2["loads"][0]["boots"] == {"ctx0": "ctx0-1", "ctx1": "ctx1-1"}
    assert all(x["kind"] == "fa" for s in plan["sources"] for x in s["loads"])
    w.core.check()


def test_a_gen_on_another_node_is_answered_the_main_copy_only():
    w = world()
    resumed(w)
    stage(w)
    released(w)
    out = w.send("gen1", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    (plan,) = w.to("gen1", P.GEN_PLAN, out)
    assert [s["rung"] for s in plan["sources"]] == [2] and w.svc.counters["gen_admit_elsewhere"] == 1
    w.send("gen1", {"t": P.LANDED, "req": "r", "ok": True, "rung": 2})
    assert w.svc.counters["staged_wasted_bytes"] == 12 * PB and w.svc.counters["gen_land_rung2"] == 1
    w.core.check()


def test_a_request_whose_ctx_does_not_stream_its_prefix_takes_the_whole_prompt():
    w = world(ctx_caps=None)
    resumed(w)
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    assert w.to("gen0", P.GEN_PLAN, out) == [{"t": P.GEN_PLAN, "req": "r", "k": 0, "sources": []}]
    assert not w.core.grants and w.svc.counters["gen_plans_whole_prompt"] == 1


@pytest.mark.parametrize("rung", [1, 2, 3, 4])
def test_the_gens_landed_settles_the_grant_for_each_rung(rung):
    w = world()
    resumed(w)
    stage(w)
    released(w)
    w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    w.core.check()
    out = w.send("gen0", {"t": P.LANDED, "req": "r", "ok": rung < 4, "rung": rung})
    assert "r" not in w.core.grants and not w.svc._ps and w.svc.counters[f"gen_land_rung{rung}"] == 1
    assert w.svc.counters["staged_wasted_bytes"] == (0 if rung == 1 else 12 * PB)
    assert held(w, "b") == [(0, 0)] * 12 and held(w, "a") == [(1, 0)] * 12  # (the main copy stays, unleased)
    assert not [m for m in w.to("ctx0", P.ORDERS, out) if m.get("drops")]
    w.core.check()
    # the gen's claim of its pages takes the whole prompt as before (its landed copy: the request's working copy)
    w.claim("gen0", "r", 16)
    w.ctx_free("ctx0", "r")
    w.gen_done("gen0", "r")
    w.core.check()


def test_a_retry_attaches_to_the_open_grant_and_its_report_settles_it():
    w = world()
    resumed(w)
    stage(w)
    released(w)
    w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": False})  # (both rungs failed: the router retries)
    g = w.core.grants["r"]
    assert w.svc.counters["gen_land_failed_kept"] == 1 and held(w, "a") == [(1, 1)] * 12
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 0, "retry_of": "r"})
    assert out == []  # (not answered: the retry lands nothing)
    assert w.core.grants["r"] is g and g.retries == 1 and len(w.core.grants) == 1
    assert w.svc.counters["gen_land_retries_attached"] == 1 and w.svc.counters["gen_land_grants_open"] == 1
    w.core.check()
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": True, "rung": 3})
    assert "r" not in w.core.grants and w.svc.counters["gen_land_rung3"] == 1
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 0, "retry_of": "r"})  # (a grant settled: none opened)
    assert w.svc.counters["gen_land_retries_without_grant"] == 1 and not w.core.grants
    w.core.check()


def test_a_request_that_ends_before_any_release_or_admission_lets_its_staged_copy_go():
    w = world()
    resumed(w)
    stage(w)
    w.prefill("ctx0", "r", 16, np.arange(2000, 2016))
    w.ctx_free("ctx0", "r", expect_gen=False)
    w.tick()
    assert "r" not in w.core.grants and w.svc.counters["stage_ended_unused"] == 1
    assert w.svc.counters["staged_wasted_bytes"] == 12 * PB and held(w, "b") == [(0, 0)] * 12
    w.core.check()


def test_a_gen_node_without_a_host_daemon_is_staged_into_its_gens_arena():
    w = world()
    resumed(w)
    out, staged = stage(w, gen_node="c")
    gen1 = arena_of(w, "gen1")
    assert all(set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {gen1} for _, mv in moves_in(out))
    assert staged[-1] == {"t": P.STAGED, "req": "r", "ok": True, "k": 12}
    out = w.send("gen1", {"t": P.GEN_ADMIT, "req": "r", "k": 12})
    (plan,) = w.to("gen1", P.GEN_PLAN, out)
    assert [s["rung"] for s in plan["sources"]] == [1, 2]
    w.send("gen1", {"t": P.LANDED, "req": "r", "ok": True, "rung": 1})
    assert w.svc.counters["staged_wasted_bytes"] == 0
    w.core.check()


def test_a_lost_target_daemon_fails_the_staging_and_takes_its_copies():
    w = world()
    resumed(w)
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12})
    w.send("hd0", {"t": P.BYE})  # (its arena goes while the staging moves are in flight)
    w.core.check()
    done(w, out)
    w.tick()
    assert w.to("ctx0", P.STAGED)[-1] == {"t": P.STAGED, "req": "r", "ok": False, "k": 0}
    w.core.check()


PLACES = {"gen0": ("srv", 0, 1), "gen1": ("srv", 1, 0)}


def staged_into(out):
    """The arenas the staging moves of ``out`` write."""
    return {int(a) for _, mv in moves_in(out) for a in P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()}


def test_stage_targets_the_hinted_rank_its_node_and_its_numa_node():
    """(server, adp_rank) as the gens declare them: gen0 (rank 0) on host b, NUMA node 1, gen1 (rank 1) on host c.
    The hints name rank 0: hd1's arena (NUMA node 1), not hd0's; rank 1: host c, whatever the address says; a rank no
    gen declares: the address's host, NUMA node 0 first."""
    for rank, into, counter in ((0, "hd1", "stage_to_rank"), (1, "gen1", "stage_to_rank"),
                                (5, "hd0", "stage_rank_unknown")):
        w = world(places=PLACES)
        resumed(w)
        out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12, "gen_server": "srv",
                              "gen_rank": rank})
        w.core.check()
        assert staged_into(out) == {arena_of(w, into)} and w.svc.counters[counter] == 1
        sent = done(w, out)
        assert w.to("ctx0", P.STAGED, out + sent)[-1] == {"t": P.STAGED, "req": "r", "ok": True, "k": 12}
        gen = "gen1" if rank == 1 else "gen0"
        (plan,) = w.to(gen, P.GEN_PLAN, w.send(gen, {"t": P.GEN_ADMIT, "req": "r", "k": 12}))
        assert [s["rung"] for s in plan["sources"]] == [1, 2]  # (the staged copy is on that gen's node)
        w.core.check()


#: what gen0's (host b) and gen1's (host c) hellos declare of their nodes; 203.0.113.5 both do
ADDRS = {"gen0": ["192.0.2.2", "2001:db8::2", "203.0.113.5", "b"], "gen1": ["192.0.2.3", "203.0.113.5", "c"]}


@pytest.mark.parametrize("gen_node, server, into, counter", [
    ("192.0.2.2", None, "hd0", None), ("[2001:db8::2]", None, "hd0", None), ("b.example.test", None, "hd0", None),
    ("c", "srv-b", "hd0", "stage_host_by_server"), ("192.0.2.3", "srv-x", "gen1", None)])
def test_stage_goes_to_the_node_the_hints_name_matched_on_the_server_id_then_the_declared_identities(
        gen_node, server, into, counter):
    """A STAGE that names no known rank: the node of the gens of its server id (gen0's, srv-b, on host b, whatever
    the address says), else the node whose gens declare the address's host: an IP literal, IPv6 in brackets, a fully
    qualified name, matched against each gen's host and host_addrs, never compared with its host as a string."""
    w = world(places={"gen0": ("srv-b", 0, 0), "gen1": ("srv-c", 0, 0)}, addrs=ADDRS)
    resumed(w)
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": gen_node, "a": 0, "b": 12,
                          **({"gen_server": server} if server else {})})
    w.core.check()
    assert staged_into(out) == {arena_of(w, into)} and not w.svc.counters["stage_host_unknown"]
    assert w.svc.counters["stage_host_by_server"] == (1 if counter else 0)
    assert w.to("ctx0", P.STAGED, out + done(w, out))[-1] == {"t": P.STAGED, "req": "r", "ok": True, "k": 12}
    w.core.check()


@pytest.mark.parametrize("gen_node", ["203.0.113.5", "198.51.100.7"])
def test_a_stage_whose_address_names_no_node_or_two_is_refused(gen_node):
    """An address two nodes declare names neither; one nobody declares names none: refused, staged nowhere."""
    w = world(addrs=ADDRS)
    resumed(w)
    out, staged = stage(w, gen_node=gen_node)
    assert not moves_in(out) and staged == [{"t": P.STAGED, "req": "r", "ok": False, "k": 0}]
    assert w.svc.counters["stage_host_unknown"] == 1 and w.svc.counters["stage_refused_gen"] == 1
    w.core.check()


def test_ready_gives_a_streaming_ctx_the_identities_the_landing_gens_declare():
    w = world(addrs=ADDRS)
    assert {x["name"]: x["host_addrs"] for x in w.to("ctx0", P.READY)[0]["locs"] if x.get("lands_prefix")} == ADDRS
    assert not any("host_addrs" in x for x in w.to("gen0", P.READY)[0]["locs"])  # (to a gen: nothing)


def test_ready_tells_a_streaming_ctx_which_generation_locations_land_prefixes():
    w = world(places=PLACES, gen1_caps=None)
    (ready,) = w.to("ctx0", P.READY)
    lands = {x["name"]: x for x in ready["locs"] if x.get("lands_prefix")}
    assert set(lands) == {"gen0"} and (lands["gen0"]["host"], lands["gen0"]["server"]) == ("b", "srv")
    assert "host_addrs" not in lands["gen0"]  # (none declared)
    assert not any(x.get("lands_prefix") for x in w.to("gen0", P.READY)[0]["locs"])  # (to a gen: nothing)
    w = world(ctx_caps=None, places=PLACES)
    assert not any(x.get("lands_prefix") for x in w.to("ctx0", P.READY)[0]["locs"])  # (to a ctx that does not stream)


def ctx_copies(w, name, a, b):
    """The directory's copies at ``name``'s location of blocks [a, b) of the conversation: [(block, copy kind)]."""
    st = w.core.ls[w.loc(name)]
    keys = P.key_list(KEYS)
    out = []
    for run, lo, hi in w.svc._path_segs(keys, len(keys)):
        for cp in run.ext:
            if cp.loc is st:
                kind = "main" if cp.main else "secondary" if cp.secondary else "working"
                out += [(i, kind) for i in range(max(cp.a, lo, a), min(cp.b, hi, b))]
    return sorted(out)


def ctx_drops(out, name="ctx0"):
    """The FA slots the drop orders of ``out`` name to ``name``."""
    return {int(x) for n, m in out if n == name and m.get("t") == P.ORDERS for d in m.get("drops") or ()
            for x in P.unpack(d["slots"]).tolist()}


@pytest.mark.parametrize("copies", [False, True])
def test_a_claim_before_the_ctxs_release_keeps_no_ctx_copy_of_the_released_blocks(copies):
    """The race: the ctx released [0, 12) at prefill end (its pages 2000..2011), and its RELEASE comes after the gen's
    CLAIM (another channel; RELEASE waits behind the ctx's prefill report). The claim then let the ctx's working copy
    of [0, 12) go with an order naming those pages, which its engine may have given to another request since (with
    secondary copies on it may keep it as one instead: readable, stale until the ctx's CTX_FREE). The gen's GEN_ADMIT
    says the ctx released them (its request's flag): the service takes that as the release, the claim neither keeps a
    ctx copy of [0, 12) nor names their pages, and the late RELEASE opens no second grant."""
    w = world(**({"sets": {"copies": True}} if copies else {}))
    resumed(w)
    stage(w)
    w.prefill("ctx0", "r", 16, np.arange(2000, 2016))
    assert [i for i, _ in ctx_copies(w, "ctx0", 0, 12)] == list(range(12))  # (its working copy)
    out = w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12, "released": True})
    assert w.core.grants["r"].released and w.svc.counters["release_by_gen"] == 1
    assert not ctx_copies(w, "ctx0", 0, 12) and not ctx_drops(out)  # (gone without an order, as at RELEASE)
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": True, "rung": 1})
    w.core.check()
    out = w.claim("gen0", "r", 16)
    assert not ctx_copies(w, "ctx0", 0, 12) and not ctx_drops(out) & set(range(2000, 2012))
    if copies:
        assert ctx_copies(w, "ctx0", 12, 16) == [(i, "secondary") for i in range(12, 16)]  # (the rest: as before)
    w.core.check()
    out = w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})  # (late)
    assert "r" not in w.core.grants and w.svc.counters["release_after_landing"] == 1 and not moves_in(out)
    assert w.svc.counters["gen_land_grants_open"] == 1 and not w.svc._ps_rel
    w.ctx_free("ctx0", "r")
    w.gen_done("gen0", "r")
    w.core.check()


def test_a_prefill_report_after_the_gens_word_is_released_again_at_the_claim():
    """The gen's GEN_ADMIT comes even before the ctx's prefill report, which makes the ctx's working copy of [0, 12)
    again: the claim lets it go."""
    w = world(sets={"copies": True})
    resumed(w)
    stage(w)
    w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12, "released": True})
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": True, "rung": 1})
    w.prefill("ctx0", "r", 16, np.arange(2000, 2016))
    w.claim("gen0", "r", 16)
    assert not ctx_copies(w, "ctx0", 0, 12) and w.svc.counters["release_by_gen_unpinned_blocks"] >= 12
    w.send("ctx0", {"t": P.RELEASE, "req": "r", "k": 12})
    w.ctx_free("ctx0", "r")
    w.gen_done("gen0", "r")
    w.core.check()


# ------------------------------------------------------------------------------------------------------- ctx push
def on_ctx0_gpu(w):
    """[0, 8) rest in ctx0's arena on host a, [8, 12) on ctx1's GPU (at rest there, not demoted); request "r" on ctx0
    resumes at 12 (its plan landed)."""
    rest_on_host_a(w, 8, "ctx0", "t1")
    w.admit("ctx1", "t2", keys_of(1, 12))
    w.landed("ctx1", "t2")
    w.prefill("ctx1", "t2", 12, np.arange(1000, 1012))
    w.ctx_free("ctx1", "t2", expect_gen=False)
    assert w.admit("ctx0", "r", KEYS)["q"] == 12
    w.landed("ctx0", "r")


def pushes(out):
    return [(n, mv) for n, mv in moves_in(out) if mv.get("op") == "push"]


def test_ctx_push_stages_the_piece_whose_main_copy_rests_on_a_ctx_gpu():
    """[0, 8): a host -> host move from host a, as before; [8, 12), whose main copy rests on ctx1's GPU: pushed from
    ctx0's own pages (the slots its STAGE named) into hd0's arena, by ctx0. STAGED ok over [0, 12) once both ended;
    rung 1 is the staged copy, rung 2 the main copies (ctx1's GPU among them, leased)."""
    w = world(ctx_caps=CTX_PUSH)
    on_ctx0_gpu(w)
    out, staged = stage(w, slots=CTX_SLOTS)
    (name, mv), = pushes(out)
    assert name == "ctx0" and mv["reason"] == "stage" and mv["req"] == "r" and mv["a"] == 8
    assert P.unpack(mv["src_slots"]).tolist() == list(range(3008, 3012))
    assert set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {arena_of(w, "hd0")}
    assert [(n, m["op"]) for n, m in moves_in(out) if m.get("op") != "push"] == [("ctx0", "write")]
    core = w.core.counters
    assert core["stage_source_gpu"] == 1 and core["stage_moves_main"] == 1 and core["stage_moves_ctx_push"] == 1
    assert w.svc.counters["stage_push_sent"] == 1
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 12}]
    assert held(w, "b") == [(1, 1)] * 12 and w.core.grants["r"].staged_bytes == 12 * PB
    (plan,) = w.to("gen0", P.GEN_PLAN, w.send("gen0", {"t": P.GEN_ADMIT, "req": "r", "k": 12}))
    assert [s["rung"] for s in plan["sources"]] == [1, 2]
    ctx1 = w.svc.parts["ctx1"].loc.id
    assert [(x["src"], x["a"], x["b"]) for x in plan["sources"][1]["loads"]][-1] == (ctx1, 8, 12)
    w.core.check()
    w.send("gen0", {"t": P.LANDED, "req": "r", "ok": True, "rung": 1})
    assert "r" not in w.core.grants and w.svc.counters["staged_wasted_bytes"] == 0
    w.core.check()


def test_ctx_push_stages_a_whole_prefix_resting_on_a_gen_gpu():
    """Generation VRAM pool: a turn decoded on gen0 leaves [0, 12) at rest on its GPU; request "r" resumes from it.
    No host main copy: the whole range is pushed from ctx0's pages, once."""
    w = world(ctx_caps=CTX_PUSH, gen_pool=True)
    w.turn("ctx1", "gen0", "t0", keys_of(1, 12))
    gen0 = w.core.ls[w.loc("gen0")]
    run = w.core.index[P.key_list(KEYS)[11]]
    assert all(c.loc is gen0 for c in run.ext if c.main)
    assert w.admit("ctx0", "r", KEYS)["q"] == 12
    w.landed("ctx0", "r")
    out, staged = stage(w, slots=CTX_SLOTS)
    assert [(n, len(P.unpack(mv["src_slots"]))) for n, mv in pushes(out)] == [("ctx0", 12)]
    assert not [mv for _, mv in moves_in(out) if mv.get("op") != "push"]
    assert w.core.counters["stage_source_gpu"] == 1 and w.core.counters["stage_moves_ctx_push"] == 1
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 12}]
    assert held(w, "b") == [(1, 1)] * 12
    w.core.check()


def test_ctx_push_stages_between_two_passive_hosts():
    """The main copy rests in host d's daemon arena (a turn decoded on gen2 spilled it there), the target is host b's
    daemon arena: no daemon moves bytes, so no host -> host move; ctx0 pushes its pages instead."""
    w = world(ctx_caps=CTX_PUSH, node_d=True)
    w.turn("ctx1", "gen2", "t0", keys_of(1, 12))
    done(w, w.sent)
    hd2 = w.core.ls[w.svc.host_locs[w.svc.parts["hd2"].node]]
    run = w.core.index[P.key_list(KEYS)[11]]
    assert hd2.loc.passive and all(c.loc is hd2 for c in run.ext if c.main)
    assert w.admit("ctx0", "r", KEYS)["q"] == 12
    w.landed("ctx0", "r")
    out, staged = stage(w, slots=CTX_SLOTS)
    assert [(n, len(P.unpack(mv["src_slots"]))) for n, mv in pushes(out)] == [("ctx0", 12)]
    assert w.core.counters["stage_source_passive"] == 1 and w.core.counters["stage_moves_ctx_push"] == 1
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 12}]
    assert held(w, "b") == [(1, 1)] * 12
    w.core.check()


@pytest.mark.parametrize("caps, slots", [(CTX, CTX_SLOTS), (CTX_PUSH, None)])
def test_without_the_push_or_its_slots_staging_stops_at_the_gpu_main_copy_as_before(caps, slots):
    """A ctx that does not declare stage_ctx_push (its slots are not read), or one whose STAGE names no slots: [0, 8)
    staged, the range ends at the GPU main copy; counted, nothing pushed."""
    w = world(ctx_caps=caps)
    on_ctx0_gpu(w)
    out, staged = stage(w, slots=slots)
    assert not pushes(out) and [len(P.unpack(mv["src_slots"])) for _, mv in moves_in(out)] == [8]
    assert staged == [{"t": P.STAGED, "req": "r", "ok": True, "k": 8}]
    assert w.core.counters["stage_source_gpu"] == 1 and not w.core.counters["stage_moves_ctx_push"]
    w.core.check()


def test_a_failed_push_reports_staged_not_ok_and_nothing_is_held_for_it():
    w = world(ctx_caps=CTX_PUSH)
    on_ctx0_gpu(w)
    out, staged = stage(w, slots=CTX_SLOTS, ok=lambda mv: mv.get("op") != "push")
    assert staged == [{"t": P.STAGED, "req": "r", "ok": False, "k": 8}] and w.core.grants["r"].failed
    assert w.svc.counters["move_stage_failed"] == 1
    w.core.check()


def test_the_ctx_working_copy_a_push_reads_stays_until_the_push_ended():
    """While the push is in flight its source, the ctx's working copy of [8, 12), is moving: an early release of the
    request's pages (unpin: RELEASE) leaves it until the push ended, and STAGED waits for the push."""
    w = world(ctx_caps=CTX_PUSH)
    on_ctx0_gpu(w)
    out = w.send("ctx0", {"t": P.STAGE, "req": "r", "gen_node": "b", "a": 0, "b": 12,
                          "ctx_slots": P.pack(CTX_SLOTS[:12])})
    (_, mv), = pushes(out)
    for n, other in moves_in(out):
        if other.get("op") != "push":
            out += w.send(n, {"t": P.DONE, "id": other["id"], "ok": True})
    assert not w.to("ctx0", P.STAGED, out)  # (the push is in flight)
    ctx0 = w.core.ls[w.loc("ctx0")]
    copies = [c for r in w.core.lru_runs for c in r.ext if c.loc is ctx0 and c.a < 12 and c.b > 8]
    assert copies and all(c.moving for c in copies)
    w.core.unpin(w.svc.reqs["r"].core_ref, 0, 12, w.loc("ctx0"))
    assert [c for r in w.core.lru_runs for c in r.ext if c.loc is ctx0 and c.a < 12 and c.b > 8] == copies
    w.core.check()
    out = w.send("ctx0", {"t": P.DONE, "id": mv["id"], "ok": True})
    assert w.to("ctx0", P.STAGED, out) == [{"t": P.STAGED, "req": "r", "ok": True, "k": 12}]
    w.core.check()
