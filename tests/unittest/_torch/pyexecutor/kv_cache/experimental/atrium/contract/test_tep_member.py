"""An attention-TP gen instance (TEP) in the pool, through the real rank agents and directory service over the fakes
(tests/tp_harness.py): whole-head ctx ranks hand requests to the instance; the members hold head slices, claim through
their leader, become holds at a lockstep point, spill to their host domain one head slice each, and release at lockstep
points only.

After every step: the directory's copies hold the right bytes (whole pages on the ctx side, every member's head slice
on the instance and in its domain), every member holds exactly the instance's pages the directory knows, and the
lockstep invariant holds -- the members' free counts, operation logs and slot tables agree, and nothing changed a
member's pages outside a lockstep point. A member that releases pages on its own pool thread is caught. Losing the
directory: the leader decides, every member degrades at the same lockstep point; a follower never degrades alone."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("msgpack")
from fake_kvcm import FA, TPB  # noqa: E402
from test_trtllm_flow import toks  # noqa: E402
from tp_harness import TepDeployment  # noqa: E402


def serve(d, rc, conv):
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, cid = d.handoff(rc, c, None, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(grid)
    d.hub.tick()
    d.pump()
    d.check()
    return ref, m


@pytest.mark.parametrize("members", [2, 4, 8])
def test_requests_through_the_instance_keep_every_member_in_step(members):
    d = TepDeployment(members=members, instance_main="gen")
    svc = d.svc
    for i in range(5):
        serve(d, d.ctx(i % 2), toks(700 + i, 29))
    # the leader claimed, every member made its hold at a lockstep point, the spills ran one part per member
    assert svc.counters["claims"] == 5
    assert d.members[0].counters["claims"] == 5
    assert all(r.counters["member_not_sent_claim"] == 5 for r in d.members[1:])
    assert svc.counters["move_member_parts"] == 5 * members
    assert svc.counters["move_spill_done"] == 5
    assert all(r.counters["lockstep_points"] > 0 for r in d.members)
    inst = svc.parts[d.members[0].cfg.name].loc
    dom = svc.host_locs[inst.node]
    mains = {c.loc.loc.name for r in svc.core.lru_runs for c in r.ext if c.main}
    assert dom.name in mains and inst.name not in mains  # (spilled: the instance's HBM is free again)
    d.check()


def test_releases_wait_for_the_lockstep_point():
    """A drop the leader receives is queued, not applied, until the lockstep point; then every member releases."""
    d = TepDeployment(members=4, instance_main="gen")
    serve(d, d.ctx(0), toks(800, 33))
    ls = d.members[0].lockstep
    assert not ls.outbox and d.members[0].counters["lockstep_msgs"] > 0
    d.check_lockstep()


def test_a_member_releasing_on_its_own_pool_thread_is_caught():
    """The negative case: a follower's pool thread releases its held pages outside a lockstep point (what the member
    mode forbids). The lockstep check must fail."""
    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")  # (pages held at rest)
    serve(d, d.ctx(0), toks(900, 33))
    r = d.members[2]
    assert r._holds, "the follower should hold the request's pages"
    with r._hold_lock:
        for h in list(r._holds.values()):
            r._queue_release(h, np.flatnonzero(h.kept))
        r._release_some_locked(1000)  # (the pool thread, outside any lockstep point)
    with pytest.raises(AssertionError):
        d.check_lockstep()
    assert d.inst.violations


def test_followers_report_nothing_but_their_move_parts():
    d = TepDeployment(members=4, instance_main="gen")
    for i in range(3):
        serve(d, d.ctx(i % 2), toks(950 + i, 21))
    for r in d.members[1:]:
        assert r.counters["member_not_sent_free"] > 0 or r.counters["member_not_sent_gen_done"] > 0
        assert r.counters["member_not_sent_gen_done"] == 3
    assert d.svc.counters["free_from_member"] == 0


# ------------------------------------------------------------------ losing the directory (failover.py, lockstep.py)
def _held(d):
    d.check_lockstep()
    return [sum(int(np.count_nonzero(h.kept)) for h in r._holds.values()) for r in d.members]


def test_losing_the_directory_degrades_every_member_at_one_lockstep_point():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import failover

    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")  # (the members keep pages held at rest)
    serve(d, d.ctx(0), toks(900, 33))
    held = _held(d)
    assert held[0] > 0 and len(set(held)) == 1
    lead = d.members[0]
    lead.svc_timeout_s, lead._t_svc = 5.0, time.monotonic() - 10.0  # the service went silent
    for r in d.members:  # the pool threads' passes: the leader decides, nothing changes yet
        with r._hold_lock:
            failover.pump(r, time.monotonic())
    assert not any(r.degraded for r in d.members) and _held(d) == held
    assert lead.counters["degrade_requested"] == 1 and lead.lockstep.outbox
    points = [r.lockstep.points for r in d.members]
    d.lockstep_point()
    assert all(r.degraded for r in d.members) and _held(d) == [0] * 4
    assert len({r.lockstep.points - p for r, p in zip(d.members, points)}) == 1  # (the same point on every member)
    # requests go on without the pool on the instance; READY would not bring it back (it does not rejoin)
    serve_degraded(d, toks(901, 29))
    failover.rejoined(d.members[1])
    assert d.members[1].degraded and d.members[1].counters["member_rejoin_refused"] == 1
    d.check_lockstep()


def serve_degraded(d, conv):
    rc = d.ctx(1)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, _ = d.handoff(rc, c, None, ref, conv)
    d.ctx_free(rc, rid, c)
    d.gen_end(grid)
    d.hub.tick()
    d.pump()
    assert all(r._holds == {} for r in d.members)


def test_a_follower_never_degrades_on_its_own():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import failover
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
    serve(d, d.ctx(0), toks(910, 33))
    held = _held(d)
    f = d.members[2]
    f.svc_timeout_s, f._t_svc = 5.0, time.monotonic() - 10.0
    with f._hold_lock:
        failover.pump(f, time.monotonic())
        f._on_msg({"t": P.RESET})
    d.lockstep_point()
    assert not any(r.degraded for r in d.members) and _held(d) == held
    assert f.counters["member_reset_ignored"] == 1
    # a RESET to the leader degrades the instance at the next point
    lead = d.members[0]
    with lead._hold_lock:
        lead._on_msg({"t": P.RESET})
    assert not lead.degraded
    d.lockstep_point()
    assert all(r.degraded for r in d.members) and _held(d) == [0] * 4


def test_a_member_degrading_on_its_own_pool_thread_is_caught():
    """The negative case: a follower that lets go of its pages when it alone loses the directory (what plain ranks
    do) changes its manager outside a lockstep point. The lockstep check must fail."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import failover

    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
    serve(d, d.ctx(0), toks(920, 33))
    failover._degrade(d.members[3], "test")  # (the pool thread, outside any lockstep point)
    with pytest.raises(AssertionError):
        d.check_lockstep()
    assert d.inst.violations


# ------------------------------------------------------------------ local reclaim at on_kv_deficit (localreclaim.py)
def _offer_now(d):
    lead = d.members[0]
    lead._t_free = 0.0  # (its next FREE report: the directory answers with its offer, through the lockstep channel)
    d.pump()
    units = [[(sec, None if sl is None else sl.tolist()) for sec, sl in r.reclaim.units] for r in d.members]
    assert all(u == units[0] for u in units), "every member holds the same offer"
    return units[0]


def _deficit(d, pages):
    with d.inst.step():  # (the engine's on_kv_deficit, at the same point on every member)
        for r in d.members:
            r.exec_deficit(0, pages)


def _drops(d):
    return [(r.counters["local_drop_main_blocks"], r.counters["local_drop_secondary_blocks"], sorted(r.reclaim.tomb))
            for r in d.members]


def test_a_deficit_drops_the_same_offered_pages_on_every_member():
    d = TepDeployment(members=4, gen_pool=True, stay=True, sets={"gen_offer": 30 * 16}, instance_main="gen")
    for i in range(4):
        serve(d, d.ctx(i % 2), toks(960 + i, 41))
    units = _offer_now(d)
    assert units and all(r.reclaim.on for r in d.members)
    for r in d.members:
        r.reclaim.grace_points = 0
    held = _held(d)
    _deficit(d, 12)
    drops = _drops(d)
    assert drops[0][0] >= 12 and all(x == drops[0] for x in drops), drops
    assert _held(d)[0] <= held[0] - 12 and len(set(_held(d))) == 1
    # only the leader reports; the barrier's answer clears the tombstones on every member at one lockstep point
    d.pump()
    assert d.svc.counters["local_drops"] >= 1
    assert all(not r.reclaim.tomb for r in d.members)
    assert all(r.counters["local_drop_reports"] == (1 if r is d.members[0] else 0) for r in d.members)
    d.check()
    serve(d, d.ctx(0), toks(960, 41) + toks(990, 9))  # (reads after the drops hold the right bytes)


def test_main_copies_go_once_the_deficit_lasted_its_points():
    d = TepDeployment(members=2, gen_pool=True, stay=True, sets={"gen_offer": 30 * 16}, instance_main="gen")
    for i in range(3):
        serve(d, d.ctx(i % 2), toks(970 + i, 41))
    _offer_now(d)
    for r in d.members:
        r.reclaim.grace_points = 2
    for k in range(3):
        _deficit(d, 5)
        got = [r.counters["local_drop_main_blocks"] for r in d.members]
        assert (got[0] == 0 if k < 2 else got[0] >= 5) and len(set(got)) == 1, (k, got)
        d.lockstep_point()
    d.check_lockstep()


def test_a_spill_starts_on_no_member_before_its_pages_are_marked():
    d = TepDeployment(members=4, instance_main="gen")
    rc = d.ctx(0)
    conv = toks(980, 33)
    rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
    grid, _ = d.handoff(rc, c, None, ref, conv)
    d.ctx_free(rc, rid, c)
    cid = d.gen_caches.pop(grid)
    with d.inst.step():  # decode ended: take_over on every member
        for r, g in zip(d.members, d.inst.caches[cid]):
            assert r.exec_adopt(grid, g)
            g.detached = True
    del d.inst.caches[cid]
    points = 0
    while any(r.lockstep.local or r.lockstep.work for r in d.members):
        d.lockstep_point()  # the holds are made, in bounded pieces over a few points (GEN_DONE from the leader follows)
        points += 1
        assert len({len(r.lockstep.work) for r in d.members}) == 1  # (every member at the same piece)
    assert points >= 2
    for _ in range(3):  # the pool threads and the directory, without a lockstep point
        for r in d.ranks.values():
            r.pump(0)
    waiting = [len(r.lockstep.parts) for r in d.members]
    assert all(n == 1 for n in waiting), waiting  # every member got its part; none started
    assert not any(r._moves for r in d.members) and not any(r.reclaim.move_src for r in d.members)
    d.lockstep_point()  # the leader's "moving": marked on every member
    marked = [sorted(r.reclaim._moves) for r in d.members]
    assert marked[0] and all(x == marked[0] for x in marked)
    d.pump()  # parts start, end; the directory's "moved" unmarks at a later point on every member
    assert not any(r.lockstep.parts for r in d.members) and not any(r.reclaim._moves for r in d.members)
    assert all(r.lockstep.marked == set() for r in d.members)
    assert d.svc.counters["move_spill_done"] == 1
    d.check()


def test_marked_spill_pages_are_never_dropped():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    d = TepDeployment(members=4, gen_pool=True, stay=True, sets={"gen_offer": 30 * 16}, instance_main="gen")
    for i in range(2):
        serve(d, d.ctx(i), toks(990 + i, 41))
    units = _offer_now(d)
    lead = d.members[0]
    for r in d.members:
        r.reclaim.grace_points, r.reclaim.drop_min_pages = 0, 1
    first = np.asarray(units[0][1], np.int64)
    lead.lockstep.queue({"t": P.ORDERS, "moving": [{"id": 999, "slots": P.pack(first)}]})  # (as the directory would)
    d.lockstep_point()
    _deficit(d, first.size)
    assert len(units) > 1 and all(r.reclaim.tomb for r in d.members)  # (the deficit dropped another unit)
    assert all(not (set(first.tolist()) & set(r.reclaim.tomb)) for r in d.members), "a marked page was dropped"
    assert len({tuple(sorted(r.reclaim.tomb)) for r in d.members}) == 1
    lead.lockstep.queue({"t": P.ORDERS, "moved": [999]})
    d.lockstep_point()
    assert all(not r.reclaim.move_src for r in d.members)
    d.check_lockstep()


def test_checksums_and_member_arenas_of_different_sizes():
    """As deployed: checksum mode on (claims, landings), member arenas of different sizes. Every turn resumes at the
    previous one's end through gathers whose digests match the ctx's; members keep their claim digests to
    themselves (a head slice is not the ctx's whole page), so the directory sees no claim mismatch."""
    from fake_kvcm import WIN

    d = TepDeployment(members=4, checksum=1, gen_arena_slots=[{FA: 200, WIN: 40}, {FA: 230, WIN: 44},
                                                              {FA: 210, WIN: 40}, {FA: 260, WIN: 48}],
                      instance_main="gen")
    conv = toks(1000, 37)
    expected = None
    for t in range(4):
        ref, m = serve(d, d.ctx(t % 2), conv)
        if t:
            assert m == expected, (t, m, expected)
        expected = (len(conv) - 1) // TPB
        conv = conv + toks(1100 + t, 19)
    svc = d.svc
    assert svc.counters["claim_dg_bad"] == 0 and svc.counters["landed_bad_logged"] == 0
    assert sum(r.counters["claim_digests_kept_local"] for r in d.members) > 0
    assert sum(r.counters["gather_landings_done"] for r in d.ranks.values() if r.role == "ctx") == 3
    assert sum(r.counters["checksum_bad"] for r in d.ranks.values()) == 0


def test_deficits_lockstep_points_and_their_reasons_are_measured():
    """What the smoke readout needs, the same on every member: deficit streaks in points (and ms), the points each
    refused request waited, why a deficit could not be met, and the composition of slow lockstep points."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as L

    d = TepDeployment(members=2, gen_pool=True, stay=True, sets={"gen_offer": 30 * 16}, instance_main="gen")
    for i in range(3):
        serve(d, d.ctx(i % 2), toks(970 + i, 41))
    _offer_now(d)
    req = SimpleNamespace(py_request_id=77)
    for r in d.members:
        r.reclaim.grace_points = 0
    for k in range(3):  # three points in a row the engine lacks far more than is offered
        with d.inst.step():
            for r in d.members:
                r.exec_deficit(0, 10 ** 6, req)
        d.lockstep_point()
    d.lockstep_point()  # the shortage is over
    for r in d.members:
        assert r.counters["deficit_streak_points"] == 3 and len(r.reclaim.waits["deficit"]) == 1
        assert list(r.reclaim.waits["refused_points"]) == [3]
        assert r.counters["local_short_deficit"] == 3
        assert r.counters["local_short_deficit_no_offer"] + r.counters["local_short_deficit_skipped"] == 3
    old = L.SLOW_MS
    L.SLOW_MS = 0.0
    try:
        d.lockstep_point()
    finally:
        L.SLOW_MS = old
    assert all(r.counters["lockstep_slow_points"] >= 1 for r in d.members)
    assert "lockstep" in d.members[0].stats_line() and "ls_" not in d.members[0].stats_line()
    d.check_lockstep()


def test_spills_and_the_next_turns_arrival_are_measured():
    """For the parked-admit readout: every instance spill's total, its parts' wait for the mark and copy; the next
    turn's admit after the previous turn's GEN_DONE; the leader's delay from the request's end to its GEN_DONE."""
    d = TepDeployment(members=4, instance_main="gen")
    conv = toks(1200, 37)
    for t in range(3):
        serve(d, d.ctx(t % 2), conv)
        conv = conv + toks(1300 + t, 19)
    st = d.svc.stats()["inst_ms"]
    assert st["spill_total"]["n"] == 3 and st["spill_mark"]["n"] == 3 and st["spill_copy"]["n"] == 3
    assert st["next_turn_after_gen_done"]["n"] == 2
    assert d.members[0].lat["gen_done_after_end"].n == 3
    assert "gen_done_after_end" in d.members[0].stats_line()
    assert "inst_ms" not in __import__("test_trtllm_flow").Deployment(ctx_nodes=1, gen_nodes=1, per_node=2).svc.stats()


def test_instance_main_ctx_spills_into_the_gen_nodes_hosts_whole_head_and_reads_them_back():
    """instance_main "ctx": the main copy stays on the ctx side; with the ctx hosts small, ctx demotions land in the
    members' arenas on the gen nodes (whole pages, written by the ctx ranks over the NIC) and later turns read them
    back there, digests checked; the members claim, hold and spill nothing. Default watermarks: the ctx holds every
    main copy, and a landing waiting for room is in its FREE reports' demand, so the directory demotes for it."""
    from fake_kvcm import WIN

    # (80 FA pages: at the defaults 200 pages and 16 conversations never press the ctx, and nothing reaches the gen
    # hosts)
    d = TepDeployment(members=4, checksum=1, gpu_slots={FA: 80, WIN: 120}, arena_slots={FA: 8, WIN: 8},
                      gen_arena_slots={FA: 400, WIN: 160}, tick_pumps=True)
    ctx = [r for r in d.ranks.values() if r.role == "ctx"]
    convs = [toks(1400 + i, 37) for i in range(16)]
    for t in range(3):
        for i in range(len(convs)):
            serve(d, d.ctx(i % 2), convs[i])
            convs[i] = convs[i] + toks(1500 + 10 * i + t, 19)
            for r in ctx:
                r._t_free = 0.0  # (its next FREE report now: the directory demotes past the watermark)
            d.pump()  # (it ticks the service first: tick_pumps)
    svc = d.svc
    gen_hosts = {loc.id for loc in svc.host_locs.values() if loc.node in svc.gen_nodes}
    on_gen_hosts = sum(c.b - c.a for r in svc.core.lru_runs for c in r.ext if c.loc.loc.id in gen_hosts)
    assert on_gen_hosts > 0, "nothing was demoted into the gen nodes' hosts"
    assert d.world.nic_bytes["write"] > 0  # (the ctx ranks wrote the whole pages into the gen hosts)
    assert sum(r.counters["load_bytes_nic_host_gen"] for r in ctx) > 0  # (read back over the NIC, no gather)
    # both gen nodes' hosts (the instance's location names only its leader's node): every byte to and from them over
    # the NIC, none over the fabric through the members' GPUs
    assert len({svc.parts[r.cfg.name].node for r in d.members}) == 2
    assert all(r.gen_nodes == svc.gen_nodes for r in ctx)
    used = {c.loc.loc.node for run in svc.core.lru_runs for c in run.ext} & svc.gen_nodes
    assert used == svc.gen_nodes, "the ctx ranks spilled into one gen node's host only"
    fabric = {k: v for r in ctx for k, v in r.counters.items()
              if k.startswith(("load_bytes_", "move_bytes_")) and ("remote" in k or "fabric" in k) and v}
    assert not fabric, fabric
    assert sum(r.counters["checksum_bad"] for r in ctx) == 0 and d.world.gathers == 0
    assert svc.counters["claims"] == 0 and not any(r._holds for r in d.members)
    d.check()


def test_a_readable_instance_keeps_finished_prompts_in_hbm_and_ctx_ranks_land_them_from_the_slices():
    """Gen VRAM in the pool: with the gen pool on, the main copy on the instance and every member's pools
    registered with its NIC agent, the instance's GPU is readable. A finished prompt stays in the members' HBM (no
    spill), and the next turn lands from there: each member's slices read over the NIC into the staging store and
    gathered into whole pages, digests checked."""
    d = TepDeployment(members=4, gen_pool=True, instance_main="gen", vram_reads=True, checksum=1)
    svc = d.svc
    inst = svc.parts[d.members[0].cfg.name].loc
    # (read by lookups; its units move only into its own host domain)
    assert inst.readable and inst.sealed and inst not in svc._sealed
    assert ("read_gpu@tep0", "on") in [(f, st) for f, st, _ in svc.features]
    conv = toks(1700, 37)
    serve(d, d.ctx(0), conv)
    spills = svc.counters.get("move_spill_sent", 0)
    st = svc.core.ls[inst]
    stayed = sum(c.b - c.a for r in st.runs for c in r.ext if c.loc is st and c.main)
    assert stayed > 0, "nothing stayed on the instance"
    conv = conv + toks(1701, 19)
    before = d.world.nic_bytes["gpu_read"]
    serve(d, d.ctx(1), conv)
    assert d.world.nic_bytes["gpu_read"] > before, "the next turn did not read the instance's HBM"
    assert d.world.gathers > 0 and sum(r.counters["gather_vram_reads"] for r in d.ranks.values()) > 0
    assert sum(r.counters["checksum_bad"] for r in d.ranks.values()) == 0
    assert svc.counters.get("move_spill_sent", 0) == spills  # (stayed: no spill)
    d.check()


def test_a_next_turn_reads_a_prompt_whose_request_still_decodes_on_the_instance():
    """The admit park (a prefix held by a request still decoding on the instance) is gone: its claimed prompt
    blocks do not change after prefill, so a ctx rank lands them from the members' HBM while the request runs."""
    d = TepDeployment(members=4, gen_pool=True, instance_main="gen", vram_reads=True, checksum=1)
    svc = d.svc
    conv = toks(1800, 41)
    rid, ref, c, m = d.ctx_request(d.ctx(0), conv, expect_gen=True)
    grid, cid = d.handoff(d.ctx(0), c, None, ref, conv)
    d.ctx_free(d.ctx(0), rid, c)
    d.hub.tick()
    d.pump()
    before = d.world.nic_bytes["gpu_read"]
    serve(d, d.ctx(1), conv + toks(1801, 23))  # (the first request has not ended on the instance)
    assert d.world.nic_bytes["gpu_read"] > before
    assert svc.counters.get("admit_parked", 0) == 0
    d.gen_end(grid)
    d.hub.tick()
    d.pump()
    d.check()


def test_a_member_without_ready_claims_holds_and_keeps_nothing():
    """A rank without READY (the directory has not built: it waits for a process, or refused one) runs as without
    atrium. A TP member then has no lockstep channel, so a claim it held would never be released on it while its leader
    released its own (the members' pools filled, 58 of 62.9 GiB, and the instance stalled): nothing is claimed, held or
    kept; the engine frees the request's cache."""
    d = TepDeployment(members=4, gen_pool=True, instance_main="gen", vram_reads=True)
    m = d.members[1]
    m.ready = False
    conv = toks(1900, 23)
    cache = m.be.k.new_cache(conv, None)
    m.be.k.grow(cache, (len(conv) - 1) // TPB)
    m.exec_received(77, "r-77", cache, len(conv), np.asarray(conv, np.int64), None)
    assert 77 not in m._gen and not m._jobs
    assert m.exec_admit(78, "r-78", np.asarray(conv, np.int64), len(conv), None, None, True) is None
    assert 78 not in m._ctx
    assert m.exec_adopt(77, cache) is False and not m._holds


def test_a_readable_instance_under_pressure_spills_into_its_host_domain_and_later_turns_gather_there():
    """Readable instance: finished prompts stay in the members' HBM while there is room; under pressure the directory
    moves them into the instance's host domain (head slices, a part per member) instead of dropping them, and later
    turns gather them from there, digests checked. (A readable instance was once unsealed, which left it no move
    target: its own domain is exclusive to it, so every unit under pressure was dropped.)"""
    from fake_kvcm import WIN

    d = TepDeployment(members=4, gen_pool=True, instance_main="gen", vram_reads=True, checksum=1,
                      gpu_slots={FA: 120, WIN: 120}, gen_arena_slots={FA: 400, WIN: 160}, tick_pumps=True)
    svc = d.svc
    convs = [toks(2000 + i, 37) for i in range(12)]
    for t in range(3):
        for i in range(len(convs)):
            serve(d, d.ctx(i % 2), convs[i])
            convs[i] = convs[i] + toks(2100 + 10 * i + t, 19)
            for r in d.ranks.values():
                r._t_free = 0.0  # (its next FREE report now: the directory makes room past the watermark)
            d.pump()
    c = svc.counters
    assert c["move_demote_done"] > 0 and c["move_member_parts"] == 4 * c["move_demote_sent"]
    assert c.get("drop_gpu_gen_fa_capacity", 0) == 0
    assert d.world.gathers > 0 and sum(r.counters["checksum_bad"] for r in d.ranks.values()) == 0
    d.check()


def _long_prompt_points(fragment=False):
    """A 30k-block prompt on a 2-member instance, the engine's side stubbed: claimed, held, then released, one lockstep
    point at a time (``fragment``: the directory drops every other block first, so the pages go back in runs of one
    and a point's calls, not its pages, bound it). Returns (deployment, k, fa, record, per-point wall times, points
    to hold, points to release); the record holds (member, point, operation, slots or pages) for every slot-map
    change and every call of the engine's KV cache manager."""
    import time
    import types

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import rank as RK
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    d = TepDeployment(members=2, instance_main="gen")
    k = 30000
    fa = np.arange(1000, 1000 + k, dtype=np.int64)
    record = []

    def spy(r, obj, name):  # (every slot-map change takes its slots second)
        f = getattr(obj, name)

        def w(*a, **kw):
            record.append((r.cfg.name, r.lockstep.points, name, int(np.asarray(a[1]).size)))
            return f(*a, **kw)
        setattr(obj, name, w)

    for r in d.members:  # (the engine's side stubbed: the work bounded is atrium's own bookkeeping)
        r.be.hold = lambda cache, kk, f=None: types.SimpleNamespace(fa_slots=np.asarray(f, np.int64), cache=None,
                                                                    partial=False)
        r.be.hold_release = lambda h, a, b, r=r: record.append((r.cfg.name, r.lockstep.points, "hold_release", b - a))
        r.be.hold_close = lambda h, r=r: record.append((r.cfg.name, r.lockstep.points, "hold_close", 0))
        r._slot_holds._ensure(10 ** 5)
        r._pending_slots._h._ensure(10 ** 5)
        for obj, name in ((r._pending_slots, "add"), (r._pending_slots, "forget"), (r._slot_holds, "add"),
                          (r._slot_holds, "remove")):
            spy(r, obj, name)
        g = RK.GenReq(1, "long", k, fa.copy())
        g.tracked = np.ones(k, bool)
        r.lockstep.local += [("claim_reg", g), ("adopt_gen", g, None, g.fa)]
    times = []

    def points(n_max=10 ** 4):
        n = 0
        while (d.members[0].lockstep.outbox or any(r.lockstep.local or r.lockstep.work or r._to_release
                                                   for r in d.members)) and n < n_max:
            payload = d.members[0].exec_lockstep_payload()
            for r in d.members:
                t0 = time.perf_counter()
                r.exec_lockstep_apply(payload)
                times.append(time.perf_counter() - t0)
            assert len({len(r.lockstep.work) for r in d.members}) == 1  # (every member at the same piece)
            n += 1
        return n

    n_hold = points()
    assert all(len(r._holds) == 1 and r._held_blocks == k for r in d.members)
    if fragment:
        d.members[0].lockstep.queue({"t": P.ORDERS, "drops": [{"kind": "fa", "slots": P.pack(fa[1::2])}]})
    d.members[0].lockstep.queue({"t": P.ORDERS, "release_req": "long"})
    n_rel = points()
    return d, k, fa, record, times, n_hold, n_rel


@pytest.mark.parametrize("fragment", [False, True])
def test_a_members_lockstep_points_do_bounded_work_for_a_long_prompt(fragment):
    """A TP member's lockstep point runs on the executor's step path. Its work is a queue of bounded
    pieces (at most LOCKSTEP_CHUNK slots each, UNITS pieces a point, one more per BACKLOG items waiting), so a 30k-block
    prompt's claim, hold, release and drop spread over many points instead of landing on one (a point carrying a
    finished request's hold took 2.5 ms at p50 and 11 ms at p99 of such points). The bounds are counted, not timed (a
    gate must not depend on the machine's load; the wall-clock check is test_..._wall_clock, opt-in): every slot-map
    change of a point covers at most LOCKSTEP_CHUNK slots, a point makes at most RELEASE_CALLS release calls of at most
    RELEASE_PAGES pages in all, and runs at most UNITS + 1 pieces here. Every member makes the same changes and calls
    at the same points, and at the end every member holds and pends nothing. ``fragment``: pages in runs of one, the
    call bound is the one reached."""
    import collections

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import lockstep as LS
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import rankstate as RK

    d, k, fa, record, _, n_hold, n_rel = _long_prompt_points(fragment)
    assert all(not r._holds and not r._to_release and not r._pending_slots for r in d.members)
    assert all(not r._slot_holds.held(fa).any() for r in d.members)
    assert n_hold >= 3 * k // RK.LOCKSTEP_CHUNK // (LS.UNITS + 1) and n_rel >= k // LS.RELEASE_PAGES
    assert all(r.lockstep.units_max <= LS.UNITS + 1 for r in d.members)
    slot_ops = [x for x in record if x[2] in ("add", "forget", "remove")]
    assert {x[2] for x in slot_ops} == {"add", "forget", "remove"}
    assert max(x[3] for x in slot_ops) <= RK.LOCKSTEP_CHUNK
    for r in d.members:
        rel = [x for x in record if x[0] == r.cfg.name and x[2] == "hold_release"]
        assert sum(x[3] for x in rel) == k
        calls = collections.Counter(x[1] for x in rel)
        assert max(calls.values()) <= LS.RELEASE_CALLS
        assert not fragment or (max(x[3] for x in rel) == 1 and max(calls.values()) == LS.RELEASE_CALLS)
        pages = collections.Counter()
        for x in rel:
            pages[x[1]] += x[3]
        assert max(pages.values()) <= LS.RELEASE_PAGES
        assert [x[2] for x in record if x[0] == r.cfg.name].count("hold_close") == 1
    m0, m1 = (d.members[0].cfg.name, d.members[1].cfg.name)
    assert [x[1:] for x in record if x[0] == m0] == [x[1:] for x in record if x[0] == m1]


@pytest.mark.skipif(os.environ.get("ATRIUM_PERF_TESTS") != "1",
                    reason="wall-clock bound: opt-in (ATRIUM_PERF_TESTS=1), "
                           "not a gate (it depends on the machine's load)")
def test_a_members_lockstep_points_do_bounded_work_for_a_long_prompt_wall_clock():
    """The same prompt timed on an idle machine: the monolithic point of this prompt took ~10x this p99."""
    *_, times, _, _ = _long_prompt_points()
    t = np.sort(np.asarray(times)) * 1e3
    assert t[len(t) // 2] < 0.25 and t[int(0.99 * (len(t) - 1))] < 1.0, (t[len(t) // 2], t[-5:])


def test_another_workers_restart_keeps_a_generation_instances_pending_lockstep_work():
    d = TepDeployment(members=4, gen_pool=True, stay=True, instance_main="gen")
    rc, tokens = d.ctx(0), toks(510, 33)
    rid, ref, cache, _ = d.ctx_request(rc, tokens, expect_gen=True)
    pump = d.pump
    d.pump = lambda: None  # leave the hand-off's jobs for the next lockstep point
    try:
        grid, _ = d.handoff(rc, cache, None, ref, tokens)
    finally:
        d.pump = pump
    objects = [r.lockstep for r in d.members]
    assert all(ls.local for ls in objects)
    payload = d.members[0].exec_lockstep_payload()
    with d.inst.step():
        d.members[0].exec_lockstep_apply(payload)
        restarted = d.ctx(1)
        restarted.boot = "replacement"
        restarted.hello()
        for r in d.members:
            r.pump(0)
        for r in d.members[1:]:
            r.exec_lockstep_apply(payload)
    assert all(ref in r._gen_by_ref for r in d.members)
    assert all(r.lockstep is old for r, old in zip(d.members, objects))
    d.ctx_free(rc, rid, cache)
    d.gen_end(grid)
    d.pump()
    d.check()
    serve(d, d.ctx(1), toks(511, 37))
