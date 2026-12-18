"""Failures, with the CPU fakes of test_trtllm_flow:

- a worker lost by the directory service (bye, silence, a new process under its name): everything it held is dropped
  from the directory, the moves and leases on it end, its requests end, and nothing is planned from it again;
- the service lost by a rank (silence, or RESET from a service that restarted or declared it lost): the rank lets go
  of every page it holds for the pool, serves without the pool, and rejoins when a service answers its hello."""
import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService
from fake_kvcm import FakeBackend, FakeKvcm
from test_trtllm_flow import FA, REWIND, WIN, Deployment, _turn, toks


def _restart(d, old):
    """A new process under `old`'s name: empty GPU and arena, a hello."""
    name = old.cfg.name
    kv = FakeKvcm(d.world, name, {FA: old.be.k.num_slots[FA], WIN: old.be.k.num_slots[WIN]})
    be = FakeBackend(kv, REWIND, old.be.arena_slots, delay=1, nic=True)
    r = AtriumRank(be, d.hub.channel(name), RankConfig(old.role, name, old.cfg.host, old.cfg.device, checksum=1,
                                                         release_slice=3, log_s=1e9, free_report_s=1.0))
    r.snap_reserve_target = 2
    r.land_poll_s = 0.0
    r.chunk_tokens = old.chunk_tokens
    d.ranks[name] = r
    r.hello()
    d.pump()
    assert r.ready
    return r


def _kill(d, r):
    """The process dies: it sends nothing more and is no longer pumped."""
    del d.ranks[r.cfg.name]
    d.hub.channels.pop(r.cfg.name, None)


def test_gen_lost_mid_decode_is_dropped_and_never_read():
    """Gen VRAM pool: a gen rank dies while a request decodes on it and with chains at rest in its HBM. After the
    service's silence timeout the directory holds nothing of it: the decoding request ended, its chains' follow-ups
    compute (nothing is planned from the dead GPU), the other gen's chain still resumes, and a new process under the
    name starts empty and serves."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    r0, r1 = d.ctx(0), d.ctx(1)
    g0, g1 = d.gen(0), d.gen(1)
    a, c = toks(1101, 41), toks(1102, 41)
    _turn(d, r0, g0, a)  # a's main copy at rest on g0
    _turn(d, r0, g1, c)  # c's on g1
    b = toks(1103, 41)
    rid, ref, cb, _ = d.ctx_request(r1, b, expect_gen=True)
    grid, gb = d.handoff(r1, cb, g0, ref, b)  # b decodes on g0 ...
    d.ctx_free(r1, rid, cb)
    _kill(d, g0)  # ... when g0 dies
    svc = d.svc
    svc.rank_timeout_s = 30.0
    svc.last_seen[g0.cfg.name] -= 100.0
    d.hub.tick()
    d.pump()
    loc = svc.parts[g0.cfg.name].loc
    st = svc.core.ls[loc]
    assert svc.counters["rank_lost"] == 1 and svc.counters["rank_lost_silent"] == 1
    assert svc.counters["rank_lost_bytes"] > 0 and svc.counters["rank_lost_reqs"] == 1
    assert st.lost and not st.runs and not any(c.loc is st for run in svc.core.lru_runs for c in run.ext)
    assert ref not in svc.reqs, "the request decoding on the dead gen ended"
    d.check()
    # a's follow-up computes from scratch: nothing is planned from the dead GPU (r1 never had a in its own tree)
    misses = svc.counters["plan_misses"]
    _, _, cx, m = d.ctx_request(r1, a + toks(1104, 9), expect_gen=True)
    assert m == 0 and svc.counters["plan_misses"] == misses + 1 and not svc.counters.get("load_fa_gen_blocks")
    d.ctx_free(r1, d.rid, cx)
    # c still resumes from the other gen
    assert _turn(d, r1, g1, c + toks(1105, 9)) == 10
    d.check()
    # a new process under g0's name: an empty location again, used
    g0b = _restart(d, g0)
    assert not st.lost and svc.counters["rehello"] == 1
    conv = toks(1106, 41)
    _turn(d, r0, g0b, conv)
    hits = svc.counters["plan_hit_blocks"]
    assert _turn(d, r1, g0b, conv + toks(1107, 9)) == 10 and svc.counters["plan_hit_blocks"] == hits + 10
    d.check()


def test_bye_drops_the_rank_and_its_arena():
    """A ctx rank says bye: its GPU's copies and snapshots and its host arena's go; moves it ran are given up and their
    destinations freed; its arena takes no new slot until a new process takes it."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r0, g = d.ctx(0), d.gen(0)
    convs = [toks(1200 + i, 41) for i in range(3)]
    for conv in convs:
        _turn(d, r0, g, conv)  # chains spilled to the gen node's host
    svc = d.svc
    host_before = {k: v for k, v in svc.core.ls[svc.host_locs[svc.parts[g.cfg.name].node]].cap.items()}
    out = svc.handle(g.cfg.name, {"t": P.BYE}, d.hub.clock())
    d.hub.deliver(out)
    _kill(d, g)
    d.pump()
    p = svc.parts[g.cfg.name]
    host = svc.core.ls[svc.host_locs[p.node]]
    assert p.lost and svc.counters["rank_lost_bye"] == 1
    dead = [ar for ar in svc.arenas if ar.owner is p]
    assert dead and all(not any(int(x) >> P.ARENA_SHIFT == ar.idx for run in svc.core.lru_runs for c in run.ext
                                    if c.loc is host and c.slots is not None for x in c.slots) for ar in dead)
    assert all(host.cap[k] < host_before[k] for k in host_before), "the node's host lost the arena's capacity"
    got = svc._alloc_host(p.node, FA, 50, prefer=None)
    assert got is not None and not any(int(x) >> P.ARENA_SHIFT in {ar.idx for ar in dead} for x in got)
    svc._free_host(FA, got)
    # a message from the dead process (it was only slow) is answered with RESET
    out = svc.handle(g.cfg.name, {"t": P.FREE, "free": {}}, d.hub.clock())
    assert out == [(g.cfg.name, {"t": P.RESET})] and svc.counters["reset_sent"] == 1
    d.check()


def test_service_restart_degrades_and_rejoins():
    """The service restarts (a new, empty process): each rank's next message is answered RESET; the rank lets go of
    every page it holds for the pool (hand-off holds, snapshot sets, the reserve), serves without the pool meanwhile
    (no lookup, no take-over, the executor never waits), says hello, and is back once every rank has: empty, and in
    use again."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_pool=True)
    rc, g = d.ctx(0), d.gen(0)
    conv = toks(1301, 41)
    _turn(d, rc, g, conv)
    assert g._holds and rc._snap_reserve and rc._win_tags
    new = AtriumService(len(d.ranks), rewind_tokens=REWIND, gen_pool=True)
    new.excluded_wait_s = 0.0
    d.svc = d.hub.service = new
    for r in d.ranks.values():
        r._send_free()  # (their next FREE report)
    for r in d.ranks.values():
        r.pump(0)
    assert all(r.degraded and not r.ready for r in d.ranks.values())
    assert not g._holds and not rc._snap_reserve and not rc._win_tags and g._held_blocks == 0
    assert g.be.k.free[FA] and len(g.be.k.free[FA]) + sum(
        1 for (lg, _), pg in g.be.k.pages.items() if lg == FA and pg.holders == 0) == g.be.k.num_slots[FA]
    # degraded: a request is served as without atrium
    nxt = conv + toks(1302, 9)
    rc.exec_admit(77, "deg", np.asarray(nxt, np.int64), len(nxt), None, None, True)
    assert 77 not in rc._ctx and not rc.exec_pending([77])
    assert rc.exec_adopt(77, object()) is False
    # every rank's hello reaches the new service (the reset sent one): it builds and they are back
    d.pump()
    assert new.core is not None and all(r.ready and not r.degraded for r in d.ranks.values())
    assert all(r.counters["rejoined"] == 1 for r in d.ranks.values())
    misses = new.counters["plan_misses"]
    _turn(d, rc, g, nxt)
    assert new.counters["plan_misses"] == misses + 1 and not new.counters.get("plan_hits"), "the new directory is empty"
    conv2 = toks(1303, 41)
    _turn(d, rc, g, conv2)
    _turn(d, rc, g, conv2 + toks(1304, 9))
    assert new.counters["plan_hits"] == 1 and new.counters["plan_hit_blocks"] == 10, "and in use again"
    d.check()


def test_silent_service_degrades_and_the_rank_rejoins_the_same_service():
    """The service is silent past the rank's timeout (a partition): the rank says bye (the service drops what it
    held), lets go of its pages, serves without the pool, says hello again and is re-adopted, empty, by the same
    service; the other ranks' chains are untouched."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_pool=True)
    r0, r1 = d.ctx(0), d.ctx(1)
    g0, g1 = d.gen(0), d.gen(1)
    a, c = toks(1401, 41), toks(1402, 41)
    _turn(d, r0, g0, a)
    _turn(d, r0, g1, c)
    g0.svc_timeout_s = 30.0
    g0._t_svc -= 100.0
    g0.pump(0)
    assert g0.degraded and not g0._holds and d.svc.parts[g0.cfg.name].lost
    assert g0.counters["degraded_msgs_dropped"] == 0
    g0._send_free()
    assert g0.counters["degraded_msgs_dropped"] == 1, "nothing but hello / bye goes out"
    d.pump()
    d.check()
    g0._t_rejoin -= 100.0
    d.pump()
    assert not g0.degraded and g0.ready and g0.counters["rejoined"] == 1 and d.svc.counters["rehello"] == 1
    assert _turn(d, r1, g1, c + toks(1403, 9)) == 10, "g1's chain untouched"
    misses = d.svc.counters["plan_misses"]
    assert _turn(d, r1, g0, a + toks(1404, 9)) == 0 and d.svc.counters["plan_misses"] == misses + 1, \
        "g0's chains were dropped"
    d.check()


def test_a_repeated_hello_of_the_same_process_changes_nothing():
    """A rejoin hello that crossed its READY: the same process (boot token) is not lost again."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gen_pool=True)
    rc, g = d.ctx(0), d.gen(0)
    _turn(d, rc, g, toks(1501, 41))
    held = dict(g._holds)
    g.hello()
    d.pump()
    assert d.svc.counters["hello_again"] == 1 and not d.svc.counters.get("rank_lost")
    assert g._holds.keys() == held.keys() and not g.degraded
    d.check()


def test_ctx_lost_between_its_prefill_and_the_gen_claim():
    """The ctx dies after its prefill report, before the gen's claim: the request ends with it; the late claim is
    answered with nothing tracked, so the gen keeps nothing after decode and nothing points at the dead ctx."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(1601, 41)
    rid, ref, c, _ = d.ctx_request(r0, conv, expect_gen=True)
    d.hub.deliver(d.svc.handle(r0.cfg.name, {"t": P.BYE}, d.hub.clock()))
    _kill(d, r0)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.gen_end(g, grid, gc)
    assert d.svc.counters["claim_unknown"] == 1 and not g._holds and ref not in d.svc.reqs
    d.check()
    misses = d.svc.counters["plan_misses"]
    assert _turn(d, r1, g, conv + toks(1602, 9)) == 0 and d.svc.counters["plan_misses"] == misses + 1
    d.check()


def test_a_late_move_into_a_restarted_workers_arena_frees_nothing_of_the_new_one():
    """A gen rank spills into another gen rank's arena of its node (its own is full); that rank dies and a new process
    takes its name (and the arena, all free) before the spill ran. The spill runs late: its end must not free slots of
    the new arena (without the service's LOST_SLOT marking: "double free of slots", or slots another unit holds)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gen_arena_slots={FA: 24, WIN: 24})
    r0, g0, g1 = d.ctx(0), d.gen(0), d.gen(1)
    svc = d.svc
    mine = {ar.idx for ar in svc.arenas if ar.owner.name == g1.cfg.name}
    held = []  # g0's first spill into g1's arena: g0 runs it late
    orig = g0._start_move

    def start(mv, t_order=0.0):
        dst = P.unpack(mv["dst_slots"]) if mv.get("op") != "pull" else None
        if not held and dst is not None and np.isin(dst >> P.ARENA_SHIFT, list(mine)).any():
            held.append(mv)
            return
        orig(mv, t_order)

    g0._start_move = start
    for i in range(8):
        if not held:
            _turn(d, r0, g0, toks(1500 + i, 41))
    assert held, "no spill of g0 went into g1's arena"
    mv = held[0]
    _kill(d, g1)
    g1b = _restart(d, g1)  # (the old one's arena: all free again)
    assert svc.counters["rehello"] == 1 and svc.counters["lost_arena_moves_in_flight"] >= 1
    orig(mv)  # the spill runs now; its end must leave the new arena's slots alone
    d.pump()
    assert svc.counters["host_free_lost_arena"] > 0
    d.check()  # (every arena's free slots + the directory's copies = its slots)
    for i in range(4):
        _turn(d, r0, g1b, toks(1600 + i, 41))
