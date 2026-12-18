"""Host daemons (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd): the generation GPU processes run without atrium (the service's gen=none
semantics: a context-only request ends at its ctx), and one daemon per NUMA node of each generation node lends that
node's host memory. Through the real rank agents and directory service over the fakes (tests/test_trtllm_flow.py's
Deployment, its checks after every step):

- the ctx ranks demote whole pages into the daemons' arenas over the NIC and later turns read them back from there,
  digests checked; nothing is ever ordered to a daemon;
- a daemon whose heartbeats stop is lost like a worker: what its arena held is dropped (chains cut there; later turns
  recompute), its node's host capacity shrinks; its next heartbeat meets a RESET, it says hello again and its arena is
  back, empty;
- a demotion in flight into an arena when its daemon is lost frees nothing of the arena that comes back."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FA, WIN  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402


def deployment(clock, **kw):
    # (80 FA pages per ctx GPU and 8 per ctx arena: the ctx side overflows into the daemons' arenas within a few turns)
    return Deployment(ctx_nodes=1, gen_nodes=0, per_node=2, gpu_slots={FA: 80, WIN: 120}, arena_slots={FA: 8, WIN: 8},
                      hostd_nodes=2, hostd_bytes=16384, clock=clock, **kw)


def turn(d, rank, conv):
    rid, ref, c, m = d.ctx_request(rank, conv, expect_gen=True)
    d.ctx_free(rank, rid, c)
    for r in d.ranks.values():
        r._t_free = 0.0  # (its next FREE report now: the directory demotes past the watermark)
    d.hub.tick()
    d.pump()
    d.check()
    return m


def rounds(d, convs, n, seed=0):
    for t in range(n):
        for i in range(len(convs)):
            turn(d, d.ctx(i % 2), convs[i])
            convs[i] = convs[i] + toks(1500 + 10 * i + t + seed, 19)


def blocks_in(d, arenas):
    """FA blocks and snapshot blocks the directory has in host arenas ``arenas`` (indexes)."""
    n = 0
    for run in d.svc.core.lru_runs:
        for c in run.ext:
            if c.loc.loc.kind == "host" and c.slots is not None:
                n += int(np.isin(np.asarray(c.slots, np.int64) >> P.ARENA_SHIFT, list(arenas)).sum())
    return n


def hostd_arenas(d, name=None):
    return {a.idx for a in d.svc.arenas if a.owner.role == P.HOSTD and (name is None or a.owner.name == name)}


@pytest.mark.parametrize("gen_host_path", ["nic", "fabric"])
def test_ctx_demotions_land_in_the_daemons_arenas_and_are_read_back(fake_clock, gen_host_path):
    """(gen_host_path "fabric": a daemon's arena has no fabric export; it is reached over the NIC all the same)"""
    d = deployment(fake_clock, gen_host_path=gen_host_path)
    svc = d.svc
    assert svc.gen_none and svc.hostd_nodes == {1, 2} and svc.gen_nodes == {1, 2}
    assert all(svc.host_locs[n].passive for n in (1, 2)) and not svc.host_locs[0].passive
    assert svc.core.node_role[1] == svc.core.node_role[2] == "gen"  # (their hosts are read over the NICs)
    for h in d.hostds.values():
        carve = h.ready["carve"]
        assert 0 < carve["bytes"] <= h.arena.size and h.arena.carves == 1
    # every reader is given one rail of each daemon: even GPUs the first, odd ones the second
    for r in (d.ctx(0), d.ctx(1)):
        metas = {a["owner"]: a["nic"] for a in r.arenas.values() if a["owner"].startswith("hostd-")}
        assert len(metas) == 4 and all(m.endswith(b"@rail%d" % (2 * int(o[-1]) + r.cfg.device)) for o, m in
                                       metas.items())
        assert r.gen_nodes == {1, 2}
    # (no GPU location names the daemons' nodes: READY lists the gen nodes, and the ctx ranks reach those hosts by NIC)
    m = svc._ready_msg(svc.parts[d.ctx(0).cfg.name])
    assert m["gen_nodes"] == [1, 2] and not [x for x in m["locs"] if x["role"] == "gen"]
    convs = [toks(1400 + i, 37) for i in range(16)]
    rounds(d, convs, 3)
    assert blocks_in(d, hostd_arenas(d)) > 0, "nothing was demoted into the daemons' arenas"
    ctx = list(d.ranks.values())
    assert d.world.nic_bytes["write"] > 0  # (the ctx ranks wrote whole pages into the gen nodes' hosts)
    assert sum(r.counters["load_bytes_nic_host_gen"] for r in ctx) > 0  # (and read them back over the NIC)
    assert sum(r.counters["checksum_bad"] for r in ctx) == 0 and d.world.fabric_gen_host == 0
    assert not any(r.counters["arena_map_failed"] or r.counters["move_failed"] for r in ctx)
    assert svc.counters["ctx_free_gen_none"] > 0 and not svc.counters["claims"]
    assert not svc.counters["move_host_no_mover"] and not svc.counters["move_host_no_nic"]
    for h in d.hostds.values():
        # a daemon only ever hears WELCOME and READY: no orders, nothing unknown
        assert not [k for k in h.counters if k.startswith("msg_unknown")] and h.counters["resets"] == 0
        assert all(a.progressed > 0 for _, a in h.agents)
    assert svc.counters["hostd_heartbeats"] >= len(d.hostds)


def test_a_silent_daemon_is_lost_and_comes_back_empty(fake_clock):
    d = deployment(fake_clock)
    svc = d.svc
    convs = [toks(2400 + i, 37) for i in range(16)]
    rounds(d, convs, 3)
    victim = max(d.hostds, key=lambda n: blocks_in(d, hostd_arenas(d, n)))
    held = blocks_in(d, hostd_arenas(d, victim))
    assert held > 0
    node = svc.parts[victim].node
    cap0 = dict(svc.core.ls[svc.host_locs[node]].cap)
    d.stalled.add(victim)
    fake_clock.advance(svc.host_timeout_s + 1)
    d.pump()  # (the others' heartbeats)
    d.hub.tick()
    d.pump()
    d.check()
    assert svc.parts[victim].lost and svc.counters["hostd_lost_silent"] == 1
    assert not any(svc.parts[n].lost for n in d.hostds if n != victim)
    assert blocks_in(d, hostd_arenas(d, victim)) == 0
    cap1 = svc.core.ls[svc.host_locs[node]].cap
    assert sum(cap1.values()) < sum(cap0.values())
    rounds(d, convs, 1, seed=7)  # (chains cut at the lost blocks: those turns recompute; every check holds)
    d.stalled.discard(victim)
    fake_clock.advance(1.5)
    d.pump()  # its heartbeat meets a RESET; it says hello again, the arena is back, all free
    h = d.hostds[victim]
    assert h.counters["resets"] == 1 and h.ready is not None and h.arena.carves == 2
    assert not svc.parts[victim].lost and svc.counters["rehello"] == 1
    assert dict(svc.core.ls[svc.host_locs[node]].cap) == cap0
    d.check()
    rounds(d, convs, 2, seed=11)
    assert sum(r.counters["checksum_bad"] for r in d.ranks.values()) == 0


def test_a_demotion_in_flight_when_its_daemon_is_lost_frees_nothing_of_the_new_arena(fake_clock):
    d = deployment(fake_clock)
    svc = d.svc
    mine = sorted(hostd_arenas(d))
    held = []  # the first demotion ordered into a daemon's arena: its rank runs it late (start function, order)
    for r in d.ranks.values():
        def start(mv, t_order=0.0, _orig=r._start_move):
            dst = P.unpack(mv["dst_slots"]) if mv.get("op") != "pull" else None
            if not held and dst is not None and np.isin(dst >> P.ARENA_SHIFT, mine).any():
                held.append((_orig, mv))
                return
            _orig(mv, t_order)

        r._start_move = start
    convs = [toks(3400 + i, 37) for i in range(16)]
    for t in range(4):
        for i in range(len(convs)):
            if not held:
                turn(d, d.ctx(i % 2), convs[i])
                convs[i] = convs[i] + toks(4400 + 10 * i + t, 19)
    assert held, "no demotion into a daemon's arena was ordered"
    run, mv = held[0]
    dst = P.unpack(mv["dst_slots"])
    victim = svc.arenas[int(dst[np.isin(dst >> P.ARENA_SHIFT, mine)][0] >> P.ARENA_SHIFT)].owner.name
    d.stalled.add(victim)
    fake_clock.advance(svc.host_timeout_s + 1)
    for n, h in d.hostds.items():
        if n != victim:
            h.pump(0)
    d.hub.tick()
    assert svc.parts[victim].lost and svc.counters["lost_arena_moves_in_flight"] >= 1
    d.stalled.discard(victim)
    for _ in range(3):  # heartbeat -> RESET -> hello -> READY: back before the rank ran the old order, all free again
        d.hostds[victim].pump(0)
    assert not svc.parts[victim].lost
    run(mv)  # the rank runs the old demotion now; its late DONE must not free the new arena's slots
    d.pump()
    assert svc.counters["host_free_lost_arena"] > 0
    d.check()  # (every arena's free slots + the directory's copies = its slots)
    for i in range(len(convs)):
        turn(d, d.ctx(i % 2), convs[i])


def test_a_daemons_arena_on_the_ctx_ranks_own_node_is_written_and_read_over_the_nic(fake_clock):
    """The daemons run on the context node itself, whose ranks keep no host arena: their demotions go into the
    daemons' arenas of their own node, and later turns read them back from there. Such an arena has no fabric export
    (nothing to map into a CUDA context), so both go over the NIC, the daemon's agent the peer, never the copy
    engines."""
    d = Deployment(ctx_nodes=1, gen_nodes=0, per_node=2, gpu_slots={FA: 80, WIN: 120}, hostd_hosts=("node0",),
                   hostd_bytes=16384, clock=fake_clock)
    svc = d.svc
    ctx = list(d.ranks.values())
    assert svc.hostd_nodes == {0} and svc.host_locs[0].passive and all(r.own_arena is None for r in ctx)
    mine = hostd_arenas(d)
    convs = [toks(5400 + i, 37) for i in range(16)]
    rounds(d, convs, 3)
    assert blocks_in(d, mine) > 0, "nothing was demoted into the daemons' arenas"
    assert d.world.nic_bytes["write"] > 0 and d.world.nic_self == 0
    assert sum(r.counters["move_bytes_nic_host_node"] for r in ctx) > 0  # (written over the NIC)
    assert sum(r.counters["load_bytes_nic_host_node"] for r in ctx) > 0  # (and read back over the NIC)
    assert not any(r.counters["load_bytes_host_node"] for r in ctx)
    assert not any(r.counters["arena_map_failed"] or r.counters["move_failed"] for r in ctx)
    assert sum(r.counters["checksum_bad"] for r in ctx) == 0
    assert all(r.node == 0 and all(r._via_nic(i) for i in mine) for r in ctx)
