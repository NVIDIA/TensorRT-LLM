"""Attention-TP context instances: a landing's fate is the instance's, never one member's. The
members map what they read at READY and report it; the leader plans only from what every member mapped; a landing
that cannot start fails on every member at one lockstep point, and every member reports its part. Through the real
rank agents and service over the fakes (tests/contract/tp_ctx_harness.py)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tp_ctx_harness import TepCtxDeployment  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FA, WIN, FakeBackend  # noqa: E402
from test_tep_ctx import conversation  # noqa: E402


def _unmappable(names, what):
    """The members' backend (TepCtxDeployment ``backend``): members ``names`` cannot map other processes' memory,
    another instance's pools (``what`` "gpu") or another member's host arena (``what`` "arena")."""

    class Backend(FakeBackend):
        def peer_store(self, export, name):
            if what == "gpu":
                raise RuntimeError("no fabric import of that GPU here")
            return super().peer_store(export, name)

        def arena_store(self, arena, own):
            if what == "arena" and not own:
                raise RuntimeError("no fabric import of that arena here")
            return super().arena_store(arena, own)

    return lambda k: Backend if k.name in names else FakeBackend


def _in_step(d, i):
    inst = d.insts[i]
    assert not inst.violations and inst.counts_equal() and inst.ops_equal() and inst.slots_equal()


@pytest.mark.parametrize("member", [0, 2])
def test_pools_one_member_did_not_map_are_a_miss_on_every_member(member):
    # member `member` of instance 1 could not map instance 0's pools at READY: the leader plans no landing from them
    # (a miss on every member at one point), and no member asks the directory for them at a lockstep point
    d = TepCtxDeployment(instances=2, members=4, backend=_unmappable({f"ctx1-m{member}"}, "gpu"))
    asked = []
    for r in d.groups[1]:
        ask = r._ask_peer
        r._ask_peer = lambda loc, *a, _r=r, _ask=ask, **kw: asked.append(_r.tpctx.at_point) or _ask(loc, *a, **kw)
    p = conversation(31, 2)
    d.turn(0, p[0])
    ref, m, held = d.turn(1, p[1])
    lead = d.groups[1][0]
    assert m == 0 and lead.counters["tp_plan_unmapped"] == 1
    assert all(r.counters["ready_miss"] == 1 and not r.counters["landing_start_failed"] for r in d.groups[1])
    assert not any(asked)
    assert d.svc.counters["landed_failed"] == 1 and not d.svc.core.leases
    _in_step(d, 1)
    d.check()


def _host_domain_turns(d):
    """Four conversations' turns on instance 0 under pressure: its host domain holds their first turns."""
    convs = [conversation(20 + c, 4) for c in range(4)]
    for t in range(3):
        for c in convs:
            d.turn(0, c[t])
    assert d.svc.counters["move_member_parts"] > 0
    return convs


def test_a_host_domain_one_member_did_not_map_is_a_miss_on_every_member():
    # member 1 of instance 1 could not map its arena of instance 0's host domain (a gang): a plan reading it is a
    # miss on every member, where member 1 alone failed its landing and the members' pages diverged
    d = TepCtxDeployment(instances=2, members=4, gpu_slots={FA: 60, WIN: 40}, arena_slots={FA: 400, WIN: 120},
                         watermarks={"ctx": (0.3, 0.4)}, backend=_unmappable({"ctx1-m1"}, "arena"))
    convs = _host_domain_turns(d)
    ref, m, held = d.turn(1, convs[0][3])
    lead = d.groups[1][0]
    assert m == 0 and lead.counters["tp_plan_unmapped"] == 1
    assert all(r.counters["ready_miss"] == 1 for r in d.groups[1])
    assert all(not r.counters["landing_start_failed"] for r in d.groups[1])
    _in_step(d, 1)
    d.check()


def test_a_landing_whose_sources_a_member_lost_since_its_plan_fails_on_every_member():
    # the plan was made while every member had instance 0's pools; member 2 lost them before the landing started (a
    # READY since: its stores were made again, and that map failed). The landing fails at one point on every member
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(33, 2)
    d.turn(0, p[0])
    group = d.groups[1]
    for r in group:
        r.land_hw = -1.0  # (the landing queue held back: the plan waits)
        r.land_queue_s = 1e9
    rid, ref, tokens = d.admit(1, p[1])
    d.pump()
    lead = group[0]
    assert lead.counters["landings_queued"] == 1 and not lead.counters["tp_verdict_land"]
    r2 = group[2]
    src = d.groups[0][0].loc
    r2._stores.pop(("gpu", src))
    r2.be.peer_store = lambda export, name: (_ for _ in ()).throw(RuntimeError("no fabric import any more"))
    r2.tpctx.on_ready()  # (a READY again: its stores are mapped again, and its report goes to the leader)
    d.pump()
    for r in group:
        r.land_hw = 0.90
    d.pump()
    with d.insts[1].step():
        gate = [bool(r.exec_pending([rid])) for r in group]
    assert gate == [False] * 4, gate
    assert lead.counters["tp_land_unmapped"] == 1
    assert all(r.counters["ready_failed"] == 1 and not r.counters["landing_start_failed"] for r in group)
    assert d.svc.counters["landed_failed"] == 1 and not d.svc.core.leases
    _in_step(d, 1)


def test_a_landing_every_member_fails_to_start_is_reported_by_every_member():
    # the copies of a landing fail to start on every member (at one point, alike): each member reports its part
    # failed; the plan's lease ends with the last part (a leader's report alone ended it while the followers' were
    # dropped)
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(35, 2)
    d.turn(0, p[0])
    for r in d.groups[1]:
        def copy(dst_store, dst, src_store, src, stream=None, _copy=r.be.copy):
            if src_store[0] == "gpu" and src_store[1].startswith("ctx0-"):
                raise RuntimeError("copy engine error")
            return _copy(dst_store, dst, src_store, src, stream=stream)

        r.be.copy = copy
    waits = d.svc.counters["landed_member_wait"]
    ref, m, held = d.turn(1, p[1])
    assert m == 0
    group = d.groups[1]
    assert all(r.counters["landing_start_failed"] == 1 and r.counters["ready_failed"] == 1 for r in group)
    assert not any(r.counters["member_not_sent_landed"] for r in group)
    assert d.svc.counters["landed_member_wait"] - waits == 3 and d.svc.counters["landed_failed"] == 1
    assert not d.svc.core.leases
    _in_step(d, 1)
    d.check()


def test_every_member_reports_the_stores_it_mapped():
    d = TepCtxDeployment(instances=2, members=4)
    for i, group in enumerate(d.groups):
        other = d.groups[1 - i][0].loc
        gangs = {idx for idx, a in group[0].arenas.items() if a.get("gang")}
        maps = getattr(group[0].tpctx, "maps", {})
        assert sorted(maps) == [0, 1, 2, 3]
        assert all(maps[m]["locs"] == {other} and maps[m]["arenas"] == gangs for m in maps)
        assert all(not r.tpctx.maps for r in group[1:])  # (the leader keeps them)
    assert np.all([r.counters["tp_peer_map_failed"] == 0 for r in d.ranks.values()])


def test_a_member_makes_its_stores_on_its_pool_thread_only():
    # the pool thread maps at READY whatever the executor does meanwhile (a lockstep point running on its thread);
    # any other thread makes no store, and asks the directory nothing
    import threading

    d = TepCtxDeployment(instances=2, members=4)
    r, src = d.groups[1][1], d.groups[0][0].loc
    r.ch.pool_thread = threading.current_thread()
    r.ch.exec_side = True  # (the executor runs a lockstep point now)
    r._stores.pop(("gpu", src))
    asked = []
    ask = r._ask_peer
    r._ask_peer = lambda loc, *a, **kw: asked.append(loc) or ask(loc, *a, **kw)
    got = []

    def other():
        try:
            r._store(src)
        except RuntimeError as exc:
            got.append(str(exc))

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert got and not asked and r.counters["tp_store_unmapped_at_point"] == 1
    assert r._store(src) == ("gpu", d.groups[0][1].cfg.name) and asked == [src]  # (the pool thread: its peer member)


def test_a_report_about_an_earlier_plan_is_never_charged_to_a_later_one():
    # request x lands on instance 1 (plan A; every member's part still in flight), and the engine admits x again
    # (plan B), which fails at the leader before any member starts it (member 2 lost its map of instance 0 since).
    # Every LANDED names its plan (plan_id): B's report ends B's lease alone, and A's sources stay leased until A's
    # parts are in. Without the ids B's report ended A's lease while the members still read, and A's parts went to B
    d = TepCtxDeployment(instances=2, members=4)
    p = conversation(37, 2)
    d.turn(0, p[0])
    group, inst = d.groups[1], d.insts[1]
    rid, ref, tokens = d.admit(1, p[1], ref="x")
    for _ in range(20):  # (A's lookup, its plan, its verdict at a point: every member's part starts)
        for r in d.ranks.values():
            r.pump(0)
        d.lockstep_point(1)
        if all(r.tpctx.parts for r in group):
            break
    a = d.svc.reqs["x"]
    lease_a = a.lease
    assert lease_a is not None and not lease_a.released
    held = [(r, list(r.tpctx.parts)) for r in group]  # (A's parts in flight: not reported yet)
    for r in group:
        r.tpctx.parts.clear()
    r2, src = group[2], d.groups[0][0].loc
    r2._stores.pop(("gpu", src))
    r2.be.peer_store = lambda export, name: (_ for _ in ()).throw(RuntimeError("no fabric import any more"))
    r2.tpctx.on_ready()  # (a READY again: its report no longer names instance 0)
    d.rid += 1
    with inst.step():
        for r in group:
            r.exec_admit(d.rid, "x", tokens, len(tokens), None, None, False)
    d.pump()
    b = d.svc.reqs["x"]
    assert b is not a and d.svc.counters["admit_replaced"] == 1 and group[0].counters["tp_plan_unmapped"] == 1
    assert not lease_a.released, "plan A's members still read: its lease waits for their parts"
    assert b.lease is None, "plan B's own report ends its lease"
    assert a.plan_id is not None and b.plan_id > a.plan_id
    waits = d.svc.counters["landed_member_wait"]
    for r, parts in held:
        r.tpctx.parts.extend(parts)
    d.pump()
    assert lease_a.released and d.svc.counters["landed_member_wait"] - waits == 3
    assert not d.svc.counters["landed_plan_gone"] and not d.svc.core.leases
    _in_step(d, 1)


def _stale_label(d, member):
    """Member ``member`` of instance 1 holds its handle of instance 0's pools under another boot than instance 0's
    member runs now (as if it had mapped an earlier process of that name), and says so at a READY."""
    r, src = d.groups[1][member], d.groups[0][0].loc
    r._store_boot[("gpu", src)] = "an earlier boot"
    r.tpctx.on_ready()  # (a READY again: its report names the boot its handle maps)
    d.pump()


@pytest.mark.parametrize("member", [0, 2])
def test_with_owner_boots_a_read_one_member_would_refuse_is_a_miss_on_every_member(member):
    # TRTLLM_ATRIUM_OWNER_BOOT: the grant names instance 0's members under their boots; member `member` of instance 1
    # reads its peer member through a handle labelled with another boot. The leader decides the boot verdict for the
    # instance from every member's handles: a miss on every member, where that member alone refused its read at the
    # lockstep point and the members' pages diverged
    d = TepCtxDeployment(instances=2, members=4, owner_boot=True)
    p = conversation(39, 2)
    d.turn(0, p[0])
    _stale_label(d, member)
    ref, m, held = d.turn(1, p[1])
    group, lead = d.groups[1], d.groups[1][0]
    assert m == 0
    assert all(r.counters["ready_miss"] == 1 and not r.counters["landing_start_failed"] for r in group)
    assert lead.counters["tp_plan_boot_refused"] == 1 and lead.counters["read_refused_boot"] == 1
    assert not any(r.counters["read_refused_boot"] for r in group[1:])  # (no member refuses on its own)
    assert d.svc.counters["landed_failed"] == 1 and not d.svc.core.leases
    _in_step(d, 1)
    d.check()


def test_with_owner_boots_a_landing_one_member_would_refuse_since_its_plan_fails_on_every_member():
    # the plan was granted while every member's handles mapped the boots it names; member 2's handle changed with a
    # READY before the landing started: the landing fails at one point on every member
    d = TepCtxDeployment(instances=2, members=4, owner_boot=True)
    p = conversation(41, 2)
    d.turn(0, p[0])
    group = d.groups[1]
    for r in group:
        r.land_hw = -1.0  # (the landing queue held back: the plan waits)
        r.land_queue_s = 1e9
    rid, ref, tokens = d.admit(1, p[1])
    d.pump()
    lead = group[0]
    assert lead.counters["landings_queued"] == 1 and not lead.counters["tp_verdict_land"]
    _stale_label(d, 2)
    for r in group:
        r.land_hw = 0.90
    d.pump()
    with d.insts[1].step():
        gate = [bool(r.exec_pending([rid])) for r in group]
    assert gate == [False] * 4, gate
    assert all(r.counters["ready_failed"] == 1 and not r.counters["landing_start_failed"] for r in group)
    assert lead.counters["tp_land_boot_refused"] == 1
    assert not any(r.counters["read_refused_boot"] for r in group[1:])
    assert d.svc.counters["landed_failed"] == 1 and not d.svc.core.leases
    _in_step(d, 1)


def test_with_owner_boots_every_member_reports_the_boots_its_handles_map():
    d = TepCtxDeployment(instances=2, members=4, owner_boot=True)
    for i, group in enumerate(d.groups):
        peers, other = d.groups[1 - i], d.groups[1 - i][0].loc
        maps = getattr(group[0].tpctx, "maps", {})
        assert sorted(maps) == [0, 1, 2, 3]
        for m, rep in maps.items():
            assert rep["owners"]["locs"] == {other: [(peers[m].cfg.name, peers[m].boot)]}
            assert set(rep["owners"]["arenas"]) == rep["arenas"] and rep["arenas"]
    p = conversation(43, 2)
    d.turn(0, p[0])
    ref, m, held = d.turn(1, p[1])
    assert m > 0 and not any(r.counters["read_refused_boot"] for r in d.ranks.values())
    d.check()


def _peer_replaced(d, member):
    """A READY reaches member ``member`` of instance 1 alone: instance 0 is another process now (its location under a
    new boot: a restart), and the member maps its peer member's new pools, under the new boot. The fake world keeps
    the two processes' memory apart: the old one's (a FABRIC import of it keeps the allocation) and the new one's,
    other bytes at the same slots. Returns the new pools' store."""
    r, src = d.groups[1][member], d.groups[0][0].loc
    peer = d.groups[0][member].cfg.name
    new = ("gpu", f"{peer}, restarted")
    d.world.mem[new] = {lg: [np.full_like(x, 7) for x in pools] for lg, pools in d.world.mem[("gpu", peer)].items()}
    ready = d.svc._ready_msg(d.svc.parts[r.cfg.name])
    for x in ready["locs"]:
        if int(x["id"]) == src:
            x["boot"] = "a new boot"
    ask = r._ask_peer
    r._ask_peer = lambda loc, *a, **kw: (
        {"t": P.PEER_EXPORT, "loc": src, "export": {"gpu": new[1]}, "name": peer, "export_boot": "a new boot"}
        if int(loc) == src else ask(loc, *a, **kw))
    d.hub.deliver([(r.cfg.name, ready)])
    r.pump(0)  # (its pool thread: the READY, its stores mapped again, its report on its way to the leader)
    assert r._store_boot[("gpu", src)] == "a new boot"
    return new


def _reads(r):
    """The stores of other processes member ``r``'s copies read from now on."""
    read, copy = [], r.be.copy

    def recording(dst_store, dst, src_store, src, stream=None):
        if src_store != r.be.gpu_store():
            read.append(src_store)
        return copy(dst_store, dst, src_store, src, stream=stream)

    r.be.copy = recording
    return read


def _land_verdict_then_peer_replaced(d, p, member):
    """The leader decides request p[1]'s landing on instance 1 from instance 0 on every member's report and queues
    its verdict; before the lockstep point that carries it, a READY replaces member ``member``'s peer
    (``_peer_replaced``), and that point starts the landing. Returns (rid, ref, tokens, the new pools' store, the
    stores of other processes member ``member``'s copies read)."""
    d.turn(0, p[0])
    group, lead = d.groups[1], d.groups[1][0]
    for r in group:
        r.land_hw = -1.0  # (the landing queue held back: the plan waits)
        r.land_queue_s = 1e9
    rid, ref, tokens = d.admit(1, p[1])
    d.pump()
    assert lead.counters["landings_queued"] == 1 and not lead.counters["tp_verdict_land"]
    for r in group:
        r.land_hw = 0.90
    for r in d.ranks.values():  # (pool threads only: the verdict waits in the leader's outbox for the next point)
        r.pump(0)
    assert lead.counters["tp_verdict_land"] == 1 and not lead.counters["tp_land_boot_refused"]
    new = _peer_replaced(d, member)
    read = _reads(group[member])
    d.lockstep_point(1)  # (the leader does not have the member's new report yet)
    return rid, ref, tokens, new, read


def test_with_owner_boots_a_member_whose_peer_a_ready_replaced_since_its_report_reads_the_granted_process():
    # the leader decided the landing on member 2's report of its handle of instance 0's pools; a READY replaced
    # instance 0 (a restart) before the point. Member 2 reads through its retired import of the granted process (the
    # bytes the grant covers), never through its new handle at slots granted for the old process; every member lands
    # the same blocks, and the retired import is closed only once the landing's copies ended. Before, member 2 read
    # the new process's memory there
    d = TepCtxDeployment(instances=2, members=4, owner_boot=True)
    group, lead, r2 = d.groups[1], d.groups[1][0], d.groups[1][2]
    rid, ref, tokens, new, read = _land_verdict_then_peer_replaced(d, conversation(45, 2), 2)
    old, imp = ("gpu", d.groups[0][2].cfg.name), ("gpu", d.groups[0][0].cfg.name)
    assert read and set(read) == {old}, set(read)
    assert r2.counters["tp_point_bound_retired"] == 1 and not r2.counters["tp_point_boot_unbound"]
    assert all(r.counters["tp_landed_at_issue"] == 1 and not r.counters["landing_start_failed"] for r in group)
    assert r2.counters["imports_retired"] == 1 and r2.counters["imports_retired_open"] == 1
    assert imp not in r2.be.closed_imports
    ev, done, copying = r2.tpctx.parts[0][1], r2.be.done, [True]
    r2.be.done = lambda e: False if copying[0] and e == ev else done(e)
    for _ in range(3):  # (the leader has member 2's new report and says so at a point)
        for r in d.ranks.values():
            r.pump(0)
        d.lockstep_point(1)
    src = d.groups[0][0].loc
    assert lead.tpctx.maps[2]["owners"]["locs"][src] == [(d.groups[0][2].cfg.name, "a new boot")]
    assert not r2._retired[0][7]["wait"], "no verdict decided on the earlier report is left"
    assert imp not in r2.be.closed_imports, "the landing's copies still run"
    copying[0] = False
    cid, m, held = d.finish(1, rid, ref, tokens)  # (every member's blocks hold its own head slices: verify_cache)
    assert m > 0 and held == 0
    assert r2.be.closed_imports.count(imp) == 1 and not r2._retired and r2.counters["imports_retired_open"] == 0
    d.ctx_free(1, rid, cid)
    _in_step(d, 1)
    d.check()


def test_with_owner_boots_a_verdict_kept_for_a_request_not_active_yet_holds_the_granted_import():
    # looked up at enqueue: the landing's verdict is broadcast and kept by every member until the request activates.
    # A READY replaces member 2's peer meanwhile, and the leader has member 2's new report before the activation: the
    # kept verdict holds the retired import, and member 2 reads the granted process at the activation
    d = TepCtxDeployment(instances=2, members=4, owner_boot=True)
    p = conversation(49, 2)
    d.turn(0, p[0])
    group, r2 = d.groups[1], d.groups[1][2]
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    group[0].tpctx.on_enqueue("early", tokens, len(tokens), None, None, False)
    d.pump()
    assert all("early" in r.tpctx.early_verdicts for r in group)
    _peer_replaced(d, 2)
    d.pump()  # (the leader's word that it has member 2's new report, at a point)
    imp = ("gpu", d.groups[0][0].cfg.name)
    assert imp not in r2.be.closed_imports, "the kept verdict holds it"
    assert not r2._retired[0][7]["wait"], "the leader's word on member 2's new report is in"
    read = _reads(r2)
    d.rid += 1
    with d.insts[1].step():
        for r in group:
            r.exec_admit(d.rid, "early", tokens, len(tokens), None, None, False)
    assert set(read) == {("gpu", d.groups[0][2].cfg.name)}, set(read)
    cid, m, held = d.finish(1, d.rid, "early", tokens)
    assert m > 0 and r2.counters["tp_point_bound_retired"] == 1
    assert r2.be.closed_imports.count(imp) == 1 and not r2._retired
    d.ctx_free(1, d.rid, cid)
    _in_step(d, 1)
    d.check()


def test_with_owner_boots_a_member_with_no_handle_of_the_granted_boot_left_fails_its_landing_alone():
    # the residual case: the import of the granted process is closed by the point (here a
    # backend that closes a replaced import at once). Member 2 reads nothing through its new handle: it fails its
    # landing (counted), the other members land
    class Closing(FakeBackend):
        def forget_import(self, key):
            close = super().forget_import(key)
            if close is not None:
                close()
            return None

    d = TepCtxDeployment(instances=2, members=4, owner_boot=True,
                         backend=lambda k: Closing if k.name == "ctx1-m2" else FakeBackend)
    group, r2 = d.groups[1], d.groups[1][2]
    rid, ref, tokens, new, read = _land_verdict_then_peer_replaced(d, conversation(47, 2), 2)
    assert r2.be.closed_imports == [("gpu", d.groups[0][0].cfg.name)] and not r2._retired
    assert new not in read
    assert r2.counters["tp_point_boot_unbound"] == 1 and r2.counters["landing_start_failed"] == 1
    assert all(r.counters["tp_landed_at_issue"] == 1 for r in group if r is not r2)


def test_an_import_a_ready_retires_while_a_members_part_reads_it_stays_open_until_the_part_ends():
    # without owner boots: instance 1 lands from instance 0's host domain; while member 2's part still copies, a READY
    # names another export for member 2's arena of that domain (here the same memory exported again). The import is
    # retired, and closed only once the part ended: a copy through an unmapped import faults the CUDA context. Before,
    # a context member's parts were not in flight for _close_retired, and the import was closed at once at the READY
    d = TepCtxDeployment(instances=2, members=4, gpu_slots={FA: 60, WIN: 40}, arena_slots={FA: 400, WIN: 120},
                         watermarks={"ctx": (0.3, 0.4)}, owner_boot=False)
    convs = _host_domain_turns(d)
    group, r2 = d.groups[1], d.groups[1][2]
    rid, ref, tokens = d.admit(1, convs[0][3])
    for _ in range(20):  # (its lookup, its plan, its verdict at a point: every member's part starts)
        for r in d.ranks.values():
            r.pump(0)
        d.lockstep_point(1)
        if all(r.tpctx.parts for r in group):
            break
    assert r2.tpctx.parts and r2.counters["load_bytes_host_remote"] > 0, r2.counters
    ev, done, copying = r2.tpctx.parts[0][1], r2.be.done, [True]
    r2.be.done = lambda e: False if copying[0] and e == ev else done(e)
    gang = next(a for a in r2.arenas.values() if a.get("gang") and d.groups[0][2].cfg.name
                in {r2.arenas[i].get("owner") for i in a["gang"]})
    idx = int(gang["gang"][2])
    assert ("arena", idx) in r2._stores and not r2._moves and not r2._landing
    old = r2.arenas[idx]["blob"]
    d.world.mem[("host", "another export")] = d.world.mem[("host", old.decode() if isinstance(old, bytes) else old)]
    ready = d.svc._ready_msg(d.svc.parts[r2.cfg.name])
    for a in ready["arenas"]:
        if int(a["idx"]) == idx:
            a["blob"] = b"another export"
    d.hub.deliver([(r2.cfg.name, ready)])
    r2.pump(0)  # (its pool thread: the READY, its arena of the domain mapped again)
    assert r2.counters["arena_replaced"] == 1 and r2.counters["imports_retired"] == 1
    assert ("arena", idx) not in r2.be.closed_imports, "member 2's part still copies through it"
    for _ in range(3):
        r2.pump(0)
    assert ("arena", idx) not in r2.be.closed_imports and r2.counters["imports_retired_open"] == 1
    copying[0] = False
    d.pump()
    r2.pump(0)  # (the pass after the one that saw the part end)
    assert r2.be.closed_imports == [("arena", idx)] and not r2._retired
    cid, m, held = d.finish(1, rid, ref, tokens)
    assert m > 0
    d.ctx_free(1, rid, cid)
    _in_step(d, 1)
    d.check()


def test_an_activation_starts_its_landing_under_the_hold_lock():
    # without owner boots: a request looked up at enqueue starts its landing at its activation (the engine's call, not
    # a lockstep point). It does so under the hold lock, as a lockstep point does, so a READY's retirement (the pool
    # thread, under that lock) never falls between its copies' issue and its part being in flight
    d = TepCtxDeployment(instances=2, members=4, owner_boot=False)
    p = conversation(51, 2)
    d.turn(0, p[0])
    group = d.groups[1]
    tokens = np.asarray(p[1], np.int64)
    d.remember(tokens)
    group[0].tpctx.on_enqueue("early", tokens, len(tokens), None, None, False)
    d.pump()
    assert all("early" in r.tpctx.early_verdicts for r in group)
    locked = []
    for r in group:
        def copy(dst_store, dst, src_store, src, stream=None, _r=r, _copy=r.be.copy):
            locked.append(_r._hold_lock._is_owned())
            return _copy(dst_store, dst, src_store, src, stream=stream)

        r.be.copy = copy
    d.rid += 1
    with d.insts[1].step():
        for r in group:
            r.exec_admit(d.rid, "early", tokens, len(tokens), None, None, False)
    assert locked and all(locked), locked
    cid, m, held = d.finish(1, d.rid, "early", tokens)
    assert m > 0
    d.ctx_free(1, d.rid, cid)
    _in_step(d, 1)
    d.check()
