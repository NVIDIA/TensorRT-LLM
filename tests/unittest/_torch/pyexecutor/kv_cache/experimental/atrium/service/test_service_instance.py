"""The directory service with an attention-TP instance (a TEP gen): its members become one sealed location, their
nodes one host domain exclusive to it, their host arenas one gang.

Driven with hello messages and the core directly (no ranks): build, READY, spills split into one part per member
(the same pages and gang slots on every member), a failed part failing the move, drops and FREE through the leader,
lookups that do not read the instance's GPU pages but read its host domain once the members described their layout,
and the instance lost with any of its members."""

import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance import Gang  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402

TPB = 4
FA, WIN = 1, 0
PB = {FA: 64, WIN: 192}  # whole-block page bytes
MEMBERS = 4


def groups(pb, slots):
    return [{"lg": WIN, "window": 8, "page_bytes": pb[WIN], "num_slots": slots[WIN], "tpb": TPB, "pools": [pb[WIN]]},
            {"lg": FA, "window": None, "page_bytes": pb[FA], "num_slots": slots[FA], "tpb": TPB, "pools": [pb[FA]]}]


def hello(name, role, host, device, pb, slots, arena_slots, instance=None, fp=None, layout=None):
    m = {"t": P.HELLO, "name": name, "role": role, "host": host, "device": device, "groups": groups(pb, slots),
         "pool_capacity": {str(lg): pb[lg] * slots[lg] for lg in pb}, "fingerprint": fp or f"fp-{pb[FA]}",
         "arena": {"size": 1 << 20, "blob": b"x", "num_slots": {str(lg): n for lg, n in arena_slots.items()}},
         "nic": None, "boot": name}
    if instance:
        m["instance"] = instance
        m["kv_logical"] = {str(lg): b for lg, b in PB.items()}
        if layout is not None:
            m["layout"] = layout
    return m


def deployment(member_slots=None, gen_pool=False, layout=None, member_arena=None, instance_main="gen"):
    """1 ctx rank (whole heads) on node ctxA, a TEP4 gen instance on genA (members 0, 1) and genB (2, 3)."""
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, gen_pool=gen_pool, instance_main=instance_main)
    out = svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    for m in range(MEMBERS):
        slots = (member_slots or {}).get(m, {FA: 400, WIN: 100})
        out += svc.handle(f"g{m}", hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, slots,
                                         (member_arena or {}).get(m, {FA: 50, WIN: 10}),
                                         {"name": "tep0", "member": m, "members": MEMBERS}, fp="fp-member",
                                         layout=layout), 0.0)
    return svc, out


def test_build_makes_one_sealed_location_and_one_exclusive_domain():
    svc, out = deployment(member_slots={2: {FA: 380, WIN: 100}})
    core = svc.core
    names = {loc.name: loc for loc in (st.loc for st in core.states)}
    assert set(names) == {"ctx0.0", "tep0", "host0", "host1"}
    inst, dom = names["tep0"], names["host1"]
    assert inst.sealed and inst.device is None and inst.role == "gen"
    # capacity: the members' smallest slot count (380) x the whole block
    assert core.ls[inst].cap["lg1"] == 380 * PB[FA]
    assert dom.sealed and dom.exclusive is inst and not names["host0"].sealed
    gang = [a for a in svc.arenas if isinstance(a, Gang)]
    assert len(gang) == 1 and len(gang[0].members) == MEMBERS and svc.arenas_of_node[dom.node] == gang
    assert core.ls[dom].cap == {"lg0": 10 * PB[WIN], "lg1": 50 * PB[FA]}
    ready = {n: m for n, m in out if m.get("t") == P.READY}
    assert set(ready) == {"ctx", "g0", "g1", "g2", "g3"}
    assert "instance" not in ready["ctx"]
    for m in range(MEMBERS):
        inf = ready[f"g{m}"]["instance"]
        assert inf == {"name": "tep0", "member": m, "members": MEMBERS, "leader": "g0", "gang": gang[0].idx,
                       "claims": True}
        assert ready[f"g{m}"]["loc"] == inst.id
    assert [a["gang"] for a in ready["ctx"]["arenas"] if "gang" in a] == [[a.idx for a in gang[0].members]]


def test_members_must_hold_the_same_logical_blocks():
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8)
    svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    for m in range(MEMBERS - 1):
        svc.handle(f"g{m}", hello(f"g{m}", "gen", "genA", m, mpb, {FA: 400, WIN: 100}, {FA: 50, WIN: 10},
                                  {"name": "tep0", "member": m, "members": MEMBERS}, fp="fp-member"), 0.0)
    bad = hello("g3", "gen", "genB", 0, mpb, {FA: 400, WIN: 100}, {FA: 50, WIN: 10},
                {"name": "tep0", "member": 3, "members": MEMBERS}, fp="fp-member")
    bad["kv_logical"] = {str(FA): 128, str(WIN): PB[WIN]}
    with pytest.raises(ValueError, match="instance tep0"):
        svc.handle("g3", bad, 0.0)


def keys(n, seed=0):
    return [bytes([seed, i]) * 8 for i in range(n)]


def main_locs(svc, ks):
    run = svc.core.index[ks[-1]]
    return {c.loc.loc.name for c in run.ext if c.main}


def put_on_instance(svc, ks, t=0.0, ref="r"):
    """A request computed on the ctx, handed to the instance (its main copy moves there); returns the instance loc."""
    core = svc.core
    ctx = svc.parts["ctx"].loc
    inst = svc.parts["g0"].loc
    p = core.lookup(ks, t)
    lease = core.acquire(p, ctx, ref, t)
    core.release(lease)
    core.publish_fa(ks, 0, len(ks), ctx, slots=P.SlotList(np.arange(len(ks))), req=ref, now=t)
    core.transfer_main(ref, inst, t, slots=P.SlotList(np.arange(100, 100 + len(ks))))
    return inst


def test_a_spill_runs_as_one_part_per_member_on_the_same_slots():
    svc, _ = deployment()
    ks = keys(12)
    inst = put_on_instance(svc, ks)
    out = []
    svc._route(svc.core.finish("r", 1.0), out)  # decode ended: spill to the instance's own host domain
    moves = {n: m["moves"] for n, m in out if m.get("t") == P.ORDERS and m.get("moves")}
    assert set(moves) == {f"g{m}" for m in range(MEMBERS)}
    parts = [mv for n in sorted(moves) for mv in moves[n]]
    assert len({mv["id"] for mv in parts}) == MEMBERS
    assert len({mv["src_slots"] for mv in parts}) == 1 and len({mv["dst_slots"] for mv in parts}) == 1
    src = P.unpack(parts[0]["src_slots"])
    assert list(src) == list(range(100, 112))
    gang = next(a for a in svc.arenas if isinstance(a, Gang))
    arena, _ = P.split_global_slot(P.unpack(parts[0]["dst_slots"]))
    assert set(arena.tolist()) == {gang.idx}
    dom = svc.host_locs[inst.node]
    for i, mv in enumerate(parts):
        assert main_locs(svc, ks) == {"tep0"}  # not complete before its last part
        svc.handle(f"g{i}", {"t": P.DONE, "id": mv["id"], "ok": True}, 2.0)
    assert main_locs(svc, ks) == {dom.name}
    assert svc.core.ls[dom].used["lg1"] == 12 * PB[FA] and svc.core.ls[inst].used["lg1"] == 0
    svc.core.check()


def test_a_failed_part_fails_the_move_and_frees_the_gang_slots():
    svc, _ = deployment()
    put_on_instance(svc, keys(10, 1))
    gang = next(a for a in svc.arenas if isinstance(a, Gang))
    free0 = gang.alloc[FA].free
    out = []
    svc._route(svc.core.finish("r", 1.0), out)
    parts = [mv for n, m in out if m.get("t") == P.ORDERS for mv in m.get("moves", [])]
    assert gang.alloc[FA].free == free0 - 10
    for i, mv in enumerate(parts):
        svc.handle(f"g{i}", {"t": P.DONE, "id": mv["id"], "ok": i != 2}, 2.0)
    assert gang.alloc[FA].free == free0
    assert svc.counters["move_spill_failed"] == 1
    svc.core.check()


def test_drops_and_free_reports_go_through_the_leader():
    svc, _ = deployment()
    inst = svc.parts["g0"].loc
    out = svc.handle("g2", {"t": P.FREE, "free": {str(FA): 1.0, str(WIN): 1.0}}, 1.0)
    assert svc.counters["free_from_member"] == 1 and not out
    svc.handle("g0", {"t": P.FREE, "free": {str(FA): 100.0 * PB[FA], str(WIN): 50.0 * PB[WIN]}}, 1.0)
    assert svc.counters.get("free_from_member", 0) == 1
    assert svc.by_loc[inst.id].name == "g0"


def test_lookups_do_not_read_the_instance():
    svc, _ = deployment(gen_pool=True)  # even with the gen pool on (gens read over their NICs)
    ks = keys(12, 2)
    put_on_instance(svc, ks)
    svc.core.finish("r", 1.0)  # (gen pool: the FA stays on the instance)
    assert svc.core.lookup(ks + keys(1, 9), 2.0).matched_blocks == 12
    excl = (() if svc.gen_pool else ("gen",)) + svc._sealed
    assert svc.core.lookup(ks + keys(1, 9), 2.0, exclude_roles=excl).resume_blocks == 0


def test_losing_one_member_loses_the_instance_and_its_domain():
    svc, _ = deployment()
    ks = keys(8, 3)
    inst = put_on_instance(svc, ks)
    out = []
    svc._route(svc.core.finish("r", 1.0), out)
    parts = [mv for n, m in out if m.get("t") == P.ORDERS for mv in m.get("moves", [])]
    for i, mv in enumerate(parts):
        svc.handle(f"g{i}", {"t": P.DONE, "id": mv["id"], "ok": True}, 2.0)
    dom = svc.host_locs[inst.node]
    assert main_locs(svc, ks) == {dom.name}
    svc.handle("g3", {"t": P.BYE}, 3.0)
    assert all(svc.parts[f"g{m}"].lost for m in range(MEMBERS))
    assert svc.counters["instance_lost"] == 1
    assert svc.core.ls[dom].used["lg1"] == 0 and svc.core.ls[inst].used["lg1"] == 0
    assert svc.core.lookup(ks, 4.0).matched_blocks == 0
    svc.core.check()


def member_layout():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.gather import tp_layouts

    bufs = {lg: [[((lg, 0), PB[lg] // MEMBERS)]] for lg in PB}
    return {str(lg): x.to_doc() for lg, x in tp_layouts(bufs, MEMBERS).items()}


def test_the_host_domain_is_read_once_the_members_describe_their_layout():
    lay = member_layout()
    svc, out = deployment(layout=lay)
    names = {st.loc.name: st.loc for st in svc.core.states}
    inst, dom = names["tep0"], names["host1"]
    assert inst in svc._sealed and dom not in svc._sealed  # GPU pages: not read; the domain: gathered by readers
    ready = next(m for n, m in out if n == "ctx" and m["t"] == P.READY)
    gang = next(a for a in ready["arenas"] if a.get("gang"))
    assert gang["layout"] == lay and len(gang["gang"]) == MEMBERS
    # (a whole-head ctx rank resuming from the domain end to end: tests/contract/test_engine_contract.py, tep2 / tep4)


def test_without_a_layout_the_host_domain_stays_unread():
    svc, out = deployment()
    names = {st.loc.name: st.loc for st in svc.core.states}
    assert names["tep0"] in svc._sealed and names["host1"] in svc._sealed
    ready = next(m for n, m in out if n == "ctx" and m["t"] == P.READY)
    assert next(a for a in ready["arenas"] if a.get("gang"))["layout"] is None


def test_members_with_different_layouts_are_refused():
    lay = member_layout()
    other = {k: dict(v, name="other") for k, v in lay.items()}
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, instance_main="gen")
    svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    with pytest.raises(ValueError, match="layout"):
        for m in range(MEMBERS):
            svc.handle(f"g{m}", hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, {FA: 400, WIN: 100},
                                      {FA: 50, WIN: 10}, {"name": "tep0", "member": m, "members": MEMBERS},
                                      fp="fp-member", layout=other if m == 3 else lay), 0.0)


def _overlap(d):
    d["members"][3]["heads"] = [[l, 2, 4] for l, _, _ in d["members"][3]["heads"]]


def _missing_head(d):
    d["members"][3]["heads"] = [[l, 2, 3] for l, _, _ in d["members"][3]["heads"]]


def _pool_twice(d):
    d["members"][0]["pools"] = d["members"][0]["pools"] * 2


#: how a layout stops holding whole blocks, and the reason the build gives (plain names as parameters: the replay
#: names a scenario by its arguments)
BREAKS = {"partial-overlap": (_overlap, "partly overlap"), "missing-head": (_missing_head, "held by no member"),
          "pool-twice": (_pool_twice, "in no pool or in two")}


@pytest.mark.parametrize("case", sorted(BREAKS))
def test_a_layout_that_does_not_hold_whole_blocks_is_refused(case):
    """Every member describes the same layout, but it does not hold whole blocks: the build names the reason."""
    break_it, why = BREAKS[case]
    lay = member_layout()
    for doc in lay.values():
        break_it(doc)
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, instance_main="gen")
    svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    with pytest.raises(ValueError, match=why):
        for m in range(MEMBERS):
            svc.handle(f"g{m}", hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, {FA: 400, WIN: 100},
                                      {FA: 50, WIN: 10}, {"name": "tep0", "member": m, "members": MEMBERS},
                                      fp="fp-member", layout=lay), 0.0)


def test_members_with_arenas_of_different_sizes_share_one_gang_slot_space():
    """Member arenas are sized per NUMA node and may differ. The gang hands out
    slots below the smallest, the same ids for every member, however many spills (with an allocator per member
    arena, the ids differed as soon as the sizes did)."""
    svc, _ = deployment(member_arena={0: {FA: 50, WIN: 10}, 1: {FA: 61, WIN: 12}, 2: {FA: 57, WIN: 10},
                                      3: {FA: 70, WIN: 11}})
    gang = next(a for a in svc.arenas if isinstance(a, Gang))
    assert gang.num_slots[FA] == 50 and gang.alloc[FA].num_slots == 50
    for i in range(3):
        ks = keys(10, 10 + i)
        put_on_instance(svc, ks, ref=f"r{i}")
        out = []
        svc._route(svc.core.finish(f"r{i}", 1.0 + i), out)
        parts = [mv for n, m in out if m.get("t") == P.ORDERS for mv in m.get("moves", [])]
        assert len(parts) == MEMBERS and len({mv["dst_slots"] for mv in parts}) == 1
        _, sl = P.split_global_slot(P.unpack(parts[0]["dst_slots"]))
        assert int(sl.max()) < 50
        for j, mv in enumerate(parts):
            svc.handle(f"g{j}", {"t": P.DONE, "id": mv["id"], "ok": True}, 2.0 + i)
    assert gang.alloc[FA].free == 50 - 30
    svc.core.check()


def test_with_the_main_copy_on_the_ctx_side_the_members_arenas_are_plain_gen_host_arenas():
    """instance_main "ctx" (the default): no gang, no host domain; every gen host is its own node
    with a plain host location; a member's arena is carved whole-head (its own carving was head slices, members times
    more slots); the members are told not to claim; no gen claims hand-offs, so requests end at their ctx."""
    svc, out = deployment(instance_main="ctx", member_arena={m: {FA: 48, WIN: 12} for m in range(MEMBERS)})
    assert not any(isinstance(a, Gang) for a in svc.arenas)
    names = {st.loc.name for st in svc.core.states}
    assert {"host1", "host2"} <= names and not any(st.loc.sealed and st.loc.kind == "host" for st in svc.core.states)
    gen_arenas = [a for a in svc.arenas if a.owner.instance]
    assert len(gen_arenas) == MEMBERS and all(a.num_slots == {FA: 12, WIN: 3} for a in gen_arenas)
    assert svc.gen_none and svc.counters["gen_none"] == 1
    ready = {n: m for n, m in out if m["t"] == P.READY}
    assert ready["g2"]["instance"]["claims"] is False
    assert ("main_on_instance@tep0", "off") in [(f, st) for f, st, _ in svc.features]
    svc.core.check()


def test_a_ready_carries_each_arena_owners_dram_registration_pieces():
    """The ctx ranks write a member's host arena whole-head, the member registered it in head-slice pieces: READY
    gives every arena its owner's DRAM pieces (nic_bounds) so a writer or reader cuts its rows there; an owner
    without them (no NIC, or the harness) adds no key."""
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, instance_main="ctx")
    out = svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    for m in range(MEMBERS):
        h = hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, {FA: 400, WIN: 100}, {FA: 48, WIN: 12},
                  {"name": "tep0", "member": m, "members": MEMBERS}, fp="fp-member")
        h["nic"] = {"meta": b"nic-g%d" % m, "dram_bounds": [1000 * m, 1000 * m + 640, 1000 * m + 1280]}
        out += svc.handle(f"g{m}", h, 0.0)
    ready = {n: m for n, m in out if m["t"] == P.READY}
    ents = {a["owner"]: a for a in ready["ctx"]["arenas"]}
    assert ents["g3"]["nic_bounds"] == [3000, 3640, 4280] and ents["g3"]["nic"] == b"nic-g3"
    assert "nic_bounds" not in ents["ctx"]


def test_a_ready_lists_every_gen_node_when_the_locations_name_only_the_leaders():
    """With the main copy on the ctx side, an instance's one GPU location names its leader's node (genA); its members
    on genB are on a generation node too, and a ctx rank must reach that node's host over the NIC like genA's (not
    over the fabric, through the members' GPUs). READY lists the generation nodes then. No key when the locations
    name them all: one location per gen GPU (DEP), or the main copy on the instance (its nodes are one host domain)."""
    svc, out = deployment(instance_main="ctx")
    nodes = {h: svc.parts[n].node for n, h in (("g0", "genA"), ("g2", "genB"))}
    assert nodes["genA"] != nodes["genB"]
    ready = {n: m for n, m in out if m["t"] == P.READY}
    for name in ("ctx", "g0", "g3"):
        assert ready[name]["gen_nodes"] == sorted(nodes.values())
    assert {x["node"] for x in ready["ctx"]["locs"] if x["role"] == "gen"} == {nodes["genA"]}
    svc, out = deployment(instance_main="gen")
    assert len({p.node for p in svc.parts.values() if p.role == "gen"}) == 1
    assert not any("gen_nodes" in m for n, m in out if m["t"] == P.READY)
    dep = AtriumService(3, rewind_tokens=8)
    out = dep.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    for i, h in enumerate(("genA", "genB")):
        out += dep.handle(f"gen{i}", hello(f"gen{i}", "gen", h, 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    assert len(dep.gen_nodes) == 2
    assert not any("gen_nodes" in m for n, m in out if m["t"] == P.READY)


def test_a_member_without_a_host_arena_leaves_its_instance_without_a_host_domain():
    """A member registered no host arena (its NUMA node had no room: page cache it could not drop). Gang slot s must
    exist on every member, so the instance gets no host domain, but the directory builds: every process gets READY,
    the feature table says so, and the instance's units have nowhere to move (dropped under pressure)."""
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, gen_pool=True, instance_main="gen")
    out = svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    for m in range(MEMBERS):
        h = hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, {FA: 400, WIN: 100}, {FA: 50, WIN: 10},
                  {"name": "tep0", "member": m, "members": MEMBERS}, fp="fp-member")
        if m == 2:
            h.pop("arena")
        out += svc.handle(f"g{m}", h, 0.0)
    ready = {n: m for n, m in out if m["t"] == P.READY}
    assert set(ready) == {"ctx", "g0", "g1", "g2", "g3"}
    assert svc.no_domain == {"tep0": ["g2"]} and svc.counters["instance_no_host_domain"] == 1
    assert ("host_domain@tep0", "off") in [(f, st) for f, st, _ in svc.features]
    assert not any(isinstance(a, Gang) for a in svc.arenas)
    inst = svc.parts["g0"].loc
    assert inst.sealed and svc.core._target_list(svc.core.ls[inst]) == []
    assert ready["g0"]["instance"]["gang"] is None


def test_a_readable_instance_moves_its_units_only_into_its_own_host_domain():
    """A readable instance's GPU pages are still head slices. Lookups read them (gathered), but no other
    location can take one as it is: its units move only into its own host domain, even with the ctx pool on (ctx HBM
    takes at-rest units from gen HBM read over the NIC: a whole-head read of a member would be a slice)."""
    lay = member_layout()
    svc = AtriumService(1 + MEMBERS, rewind_tokens=8, gen_pool=True, instance_main="gen", sets={"ctx_pool": 1, "ctx_hold": 1})
    out = svc.handle("ctx", hello("ctx", "ctx", "ctxA", 0, PB, {FA: 100, WIN: 50}, {FA: 200, WIN: 60}), 0.0)
    mpb = {lg: b // MEMBERS for lg, b in PB.items()}
    for m in range(MEMBERS):
        h = hello(f"g{m}", "gen", "genA" if m < 2 else "genB", m % 2, mpb, {FA: 400, WIN: 100}, {FA: 50, WIN: 10},
                  {"name": "tep0", "member": m, "members": MEMBERS}, fp="fp-member", layout=lay)
        h["nic"] = {"meta": b"nic-%d" % m, "vram": True, "pools": [[0, 64]]}
        out += svc.handle(f"g{m}", h, 0.0)
    inst = svc.parts["g0"].loc
    assert inst.readable and inst.sealed and inst not in svc._sealed  # (read by lookups, sealed for moves)
    assert svc.core.pc.ctx_pool and svc.cfg.paths.gen_read_via_nic
    targets = svc.core._target_list(svc.core.ls[inst])
    assert [s.loc.name for s in targets] == [svc.host_locs[inst.node].name]
    assert targets[0].loc.exclusive is inst


def _spill_parts(out):
    """(member, move id) of every part of the instance's spill orders in `out`."""
    return [(n, mv["id"]) for n, m in out if m.get("t") == P.ORDERS for mv in m.get("moves", [])]


def _main_locs(core):
    return {c.loc.loc.name for r in core.lru_runs for c in r.ext if c.main}


def test_a_failed_spill_is_planned_again_at_the_next_tick_and_lands():
    """The instance cannot be read (its members did not describe their layout), so its prompt must leave it at the
    end of the request. One member's part of the spill fails: the move fails, its domain slots go back, and the
    prompt's main copy stays at rest on the instance, where nobody can read it. The next tick plans the spill again,
    and this time it lands in the instance's host domain."""
    svc, _ = deployment()
    put_on_instance(svc, keys(10, 1))
    out = []
    svc._route(svc.core.finish("r", 1.0), out)
    parts = _spill_parts(out)
    assert len(parts) == MEMBERS
    for i, (n, mid) in enumerate(parts):
        svc.handle(n, {"t": P.DONE, "id": mid, "ok": i != 2}, 2.0)
    assert svc.counters["move_spill_failed"] == 1 and _main_locs(svc.core) == {"tep0"}
    svc.core.check()
    parts = _spill_parts(svc.tick(3.0))
    assert len(parts) == MEMBERS and svc.core.counters["respill_unreadable"] == 1
    for n, mid in parts:
        svc.handle(n, {"t": P.DONE, "id": mid, "ok": True}, 4.0)
    assert svc.counters["move_spill_done"] == 1
    assert "tep0" not in _main_locs(svc.core)
    svc.tick(5.0)
    assert not svc.core._respill and svc.core.counters["dead_main_dropped"] == 0
    svc.core.check()


def test_a_spill_that_keeps_failing_is_dropped_and_counted():
    """Every spill of the prompt fails: after the first and RESPILL_TRIES more, nothing is planned again; the prompt
    (unreadable where it is) is dropped, the drop ordered to the instance's leader, and counted."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory

    svc, _ = deployment()
    put_on_instance(svc, keys(10, 1))
    out = []
    svc._route(svc.core.finish("r", 1.0), out)
    t = 2.0
    for _ in range(1 + Directory.RESPILL_TRIES):
        parts = _spill_parts(out)
        assert len(parts) == MEMBERS
        for n, mid in parts:
            svc.handle(n, {"t": P.DONE, "id": mid, "ok": False}, t)
        svc.core.check()
        out = svc.tick(t + 0.5)
        t += 1.0
    c = svc.core.counters
    assert svc.counters["move_spill_failed"] == 1 + Directory.RESPILL_TRIES
    assert c["respill_unreadable"] == Directory.RESPILL_TRIES
    assert c["dead_main_dropped"] == 1 and c["dead_main_dropped_blocks"] == 10
    assert not _spill_parts(out) and not list(svc.core.lru_runs) and not svc.core._respill
    assert any(n == "g0" and m.get("t") == P.ORDERS and m.get("drops") for n, m in out)  # (the leader frees them)
    assert svc.stats()["core"]["dead_main_dropped"] == 1
    svc.core.check()


def _context_barrier():
    svc = AtriumService(2, rewind_tokens=8)
    pb = {lg: b // 2 for lg, b in PB.items()}
    for i in range(2):
        h = hello(f"c{i}", "ctx", "ctxA", i, pb, {FA: 100, WIN: 50}, {FA: 200, WIN: 60},
                  instance={"name": "ctx-tp", "member": i, "members": 2})
        h["capabilities"] = {P.CAP_SLICES: P.SLICES_HEADS}
        svc.handle(h["name"], h, 0.0)
    assert svc.core is not None
    return svc


@pytest.mark.parametrize("changed", [(0,), (0, 1)])
def test_a_new_cohort_of_member_processes_gets_go_again(changed):
    from copy import copy

    svc = _context_barrier()
    members = svc.instances["ctx-tp"]
    for p in members[:-1]:
        assert not svc.handle(p.name, {"t": "tp_ready"}, 1.0)
    assert svc.handle(members[-1].name, {"t": "tp_ready"}, 1.0) == [("c0", {"t": "tpgo"})]
    for p in members:
        assert not svc.handle(p.name, {"t": "tp_ready"}, 2.0)
    # Install new process records at the barrier boundary; this does not change membership's readmission policy.
    for i in changed:
        old = members[i]
        p = copy(old)
        p.boot = f"next-{old.boot}"
        members[i] = svc.parts[p.name] = p
    for i, p in enumerate(members):
        if i not in changed:
            assert not svc.handle(p.name, {"t": "tp_ready"}, 3.0)
    for i in changed[:-1]:
        assert not svc.handle(members[i].name, {"t": "tp_ready"}, 3.0)
    assert svc.handle(members[changed[-1]].name, {"t": "tp_ready"}, 3.0) == [("c0", {"t": "tpgo"})]
    for p in members:
        assert not svc.handle(p.name, {"t": "tp_ready"}, 4.0)
    assert svc.counters["tp_go"] == 2


@pytest.mark.parametrize("why", ["bye", "silent", "rehello"])
@pytest.mark.parametrize("ready_members", [1, 2])
def test_losing_an_instance_clears_its_partial_or_completed_go_barrier(why, ready_members):
    svc = _context_barrier()
    members = svc.instances["ctx-tp"]
    for p in members[:ready_members]:
        svc.handle(p.name, {"t": "tp_ready"}, 1.0)
    assert "ctx-tp" in svc.tp_ready_seen
    svc._lose(members[1], why, 2.0, [])
    assert all(p.lost for p in members)
    assert "ctx-tp" not in svc.tp_ready_seen and "ctx-tp" not in svc.tp_go_sent
    assert svc.handle(members[0].name, {"t": "tp_ready"}, 3.0) == [("c0", {"t": P.RESET})]
    assert "ctx-tp" not in svc.tp_ready_seen


def test_members_without_boots_still_wait_for_every_ready():
    svc = _context_barrier()
    for p in svc.instances["ctx-tp"]:
        p.boot = None
    assert not svc.handle("c0", {"t": "tp_ready"}, 1.0)
    assert svc.handle("c1", {"t": "tp_ready"}, 1.0) == [("c0", {"t": "tpgo"})]
    assert not svc.handle("c0", {"t": "tp_ready"}, 2.0)
