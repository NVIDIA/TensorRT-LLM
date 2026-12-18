# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner boots in the service (atrium/service/ownerboots.py), with fake participants and the gen pool on (a plan reads
a gen's HBM):

- a reader that does not declare owner_boot is told nothing of them: its messages are as before;
- a reader that declares it gets the owner's boot on every location, arena and readable instance member of its READY,
  the exporter's on PEER_EXPORT ("export_boot"), and "boots" on every read granted to it ({owner name: boot}, by
  physical owner: every arena owner of a host read, every member of a group);
- after a new process says hello under an owner's name, its READY and the grants made from then on name the new boot;
  a load of the reader's own location names none;
- a write carries no boots: one into a process replaced while it runs is given up at the loss, and its late DONE
  records nothing in the new process's arena."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, hostd_hello, keys_of  # noqa: E402

BOOTS = {P.CAP_OWNER_BOOT: True}


def world(checks=True, **svc):
    return World([hello("ctx0", "ctx", "a", 0, caps=BOOTS if checks else None), hello("ctx1", "ctx", "a", 1),
                  hello("gen0", "gen", "b", 0, arena_slots=50), hello("gen1", "gen", "b", 1, arena_slots=50)],
                 gen_pool=True, **svc)


def test_a_reader_that_does_not_declare_it_is_told_nothing():
    w = world(checks=False)
    k = keys_of(1, 8)
    w.turn("ctx1", "gen0", "r0", k)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 8 and plan["loads"] and all("boots" not in x for x in plan["loads"])
    ready = w.to("ctx0", P.READY)[-1]
    assert all("boot" not in x for x in ready["locs"] + ready["arenas"])
    peer = w.to("ctx0", P.PEER_EXPORT, w.send("ctx0", {"t": P.PEER, "loc": w.svc.parts["gen0"].loc_id}))[-1]
    assert "export_boot" not in peer


def test_a_reader_that_declares_it_learns_every_owners_boot():
    w = world()
    ready = w.to("ctx0", P.READY)[-1]
    assert {x["name"]: x["boot"] for x in ready["locs"]} == {n: f"{n}-1" for n in ("ctx0", "ctx1", "gen0", "gen1")}
    assert {x["owner"]: x["boot"] for x in ready["arenas"]} == {"gen0": "gen0-1", "gen1": "gen1-1"}
    assert all("boot" not in x for x in w.to("ctx1", P.READY)[-1]["locs"])  # (per reader)
    peer = w.to("ctx0", P.PEER_EXPORT, w.send("ctx0", {"t": P.PEER, "loc": w.svc.parts["gen0"].loc_id}))[-1]
    assert peer["export_boot"] == "gen0-1" and peer["name"] == "gen0"


def test_a_granted_load_names_its_owners_boot_and_an_own_load_names_none():
    w = world()
    k = keys_of(1, 8)
    w.turn("ctx1", "gen0", "r0", k)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 8 and [x["boots"] for x in plan["loads"]] == [{"gen0": "gen0-1"}]
    w.landed("ctx0", "r1")
    w.prefill("ctx0", "r1", 8, np.arange(500, 508))
    w.ctx_free("ctx0", "r1", expect_gen=False)
    own = w.admit("ctx0", "r2", k)
    assert own["q"] == 8 and own["loads"]
    mine = w.svc.parts["ctx0"].loc_id
    assert all("boots" not in x for x in own["loads"] if x["src"] == mine)
    assert all(x.get("boots") == {"gen0": "gen0-1"} for x in own["loads"] if x["src"] != mine)


def test_a_new_process_under_an_owners_name_is_named_from_then_on():
    w = world()
    k = keys_of(1, 8)
    w.turn("ctx1", "gen0", "r0", k)
    out = w.send("gen0", hello("gen0", "gen", "b", 0, arena_slots=50, boot="gen0-2"))
    ready = w.to("ctx0", P.READY, out)[-1]
    assert next(x for x in ready["locs"] if x["name"] == "gen0")["boot"] == "gen0-2"
    assert next(x for x in ready["arenas"] if x["owner"] == "gen0")["boot"] == "gen0-2"
    k2 = keys_of(2, 8)
    w.turn("ctx1", "gen0", "r3", k2)
    plan = w.admit("ctx0", "r4", k2)
    assert plan["q"] == 8 and [x["boots"] for x in plan["loads"]] == [{"gen0": "gen0-2"}]
    w.core.check()


def test_a_host_read_names_every_arena_owner_and_a_group_every_member():
    w = World([hello("ctx0", "ctx", "a", 0, caps=BOOTS), hello("gen0", "gen", "b", 0, arena_slots=50),
               hello("gen1", "gen", "b", 1, arena_slots=50, boot="gen1-7"), hostd_hello("hd0", "c", boot="hd0-3")])
    svc = w.svc
    ctx0 = svc.parts["ctx0"]
    lg = svc.fa_lg
    for node, want in ((svc.parts["gen0"].node, {"gen0": "gen0-1", "gen1": "gen1-7"}),
                       (svc.parts["hd0"].node, {"hd0": "hd0-3"})):
        arenas = [a for a in svc.arenas if a.node == node]
        slots = np.concatenate([P.global_slot(a.idx, a.alloc[lg].alloc(2)) for a in arenas])
        host = svc.host_locs[node]
        assert svc._read_boots(ctx0, host.id, slots) == {"boots": want}
        assert svc._read_boots(svc.parts["gen0"], host.id, slots) == {}  # (a reader that does not declare it)

    members = [hello(f"t{i}", "gen", "b", i, caps=None, instance={"name": "i0", "member": i, "members": 2})
               for i in range(2)]
    w = World([hello("ctx0", "ctx", "a", 0, caps=BOOTS)] + members)
    loc = w.svc.parts["t0"].loc_id
    assert w.svc._read_boots(w.svc.parts["ctx0"], loc, np.arange(2)) == {"boots": {"t0": "t0-1", "t1": "t1-1"}}


def test_a_replace_part_names_the_owner_of_the_copy_it_reads():
    w = World([hello("ctx0", "ctx", "a", 0, caps={P.CAP_PLAN_REPLACE: True, **BOOTS}),
               hello("gen0", "gen", "b", 0, arena_slots=50), hello("gen1", "gen", "b", 1, arena_slots=50)],
              gen_pool=True, sets={"move_leased": True})
    k = keys_of(1, 8)
    w.turn("ctx0", "gen0", "r0", k)  # (at rest on gen0: the gen pool)
    plan = w.admit("ctx0", "r1", k)
    assert [x["boots"] for x in plan["loads"]] == [{"gen0": "gen0-1"}]
    out = w.free("gen0", 0.0)  # (gen0 short of pages: the leased prompt goes to a host arena of its node)
    (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
    out = w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    (rp,) = [m for m in w.to("ctx0", P.PLAN, out) if m.get("replace")]
    owners = {w.svc.arenas[int(a)].owner.name
              for a in np.unique(P.split_global_slot(P.unpack(rp["replace"]["parts"][0]["slots"]))[0])}
    assert rp["replace"]["parts"][0]["boots"] == {o: f"{o}-1" for o in owners}



def test_a_write_into_a_process_replaced_while_it_runs_is_never_recorded():
    """Writes carry no boots: the service already keeps their completion out of the directory. gen0, without a host
    arena of its own, demotes a prompt into gen1's arena (its write); gen1 is replaced under its name while that write
    is in flight. The loss gives the move up (its destination in the lost arena marked LOST_SLOT), so the writer's late
    DONE, ok or not, records no copy in the new process's arena and frees none of its slots: the directory never says
    the new process holds bytes it does not."""
    for ok in (True, False):
        w = World([hello("ctx0", "ctx", "a", 0), hello("gen0", "gen", "b", 0),
                   hello("gen1", "gen", "b", 1, arena_slots=50)], gen_pool=True)
        svc, lg = w.svc, w.svc.fa_lg
        k = keys_of(1, 8)
        w.turn("ctx0", "gen0", "r0", k)  # (at rest on gen0: the gen pool)
        out = w.free("gen0", 0.0)  # (gen0 short of pages: the prompt is demoted to its node's host)
        (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
        ar = {int(a) for a in P.split_global_slot(P.unpack(mv["dst_slots"]))[0]}
        assert {svc.arenas[a].owner.name for a in ar} == {"gen1"} and "op" not in mv  # (gen0 writes gen1's arena)
        w.send("gen1", hello("gen1", "gen", "b", 1, arena_slots=50, boot="gen1-2"))  # (replaced while it writes)
        new = next(a for a in svc.arenas if a.owner is svc.parts["gen1"])
        assert new.alloc[lg].free == 50 and svc.counters["lost_arena_moves_in_flight"] == 1
        w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": ok})  # (the write ends late, through the old mapping)
        host = w.core.ls[svc.host_locs[svc.parts["gen0"].node]]
        run = w.core.index[P.key_list(k)[-1]]
        assert not any(c.loc is host for c in run.ext), "no copy recorded in the replaced process's arena"
        assert new.alloc[lg].free == 50, "none of the new arena's slots was freed or taken"
        assert any(c.loc.loc is w.loc("gen0") and c.main for c in run.ext), "the source stays the main copy"
        w.core.check()
