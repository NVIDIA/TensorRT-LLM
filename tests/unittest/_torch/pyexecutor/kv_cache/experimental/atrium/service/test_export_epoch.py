# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validated reads in the service (atrium/service/epochs.py), with fake participants and the gen pool
on (a plan reads a gen's HBM):

- off, what participants declare changes nothing: no label, no "epochs", the messages as before;
- on, the bytes a gen claims carry the epoch it reported them under, and a ctx that checks is granted a read of them
  with that epoch; the owner's metadata is relayed to readers (READY, PEER_EXPORT);
- a read is not granted (the plan computes) to a reader that does not check, of bytes reported without an epoch, or
  once the owner's word has advanced past their label; an owner that does not export with an epoch is read as before;
- a landing that failed its check is counted; labels follow the slots through slices and concatenations;
- a grant settles with its reader's LANDED; a drop under a grant never reported marks the owner's pages
  (invalidate_export) until the owner advances; a host drop keeps the blocks a grant reads out of the free list, and
  they go back with the owner's advance."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402

SP = bytes(range(16))
EPOCH = {P.CAP_EXPORT_EPOCH: 1}


def meta(ep, sp=SP):
    return {"source_process": sp, "epoch_address": 4096, "epoch_registration": {"nic": []}, "export_epoch": ep}


def world(on=True, gen_exports=True, ctx_checks=True, **svc):
    gen = hello("gen0", "gen", "b", 0, caps=EPOCH if gen_exports else None, arena_slots=50)
    if gen_exports:
        gen["read_epoch"] = meta(40)
    w = World([hello("ctx0", "ctx", "a", 0, caps=EPOCH if ctx_checks else None), hello("gen0x", "gen", "b", 1),
               gen], gen_pool=True, validate_export_epoch=on, **svc)
    return w


def handed_over(w, keys, epoch=40):
    """Request r0 computed on ctx0 and claimed by gen0, which reports its pages under ``epoch`` (None: no report):
    its prompt stays in gen0's HBM (the gen pool)."""
    n = len(keys) // P.KEY_BYTES
    w.admit("ctx0", "r0", keys)
    w.prefill("ctx0", "r0", n, np.arange(1000, 1000 + n))
    w.send("gen0", {"t": P.CLAIM, "req": "r0", "slots": P.pack(np.arange(n)),
                    **({"read_epoch": {"source_process": SP, "export_epoch": epoch}} if epoch is not None else {})})
    w.ctx_free("ctx0", "r0")
    w.gen_done("gen0", "r0")


def test_off_nothing_changes():
    k = keys_of(1, 8)
    w = world(on=False)
    handed_over(w, k)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] and plan["loads"] and all("epochs" not in x for x in plan["loads"])
    ready = w.to("ctx0", P.READY)[-1]
    assert all("read_epoch" not in loc for loc in ready["locs"])
    assert not any(k.startswith("epoch_") for k in w.svc.counters)


def test_a_checking_reader_is_granted_the_epoch_the_bytes_were_reported_under():
    k = keys_of(1, 8)
    w = world()
    handed_over(w, k, epoch=40)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 8 and plan["loads"]
    assert plan["loads"][0]["epochs"] == {"gen0": {"source_process": SP, "export_epoch": 40}}
    gen0 = next(x for x in w.to("ctx0", P.READY)[-1]["locs"] if x["name"] == "gen0")
    assert gen0["read_epoch"]["export_epoch"] == 40 and gen0["read_epoch"]["source_process"] == SP
    peer = w.to("ctx0", P.PEER_EXPORT, w.send("ctx0", {"t": P.PEER, "loc": w.svc.parts["gen0"].loc_id}))[-1]
    assert peer["read_epoch"]["source_process"] == SP
    assert w.svc.counters["epoch_grants"] == 1
    w.core.check()


@pytest.mark.parametrize("case", ["reader", "unlabelled", "stale"])
def test_a_read_that_cannot_be_checked_is_not_granted(case):
    k = keys_of(1, 8)
    w = world(ctx_checks=case != "reader")
    handed_over(w, k, epoch=None if case == "unlabelled" else 40)
    if case == "stale":
        w.free("gen0", 1e12, read_epoch={"source_process": SP, "export_epoch": 41})  # (its word advanced)
        assert w.svc.parts["gen0"].epoch == (SP, 41)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 0 and not plan["loads"]
    assert w.svc.counters[f"epoch_grant_refused_{case}"] == 1
    w.core.check()


def test_an_owner_without_an_epoch_is_read_as_before():
    k = keys_of(1, 8)
    w = world(gen_exports=False)
    handed_over(w, k, epoch=None)
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 8 and all("epochs" not in x for x in plan["loads"])


def test_an_advance_of_another_process_or_backwards_is_ignored():
    w = world()
    w.free("gen0", 1e12, read_epoch={"source_process": bytes(16), "export_epoch": 99})
    w.free("gen0", 1e12, read_epoch={"source_process": SP, "export_epoch": 39})
    assert w.svc.parts["gen0"].epoch == (SP, 40) and w.svc.counters["epoch_advances"] == 0


def test_a_landing_that_failed_its_check_is_counted():
    k = keys_of(1, 8)
    w = world()
    handed_over(w, k)
    assert w.admit("ctx0", "r1", k)["q"]
    w.landed("ctx0", "r1", ok=False, why="epoch")
    assert w.svc.counters["epoch_rejected_landings"] == 1 and w.svc.counters["landed_failed"] == 1


def test_labels_follow_slices_and_concatenations():
    a = P.SlotList([1, 2, 3], [7, 7, 8])
    b = P.SlotList([4, 5])
    assert (a[1:] + b).e.tolist() == [7, 8, -1, -1] and (b + a[:1]).e.tolist() == [-1, -1, 7]
    assert (b + P.SlotList([6])).e is None and a == [1, 2, 3]


# --------------------------------------------------------------------------- settlement
def demoted(w):
    """gen0 short of pages: its prompt is demoted into its host arena, and the move ends; the drops it is sent."""
    out = w.free("gen0", 0.0)
    (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
    out = w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    return [d for m in w.to("gen0", P.ORDERS, out) for d in m.get("drops", ())]


def test_a_landed_grant_settles_and_its_pages_drop_plainly():
    k = keys_of(1, 8)
    w = world()
    handed_over(w, k)
    assert w.admit("ctx0", "r1", k)["q"] and w.svc._open_grants
    w.landed("ctx0", "r1")
    assert not w.svc._open_grants and w.svc.counters["epoch_grants_settled"] == 1
    drops = demoted(w)
    assert drops and not any(d.get("invalidate_export") for d in drops)


def test_a_drop_under_a_grant_never_reported_invalidates_until_the_owner_advances():
    k = keys_of(1, 8)
    w = world(lease_timeout_s=1.0)
    handed_over(w, k)
    assert w.admit("ctx0", "r1", k)["q"]
    w.tick(2.0)  # (its lease runs out: the reader never reported)
    assert w.svc._open_grants and w.svc.reqs["r1"].lease.released
    drops = demoted(w)
    assert drops and all(d.get("invalidate_export") for d in drops)
    assert w.svc.counters["epoch_drop_invalidates"] >= 1
    w.free("gen0", 1e12, read_epoch={"source_process": SP, "export_epoch": 41})  # (it incremented)
    assert not w.svc._open_grants


def test_a_host_drop_keeps_the_read_blocks_until_the_owner_advances():
    from types import SimpleNamespace

    from fake_participants import hostd_hello

    hd = hostd_hello("hd0", "a", caps=EPOCH)
    hd["read_epoch"] = meta(7, sp=bytes(range(1, 17)))
    w = World([hello("ctx0", "ctx", "a", 0, caps=EPOCH), hello("gen0", "gen", "b", 0), hd],
              validate_export_epoch=True)
    svc = w.svc
    owner = svc.parts["hd0"]
    ar = next(a for a in svc.arenas if a.owner is owner)
    lg = svc.fa_lg
    slots = P.global_slot(ar.idx, ar.alloc[lg].alloc(4))
    host = svc.host_locs[ar.node]
    svc._epoch_record(("plan", "rX"), host.id, slots[:2], {"hd0": {"source_process": owner.epoch[0],
                                                                   "export_epoch": 7}})
    per = {}
    free_before = ar.alloc[lg].free
    kept = svc._host_drop_kept(SimpleNamespace(loc=host, slots=P.SlotList(slots)), lg, per)
    svc._free_host(lg, kept)
    assert kept.tolist() == slots[2:].tolist() and per["hd0"]["invalidate_export"] is True
    assert ar.alloc[lg].free == free_before + 2 and svc._epoch_held(ar.node) == {lg: 2}
    out = w.send("hd0", {"t": P.FREE, "free": {}, "read_epoch": {"source_process": owner.epoch[0],
                                                                  "export_epoch": 8}})
    assert out is not None and ar.alloc[lg].free == free_before + 4 and not svc._quarantine
    assert svc.counters["epoch_host_blocks_back"] == 2


# --------------------------------------------------------------------------- review fixes
def test_off_no_label_is_computed():
    k = keys_of(1, 8)
    w = world(on=False)
    handed_over(w, k)
    run = w.core.index[P.key_list(k)[-1]]
    assert w.svc._copy_labels(run, 0, 8, w.core.ls[w.loc("gen0")]) is None
    demoted(w)
    assert not w.svc._move_labels


def test_a_host_copy_takes_the_owners_epoch_of_its_reservation():
    """gen0's word advances between the slots' reservation and the move's DONE: the copy keeps the older label (the
    completion-time value would cover bytes the reservation-time one does not), so a read of it is not granted."""
    k = keys_of(1, 8)
    w = world()
    handed_over(w, k)
    out = w.free("gen0", 0.0)
    (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
    w.free("gen0", 1e12, read_epoch={"source_process": SP, "export_epoch": 41})
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    run = w.core.index[P.key_list(k)[-1]]
    host = w.svc.host_locs[w.svc.parts["gen0"].node]
    labels = w.svc._copy_labels(run, 0, 8, w.core.ls[host])
    assert {w.svc._epoch_labels[i] for i in labels.tolist()} == {(SP, 40)}
    plan = w.admit("ctx0", "r1", k)
    assert plan["q"] == 0 and w.svc.counters["epoch_grant_refused_stale"] == 1


def test_a_groups_landing_counts_an_epoch_failure_of_any_member():
    hs = [hello(f"s{i}", "ctx", "a", i, caps={**EPOCH, P.CAP_SLICES: P.SLICES_LAYERS},
                instance={"name": "p0", "member": i, "members": 2}) for i in range(2)]
    w = World(hs + [hello("gen0", "gen", "b", 0)], gen_pool=True, validate_export_epoch=True)
    k = keys_of(1, 8)
    w.turn("s0", "gen0", "r0", k)
    assert w.admit("s0", "r1", k)["q"]
    w.landed("s1", "r1", ok=False, why="epoch", member=1, members=2)
    w.landed("s0", "r1", member=0, members=2)
    assert w.svc.counters["landed_failed"] == 1 and w.svc.counters["epoch_rejected_landings"] == 1


def test_settling_one_attempt_keeps_another_attempts_grants():
    """The ledger keys a plan's grants by its attempt (the request's record), not by its ref: an old attempt of the
    same ref settling does not drop a newer one's."""
    k = keys_of(1, 8)
    w = world()
    handed_over(w, k)
    svc = w.svc
    old, new = object(), object()
    gen0 = svc.parts["gen0"]
    grant = {"gen0": {"source_process": SP, "export_epoch": 40}}
    svc._epoch_record(("plan", old), gen0.loc_id, np.arange(4), grant)
    svc._epoch_record(("plan", new), gen0.loc_id, np.arange(4, 8), grant)
    svc._epoch_settle(("plan", old), [])
    assert list(svc._open_grants) == [("plan", new)] and svc._drop_invalidates(gen0, np.arange(4, 8))


def test_a_rebuilt_arena_does_not_take_back_quarantined_slots():
    from types import SimpleNamespace

    from fake_participants import hostd_hello

    def hd(boot):
        h = hostd_hello("hd0", "a", caps=EPOCH, boot=boot)
        h["read_epoch"] = meta(7, sp=bytes(range(1, 17)))
        return h

    w = World([hello("ctx0", "ctx", "a", 0, caps=EPOCH), hello("gen0", "gen", "b", 0), hd("hd0-1")],
              validate_export_epoch=True)
    svc = w.svc
    owner = svc.parts["hd0"]
    ar = next(a for a in svc.arenas if a.owner is owner)
    lg = svc.fa_lg
    slots = P.global_slot(ar.idx, ar.alloc[lg].alloc(2))
    host = svc.host_locs[ar.node]
    svc._epoch_record(("plan", "rX"), host.id, slots, {"hd0": {"source_process": owner.epoch[0], "export_epoch": 7}})
    svc._free_host(lg, svc._host_drop_kept(SimpleNamespace(loc=host, slots=P.SlotList(slots)), lg, {}))
    assert len(svc._quarantine) == 1
    w.send("hd0", hd("hd0-2"))  # (a new process under its name: its arena starts afresh)
    ar = next(a for a in svc.arenas if a.owner is svc.parts["hd0"])
    taken = ar.alloc[lg].alloc(2)  # (the same slots handed out again)
    free = ar.alloc[lg].free
    svc._epoch_settle(("plan", "rX"), [])
    assert ar.alloc[lg].free == free and not svc._quarantine and taken is not None
    assert svc.counters["epoch_host_blocks_rebuilt"] == 2 and not svc.counters["epoch_host_blocks_back"]


def test_a_hung_move_that_ends_leaves_no_labels_behind():
    k = keys_of(1, 8)
    w = world(sets={"move_deadline_s": 30.0})
    handed_over(w, k)
    out = w.free("gen0", 0.0)
    (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
    assert mv["id"] in w.svc._move_labels
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": False, "hung": True})
    assert mv["id"] in w.svc.hung_moves and mv["id"] in w.svc._move_labels  # (it may still complete)
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": False, "ended": True})
    assert not w.svc.hung_moves and not w.svc._move_labels
