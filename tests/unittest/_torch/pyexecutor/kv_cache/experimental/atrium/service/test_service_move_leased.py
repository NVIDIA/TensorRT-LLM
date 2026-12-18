"""Leased copies moved under their readers (core move_leased) as the service runs them, with fake participants and the
gen pool on: a prompt at rest on gen0 that queued plans lease; gen0 runs short of pages and demotes it to its host
anyway. When the move lands, a plan of a ctx that declares CAP_PLAN_REPLACE is told to read the host's copy (PLAN
replace), its lease holds both copies until its answer (REPLANNED), and then the copy it does not read goes; a plan of
a ctx that does not declare it is told nothing and keeps the gen's copy until it landed."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402


def world():
    w = World([hello("ctx0", "ctx", "a", 0, caps={P.CAP_PLAN_REPLACE: True}), hello("ctx1", "ctx", "a", 1),
               hello("gen0", "gen", "b", 0, arena_slots=50), hello("gen1", "gen", "b", 1, arena_slots=50)],
              gen_pool=True, sets={"move_leased": True})
    k = keys_of(1, 8)
    w.turn("ctx0", "gen0", "r0", k)  # (at rest on gen0: the gen pool)
    return w, k


def demote(w):
    """gen0 short of pages: its leased prompt is demoted; the move ends."""
    out = w.free("gen0", 0.0)
    (mv,) = [mv for m in w.to("gen0", P.ORDERS, out) for mv in m.get("moves", ())]
    return mv, w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})


def test_a_reader_that_declares_it_is_pointed_at_the_moved_copy():
    w, k = world()
    w.admit("ctx0", "r1", k)
    lease = w.svc.reqs["r1"].lease
    gen = w.loc("gen0")
    run = w.core.index[P.key_list(k)[-1]]
    mv, out = demote(w)
    (rp,) = [m for m in w.to("ctx0", P.PLAN, out) if m.get("replace")]
    part = rp["replace"]["parts"][0]
    assert rp["req"] == "r1" and (part["a"], part["b"]) == (0, 8) and part["src"] == w.svc.host_locs[w.svc.parts[
        "gen0"].node].id
    assert np.array_equal(P.unpack(part["slots"]), P.unpack(mv["dst_slots"]))
    assert w.core.readers_of(run, 0, 8, gen) == [(lease, 0, 8)]  # (both copies, until it answers)
    w.core.check()
    out = w.send("ctx0", {"t": P.REPLANNED, "req": "r1", "n": rp["replace"]["n"], "ok": True})
    assert not any(c.loc.loc is gen for c in run.ext), "the gen's pages go once nothing reads them"
    assert any(d for m in w.to("gen0", P.ORDERS, out) for d in m.get("drops", ()))
    assert w.svc.counters["replan_ok"] == 1 and w.svc.counters["replan_blocks"] == 8
    w.core.check()


def test_a_reader_that_does_not_declare_it_keeps_the_gen_copy_until_it_landed():
    w, k = world()
    w.admit("ctx1", "r1", k)
    gen = w.loc("gen0")
    run = w.core.index[P.key_list(k)[-1]]
    _, out = demote(w)
    assert not any(m.get("replace") for m in w.to("ctx1", P.PLAN, out)) and not w.svc.counters["replans_sent"]
    assert any(c.loc.loc is gen and c.leases for c in run.ext)
    w.landed("ctx1", "r1")
    assert not any(c.loc.loc is gen for c in run.ext)
    w.core.check()
