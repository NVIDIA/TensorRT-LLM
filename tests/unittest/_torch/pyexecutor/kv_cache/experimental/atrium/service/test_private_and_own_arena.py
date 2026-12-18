"""Two engine facts of the hello (protocol CAP_PRIVATE_COPIES, CAP_OWN_ARENA), with fake participants:

- a ctx whose copies are its engine's own: lookups do not read its GPU (a later request computes what only rests
  there), its occupancy is its FREE report (its plans' working copies do not fill it), a move out of it is refused,
  and when every ctx declares it the ctx GPUs have no demotion targets;
- a rank that writes only its own arena: it and its arena are a node of their own, a spill from its GPU lands in its
  own arena (never another rank's), in one arena, and no host -> host move runs;
- a deployment that declares neither is built as before."""
import numpy as np
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import PB, World, hello, keys_of  # noqa: E402

PRIVATE = {P.CAP_PRIVATE_COPIES: True}
OWN = {P.CAP_OWN_ARENA: True}


def test_lookups_do_not_read_a_private_ctx_and_its_plans_do_not_fill_it():
    w = World([hello("ctx0", "ctx", "a", 0, caps=PRIVATE), hello("ctx1", "ctx", "a", 1, caps=PRIVATE),
               hello("gen0", "gen", "b", 0, arena_slots=50)])
    ctx0 = w.loc("ctx0")
    st = w.core.ls[ctx0]
    assert ctx0.uncounted and ctx0 in w.svc._unread() and w.svc._ctx_unread == (ctx0, w.loc("ctx1"))
    assert not w.core._targets[st], "every ctx's copies are private: no demotion target"
    k = keys_of(1, 8)
    # a context-only request: its prompt's main copy rests on ctx0, where nobody reads it
    assert w.admit("ctx0", "r1", k)["q"] == 0
    w.prefill("ctx0", "r1", 8)
    assert st.working == 8 * PB and sum(st.used.values()) == 0  # (its copies: not counted against the GPU)
    w.ctx_free("ctx0", "r1", expect_gen=False)
    assert any(c.main and c.loc is st for c in w.core.index[k[-16:]].ext)
    for ctx in ("ctx0", "ctx1"):
        assert w.admit(ctx, f"r2{ctx}", k)["q"] == 0, "a private copy is never a source"
    w.core.check()


def test_every_ctx_declares_private_copies_alike():
    """The directory keeps the ctx GPUs' copies one way for the role: a ctx whose private_copies differs from the ctx
    ranks known is refused (with some ctx ranks private and others not, a plan would pick demotions out of a private
    one that nobody can run, and no room would ever be made there)."""
    w = World([hello("ctx0", "ctx", "a", 0, caps=PRIVATE), hello("gen0", "gen", "b", 0)])
    for name, caps in (("ctx1", None), ("ctx2", {P.CAP_PRIVATE_COPIES: False})):
        out = w.send(name, hello(name, "ctx", "a", 1, caps=caps))
        assert [m["t"] for _, m in out] == [P.REFUSED] and "private_copies" in out[0][1]["why"]
    out = w.send("ctx3", hello("ctx3", "ctx", "a", 3, caps=PRIVATE))
    assert [m["t"] for _, m in out] == [P.WELCOME]  # (it fits: late, as any worker past --expect)


def test_the_core_switch_follows_the_ctx_ranks_declaration():
    """private_copies is the one source of the core's ctx_private_copies: on with private ctx ranks (and "ctx" out of
    copies_at, which may not hold their secondary copies), off without; --set may not name it."""
    w = World([hello("ctx0", "ctx", "a", 0, caps=PRIVATE), hello("gen0", "gen", "b", 0)],
              sets={"copies": True, "copies_at": "ctx,gen,host"})
    pc = w.svc.cfg.policy
    assert pc.ctx_private_copies and pc.copies_at == ("gen", "host") and pc.demote_targets["ctx"] == ()
    w = World([hello("ctx0", "ctx", "a", 0), hello("gen0", "gen", "b", 0)])
    assert not w.svc.cfg.policy.ctx_private_copies and w.svc.cfg.policy.demote_targets["ctx"] == ("host",)
    with pytest.raises(ValueError, match="ctx_private_copies: an engine fact"):
        World([hello("ctx0", "ctx", "a", 0, caps=PRIVATE)], sets={"ctx_private_copies": True})


def test_a_rank_that_writes_only_its_own_arena_spills_there_only():
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=50),
               hello("gen0", "gen", "b", 0, arena_slots=6, caps=OWN), hello("gen1", "gen", "b", 1, arena_slots=50,
                                                                            caps=OWN)])
    svc = w.svc
    g0, g1 = svc.parts["gen0"], svc.parts["gen1"]
    assert g0.node != g1.node and not svc.host_moves_on
    own = {p.name: next(a.idx for a in svc.arenas if a.owner is p) for p in (g0, g1)}
    assert [a.idx for a in svc.arenas_of_node[g0.node]] == [own["gen0"]]
    # a 4-block prompt decoded on gen0 spills into gen0's arena
    w.turn("ctx0", "gen0", "r1", keys_of(3, 4))
    moves = [mv for m in w.to("gen0", P.ORDERS) for mv in m.get("moves", ())]
    assert moves and all(set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {own["gen0"]}
                         for mv in moves)
    # its only demotion target is its own arena's host location; slots for it come from that arena alone, and never
    # spread over two (a full own arena gives none, whatever another rank's has)
    st = w.core.ls[g0.loc]
    assert [t.loc for t in w.core._targets[st]] == [svc.host_locs[g0.node]]
    ars = svc.arenas_of_node[g0.node] + svc.arenas_of_node[g1.node]
    assert svc._alloc_own(ars, 0, 7, g0) is None and svc._alloc_own(ars, 0, 2, g0) is not None
    w.turn("ctx0", "gen0", "r2", keys_of(4, 8), first=100)
    assert not any(set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) - {own["gen0"]}
                   for m in w.to("gen0", P.ORDERS) for mv in m.get("moves", ()))
    w.core.check()


def test_a_deployment_that_declares_neither_is_built_as_before():
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=50), hello("ctx1", "ctx", "a", 1, arena_slots=50),
               hello("gen0", "gen", "b", 0, arena_slots=50), hello("gen1", "gen", "b", 1, arena_slots=50)])
    svc = w.svc
    assert svc._ctx_unread == () and svc.host_moves_on
    assert {p.node for p in svc.parts.values()} == {0, 1} and not any(l.uncounted for l in
                                                                       (st.loc for st in w.core.states))
    assert svc.cfg.policy.demote_targets["ctx"] == ("host",)
    assert len(svc.host_locs) == 2 and np.isclose(w.core.ls[svc.host_locs[1]].cap["lg0"], 100 * PB)
