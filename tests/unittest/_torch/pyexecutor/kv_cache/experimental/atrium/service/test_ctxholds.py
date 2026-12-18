"""A ctx engine's holds and resident sessions (atrium/service/ctxholds.py; core ctx_private_copies, ctx_resident), with
fake participants: a ctx whose copies are its own (CAP_PRIVATE_COPIES) keeps what it prefilled after its requests
left it (CTX_FREE held), and the service

- lists a hold on the ctx's location once its request left the ctx (the engine's private copies: no source for any
  plan), and counts what a later plan's holds cover;
- lets the oldest holds go by name when the ctx runs low, and follows what the engine cut on its own (EVICTED);
- tells the ctx to let go of a hold it will not know (the switch off);
- with resident sessions: a conversation back within its gap has its hold marked (ORDERS marks); once the ctx answers
  (MARKED) the hold is the pool's only copy, and the next turn on that ctx uses it in place (PLAN local);
- refuses to start resident sessions without their priors; forgets a lost ctx's holds."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from fake_participants import PB, TPB, World, hello, keys_of  # noqa: E402

HOLDS = {}  # (the core's ctx_private_copies follows the ctx ranks' private_copies)
RESIDENT = {"ctx_resident": True}
PRIORS = {"ctx_resident_tokens": 1e6, "ctx_resident_gap_s": 30.0, "ctx_resident_idle_s": 300.0}


def world(sets=HOLDS, **kw):
    return World([hello("ctx0", "ctx", "a", 0, caps={P.CAP_PRIVATE_COPIES: True}),
                  hello("ctx1", "ctx", "a", 1, caps={P.CAP_PRIVATE_COPIES: True}),
                  hello("gen0", "gen", "b", 0, arena_slots=100), hello("gen1", "gen", "b", 1, arena_slots=100)],
                 sets=dict(sets), **kw)


def held_turn(w, req, keys, held, first=0, done=True):
    """A request on ctx0 handed to gen0, released by ctx0 keeping its first ``held`` blocks, then decoded and ended
    (its prompt spilled to gen0's host, the spill reported done)."""
    n = len(keys) // P.KEY_BYTES
    plan = w.admit("ctx0", req, keys)
    if plan["q"]:
        w.landed("ctx0", req)
    w.prefill("ctx0", req, n)
    w.claim("gen0", req, n, first)
    w.ctx_free("ctx0", req, held=held)
    out = w.gen_done("gen0", req)
    if done:
        for m in w.to("gen0", P.ORDERS, out):
            for mv in m.get("moves", ()):
                w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    return plan


def at_ctx(w, keys, name="ctx0"):
    st = w.core.ls[w.loc(name)]
    run = w.core.index[P.key_list(keys)[-1]]
    return [(c.a, c.b, "main" if c.main else "secondary" if c.secondary else "copy") for c in run.ext if c.loc is st]


def test_a_hold_is_listed_on_its_ctx_once_its_request_left_it():
    w = world()
    k = keys_of(1, 8)
    held_turn(w, "r1", k, held=8)
    assert w.svc.holds["ctx0"] == {"r1": (P.key_list(k), 8)}
    assert at_ctx(w, k) == [(0, 8, "secondary")]
    # the next turn reads the host's copy (a private copy is no source); its plan's holds cover the prompt
    plan = w.admit("ctx0", "r2", keys_of(1, 12))
    assert plan["q"] == 8 and plan["loads"] and "local" not in plan
    assert w.svc.counters["plan_held_blocks"] == 8
    w.core.check()


def test_the_oldest_holds_go_by_name_when_the_ctx_runs_low():
    w = world()
    held_turn(w, "r1", keys_of(1, 8), held=8)
    held_turn(w, "r2", keys_of(2, 8), held=8, first=100)
    st = w.core.ls[w.loc("ctx0")]
    out = w.free("ctx0", st.low * st.fa_cap() - PB)  # (just below its low watermark: 6 blocks short of its high one)
    drops = [d for m in w.to("ctx0", P.ORDERS, out) for d in m.get("drops", ())]
    assert drops == [{"req": "r1", "from": 0}] and list(w.svc.holds["ctx0"]) == ["r2"]
    assert at_ctx(w, keys_of(1, 8)) == [] and at_ctx(w, keys_of(2, 8)) == [(0, 8, "secondary")]
    assert w.svc.counters["hold_drop_blocks"] == 8
    w.core.check()


def test_a_hold_the_engine_cut_on_its_own():
    w = world()
    k = keys_of(1, 8)
    held_turn(w, "r1", k, held=8)
    w.send("ctx0", {"t": P.EVICTED, "req": "r1", "k": 3})
    assert w.svc.holds["ctx0"]["r1"][1] == 3 and at_ctx(w, k) == [(0, 3, "secondary")]
    assert w.svc.counters["hold_evicted_blocks"] == 5
    w.core.check()


def test_a_hold_the_directory_will_not_know_is_let_go():
    """A ctx that does not declare private copies reports a hold: the directory will not know it, the ctx is told to
    let it go."""
    w = World([hello("ctx0", "ctx", "a", 0), hello("gen0", "gen", "b", 0, arena_slots=100)])
    assert not w.svc.cfg.policy.ctx_private_copies
    k = keys_of(1, 8)
    w.admit("ctx0", "r1", k)
    w.prefill("ctx0", "r1", 8)
    w.claim("gen0", "r1", 8)
    out = w.ctx_free("ctx0", "r1", held=8)
    assert [d for m in w.to("ctx0", P.ORDERS, out) for d in m.get("drops", ())] == [{"req": "r1", "from": 0}]
    assert not w.svc.holds and w.svc.counters["held_refused"] == 1


def test_a_conversation_back_within_its_gap_stays_resident_on_its_ctx():
    w = world(sets=RESIDENT, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.tick(5.0)
    # its next turn, 5 s later: the hold it comes back to is marked once the request left the ctx
    held_turn(w, "r2", keys_of(1, 12), held=12, done=False)
    marks = [x for m in w.to("ctx0", P.ORDERS) for x in m.get("marks", ())]
    assert marks == [{"req": "r2", "sole": 1}] and list(w.svc.holds["ctx0"]) == ["r2"]  # (r1's hold merged into it)
    for m in w.to("gen0", P.ORDERS)[-1:]:
        for mv in m.get("moves", ()):
            w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})  # (its spill landed: the main copy rests there)
    w.send("ctx0", {"t": P.MARKED, "req": "r2", "k": 12})
    k12 = keys_of(1, 12)
    assert at_ctx(w, k12) == [(0, 12, "main")] and w.svc.resident["ctx0"]["r2"][0] == 12
    assert w.svc.counters["resident_blocks"] == 12
    # the next turn on that ctx uses it in place; another ctx does not read it
    plan = w.admit("ctx0", "r3", keys_of(1, 16))
    assert plan["q"] == 12 and plan["local"] == 12 and not plan["loads"]
    assert w.admit("ctx1", "r4", keys_of(1, 16))["q"] == 0
    w.core.check()


def test_resident_sessions_need_their_priors():
    with pytest.raises(ValueError, match="ctx_resident_tokens"):
        AtriumService(1, sets=dict(RESIDENT))
    AtriumService(1, sets=dict(RESIDENT), **PRIORS)
    assert PRIORS["ctx_resident_tokens"] // TPB > 0


def test_a_lost_ctx_takes_its_holds_with_it():
    w = world(sets=RESIDENT, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.send("ctx0", {"t": P.BYE})
    assert "ctx0" not in w.svc.holds and "ctx0" not in w.svc.resident
    w.core.check()


def low(w, name="ctx0"):
    """A FREE of ctx ``name`` just below its low watermark (6 blocks short of its high one)."""
    st = w.core.ls[w.loc(name)]
    return w.free(name, st.low * st.fa_cap() - PB)


def test_a_hold_whose_request_has_not_left_the_ctx_is_not_let_go():
    """CTX_FREE(held) comes before the gen's claim: the prompt's main copy is still the request's prefilled copy at
    the ctx. A low FREE then lets no hold go (its request has not left the ctx), the chain stays, and the claim
    records the gen's copy."""
    w = world()
    k = keys_of(1, 8)
    w.admit("ctx0", "r1", k)
    w.prefill("ctx0", "r1", 8)
    w.ctx_free("ctx0", "r1", held=8)
    out = low(w)
    assert not [m for m in w.to("ctx0", P.ORDERS, out)] and at_ctx(w, k) == [(0, 8, "main")]
    ack = w.to("gen0", P.ACK, w.claim("gen0", "r1", 8))[-1]
    assert ack["fa_end"] == 8 and P.unpack(ack["tracked"]).tolist() == [0, 8]
    w.core.check()


def test_a_hold_let_go_takes_only_the_engines_own_copies():
    """r1's hold is listed (a private secondary copy); r2, a later turn on the same ctx, takes those blocks over as its
    working copy. Letting r1's hold go tells the ctx so by name and leaves r2's working copy: the ctx still holds the
    pages for r2, and the directory says so."""
    w = world()
    k = keys_of(2, 8)
    held_turn(w, "r1", k, held=8)
    w.admit("ctx0", "r2", keys_of(2, 12))
    assert at_ctx(w, k) == [(0, 8, "copy")]
    pins = list(w.core.reqs["r2"].pins)
    out = low(w)
    orders = w.to("ctx0", P.ORDERS, out)
    assert [d for m in orders for d in m.get("drops", ())] == [{"req": "r1", "from": 0}]
    assert w.core.reqs["r2"].pins == pins and at_ctx(w, k) == [(0, 8, "copy")]
    w.core.check()


def test_drops_just_sent_count_as_free_in_the_next_two_reports():
    w = world()
    for i in range(3):
        held_turn(w, f"r{i}", keys_of(10 + i, 8), held=8, first=100 * i)
    drops = []
    for _ in range(4):  # (the ctx reports the same free pages: it has not applied the drops yet)
        drops += [d["req"] for m in w.to("ctx0", P.ORDERS, low(w)) for d in m.get("drops", ())]
    assert drops == ["r0", "r1"]
    w.core.check()


def test_an_orphan_kept_for_its_ctxs_release_is_forgotten_after_the_lease_time_out():
    w = world(lease_timeout_s=10.0)
    k = keys_of(3, 8)
    w.admit("ctx0", "r1", k)
    w.prefill("ctx0", "r1", 8)
    w.claim("gen0", "r1", 8)
    w.gen_done("gen0", "r1")  # (ended on its gen; kept until ctx0 says what it holds of it)
    w.admit("ctx1", "r1", k)  # (the same request admitted again elsewhere: the first is an orphan now)
    assert ("r1", "ctx0") in w.svc.orphans
    for _ in range(30):
        w.tick(0.5)
    assert ("r1", "ctx0") not in w.svc.orphans and w.svc.counters["ctx_free_missing"] == 1


def test_an_idle_resident_session_makes_room_for_another_and_takes_its_blocks_with_it():
    """A resident hold nobody used for ctx_resident_idle_s goes when another conversation needs the ctx's resident
    room: the ctx is told to let it go, and its blocks, which were the pool's only copy, leave the directory."""
    w = world(sets=RESIDENT, **dict(PRIORS, ctx_resident_tokens=12 * TPB))
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.tick(5.0)
    out = held_turn(w, "r2", keys_of(1, 12), held=12)
    w.send("ctx0", {"t": P.MARKED, "req": "r2", "k": 12})
    assert w.svc.resident["ctx0"]["r2"][0] == 12 and at_ctx(w, keys_of(1, 12)) == [(0, 12, "main")]
    w.tick(400.0)  # (idle beyond ctx_resident_idle_s)
    held_turn(w, "s1", keys_of(2, 8), held=8, first=200)
    w.tick(5.0)
    n = len(w.sent)
    held_turn(w, "s2", keys_of(2, 10), held=10, first=300, done=False)
    orders = [m for nm, m in w.sent[n:] if nm == "ctx0" and m["t"] == P.ORDERS]
    assert {"req": "r2", "from": 0} in [d for m in orders for d in m.get("drops", ())]
    assert {"req": "s2", "sole": 1} in [x for m in orders for x in m.get("marks", ())]
    assert w.svc.counters["resident_dropped"] == 1 and "r2" not in w.svc.resident["ctx0"]
    assert P.key_list(keys_of(1, 12))[-1] not in w.core.index  # (its only copy went with its hold)
    w.core.check()


def test_plan_local_is_a_prefix_from_block_0():
    """A ctx with a resident session looks up with its own location in place, which may find another request's
    prefilled copy there in the middle of a chain: blocks [0, 10) rest on a host, [10, 20) were prefilled on ctx0 by a
    request not handed off yet. The plan loads [0, 10), and "local" (its leading blocks in the ctx's cache) is 0: no
    load names a block below it."""
    w = world(sets=RESIDENT, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.tick(5.0)
    held_turn(w, "r2", keys_of(1, 12), held=12, first=20)
    w.send("ctx0", {"t": P.MARKED, "req": "r2", "k": 12})
    assert w.svc.resident["ctx0"]
    n = len(w.sent)
    w.turn("ctx1", "gen0", "a0", keys_of(5, 10), first=40)  # ([0, 10) of chain 5 rests on a host: its spill lands)
    for mv in [mv for nm, m in w.sent[n:] if nm == "gen0" and m["t"] == P.ORDERS for mv in m.get("moves", ())]:
        w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    w.admit("ctx0", "A", keys_of(5, 20))
    w.landed("ctx0", "A")
    w.prefill("ctx0", "A", 20)  # ([10, 20) prefilled on ctx0, not claimed)
    plan = w.admit("ctx0", "B", keys_of(5, 24))
    assert plan["q"] == 20 and [(x["a"], x["b"]) for x in plan["loads"]] == [(0, 10)]
    assert plan.get("local", 0) == 0
    w.core.check()


def test_after_marked_the_ctx_hears_how_far_its_only_copy_reaches():
    """A resident hold is marked whole, but only the blocks whose host copy was at rest become the ctx's alone. r2's
    12 blocks are (its spill landed); its conversation's next turn grows the hold to 16 while that turn's spill is
    still in flight (the main copy of [12, 16) is the gen's): after MARKED the service says the ctx's alone reaches
    12, a mark with k the ctx does not answer, and short of room it lets [12, 16) go before any only copy. With the
    whole hold its alone, no such mark."""
    w = world(sets=RESIDENT, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.tick(5.0)
    held_turn(w, "r2", keys_of(1, 12), held=12)
    n = len(w.sent)
    w.send("ctx0", {"t": P.MARKED, "req": "r2", "k": 12})
    assert not [m for nm, m in w.sent[n:] if nm == "ctx0" and m["t"] == P.ORDERS]  # (all 12 are its alone)
    assert w.svc.resident["ctx0"]["r2"][0] == 12
    w.tick(5.0)
    held_turn(w, "r3", keys_of(1, 16), held=16, done=False)
    n = len(w.sent)
    w.send("ctx0", {"t": P.MARKED, "req": "r3", "k": 16})
    marks = [x for nm, m in w.sent[n:] if nm == "ctx0" and m["t"] == P.ORDERS for x in m.get("marks", ())]
    assert marks == [{"req": "r3", "sole": 1, "k": 12}] and w.svc.counters["resident_marks_k"] == 1
    assert w.svc.resident["ctx0"]["r3"][0] == 12
    w.core.check()


def test_the_ctx_hears_where_its_only_copy_ends_also_when_it_does_not_begin_at_block_0():
    """A conversation's first blocks are often another's too: another request, waiting with its plan, leases the
    host's copy of [0, 5), which stays the main one. r2's resident hold is the ctx's alone over [5, 12); the next
    turn grows it to 16 with [12, 16) still the gen's. The ctx is told its only copy ends at 12 (k 12), though it does
    not begin at block 0."""
    w = world(sets=RESIDENT, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    assert w.admit("ctx1", "x1", keys_of(1, 5) + keys_of(9, 8)[5 * P.KEY_BYTES:])["q"] == 5  # (it waits, leasing)
    w.tick(5.0)
    held_turn(w, "r2", keys_of(1, 12), held=12)
    n = len(w.sent)
    w.send("ctx0", {"t": P.MARKED, "req": "r2", "k": 12})
    k12, ctx0 = P.key_list(keys_of(1, 12)), w.loc("ctx0")
    assert w.core.main_at(k12, ctx0) == 7 and w.core.main_prefix(k12, ctx0) == 0  # ([0, 5): the host's, leased)
    assert not [m for nm, m in w.sent[n:] if nm == "ctx0" and m.get("marks")]  # (7 of 12, up to its end: no k)
    w.tick(5.0)
    held_turn(w, "r3", keys_of(1, 16), held=16, done=False)
    n = len(w.sent)
    w.send("ctx0", {"t": P.MARKED, "req": "r3", "k": 16})
    marks = [x for nm, m in w.sent[n:] if nm == "ctx0" and m["t"] == P.ORDERS for x in m.get("marks", ())]
    assert marks == [{"req": "r3", "sole": 1, "k": 12}]  # (the leading-stretch rule would have said nothing)
    w.core.check()


#: the deployed configuration's settings of the service (holds on through the ctx ranks' private_copies; resident
#: sessions off; the decode copy of a running request main, the host copy a secondary one, flipped back at its end)
SCORED = {"copies": True, "copies_at": "host", "flip_at_finish": True, "flip_anywhere": True,
          "lost_main_handover": True, "evict_global": True, "gen_demote_targets": "host_same_node,host_ctx"}


def test_with_holds_on_and_resident_sessions_off_no_hold_is_marked():
    """The pool's-only-copy marks (and their k: where the ctx's only copy ends) are resident sessions' alone, as on the
    deployed one: with resident sessions off the service sends none, whatever the holds and the turns, so the ctx's
    room-making takes its holds the earliest first, whole."""
    w = world(sets=SCORED, **PRIORS)
    held_turn(w, "r1", keys_of(1, 8), held=8)
    w.tick(5.0)
    held_turn(w, "r2", keys_of(1, 12), held=12)
    w.tick(5.0)
    held_turn(w, "r3", keys_of(1, 16), held=16, done=False)
    assert not [m for m in w.to("ctx0", P.ORDERS) if m.get("marks")] and not w.svc.resident.get("ctx0")
    assert list(w.svc.holds["ctx0"]) == ["r3"] and not w.svc.counters["resident_marks"]
    w.send("ctx0", {"t": P.MARKED, "req": "r3", "k": 16})  # (a MARKED nobody asked for changes nothing)
    assert w.svc.counters["marked_unknown"] == 1 and not w.svc.counters["resident_marks_k"]
    w.core.check()
