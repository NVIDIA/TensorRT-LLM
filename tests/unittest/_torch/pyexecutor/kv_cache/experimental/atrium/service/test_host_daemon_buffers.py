"""Host daemons (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd) for an engine that addresses host arenas by KV buffer, on nodes without GPUs (protocol
CAP_ARENA_REGIONS, CAP_NO_GPUS), with fake participants:

- a daemon's arena is carved by the KV buffers of a whole-block rank that declares arena_regions: one region per
  buffer, one after another from its base, in READY "regions" (the daemon's carve and its readers' arena entry); a
  rank's own arena's regions are relayed as its hello gave them;
- a daemon that declares no_gpus leaves its node without a role: with the operator's gen_demote_targets
  host_same_node,host_nogpu a gen rank that writes only its own arena and daemons' spills into a daemon's arena when its
  own has no room, in one arena; without no_gpus the node is a generation node, no such target;
- without either fact a daemon is carved and its node declared as before;
- a hung move's "ended" counts only from its writer and frees nothing of an arena its process started afresh; a writer
  that declares moves_survive_degrade keeps its moves' destinations at its loss until it reports their end (or
  move_stale_s)."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_participants import BUFS, PB, World, hello, hostd_hello, keys_of  # noqa: E402

GEN = {P.CAP_ARENA_REGIONS: True, P.CAP_OWN_ARENA: True}
BASE = 1 << 40
TARGETS = {"gen_demote_targets": "host_same_node,host_nogpu", "evict_global": True}


def world(no_gpus=True, own_slots=4):
    return World([hello("ctx0", "ctx", "a", 0, kv_bufs=BUFS, caps={P.CAP_PRIVATE_COPIES: True,
                                                                     P.CAP_ARENA_REGIONS: True}),
                  hello("gen0", "gen", "b", 0, arena_slots=own_slots, kv_bufs=BUFS, caps=GEN, regions=True, base=1 << 30),
                  hello("gen1", "gen", "b", 1, arena_slots=50, kv_bufs=BUFS, caps=GEN, regions=True, base=1 << 31),
                  hostd_hello("h0", "c", size=1000 * PB + 5, base=BASE, caps={P.CAP_NO_GPUS: True} if no_gpus else None)],
                 sets=TARGETS)


def test_a_daemons_arena_is_carved_by_kv_buffer():
    w = world()
    svc = w.svc
    carve = w.to("h0", P.READY)[-1]["carve"]
    assert carve["num_slots"] == {"0": 1000} and carve["bytes"] == 1000 * PB
    want = {k: [BASE + i * 1000 * 16, 16, 1000] for i, k in enumerate(BUFS)}
    assert carve["regions"] == want
    arenas = {a["owner"]: a for a in w.to("ctx0", P.READY)[-1]["arenas"]}
    assert arenas["h0"]["regions"] == want
    assert arenas["gen0"]["regions"] == {k: [(1 << 30) + i * 4 * 16, 16, 4] for i, k in enumerate(BUFS)}
    assert svc._carve_bufs == BUFS


def test_a_daemon_on_a_node_without_gpus_takes_what_a_full_own_arena_cannot():
    w = world()
    svc = w.svc
    h = svc.parts["h0"]
    assert h.node not in w.core.node_role
    g0 = svc.parts["gen0"]
    targets = [t.loc for t in w.core._targets[w.core.ls[g0.loc]]]
    assert targets == [svc.host_locs[g0.node], svc.host_locs[h.node]]
    hidx = next(a.idx for a in svc.arenas if a.owner is h)
    w.turn("ctx0", "gen0", "r1", keys_of(1, 8))  # (8 blocks: its own arena holds 4)
    moves = [mv for m in w.to("gen0", P.ORDERS) for mv in m.get("moves", ())]
    assert moves and all(set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {hidx} for mv in moves)
    w.core.check()


def test_without_no_gpus_the_daemons_node_is_a_generation_node():
    w = world(no_gpus=False)
    svc = w.svc
    h, g0 = svc.parts["h0"], svc.parts["gen0"]
    assert w.core.node_role[h.node] == "gen"
    assert [t.loc for t in w.core._targets[w.core.ls[g0.loc]]] == [svc.host_locs[g0.node]]


def test_a_daemon_is_carved_whole_head_without_the_facts():
    w = World([hello("ctx0", "ctx", "a", 0, arena_slots=50), hello("gen0", "gen", "b", 0, arena_slots=50),
               hostd_hello("h0", "c", size=200 * PB)])
    carve = w.to("h0", P.READY)[-1]["carve"]
    assert carve["num_slots"] == {"0": 200} and "regions" not in carve
    assert all("regions" not in a for a in w.to("ctx0", P.READY)[-1]["arenas"])
    assert w.core.node_role[w.svc.parts["h0"].node] == "gen" and w.svc._carve_bufs is None


def test_an_ended_move_frees_nothing_of_an_arena_its_process_started_afresh():
    """gen0's spill into h0's arena is given up while its WRITEs run (DONE hung: its destination stays reserved);
    h0 dies and comes back, its arena all free again. gen0's "ended" must not give the old move's slots back into the
    new arena's allocator (they may be handed out again), and an "ended" from another process frees nothing."""
    w = world()
    svc = w.svc
    h = svc.parts["h0"]
    ar = next(a for a in svc.arenas if a.owner is h)
    w.turn("ctx0", "gen0", "r1", keys_of(1, 8))
    mv = next(mv for m in w.to("gen0", P.ORDERS) for mv in m.get("moves", ()))
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": False, "hung": True})
    assert mv["id"] in svc.hung_moves
    w.send("gen1", {"t": P.DONE, "id": mv["id"], "ended": True})  # (not its move)
    assert mv["id"] in svc.hung_moves and svc.counters["done_foreign"] == 1
    w.send("h0", {"t": P.BYE})
    w.send("h0", hostd_hello("h0", "c", size=1000 * PB + 5, base=BASE, caps={P.CAP_NO_GPUS: True}, boot="h0-2"))
    ar = next(a for a in svc.arenas if a.node == ar.node)
    free = {lg: al.free for lg, al in ar.alloc.items()}
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ended": True})
    assert mv["id"] not in svc.hung_moves and svc.counters["host_free_lost_arena"] > 0
    assert {lg: al.free for lg, al in ar.alloc.items()} == free
    w.core.check()


def _survivor_world(survive, **sets):
    caps = dict(GEN, **({P.CAP_MOVES_SURVIVE: True} if survive else {}))
    return World([hello("ctx0", "ctx", "a", 0, kv_bufs=BUFS, caps={P.CAP_PRIVATE_COPIES: True,
                                                                     P.CAP_ARENA_REGIONS: True}),
                  hello("gen0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True, base=1 << 30),
                  hello("gen1", "gen", "b", 1, arena_slots=50, kv_bufs=BUFS, caps=GEN, regions=True, base=1 << 31),
                  hostd_hello("h0", "c", size=1000 * PB + 5, base=BASE, caps={P.CAP_NO_GPUS: True})],
                 sets=dict(TARGETS, **sets))


def _spill_into_daemon(w):
    """gen0's first spill into h0's arena, ordered and not reported: (move, h0's arena)."""
    h = w.svc.parts["h0"]
    ar = next(a for a in w.svc.arenas if a.owner is h)
    w.turn("ctx0", "gen0", "r1", keys_of(1, 8))
    mv = next(mv for m in w.to("gen0", P.ORDERS) for mv in m.get("moves", ())
              if set(P.split_global_slot(P.unpack(mv["dst_slots"]))[0].tolist()) == {ar.idx})
    return mv, ar


@pytest.mark.parametrize("survive", [False, True])
def test_a_lost_writer_that_reports_its_moves_later_keeps_their_destinations(survive):
    """gen0 degrades (lost; it says hello again as another process) while its spill into h0's arena runs. A writer that
    declares moves_survive_degrade reports that move's end after its new READY (DONE ended, with the boot of the process
    that received it): the destination stays reserved until then, as a WRITE it posted may still land there. One that
    does not declare it has the destination given back at its loss (nobody will report the move)."""
    w = _survivor_world(survive)
    svc = w.svc
    mv, ar = _spill_into_daemon(w)
    full = {lg: al.free for lg, al in ar.alloc.items()}  # (its destination taken)
    w.send("gen0", {"t": P.BYE})
    assert svc.counters["rank_lost_moves"] >= 1 and mv["id"] not in svc.moves
    lg = next(iter(full))
    n = len(P.unpack(mv["dst_slots"]))
    if not survive:
        assert ar.alloc[lg].free == full[lg] + n and not svc.hung_moves and not svc.counters["move_kept_lost_writer"]
        w.core.check()
        return
    assert ar.alloc[lg].free == full[lg] and mv["id"] in svc.hung_moves and svc.counters["move_kept_lost_writer"] >= 1
    caps = dict(GEN, **{P.CAP_MOVES_SURVIVE: True})
    w.send("gen0", hello("gen0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True, base=1 << 30,
                         boot="gen0-2"))
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ended": True, "boot": "gen0-2"})  # (not the process that ran it)
    assert mv["id"] in svc.hung_moves and svc.counters["done_foreign"] == 1
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ended": True, "boot": "gen0-1"})
    assert mv["id"] not in svc.hung_moves and not svc.kept_until and ar.alloc[lg].free == full[lg] + n
    w.core.check()


def test_a_kept_destination_goes_back_after_move_stale_s_when_its_end_never_comes():
    w = _survivor_world(True, move_stale_s=5.0)
    svc = w.svc
    mv, ar = _spill_into_daemon(w)
    w.send("gen0", {"t": P.BYE})
    lg = next(iter(ar.alloc))
    kept = ar.alloc[lg].free
    w.tick(4.0)
    assert mv["id"] in svc.hung_moves and ar.alloc[lg].free == kept
    w.tick(2.0)
    assert mv["id"] not in svc.hung_moves and svc.counters["move_kept_expired"] == 1
    assert ar.alloc[lg].free == kept + len(P.unpack(mv["dst_slots"]))
    w.core.check()


@pytest.mark.parametrize("how", ["hung", "lost"])
def test_a_held_destination_is_no_room_of_its_host_until_it_goes_back(how):
    """A destination the directory no longer reserves (its move given up: hung, or its writer lost) but whose slots the
    arena still holds is left out of its host location's capacity until they go back: no plan counts it as room."""
    w = _survivor_world(True)
    svc = w.svc
    mv, ar = _spill_into_daemon(w)
    st = w.core.ls[svc.host_locs[ar.node]]
    cap = dict(st.cap)
    n = len(P.unpack(mv["dst_slots"]))
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": False, "hung": True} if how == "hung" else {"t": P.BYE})
    lc = next(iter(cap))
    assert mv["id"] in svc.hung_moves and st.cap[lc] == cap[lc] - n * PB
    assert st.cap[lc] - st.used[lc] <= ar.alloc[0].free * PB
    if how == "lost":
        caps = dict(GEN, **{P.CAP_MOVES_SURVIVE: True})
        w.send("gen0", hello("gen0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True,
                             base=1 << 30, boot="gen0-2"))
    w.send("gen0", {"t": P.DONE, "id": mv["id"], "ended": True, "boot": "gen0-1"})
    assert mv["id"] not in svc.hung_moves and st.cap == cap
    w.core.check()


def _rehello(w, boot, carrying):
    caps = dict(GEN, **{P.CAP_MOVES_SURVIVE: True})
    m = hello("gen0", "gen", "b", 0, arena_slots=4, kv_bufs=BUFS, caps=caps, regions=True, base=1 << 30, boot=boot)
    if carrying is not None:
        m["carrying"] = carrying
    return w.send("gen0", m)


def test_a_writer_back_says_which_moves_it_carries_and_the_others_go_back():
    """A writer that declares moves_survive_degrade, back as a new process, lists in its hello the moves an earlier
    process of its name received whose transfers it still runs ("carrying": [move id, that process's boot]). Those
    stay kept, now its own, with no time bound (move_stale_s bounds only a writer that does not come back): its DONE
    with that boot gives them back, and its next loss keeps them again. A kept destination it does not list goes back
    at its hello."""
    w = _survivor_world(True, move_stale_s=5.0)
    svc = w.svc
    mv, ar = _spill_into_daemon(w)
    st = w.core.ls[svc.host_locs[ar.node]]
    cap = dict(st.cap)
    mid = mv["id"]
    w.send("gen0", {"t": P.BYE})
    _rehello(w, "gen0-2", [[mid, "gen0-1"], [mid + 1000, "gen0-1"]])  # (one it does not hold: nothing to keep)
    assert mid in svc.hung_moves and svc.hung_moves[mid][2] is svc.parts["gen0"] and not svc.kept_until
    assert svc.counters["move_carried"] == 1 and st.cap != cap
    w.tick(10.0)  # (past move_stale_s: the writer is here and carries it)
    assert mid in svc.hung_moves
    w.send("gen0", {"t": P.DONE, "id": mid, "ok": False})  # (without "boot": its current process, which did not get it)
    assert mid in svc.hung_moves and svc.counters["done_foreign"] == 1
    w.send("gen0", {"t": P.BYE})  # lost again: kept again, bounded again
    assert mid in svc.hung_moves and mid in svc.kept_until
    _rehello(w, "gen0-3", [[mid, "gen0-1"]])
    assert mid in svc.hung_moves and not svc.kept_until and svc.counters["move_carried"] == 2
    w.send("gen0", {"t": P.DONE, "id": mid, "ok": True, "boot": "gen0-1"})  # its end, ok or not
    assert mid not in svc.hung_moves and not svc.carried_boot and st.cap == cap
    w.core.check()


@pytest.mark.parametrize("carrying", [[], None])
def test_a_kept_destination_the_writer_back_does_not_carry_goes_back_at_its_hello(carrying):
    """[]: it runs none of them, so nothing writes there: given back at once. No "carrying" at all: the hello says
    nothing of them, they stay kept until their end or move_stale_s."""
    w = _survivor_world(True, move_stale_s=5.0)
    svc = w.svc
    mv, ar = _spill_into_daemon(w)
    lg = next(iter(ar.alloc))
    free = ar.alloc[lg].free
    w.send("gen0", {"t": P.BYE})
    _rehello(w, "gen0-2", carrying)
    if carrying is None:
        assert mv["id"] in svc.hung_moves and mv["id"] in svc.kept_until
        w.tick(6.0)
    assert mv["id"] not in svc.hung_moves and ar.alloc[lg].free == free + len(P.unpack(mv["dst_slots"]))
    assert svc.counters["move_kept_not_carried" if carrying is not None else "move_kept_expired"] == 1
    w.core.check()
