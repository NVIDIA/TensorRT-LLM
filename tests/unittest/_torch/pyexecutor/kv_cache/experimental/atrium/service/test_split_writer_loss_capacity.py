"""A split writer's loss must not advertise or reuse destinations whose writes can still run."""
import numpy as np

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from fake_participants import PB, World, hello, hostd_hello, keys_of


def _pending_host_spill(survive=False):
    caps = {P.CAP_MOVES_SURVIVE: True} if survive else None
    w = World([hello("c0", "ctx", "a", 0, arena_slots=4, caps=caps),
               hello("c1", "ctx", "a", 1, arena_slots=4, caps=caps),
               hostd_hello("host", "b", size=12 * PB)], host_timeout_s=0)
    svc = w.svc
    src = svc.host_locs[svc.parts["c0"].node]
    dst = svc.host_locs[svc.parts["host"].node]
    arenas = svc.arenas_of_node[src.node]
    slots = np.concatenate([P.global_slot(ar.idx, ar.alloc[0].alloc(n))
                            for ar, n in zip(arenas, (2, 1))])
    w.core.publish_fa(P.key_list(keys_of(1, 3)), 0, 3, src, slots=P.SlotList(slots), now=0.0)
    out = []
    svc._route(w.core.report_free(src, 0.0, now=1.0), out)
    parts = [(name, move["id"]) for name, msg in out for move in msg.get("moves", ())]
    assert len(parts) == 2 and len(svc.split_moves) == 1
    arena = next(ar for ar in svc.arenas if ar.owner.name == "host")
    return w, parts, arena, w.core.ls[dst]


def test_a_split_destination_stays_out_of_room_when_an_unhung_writer_is_lost():
    """Two writers reserve three slots; one leaves without a hung report. Its source loss aborts the directory's
    move while the other part still writes. The core currently advertises all twelve slots; only nine are free."""
    w, parts, arena, host = _pending_host_spill()
    w.send("c0", {"t": P.BYE})
    assert len(w.svc.moves) == 1 and w.svc.split_moves
    assert arena.alloc[0].free == 9
    assert host.pool_free("lg0")[0] <= arena.alloc[0].free * PB


def test_a_surviving_split_writer_keeps_its_destination_after_its_peers_end():
    """A writer that reports across restart leaves with two writes outstanding; its peer finishes. Its two target
    slots are currently freed with the split. They must stay unavailable until its own terminal report or timeout."""
    w, parts, arena, host = _pending_host_spill(survive=True)
    w.send("c0", {"t": P.BYE})
    for name, mid in parts:
        if name != "c0":
            w.send(name, {"t": P.DONE, "id": mid, "ok": True})
    assert w.svc.parts["c0"].lost
    assert arena.alloc[0].free <= 10


def test_a_split_given_up_at_a_writer_loss_gives_its_destination_back_with_its_last_part():
    """The unhung writer is lost, then the other part ends: the move failed, its three slots go back, and the room
    the directory sees is the allocator's again."""
    w, parts, arena, host = _pending_host_spill()
    w.send("c0", {"t": P.BYE})
    for name, mid in parts:
        if name != "c0":
            w.send(name, {"t": P.DONE, "id": mid, "ok": True})
    assert not w.svc.split_moves and arena.alloc[0].free == 12
    assert host.pool_free("lg0")[0] == arena.alloc[0].free * PB


def test_a_surviving_split_writers_kept_part_expires_with_the_split():
    """The surviving writer never comes back: move_stale_s after its loss its kept part goes back, and the split, its
    other part ended, ends with it; its three slots go back and the room is the allocator's again."""
    w, parts, arena, host = _pending_host_spill(survive=True)
    w.send("c0", {"t": P.BYE})
    for name, mid in parts:
        if name != "c0":
            w.send(name, {"t": P.DONE, "id": mid, "ok": True})
    mid = next(m for name, m in parts if name == "c0")
    assert mid in w.svc.hung_moves and w.svc.split_moves
    w.t += w.svc.core.pc.move_stale_s + 1.0
    w.send("host", {"t": P.CLOCK, "c0": w.t})
    w.tick(0.0)
    assert w.svc.counters["move_kept_expired"] == 1
    assert not w.svc.split_moves and not w.svc.hung_moves and arena.alloc[0].free == 12
    assert host.pool_free("lg0")[0] == arena.alloc[0].free * PB
