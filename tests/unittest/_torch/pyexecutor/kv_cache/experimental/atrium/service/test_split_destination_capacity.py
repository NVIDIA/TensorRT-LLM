"""A split spill reserves one gang destination until the last member finishes."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance import Gang
from test_service_instance import FA, PB, deployment, keys, put_on_instance


def _pending_spill():
    svc, _ = deployment()
    loc = put_on_instance(svc, keys(12))
    out = []
    svc._route(svc.core.finish("r", 1.0), out)
    parts = [(name, move["id"]) for name, msg in out if msg.get("t") == P.ORDERS
             for move in msg.get("moves", ())]
    gang = next(a for a in svc.arenas if isinstance(a, Gang))
    return svc, parts, gang, svc.core.ls[svc.host_locs[loc.node]]


def test_a_split_destination_stays_unavailable_until_its_last_part_ends():
    """One member hangs, then ends while peers still write. The allocator retains twelve slots; the directory
    currently advertises them again. Capacity must exclude the entire shared destination until the last part ends."""
    svc, parts, gang, host = _pending_spill()
    writer, mid = parts[0]
    svc.handle(writer, {"t": P.DONE, "id": mid, "hung": True, "ok": False}, 1.0)
    svc.handle(writer, {"t": P.DONE, "id": mid, "ended": True}, 1.0)
    assert gang.alloc[FA].free == 38
    assert len(svc.moves) == 3
    assert host.cap["lg1"] == gang.alloc[FA].free * PB[FA]


def test_a_gang_destination_is_counted_once_when_several_members_are_hung():
    """Every member hangs on the same twelve slots, then one ends. The allocator still retains twelve slots;
    capacity currently subtracts them three times. A shared destination must be counted once until all parts end."""
    svc, parts, gang, host = _pending_spill()
    for writer, mid in parts:
        svc.handle(writer, {"t": P.DONE, "id": mid, "hung": True, "ok": False}, 1.0)
    writer, mid = parts[0]
    svc.handle(writer, {"t": P.DONE, "id": mid, "ended": True}, 1.0)
    assert gang.alloc[FA].free == 38
    assert len(svc.hung_moves) == 3
    assert host.cap["lg1"] == gang.alloc[FA].free * PB[FA]


def test_a_hung_split_destination_comes_back_when_its_last_running_part_ends():
    """One member hangs and ends, then the others finish: the move failed, so its twelve slots go back to the
    allocator, and the capacity follows them as the split move is no longer pending."""
    svc, parts, gang, host = _pending_spill()
    writer, mid = parts[0]
    svc.handle(writer, {"t": P.DONE, "id": mid, "hung": True, "ok": False}, 1.0)
    svc.handle(writer, {"t": P.DONE, "id": mid, "ended": True}, 1.0)
    for w, m in parts[1:]:
        svc.handle(w, {"t": P.DONE, "id": m, "ok": True}, 1.0)
    assert not svc.split_moves and not svc.hung_moves
    assert gang.alloc[FA].free == 38 + 12
    assert host.cap["lg1"] == gang.alloc[FA].free * PB[FA]
