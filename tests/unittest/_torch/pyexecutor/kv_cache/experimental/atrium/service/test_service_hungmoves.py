"""The service's side of a move whose transfers outlive the policy's move_deadline_s (atrium/service/hungmoves.py): a DONE
"hung" fails the move for its source at once and keeps its destination reserved; "ended" gives the destination back. Only
from the move's writer: another process's (by name, or by boot when the message carries one) is ignored."""
import collections
from types import SimpleNamespace as NS

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import hungmoves as M


def _svc():
    calls = collections.defaultdict(list)
    core = NS(abort=lambda mv: calls["abort"].append(mv.id) or ["drop"])
    svc = NS(moves={}, part_of={}, split_moves={}, hung_moves={}, kept_until={}, carried_boot={}, counters=collections.Counter(),
             core=core, fa_lg=1, win_lg=0, calls=calls, arenas=[NS(node=0, owner=NS(lost=False))], host_locs={})
    svc._route = lambda items, out: calls["route"].append(items)
    svc._resolve_waiters = lambda mid, ok, out: calls["waiters"].append((mid, ok))
    svc._part_done = lambda pid, ok, out: calls["part_done"].append((pid, ok))
    svc._free_host = lambda lg, slots: calls["free"].append((lg, list(slots)))
    svc._retry_slot_waits = lambda out: calls["retry"].append(1)
    return svc


W = NS(name="w", boot="w-1")  # the writer the moves are ordered to


def test_a_hung_move_fails_for_its_source_and_keeps_its_destination_until_it_ends():
    svc = _svc()
    mv = NS(id=7, reason="demote", kind="fa")
    svc.moves[7] = (mv, [11, 12], W)
    assert not M.on_done(svc, "w", 7, {"t": "done", "id": 7, "ok": True}, [])  # (an ordinary DONE: not handled here)
    assert M.on_done(svc, "w", 7, {"id": 7, "ok": False, "hung": True}, [])
    assert svc.calls["abort"] == [7] and svc.calls["waiters"] == [(7, False)] and 7 in svc.hung_moves
    assert 7 not in svc.moves and not svc.calls["free"] and svc.counters["move_demote_failed"] == 1
    assert M.on_done(svc, "w", 7, {"id": 7, "ended": True}, [])
    assert svc.calls["free"] == [(1, [11, 12])] and not svc.hung_moves and svc.counters["move_hung_ended"] == 1
    assert M.on_done(svc, "w", 7, {"id": 7, "ended": True}, []) and svc.counters["done_unknown"] == 1


def test_a_hung_part_fails_its_split_move_once_and_its_slots_go_back_with_the_last_part():
    svc = _svc()
    mv = NS(id=5, reason="demote", kind="fa")
    svc.split_moves[5] = {"mv": mv, "dst": [1, 2, 3, 4], "ok": True, "left": {50, 51}}
    svc.part_of.update({50: 5, 51: 5})
    svc.moves.update({50: (mv, [1, 2], W), 51: (mv, [3, 4], W)})
    assert M.on_done(svc, "w", 50, {"id": 50, "ok": False, "hung": True}, [])
    assert M.on_done(svc, "w", 51, {"id": 51, "ok": False, "hung": True}, [])
    assert svc.calls["abort"] == [5] and svc.split_moves[5]["ok"] is False and set(svc.hung_moves) == {50, 51}
    assert not svc.counters["move_demote_failed"]  # (counted when its last part ends: the split move's _move_done)
    for pid in (50, 51):
        assert M.on_done(svc, "w", pid, {"id": pid, "ended": True}, [])
    assert svc.calls["part_done"] == [(50, False), (51, False)] and not svc.calls["free"]


def test_a_hung_or_ended_report_of_another_process_is_ignored():
    """Move ids start again at 1 when the service restarts: an "ended" a process kept from an earlier service, or one
    for another process's move, must not free a destination another writer's transfer may still write."""
    svc = _svc()
    mv = NS(id=7, reason="demote", kind="fa")
    svc.moves[7] = (mv, [11, 12], W)
    assert M.on_done(svc, "other", 7, {"id": 7, "ok": False, "hung": True}, [])
    assert 7 in svc.moves and not svc.calls["abort"] and svc.counters["done_foreign"] == 1
    assert M.on_done(svc, "w", 7, {"id": 7, "ok": False, "hung": True}, [])
    for name, msg in (("other", {"id": 7, "ended": True}), ("w", {"id": 7, "ended": True, "boot": "w-0"})):
        assert M.on_done(svc, name, 7, msg, [])
    assert 7 in svc.hung_moves and not svc.calls["free"] and svc.counters["done_foreign"] == 3
    # its writer's, also from the process that came back under its name, saying which process ran the move
    assert M.on_done(svc, "w", 7, {"id": 7, "ended": True, "boot": "w-1"}, [])
    assert svc.calls["free"] == [(1, [11, 12])] and not svc.hung_moves
