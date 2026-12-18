"""The service's detailed stats (--stats-detail, atrium/service/detail.py), with fake participants: off, nothing of
them is kept and a stats line is as before; on, a window of the load per log period (bounded samples), the pool
report, the open leases and each move reason's bytes per destination."""
import pytest

pytest.importorskip("msgpack")

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.detail import Detail  # noqa: E402
from fake_participants import World, hello, keys_of  # noqa: E402

DETAIL = ("msgs_out", "window", "leases", "pinned", "dup", "working", "moving_bytes", "secondary_bytes")


def world(**kw):
    return World([hello("ctx0", "ctx", "a", 0, arena_slots=50), hello("gen0", "gen", "b", 0, arena_slots=50)], **kw)


def test_off_nothing_is_kept():
    w = world()
    w.turn("ctx0", "gen0", "r1", keys_of(1, 8))
    assert w.svc._detail is None
    s = w.svc.stats()
    assert not set(DETAIL) & set(s) and not any("_bytes_to_" in k for k in s["counters"])


def test_on_the_load_and_the_pool():
    w = world(stats_detail=True)
    d = w.svc._detail
    assert d.hw.maxlen == Detail.SAMPLES
    d.window(w.svc.nmsg, 0.0)
    w.turn("ctx0", "gen0", "r1", keys_of(1, 8))
    for m in w.to("gen0", P.ORDERS):  # (its spill lands)
        for mv in m.get("moves", ()):
            w.send("gen0", {"t": P.DONE, "id": mv["id"], "ok": True})
    w.admit("ctx0", "r2", keys_of(1, 12))  # (an open lease)
    win = d.window(w.svc.nmsg, 10.0)
    assert win["rate"]["in_admit"] == 0.2 and win["rate"]["out_plan"] == 0.2 and win["handled"] > 0
    assert set(win["handle_ms"]) == {"p50", "p99", "max"} and not d.hw
    assert "rate/s admit 0.2" in d.line()
    s = w.svc.stats()
    assert set(DETAIL) <= set(s) and s["leases"]["open"] == 1 and s["msgs_out"][P.PLAN] == 2
    host = w.svc.host_locs[w.svc.parts["gen0"].node].name
    assert s["counters"][f"move_spill_bytes_to_{host}"] == s["counters"]["move_spill_bytes"] > 0
    assert set(s["pinned"]) == {st.loc.name for st in w.core.states}
