"""Contract: a DEP-shaped deployment (DEP4 context servers, a DEP16 generation server; the reference's capability
records, caps.CLASSES C1 / C3) with a context node whose incoming transfers never end (hung_transfers.py).
In the replay's dep set."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
import hung_transfers as H  # noqa: E402
from conftest import fake_time  # noqa: E402  (the replay calls these scenarios without fixtures)
from test_trtllm_flow import P  # noqa: E402


def test_dep_a_node_whose_reads_hang_stalls_the_pool_without_the_deadline():
    with fake_time() as clock:
        H.check_without_deadline(H.run("dep", clock, 0.0))


def test_dep_the_deadline_contains_a_node_whose_reads_hang():
    with fake_time() as clock:
        H.check_with_deadline(H.run("dep", clock, H.DEADLINE))


def test_dep_a_move_nobody_reports_stops_pinning_its_source_past_move_stale_s():
    """With the deadline on, a move whose mover never reports at all (its DONE never comes) is given up by the
    directory past move_stale_s: its source stays the main copy and is no longer pinned (core move_stale_released)."""
    with fake_time() as clock:
        _nobody_reports(clock)


def _nobody_reports(fake_clock):
    d = H.world("dep", fake_clock, H.DEADLINE)
    for r in d.ranks.values():
        send = r.ch.send
        r.ch.send = lambda m, send=send: None if m.get("t") == P.DONE and int(m.get("id", -1)) >= 0 else send(m)
    H.fill(d)
    opened = list(d.svc.moves)  # (the generation GPU's spills: never reported)
    assert opened and H.pinned(d, None) > 0
    H.advance(d, fake_clock, d.svc.core.pc.move_stale_s + 10.0)
    core = d.svc.core
    assert core.counters["move_stale_released"] >= len(opened) and H.pinned(d, None) == 0
    assert not any(d.svc.moves[m][0].id in core.moves for m in opened)
    d.check()
