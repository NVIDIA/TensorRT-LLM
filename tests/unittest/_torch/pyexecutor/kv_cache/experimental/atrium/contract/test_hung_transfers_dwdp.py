"""Contract: a DWDP-shaped deployment (single-GPU context servers, a DEP16 generation server; the reference's capability
records, caps.CLASSES C2 / C3) with a context node whose incoming transfers never end (hung_transfers.py). The gap is
layout-independent. In the replay's dwdp-ctx set."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
import hung_transfers as H  # noqa: E402
from conftest import fake_time  # noqa: E402  (the replay calls these scenarios without fixtures)


def test_dwdp_a_node_whose_reads_hang_stalls_the_pool_without_the_deadline():
    with fake_time() as clock:
        H.check_without_deadline(H.run("dwdp", clock, 0.0))


def test_dwdp_the_deadline_contains_a_node_whose_reads_hang():
    with fake_time() as clock:
        H.check_with_deadline(H.run("dwdp", clock, H.DEADLINE))
