# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unreadable sources (kv_pool/directory.py; a context rank's load_done `unreadable` rows, sent with
TRTLLM_KV_POOL_LOAD_LIVENESS=1 on the context ranks): a source a load could not read -- a generation rank's HBM, a
lender's lent pages, a device arena -- has the blocks the load named there lost (unbound, never bound again: their
units void, the rank told to release them) and is quarantined: no lookup or bind names it (I84) for
source_quarantine_s, doubled at each report again; past its hold a bind may read it again (a probe), and a clean read
-- or a pull of that rank that landed -- ends it. The stats line shows the reports, the lost bytes and the sources
quarantined now."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only


def on_gen(p: Pool, rid: str, n: int = 8, gen: int = 0, base: bytes = b"") -> bytes:
    """A chain whose decode ended on its gen rank, nothing landed (pull mode, no puller: it stays held there)."""
    c = chain(rid, n, base)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=7, pages={"1": list(range(100, 100 + n))})
    return c


def pool(**options) -> Pool:
    """d2h (the default): a chain on gen not landed is read where it is (its gen_end named the pages)."""
    return Pool(**options)


def read_from_gen(p: Pool, rid: str, c: bytes, n: int):
    """`rid` continues chain `c`: its bind reads the first `n` blocks where they are, on the gen rank."""
    c2 = chain(rid, n + 4, c)
    a = p.lookup(rid, c2)
    b, _ = p.bind(rid, a["resume"])
    return c2, a, b


def released(p: Pool, rid: str, dest: str = "gen0"):
    return [
        row
        for d, m, _ in p.box
        if d == dest and m["op"] == "landed" and m["rid"] == rid
        for row in m["tasks"]
    ]


def test_an_unreadable_gen_source_loses_the_blocks_named_and_is_quarantined():
    p = pool()
    c1 = on_gen(p, "r1")
    _, a, b = read_from_gen(p, "r2", c1, 8)
    assert a["resume"] == 8 and b["gen_reads"] and b["gen_reads"][0][2:4] == ["g", 0]
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "timeout", [[0, 8]]]],
        }
    )
    c = p.d.counts
    assert (
        c["source_unreadable_reports"],
        c["quarantined_sources"],
        c["source_unreadable_lost_blocks"],
    ) == (1, 1, 8)
    assert (
        c["source_unreadable_gen_timeout"] == 1 and p.seg(c1, 0) is None and p.unit(c1, 8) is None
    )
    assert any(
        row[0] == 0 and len(row) > 5 and row[5] == "lost" for row in released(p, "r1")
    )  # (its rank releases)
    st = p.d.stats()["sources"]
    assert (
        st["now"][0]["kind"] == "gen"
        and st["now"][0]["source"] == "g/0"
        and st["lost_bytes"] == 8 << 20
    )


def test_a_quarantined_source_is_offered_to_nobody_until_its_hold_ends_then_a_clean_read_ends_it():
    p = pool(source_quarantine_s=5.0)
    c1 = on_gen(p, "r1")
    c3 = on_gen(
        p, "r3", base=chain("s3", 8)
    )  # another chain held on the same rank, not named by the report
    _, _, b = read_from_gen(p, "r2", c1, 8)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "unsafe", [[0, 8]]]],
        }
    )
    assert p.seg(c3, 0) is not None  # (not lost: only not offered)
    c4 = chain("r4", 12, c3)
    a = p.lookup("r4", c4)
    assert a["resume"] == 0 and p.d.counts["lookup_source_quarantined"] >= 1  # not offered (I84)
    b, _ = p.bind("r4", 8)
    assert not b.get("gen_reads") and p.d.counts["bind_source_quarantined"] >= 1
    p.t += 6.0  # past its hold: a probe
    p.lookup("r5", chain("r5", 12, c3))
    b5, _ = p.bind("r5", 8)
    assert b5["gen_reads"]
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r5", "grant": b5["grant"], "used": [[0, 8]]})
    assert p.d.counts["sources_unquarantined_read"] == 1 and not p.d._src_q


def test_a_failed_probe_doubles_the_hold():
    p = pool(source_quarantine_s=5.0)
    c1 = on_gen(p, "r1")
    _, _, b = read_from_gen(p, "r2", c1, 8)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "timeout", [[0, 8]]]],
        }
    )
    c3 = on_gen(p, "r3")
    p.t += 6.0
    _, _, b = read_from_gen(p, "r4", c3, 8)
    assert b["gen_reads"]  # (the probe)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r4",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "timeout", [[0, 8]]]],
        }
    )
    q = p.d._src_q[("gen", "g/0")]
    assert q["hold"] == 10.0 and q["reports"] == 2 and p.d.counts["source_quarantine_extended"] == 1


def test_a_pull_of_the_rank_that_lands_ends_its_quarantine():
    """The mover's own read of that rank's HBM worked: readable again."""
    p = pool(gen_writeback="pull", pullers=("m0",), quiet_s=0.0)
    c1 = on_gen(p, "r1")
    _, _, b = read_from_gen(p, "r2", c1, 8)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "timeout", [[0, 8]]]],
        }
    )
    assert ("gen", "g/0") in p.d._src_q
    on_gen(p, "r3")
    p.tick(0.1)
    orders = [m for d, m, _ in p.box if d == "mv:m0" and m["op"] == "pull" and m["rid"] == "r3"]
    assert orders
    o = orders[0]
    p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": o["task"],
            "rid": o["rid"],
            "version": o["version"],
            "group": o["group"],
            "pages": len(o["pages"]),
            "pull": "read",
            "ok": True,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": "m0",
        }
    )
    assert (
        p.d.counts["pull_landed"] >= 1
        and p.d.counts["sources_unquarantined_pull"] == 1
        and not p.d._src_q
    )


@pytest.mark.parametrize("ablate", [(), ("I84",)])
def test_ablated_the_quarantine_leaves_the_source_offered(ablate):
    p = pool(ablate=ablate)
    c1 = on_gen(p, "r1")
    c3 = on_gen(p, "r3", base=chain("s3", 8))
    _, _, b = read_from_gen(p, "r2", c1, 8)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [],
            "unreadable": [["gen", "g/0", "timeout", [[0, 8]]]],
        }
    )
    a = p.lookup("r4", chain("r4", 12, c3))
    assert a["resume"] == (8 if ablate else 0)


def test_malformed_rows_are_counted_and_dropped_and_a_report_without_rows_changes_nothing():
    p = pool()
    c1 = on_gen(p, "r1")
    _, _, b = read_from_gen(p, "r2", c1, 8)
    p.send(
        {
            "op": "load_done",
            "peer": "ctx0",
            "rid": "r2",
            "grant": b["grant"],
            "used": [[0, 8]],
            "unreadable": [["disk", "g/0", "timeout", [[0, 8]]], ["gen"]],
        }
    )
    assert p.d.counts["unreadable_rows_bad"] == 2 and not p.d._src_q and p.seg(c1, 0) is not None
    assert "sources" not in p.d.stats()


def test_the_three_kinds_name_their_sources():
    p = pool()
    c1 = on_gen(p, "r1")
    s = p.seg(c1, 0)
    assert p.d._seg_source(s) == ("gen", "g/0")
    p.d._src_q[("device", "m0/65536")] = {
        "since": p.t,
        "hold": 30.0,
        "until": p.t + 30.0,
        "reports": 1,
    }
    assert p.d._quarantined_src("device", "m0/65536") and not p.d._quarantined_src("victim", "g/1")
    assert kp is not None
