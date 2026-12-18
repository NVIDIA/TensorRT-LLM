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
"""kv_pool on CPU: the stats line's interval timing (msg_us {p99, max, max_iv, n, s}, protocol.py's stats note).

max (since the start) and p99 (the last 4096) cannot tell a judged window from the start-up before it: a 1 s pack at
the start stays the max of every later line. Each line now carries its interval's max_iv, n and s -- since the line
before it, reset by every stats line and by nothing else -- so a readout judges exactly the lines of its window: the
lines' n and s add up to the process's own count and seconds (Directory.cpu)."""

__extra_import_path__ = ["."]

import json
import math

import pytest
from directory_fakes import FP, Pool, chain, export, kd

pytestmark = pytest.mark.cpu_only

PREFIX = "[kv-pool directory] "


def line_of(d) -> dict:
    text = d.stats_line()
    assert text.startswith(PREFIX)
    return json.loads(text[len(PREFIX) :])


def sliced_line_of(d, between=None) -> dict:
    """A stats line in parts (stats_sliced), `between()` run after every part (inputs handled while it is on its
    way)."""
    assert d.stats_begin()
    text = None
    while text is None:
        text = d.stats_step(0.0)
        if text is None and between is not None:
            between()
    return json.loads(text[len(PREFIX) :])


def totals(lines, op):
    rows = [ln["msg_us"].get(op) or {"n": 0, "s": 0.0} for ln in lines]
    return sum(r["n"] for r in rows), math.fsum(r["s"] for r in rows)


def test_max_iv_resets_at_every_stats_line_and_only_there():
    """A peak in interval k is in line k alone; a line whose interval had none of that type lists it with zeros (not
    left out); a look at the stats (`stats()`) resets nothing. max and p99 are as before."""
    p = Pool(debug=False)
    for i in range(3):
        p.lookup(f"a{i}", chain(f"a{i}", 4))
    lines = [line_of(p.d)]
    p.lookup("b0", chain("b0", 4))
    p.d._took("lookup", 0.25)  # the peak: interval 2 (a lookup that took 250 ms)
    p.lookup("b1", chain("b1", 4))
    look = p.d.stats()["msg_us"]["lookup"]
    assert (
        look["max_iv"] == 250000.0 and look["n"] == 3
    )  # (a look: the running interval, nothing reset)
    lines.append(line_of(p.d))
    lines.append(line_of(p.d))  # nothing came between: zeros
    p.lookup("c0", chain("c0", 4))
    lines.append(line_of(p.d))
    lk = [ln["msg_us"]["lookup"] for ln in lines]
    assert [x["n"] for x in lk] == [3, 3, 0, 1]
    assert lk[1]["max_iv"] == 250000.0 and all(
        x["max_iv"] < 250000.0 for i, x in enumerate(lk) if i != 1
    )
    assert (
        lk[2] == dict(lk[2], max_iv=0.0, n=0, s=0.0) and lk[2]["max"] == 250000.0
    )  # (max: since the start)
    assert lk[0]["max"] < 250000.0 and lk[3]["max"] == 250000.0 and lk[3]["p99"] is not None
    assert set(lk[0]) == {"p99", "max", "max_iv", "n", "s"}


def test_the_lines_add_up_to_the_process_totals_at_once_and_in_parts():
    """Over every line, n and s per type are the process's own count and seconds (Directory.cpu): s to floating-point
    rounding only. Sliced lines too, with inputs handled between their parts -- each input in exactly one line."""
    for sliced in (False, True):
        p = Pool(debug=False, stats_sliced=sliced)
        lines, k = [], [0]

        def more():
            k[0] += 1
            p.lookup(f"m{k[0]}", chain(f"m{k[0]}", 3))

        for round_ in range(6):
            for i in range(round_ + 1):
                p.turn(f"r{round_}-{i}", chain(f"r{round_}-{i}", 8))
            p.tick(0.1)
            lines.append(sliced_line_of(p.d, more) if sliced else line_of(p.d))
        assert k[0] > 0 or not sliced
        lines.append(
            sliced_line_of(p.d) if sliced else line_of(p.d)
        )  # (what came during the last one)
        assert p.d._iv == {}  # nothing after the last line: the lines hold it all
        for op, (n_all, s_all) in p.d.cpu.items():
            n, s = totals(lines, op)
            assert n == n_all and math.isclose(s, s_all, rel_tol=1e-12, abs_tol=1e-15), (
                sliced,
                op,
                n,
                n_all,
            )
        assert {"lookup", "bind", "tick"} <= set(p.d.cpu)


class Link:
    """A connection's socket that takes everything at once."""

    def send(self, buf) -> int:
        return len(buf)

    def shutdown(self, how) -> None:
        pass

    def close(self) -> None:
        pass


def test_encode_and_send_carry_their_interval_too():
    d = kd.Directory(FP, segment_blocks=4)
    server = kd.DirectoryServer(d, "127.0.0.1", 0, log=lambda line: None, stats_s=3600.0)
    try:
        lines = []
        for i in range(4):
            c = kd._Conn(Link(), f"mv{i}")
            server._conns[c.peer] = c
            server._handle_frame(
                c,
                {
                    "op": "hello",
                    "seq": 1,
                    "peer": c.peer,
                    "role": "mover",
                    "machine": f"m{i}",
                    "fingerprint": FP,
                    "export": export(f"m{i}", 2, 64),
                },
                b"",
            )
            lines.append(line_of(d))
        lines.append(line_of(d))
        for op in ("encode", "send"):
            per = [ln["msg_us"][op] for ln in lines]
            assert [x["n"] > 0 for x in per] == [True] * 4 + [False] and per[-1]["max_iv"] == 0.0
            n, s = totals(lines, op)
            assert n == d.cpu[op][0] and math.isclose(s, d.cpu[op][1], rel_tol=1e-12, abs_tol=1e-15)
    finally:
        server.close()
