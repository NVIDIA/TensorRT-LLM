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
"""kv_pool on CPU: a bind's `wait` says what its block waits for and whether that has an ETA -- [first, wait_s,
reason, no_eta].

The context rank's timeline names the reason of a wait that timed out, so a readout tells the gen egress (
booked now, never a wait) from a chain moved off its rank (landing_gen) and the rest. reason: landing_ctx (a
context rank's own write not landed), landing_gen (on a generation rank, its gen_end not in: no readable copy), sig
(its writer's signature not in), window (the end's window not landed). no_eta: nothing of it is on its way -- no
pre-copy, pull or window write (wait_s a guess): the context rank's cost rule may bind again clamped at `first`
instead (a lookup with max_end there), answered ok up to there at once."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only


def test_landing_gen_a_chain_handed_off_its_gen_end_not_in():
    p = Pool()
    c = chain("r1", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)  # on gen0 now, no gen_end: no readable copy
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["status"] == "wait" and b["wait"][0] == 0 and b["wait"][2:] == ["landing_gen", True]
    assert b["eta_s"] == b["wait"][1] and p.d.counts["bind_no_eta_waits"] == 1


def test_landing_ctx_a_context_ranks_own_write_not_landed():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0, mode="copy")  # copy mode: the context rank writes [0, 8) into its arena
    assert b1["fa_write"]
    p.sign("r1", c, 0, 8)
    p.win("r1", b1["write"])
    p.handoff("r1", c, 0)  # (its FA writes not copied yet: still landing)
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["status"] == "wait" and b["wait"][2:] == ["landing_ctx", False], b[
        "wait"
    ]  # (its write: a task)
    assert b["eta_s"] == b["wait"][1] == p.d.plan_eta_s


def test_sig_a_gen_held_chain_whose_writer_signature_is_not_in():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0)
    p.win("r1", b1["write"])
    p.handoff("r1", c, 0)
    p.gen_end("r1", 0, generation=7, pages={"1": list(range(100, 108))})
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert (
        b["status"] == "wait"
        and b["wait"] == [0, p.d.sig_eta_s, "sig", True]
        and b["eta_s"] == b["wait"][1]
    )


def test_window_an_ends_window_not_landed():
    p = Pool()
    c = chain("r1", 8)
    p.lookup("r1", c)
    b1, _ = p.bind("r1", 0)
    p.sign("r1", c, 0, 8)  # its window's write target given, never written
    p.handoff("r1", c, 0)
    p.land_all("r1")
    p.gen_end("r1")
    p.lookup("r2", chain("r1", 12, c))
    b, _ = p.bind("r2", 8)
    assert b["wait"] is not None and b["wait"][2:] == ["window", False], (
        b
    )  # (its write target given: a task)
    assert b["eta_s"] == b["wait"][1] == p.d.win_eta_s  # (its host reads: no egress booking)


def test_a_no_eta_wait_then_a_bind_clamped_at_its_cut_is_answered_ok_there_at_once():
    """r1's chain [0, 8) ended on gen0, readable there; r2 continued it to 12 and is decoding on gen1 (its gen_end not
    in: [8, 12) has no readable copy and nothing of it on its way). r3 continues r2: its bind at 12 is granted
    [0, 8) and waits at 8, landing_gen, no_eta (no window: not at its end). Its context rank gives that grant back
    and binds again clamped at the cut -- a lookup with max_end 8, a bind at its resume --: ok at 8 at once, [0, 8)
    read from gen0 and r1's window, no wait (it computes [8, 16) itself)."""
    p = Pool()
    c1 = chain("r1", 8)
    p.lookup("r1", c1)
    b1, _ = p.bind("r1", 0)
    p.win("r1", b1["write"])
    p.sign("r1", c1, 0, 8)
    p.handoff("r1", c1, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(100, 108))})
    c2 = chain("r1", 12, c1)
    p.prefill("r2", c2, hit=8)
    p.handoff("r2", c2, 8, gen=1)
    c3 = chain("r1", 16, c2)
    look = p.lookup("r3", c3)
    assert (look["resume"], look["ready"], look["no_eta"]) == (
        12,
        8,
        True,
    )  # ([8, 12): nothing on its way)
    b, _ = p.bind("r3", 12)
    assert b["status"] == "ok" and b["wait"][0] == 8 and b["wait"][2:] == ["landing_gen", True], b[
        "wait"
    ]
    assert b["win"] is None and [(r[0], r[1], r[3]) for r in b["gen_reads"]] == [(0, 8, 0)]
    p.send(
        {"op": "load_done", "peer": "ctx0", "rid": "r3", "grant": b["grant"], "used": []}
    )  # (given back)
    look = p.ask({"op": "lookup", "peer": "ctx0", "rid": "r3", "max_end": b["wait"][0]}, c3)[0]
    assert (look["resume"], look["ready"], look["no_eta"]) == (8, 8, False)
    b, _ = p.bind("r3", look["resume"])
    assert b["status"] == "ok" and b["wait"] is None and b["hit"] == 8 and b["win"] is not None, b
    assert [(r[0], r[1], r[3]) for r in b["gen_reads"]] == [(0, 8, 0)]


def test_the_lookup_says_no_eta_only_when_nothing_past_ready_is_on_its_way():
    """r1's chain on gen0 not landed, its gen_end not in: past ready (0) nothing is on its way -- no_eta. Once its
    rank's plan made pre-copy tasks of it, the landing has an ETA: no_eta false (wait_s plan_eta_s). Once readable
    (its gen_end, its sigs): ready == resume, no_eta false."""
    p = Pool()
    c = chain("r1", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0)
    look = p.lookup("r2", chain("r1", 12, c))
    assert (look["resume"], look["ready"], look["no_eta"]) == (8, 0, True)
    assert p.plan("r1")["tasks"]  # (d2h: its rank pre-copies it -- tasks on their way)
    look = p.lookup("r2", chain("r1", 12, c))
    assert (look["resume"], look["ready"], look["no_eta"]) == (8, 0, False) and look[
        "wait_s"
    ] == p.d.plan_eta_s
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(8))})
    look = p.lookup("r2", chain("r1", 12, c))
    assert (look["resume"], look["ready"], look["no_eta"], look["wait_s"]) == (8, 8, False, 0.0)


def test_a_wait_carries_its_own_eta_as_wait_s_and_a_grant_with_one_eta_s_past_its_gen_reads():
    """Pacing (the context rank binds again at the ETA, 20 ms at least): a gen-held read never
    answers wait -- it is booked on its rank's egress and granted with its schedule --, so a `wait` is only ever a
    block that is not readable yet, its wait_s that block's own ETA, the answer's eta_s the same (above: every reason).
    A grant that loads some rows and waits at a later block (r3: [0, 8) read from gen0 behind 256 MiB booked before,
    [8, 12) landing_gen): wait_s the waited block's ETA, eta_s the later of it and its gen reads' covered time -- a
    client that binds again at wait_s comes back no sooner than gen_eta_s, never at 20 ms."""
    p = Pool(gen_egress_bps=1e8, gen_egress_burst=float(1 << 20))
    c1 = chain("r1", 8)
    p.lookup("r1", c1)
    b1, _ = p.bind("r1", 0)
    p.win("r1", b1["write"])
    p.sign("r1", c1, 0, 8)
    p.handoff("r1", c1, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(100, 108))})
    p.d.egress.reserve("g/0", 256 << 20, p.t)  # (256 MiB booked on gen0 before: 2.7 s at 100 MB/s)
    c2 = chain("r1", 12, c1)
    p.prefill("r2", c2, hit=8)
    p.handoff("r2", c2, 8, gen=1)
    p.lookup("r3", chain("r1", 16, c2))
    b, _ = p.bind("r3", 12)
    assert b["status"] == "ok" and b["wait"][:1] + b["wait"][2:] == [8, "landing_gen", True], b[
        "wait"
    ]
    assert b["wait"][1] == p.d.gen_eta_s and b["gen_read_at"][0][0] > 0.0
    assert (
        b["eta_s"] == b["gen_read_at"][-1][1] > b["wait"][1]
    )  # (its gen reads covered: past the wait)
