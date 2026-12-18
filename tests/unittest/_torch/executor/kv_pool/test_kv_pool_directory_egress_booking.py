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
"""kv_pool on CPU: a bind books its whole gen-held range on the ranks' egress (T1', T2').

A chain held on a gen rank is read where it is, through that GPU's egress bucket (16 GB/s, 256 MiB
banked). A bind took what the bucket held and answered `wait` past it -- 256 blocks a round trip --, the context
rank came back no sooner than retry_s (20 ms) and gave up after bind_wait_s (2.0 s): ~20 k blocks at most, so every
turn of a longer gen-held chain timed out at a multiple of 256 (block 20736 = 81 x 256), restarted, timed out again,
and recomputed after the 60 s load deadline -- a 21 GiB read (1.4 s at 16 GB/s) traded for ~680 k tokens of prefill
(~46 s). Now the bind books every gen read on its rank's egress behind the reads booked before (first come, first
served, fair across binds), grants the whole range at once and says when: gen_read_at [[at_s, done_s], ...] per row,
eta_s and eta_bytes for the grant; a grant returned unread gives its booking back."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kd

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
RATE, BURST = 16e9, float(256 << 20)  # a gen egress: 16 GB/s, 256 MiB banked


def pool() -> Pool:
    return Pool(segment_blocks=32, gen_egress_bps=RATE, gen_egress_burst=BURST, debug=False)


def on_gen(p: Pool, rid: str, n: int, gen: int = 0) -> bytes:
    """A chain of `n` blocks whose decode ended on gen rank `gen`, nothing landed, every block signed: readable
    there."""
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen, generation=7, pages={"1": list(range(100, 100 + n))})
    return c


def ctx_load(
    p: Pool, rid: str, hit: int, budget_s: float = 2.0, retry_s: float = 0.02, rtt_s: float = 0.002
):
    """The context rank's bind loop as older code ran it: a `wait` is asked again from its
    block after max(retry_s, its wait), and the whole bind gives up past budget_s. ("loaded", seconds, answers) or
    ("timeout", the block it waited at, answers)."""
    t0, frm, answers = p.t, 0, []
    while True:
        b, _ = p.bind(rid, hit, **{"from": frm})
        answers.append(b)
        if b.get("wait") is None:
            return "loaded", p.t - t0, answers
        first, wait_s = b["wait"][:2]
        if p.t - t0 >= budget_s:
            return "timeout", first, answers
        p.t += max(retry_s, min(wait_s, t0 + budget_s - p.t)) + rtt_s
        frm = first


def test_a_long_gen_held_chain_is_bound_whole_with_its_schedule():
    """T1': a 28,000-block chain held on gen rank 0 (28 GiB at 1 MiB a block). On older code the bind loop times out
    near a multiple of 256 blocks; now one answer grants it all, its rows scheduled back to back
    at the rank's rate, eta_s its bytes over the rate (less what the bucket held)."""
    p = pool()
    n = 28000
    c = on_gen(p, "r1", n)
    p.lookup("r2", chain("r1", n + 4, c))
    how, took, answers = ctx_load(p, "r2", n)
    assert how == "loaded", f"the bind gave up at block {took} after {len(answers)} answers"
    b = answers[0]
    assert len(answers) == 1 and b["status"] == "ok" and b["wait"] is None
    assert sum(r[1] for r in b["gen_reads"]) == n
    total = n * MIB
    assert b["eta_bytes"] == total and b["eta_s"] == pytest.approx((total - BURST) / RATE, rel=1e-6)
    at = b["gen_read_at"]
    assert len(at) == len(b["gen_reads"]) and at[0][0] == 0.0
    assert all(x[0] <= x[1] for x in at) and all(
        at[i][1] <= at[i + 1][1] for i in range(len(at) - 1)
    )
    assert (
        p.d.counts.get("gen_egress_waits", 0) == 0
        and p.d.counts["gen_egress_booked_bytes"] == total
    )


def test_requests_sharing_one_ranks_egress_are_served_in_turn_each_with_its_own_eta():
    """T2': four chains of 4,000 blocks held on one gen rank, bound one after another: each granted at once, the
    later ones' rows starting later -- first come, first served --, every eta within the scaled deadline (all the
    bytes booked before it and its own, over the rate); a grant returned unread moves the next booking up."""
    p = pool()
    n, k = 4000, 4
    chains = [on_gen(p, f"r{i}", n) for i in range(k)]
    etas = []
    for i, c in enumerate(chains):
        p.lookup(f"q{i}", chain(f"r{i}", n + 4, c))
        b, _ = p.bind(f"q{i}", n)
        assert b["status"] == "ok" and b["wait"] is None and sum(r[1] for r in b["gen_reads"]) == n
        etas.append(b["eta_s"])
        assert (
            b["eta_s"] <= ((i + 1) * n * MIB - BURST) / RATE + 1e-6
        )  # (scaled deadline; the answer's 1 us)
        if i:
            assert b["gen_read_at"][0][0] > 0.0  # (behind the ones booked before it)
    assert etas == sorted(etas) and etas[-1] == pytest.approx(
        (k * n * MIB - BURST) / RATE, rel=1e-6
    )
    # the third request gives its grant back unread (a load given up): the next booking moves up by its bytes
    g3 = p.d.reqs["q2"].grants
    gid = next(iter(g3))
    p.send({"op": "load_done", "peer": "ctx0", "rid": "q2", "grant": gid, "used": []})
    assert p.d.counts["gen_egress_refunded_bytes"] == n * MIB
    c5 = on_gen(p, "r5", n)
    p.lookup("q5", chain("r5", n + 4, c5))
    b5, _ = p.bind("q5", n)
    assert b5["eta_s"] == pytest.approx(
        etas[-1], rel=1e-6
    )  # (q2's bytes given back: q5 ends where q3 does)


def test_a_restart_binds_again_from_the_same_booking_cost():
    """The context rank gives a grant back and binds again (a restart): it is booked again once, not on top."""
    p = pool()
    n = 6000
    c = on_gen(p, "r1", n)
    p.lookup("r2", chain("r1", n + 4, c))
    b1, _ = p.bind("r2", n)
    p.send({"op": "load_done", "peer": "ctx0", "rid": "r2", "grant": b1["grant"], "used": []})
    b2, _ = p.bind("r2", n)
    assert b2["eta_s"] == pytest.approx(b1["eta_s"], rel=1e-6)


def test_the_bucket_books_in_turn_and_takes_a_refund_back():
    clock = [0.0]
    e = kd.GenEgress(1e8, 10 * MIB, lambda: clock[0])
    assert e.reserve("g/0", 4 * MIB) == (0.0, 0.0)  # (in the bucket)
    at, done = e.reserve(
        "g/0", 20 * MIB
    )  # 6 MiB left: its first 10 MiB once 4 more came, all of it after 14
    assert at == pytest.approx(4 * MIB / 1e8) and done == pytest.approx(14 * MIB / 1e8)
    at2, done2 = e.reserve("g/0", MIB)  # behind it
    assert at2 == pytest.approx(15 * MIB / 1e8) and done2 == pytest.approx(15 * MIB / 1e8)
    e.refund("g/0", 20 * MIB)  # -15 MiB + 20: 5 MiB in the bucket again
    assert e.level("g/0") == pytest.approx(5 * MIB) and e.reserve("g/0", MIB) == (0.0, 0.0)
    assert kd.GenEgress(0, MIB, lambda: 0.0).reserve("g/0", 1 << 40) == (0.0, 0.0)
