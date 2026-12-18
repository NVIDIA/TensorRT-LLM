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
"""The hold valve (kv_pool/directory.py, pull modes): a generation rank holds for the pool the pages of its ended
decodes that have not landed; past its budget -- min(hold_share of its FA pool, its pull rate P x hold_s) -- its next
hand-offs go inclusive: at the bind the context rank writes the host copy (fa_write), at a hand-off nothing moves, so
the rank frees at decode end. The stats line shows each rank's held bytes, budget, p50 / p99, the wait from a decode's
end to its chain's first pull and the pulls in flight too long."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import FP, GEN_SOURCE, Pool, chain, kp

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = 1 << 30


def pool(**options) -> Pool:
    """Pull mode, m0's mover pulling, the instance quiet the whole time (a wall clock that stands still at the start
    of its quiet part): no pull goes out, what a rank owns stays held; P = 1 MiB/s, so the rate term of the budget is
    2 MiB (2 FA pages here)."""
    options.setdefault("quiet_period_s", 100.0)
    options.setdefault("quiet_s", 99.0)
    options.setdefault("precopy_gibps", MIB / GIB)
    options.setdefault("gen_writeback", "pull")
    options.setdefault("pullers", ("m0",))
    return Pool(wall=lambda: 5000.0, **options)


def handed(p: Pool, rid: str, n: int = 8, gen: int = 0, base: bytes = b"") -> bytes:
    c = chain(rid, n, base)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    return c


def ended(p: Pool, rid: str, n: int = 8, gen: int = 0) -> None:
    p.gen_end(rid, gen=gen, generation=3, pages={"1": list(range(100, 100 + n))})


def hold(p: Pool, rank: int = 0) -> dict:
    return p.d.stats()["hold"][f"g/{rank}"]


def test_a_rank_holds_only_what_its_ended_decodes_own_and_have_not_landed():
    p = pool()
    handed(p, "r1")
    assert hold(p)["held_bytes"] == 0  # decoding: its pages are in use anyway
    ended(p, "r1")
    h = hold(p)
    assert h["held_bytes"] == 8 * p.d.fa_page_bytes and h["budget_bytes"] == 2 * MIB and h["over"]
    p.lost("r1")
    assert hold(p)["held_bytes"] == 0 and not hold(p)["over"]


def test_past_its_budget_the_next_binds_have_the_context_rank_write_the_host_copy():
    """r1's ended decode holds 8 MiB on rank 0, past its 2 MiB: r2's bind is predicted inclusive -- its context rank
    writes the new blocks (fa_write) and nothing moves -- so rank 1 owns nothing of r2 and frees at decode end."""
    p = pool()
    handed(p, "r1")
    ended(p, "r1")
    c2 = chain("r2", 8)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 0, max_new=1)
    assert b["fa_write"], b
    assert (
        p.d.counts["sel_hold_predicted_chains"] == 1
        and p.d.counts["sel_predicted_inclusive_chains"] == 1
    )
    p.sign("r2", c2, 0, 8)
    p.win("r2", b["write"])
    for t in b["fa_write"]:
        p.send({"op": "copied", "peer": "ctx0", "rid": "r2", "tasks": [t[0]]})
        p.land(t[0])
    p.handoff("r2", c2, 0, gen=1)
    ended(p, "r2", gen=1)
    assert (
        hold(p, 1)["held_bytes"] == 0 and p.d.counts.get("sel_release_chains") == 1
    )  # (r1's alone)


def test_pull_lazy_holds_by_design_so_the_valve_stays_out():
    """pull_lazy keeps finished chains on their ranks until the rank is short of room: 8 MiB held past the 2 MiB
    budget is no reason for the next bind to be inclusive there."""
    p = pool(gen_writeback="pull_lazy")
    handed(p, "r1")
    ended(p, "r1")
    assert hold(p)["held_bytes"] == 8 * p.d.fa_page_bytes and not hold(p)["over"]
    p.lookup("r2", chain("r2", 8))
    b, _ = p.bind("r2", 0, max_new=1)
    assert not b.get("fa_write") and not p.d.counts.get("sel_hold_predicted_chains")


@pytest.mark.parametrize("valve", [True, False])
def test_a_rank_over_its_budget_at_the_hand_off_moves_nothing(valve):
    """r2 is bound while no rank holds anything (a candidate), then rank 0 goes over before r2's hand-off: nothing of
    r2's resumed prefix moves (sel_hold_chains), its new blocks are the rank's, late. The valve off: it is exclusive."""
    p = pool(hold_valve=valve)
    c1 = chain("s", 8)
    p.prefill(
        "r0", c1, mode="copy"
    )  # [0, 8) on the host (its context rank wrote it): a prefix r2 resumes, and
    p.handoff("r0", c1, 0)  # would move
    p.gen_end("r0")
    c2 = chain("s", 16, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8, max_new=1)
    assert not b.get("fa_write")
    handed(p, "r1")
    ended(p, "r1")
    p.load_done("r2", b["grant"])
    p.sign("r2", c2, 8, 8)
    p.win("r2", b["write"])
    p.handoff("r2", c2, 8)
    if valve:  # (r1's hand-off was exclusive)
        assert p.d.counts["sel_hold_chains"] == 1 and p.d.counts.get("sel_release_chains") == 1
        assert p.seg(c2, 0).owner == kp.HOST  # the resumed prefix stayed on the host
    else:
        assert not p.d.counts.get("sel_hold_chains") and p.d.counts["sel_release_chains"] == 2


def test_the_budget_is_the_smaller_of_the_fa_pool_share_and_the_pull_rate():
    """With a rank's hello naming its FA pool (fa_pool_pages): min(hold_share of it, P x hold_s)."""
    p = pool(precopy_gibps=1.0)
    page = p.d.fa_page_bytes
    assert hold(p)["budget_bytes"] == 2 * GIB  # (no pool size: the rate term)
    p.ask(
        {
            "op": "hello",
            "peer": "gen0",
            "role": "gen",
            "machine": "m1",
            "instance": "g",
            "rank": 0,
            "numa": 0,
            "fingerprint": FP,
            "gen_source": GEN_SOURCE,
            "fa_pool_pages": 1000,
        }
    )
    assert hold(p)["budget_bytes"] == int(0.1 * 1000 * page)
    p.ask(
        {
            "op": "hello",
            "peer": "gen1",
            "role": "gen",
            "machine": "m1",
            "instance": "g",
            "rank": 1,
            "numa": 0,
            "fingerprint": FP,
            "gen_source": GEN_SOURCE,
            "fa_pool_pages": 10**9,
        }
    )
    assert hold(p, 1)["budget_bytes"] == 2 * GIB


def test_the_stats_line_shows_held_percentiles_the_first_pull_wait_and_old_pulls():
    p = pool(quiet_s=0.0, precopy_gibps=1.0, pull_old_s=1.0)
    handed(p, "r1")
    p.tick(0.5)
    ended(p, "r1")
    p.tick(0.5)
    p.tick(1.5)  # (a held sample a second)
    st = p.d.stats()
    assert st["pull_wait_s"]["n"] == 1 and st["pull_wait_s"]["p99"] is not None
    assert st["pull_old"] == {"g/0": 2}  # its two pulls, in flight 1.5 s now
    h = st["hold"]["g/0"]
    assert h["p50"] is not None and h["p99"] >= h["p50"] >= 0


def test_a_chain_that_waits_for_room_for_all_of_it_shows_that_wait():
    """No destination has room for r1's chain, whole (I31): it waits, held, and the stats line shows it waiting and
    for how long; once room comes, its first pull is placed and its wait is one sample of pull_resv_wait_s."""
    p = pool(quiet_s=0.0, precopy_gibps=1.0)
    handed(p, "r1")
    real = p.d._alloc
    p.d._alloc = lambda *args, **kw: None  # (nowhere: every destination full, nothing evictable)
    ended(p, "r1")
    st = p.d.stats()["pull_resv_wait_s"]
    assert (
        st["n"] == 0
        and st["waiting"] == 1
        and st["oldest_s"] == 0.0
        and p.d.counts["pull_chain_waits"] == 1
    )
    p.tick(3.0)
    assert p.d.stats()["pull_resv_wait_s"]["oldest_s"] == pytest.approx(3.0)
    p.d._alloc = real
    p.tick(1.0)
    st = p.d.stats()["pull_resv_wait_s"]
    assert (
        st["n"] == 1
        and st["p99"] == pytest.approx(4.0)
        and st["waiting"] == 0
        and st["oldest_s"] is None
    )
    assert p.d.stats()["pull_wait_s"]["p99"] == pytest.approx(
        4.0
    )  # (its first pull: 4 s after its decode ended)


def test_a_lower_pull_rate_puts_a_rank_over_a_budget_it_was_under():
    """The budget follows P: 8 MiB held is under 2 GiB/s x 2 s, and over once the tax loop has taken P to
    1 MiB/s (the valve's set of ranks over their budget is kept on every change: P's too)."""
    p = pool(precopy_gibps=2.0)
    handed(p, "r1")
    ended(p, "r1")
    assert not hold(p)["over"]
    st = p.d._state("g")
    st["windows"] = {w: {0: (0.0110, 0.0100), 1: (0.0110, 0.0100)} for w in range(10)}  # a 10 % tax
    p.d.budget_min_gibps = MIB / GIB
    for _ in range(80):
        p.tick(p.d.tax_every_s)
    assert st["B"] == MIB and hold(p)["over"] and p.d._over == {("g", 0)}


def test_one_hot_rank_alone_does_not_make_every_bind_inclusive():
    """Rank 0 holds 3 MiB, past its 2 MiB; all ranks together hold 3 MiB, under their 4 MiB: binds stay candidates
    (a bind does not know its rank -- one hot rank must not make every chain a duplicate). A hand-off to rank 0 is
    inclusive (nothing moves), one to rank 1 exclusive; and once the ranks together are over, every bind is
    inclusive. The stats line: each rank's and all ranks' held bytes, the inclusive share."""
    p = pool()
    handed(p, "r1", n=3)
    ended(p, "r1", n=3)
    assert hold(p)["over"] and not p.d.stats()["hold_total"]["over"]
    for rid, gen in (("r2", 0), ("r3", 1)):
        c = chain(rid, 4)
        p.lookup(rid, c)
        b, _ = p.bind(rid, 0, max_new=1)
        assert not b.get("fa_write")
        p.sign(rid, c, 0, 4)
        p.win(rid, b["write"])
        p.handoff(rid, c, 0, gen=gen)
    assert (
        p.d.counts["sel_hold_chains"] == 1 and p.d.counts["sel_release_chains"] == 2
    )  # (r1's and r3's)
    assert not p.d.counts.get("sel_hold_predicted_chains")
    ended(p, "r3", n=4, gen=1)  # 3 + 4 MiB held now: past the 4 MiB of both
    st = p.d.stats()
    assert st["hold_total"]["held_bytes"] == 7 * MIB and st["hold_total"]["budget_bytes"] == 4 * MIB
    assert st["hold_total"]["over"]
    p.lookup("r4", chain("r4", 4))
    b, _ = p.bind("r4", 0, max_new=1)
    assert b["fa_write"] and p.d.counts["sel_hold_predicted_chains"] == 1
    assert (
        p.d.stats()["sel_inclusive_share"] == 0.5
    )  # (r2 at its hand-off, r4 at its bind; r1 and r3 exclusive)


@pytest.mark.parametrize("committed", [True, False])
def test_what_is_committed_triggers_the_valve_before_the_decodes_end(committed):
    """`hold_committed`: r1 decoding on rank 0 (1 MiB owned, nothing held yet) and r2 bound a candidate (2 MiB
    private, not handed off: 1 + 2 MiB with its own, within the 4 MiB of both budgets) commit 3 MiB; r3's bind, its
    own 2 MiB with them past the budgets, is inclusive though nothing is held (sel_hold_committed_chains / _bytes).
    Off (the default): held alone, r3 is a candidate."""
    p = pool(hold_committed=committed)
    handed(p, "r1", n=1)
    c2 = chain("r2", 2)
    p.lookup("r2", c2)
    b2, _ = p.bind("r2", 0, max_new=1)
    assert not b2.get("fa_write") and p.d._bound_private == 2 * MIB
    st = p.d.stats()["hold_total"]
    assert st["held_bytes"] == 0 and st["committed_bytes"] == 3 * MIB and not st["committed_over"]
    c3 = chain("r3", 2)
    p.lookup("r3", c3)
    b3, _ = p.bind("r3", 0, max_new=1)
    assert bool(b3.get("fa_write")) == committed
    assert p.d.counts.get("sel_hold_committed_chains", 0) == int(committed)
    assert p.d.counts.get("sel_hold_committed_bytes", 0) == (2 * MIB if committed else 0)
    p.sign("r2", c2, 0, 2)
    p.win("r2", b2["write"])
    p.handoff("r2", c2, 0, gen=1)  # its private bytes are rank 1's backlog now
    assert p.d._bound_private == (0 if committed else 2 * MIB) and p.d._committed() == 3 * MIB + (
        0 if committed else 2 * MIB
    )


def test_a_candidate_that_goes_before_its_hand_off_commits_nothing_more():
    p = pool(hold_committed=True)
    c2 = chain("r2", 4)
    p.lookup("r2", c2)
    p.bind("r2", 0, max_new=1)
    assert p.d._bound_private == 4 * MIB
    p.lost("r2", side="ctx", peer="ctx0")
    assert p.d._bound_private == 0 and p.d._committed() == 0
