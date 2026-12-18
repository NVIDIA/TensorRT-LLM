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
"""kv_pool/directory.py's dirty-byte budget (`keep_budget`, TRTLLM_KV_POOL_KEEP_BUDGET=1): one
book per container -- each generation rank, each context rank -- for pull's holds and pull_lazy's keeps, one test an
event:

- bind: no guess of the rank -- never inclusive for the budget; its context rank's book counts its new blocks (dirty:
  only there) and its loaded prefix (clean: the host keeps it) until the hand-off or its loss;
- moved (load-is-move): moves nothing -- the host keeps the prefix till the hand-off decides;
- hand-off: D and Q take its bytes, K its peak; the prefix moves to the rank only if its dirty bytes with the prefix
  and the delta stay within its budget B = FA - K - clean bytes in decode, else the host keeps it and the delta alone
  is the rank's;
- gen_end: the decode's pages leave the live ones (an inclusive chain's clean bytes give the budget back);
- landing: E is the landed pull bytes a second while pulls have work, else the cap;
- tick: pull mode's hold FIFO counts a leak by cause and drops at its due time;
- room: answered with the rank's pulls in flight and their expected landings (negative once overdue).
No rank pauses with the budget on (keep_flow's pause neither). The directory's debug audit (every tick) holds each
book to its requests."""

__extra_import_path__ = ["."]

import math

import pytest
from directory_fakes import Pool, chain, kd

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = 1 << 30
FA = 40  # each rank's FA pool, pages (1 MiB a page here)


def pool(**options) -> Pool:
    """Pull mode with the budget on, m0's mover pulling; P = 1 MiB/s (one page a second: E's cap), no quiet part;
    D's kernel and E's EWMA over 1000 s, K's decay over 100 s; FA pools of 40 pages."""
    options.setdefault("gen_writeback", "pull")
    options.setdefault("keep_budget", True)
    options.setdefault("quiet_s", 0.0)
    options.setdefault("precopy_gibps", MIB / GIB)
    options.setdefault("pullers", ("m0",))
    options.setdefault("keep_flow_tau_s", 1000.0)
    options.setdefault("keep_budget_tau_k_s", 100.0)
    p = Pool(wall=lambda: 5000.0, **options)
    for g in (0, 1):
        p.d.peers[f"gen{g}"]["fa_pool_pages"] = FA  # (as their hellos would name it)
    p.d._hold_budget_key = None  # (the hold valve's cached budgets: computed again with the pools)
    return p


def book(p: Pool, g: int = 0):
    return p.d._kb[("g", g)]


def view(p: Pool, g: int = 0):
    """(D, measured egress, Q, K) of rank `g` now, bytes and bytes/s."""
    return p.d._kb_view(("g", g), book(p, g), p.t)[:4]


def handed(p: Pool, rid: str, n: int, gen: int = 0, **bind) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c, max_new=1, **bind)
    p.handoff(rid, c, 0, gen=gen)
    return c


def bind_new(p: Pool, rid: str, n: int):
    c = chain(rid, n)
    p.lookup(rid, c)
    b, _ = p.bind(rid, 0, max_new=1)
    return c, b


def pulls(p: Pool):
    return [m for d, m, _ in p.box if d == "mv:m0" and m["op"] == "pull"]


def landed(p: Pool, order: dict):
    return p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": order["task"],
            "rid": order["rid"],
            "version": order["version"],
            "group": order["group"],
            "pages": len(order["pages"]),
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


def room(p: Pool, gen: int = 0):
    return p.send(
        {
            "op": "room",
            "peer": f"gen{gen}",
            "total_pages": FA,
            "free_pages": FA,
            "need_pages": 0,
            "held_finished_pages": 0,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": 0,
        }
    )


def test_a_bind_never_guesses_and_its_context_rank_s_book_holds_it_until_its_hand_off():
    """Every rank paused-worthy or past its budget makes no bind inclusive: rank 0 holds 30 dirty pages of its 40, a
    new 16-block chain is still a candidate. Its context rank's book: 16 MiB dirty (new blocks, only in its HBM) till
    the hand-off; a continuing turn's loaded prefix is clean there (the host keeps it). A request lost before its
    hand-off leaves the book."""
    p = pool()
    handed(p, "r0", 30, gen=0)
    handed(p, "r9", 30, gen=1)
    c, b = bind_new(p, "r1", 16)
    assert not b.get("fa_write") and p.d._kb_ctx == {"ctx0": [16 * MIB, 0]}
    assert p.d.reqs["r1"].ctx_dirty == 16 * MIB
    p.sign("r1", c, 0, 16)
    p.win("r1", b["write"])
    p.handoff("r1", c, 0, gen=0)
    assert p.d._kb_ctx == {} and p.d.reqs["r1"].ctx_dirty == 0
    bind_new(p, "r2", 5)
    p.lost("r2", side="ctx", peer="ctx0")
    p.tick(0.0)  # (the audit: every context book is its requests')
    assert p.d._kb_ctx == {} and not any(k.startswith("kb_bind") for k in p.d.counts)


def test_k_is_the_hand_offs_backlog_drained_at_e_and_its_decayed_peak():
    """10 pages handed at t, 10 more 4 s later: Q = 10 - 4 + 10 = 16 MiB (drained at 1 MiB/s), K = 16 MiB; 6 s later
    Q = 10 MiB and K = 16 MiB x e^(-6 / 100) -- its peak decays, it does not fall with Q."""
    p = pool()
    handed(p, "r0", 10)
    p.t += 4.0
    handed(p, "r1", 10)
    _, _, q, k = view(p)
    assert math.isclose(q, 16 * MIB) and math.isclose(k, 16 * MIB)
    p.t += 6.0
    _, _, q, k = view(p)
    assert math.isclose(q, 10 * MIB) and math.isclose(k, 16 * MIB * math.exp(-0.06))


def test_a_hand_off_past_its_rank_s_budget_moves_nothing_of_its_prefix():
    """r1's 8 blocks landed on the host; rank 1 holds 30 dirty pages of its 40 (K 30 MiB too): r2's prefix (8 pages)
    and delta (4) would pass its budget -- inclusive: the host keeps the prefix, the delta alone is the rank's."""
    p = pool()
    c1 = handed(p, "r1", 8, gen=0)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    for m in pulls(p):
        landed(p, m)
    c2 = chain("r2", 12, c1)
    p.prefill("r2", c2, max_new=1)
    handed(p, "r9", 30, gen=1)
    p.handoff("r2", c2, 8, gen=1)
    assert p.seg(c1, 0).owner == "host" and p.d.counts["kb_handoff_inclusive_chains"] == 1
    assert p.seg(chain("r2", 12, c1), 8).owner == "gen"  # (its delta: the rank's either way)


def test_an_inclusive_chain_in_decode_is_clean_and_its_gen_end_gives_the_budget_back():
    """A chain the threshold predicts inclusive: its rank owns nothing of it (dirty 0) but holds its 12 pages while it
    decodes -- clean bytes in decode, off the budget (B = 40 - K 12 - 12 = 16 MiB); its gen_end frees them (28)."""
    p = pool()
    p.d._state("g")["theta"] = 1e30  # (every chain scores under it: inclusive)
    handed(p, "r0", 12)
    b0 = book(p)
    assert p.d._kb_dirty(("g", 0)) == 0 and p.d._kb_clean_live(("g", 0), b0) == 12 * MIB
    assert p.d._kb_budget(("g", 0), b0) == 16 * MIB
    p.gen_end("r0", generation=3, pages={"1": [-1] * 12})
    assert b0.live == 0 and p.d._kb_budget(("g", 0), b0) == 28 * MIB


def test_e_is_the_landed_egress_while_the_rank_s_pulls_have_work():
    """E's EWMA and D's kernel over 10 s. r0's 7 pages end on rank 0: two pull tasks go out and none lands for 5 s --
    the pulls had work: E = 1 MiB/s x e^(-0.5), D decayed alike; no rank pauses with the budget. Both pulls land: E
    takes their 7 MiB."""
    p = pool(keep_flow_tau_s=10.0)
    handed(p, "r0", 7)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 57))})
    orders = pulls(p)
    assert len(orders) == 2 and len(book(p).eta) == 2
    p.tick(5.0)
    d, meas, _, _ = view(p)
    assert math.isclose(meas, MIB * math.exp(-0.5)) and math.isclose(d, 0.7 * MIB * math.exp(-0.5))
    handed(p, "r1", 3)
    assert not p.d._keep_paused(("g", 0)) and not any(k.startswith("kb_pause") for k in p.d.counts)
    p.t += 1.0
    for m in orders:
        landed(p, m)
    assert not book(p).eta and view(p)[1] > MIB * math.exp(-0.5)


def test_a_room_is_answered_with_the_rank_s_pulls_in_flight_and_their_expected_landings():
    """Two 4-page pulls in flight from rank 0 at 1 MiB/s: expected 4 s and 8 s after they went, each with its 0.05 s
    check; 1 s later a room is answered with 3.05 and 7.05 s, 9 s later with -4.95 and -0.95 (overdue, not landed).
    Off, a room is never answered."""
    p = pool()
    handed(p, "r0", 8)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 58))})
    p.t += 1.0
    out = room(p)
    eta = [m for d, m, _ in out if d == "gen0" and m["op"] == "room_eta"]
    assert len(eta) == 1 and [e[0] for e in eta[0]["eta"]] == ["r0", "r0"]
    assert [e[2] for e in eta[0]["eta"]] == [4, 4] and [e[3] for e in eta[0]["eta"]] == [3.05, 7.05]
    p.t += 8.0
    eta = [m for d, m, _ in room(p) if d == "gen0" and m["op"] == "room_eta"]
    assert [e[3] for e in eta[0]["eta"]] == [-4.95, -0.95]
    q = pool(keep_budget=False)
    handed(q, "r0", 8)
    assert not [m for _, m, _ in room(q) if m["op"] == "room_eta"] and not q.d._kb
    assert not any(k.startswith("kb_") for k in q.d.counts) and "keep_budget" not in q.d.stats()


def test_a_hold_that_waits_is_counted_by_cause_then_dropped_at_its_due_time():
    """Pull mode, rank 0's instance quiet 99 s of 100 (no pull goes; E's cap 1 % of P = 1 GiB/s): r0's 8 pages held,
    expected to land in 8 MiB / 10.24 MiB/s + 0.05 = 0.83 s -- a leak (queued) past 2.5 s, dropped past max(2.5 s,
    the 5 s floor): its blocks lost, the rank told to release them."""
    p = pool(precopy_gibps=1.0, quiet_period_s=100.0, quiet_s=99.0, keep_budget_hold_floor_s=5.0)
    c = handed(p, "r0", 8)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 58))})
    assert not pulls(p) and len(book(p).holds) == 1
    p.tick(2.0)
    assert not p.d.counts.get("kb_hold_leaks")
    p.tick(1.0)
    assert p.d.counts["kb_hold_leaks"] == p.d.counts["kb_hold_leaks_queued"] == 1
    p.tick(1.0)
    assert not p.d.counts.get("kb_hold_timeout_drops") and p.seg(c, 0) is not None
    p.tick(1.5)
    c_ = p.d.counts
    assert (c_["kb_hold_timeout_drops"], c_["kb_hold_timeout_drop_bytes"]) == (1, 8 * MIB)
    assert p.seg(c, 0) is None and p.unit(c, 8) is None and not book(p).holds
    rows = [r for d, m, _ in p.box if d == "gen0" and m["op"] == "landed" for r in m["tasks"]]
    assert sorted(rows) == [[0, 0, 4, False, False, "lost"], [0, 4, 4, False, False, "lost"]]


def test_a_hold_whose_pulls_are_in_flight_at_its_due_time_is_left_to_them():
    """The pulls went and nobody answers: a leak in flight; at its due time nothing is dropped (a pull's own timeout
    and max_attempts end it), the hold leaves the FIFO."""
    p = pool(
        precopy_gibps=1.0, keep_budget_hold_floor_s=5.0
    )  # (P 1 GiB/s: expected to land in 0.06 s)
    c = handed(p, "r0", 8)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 58))})
    assert len(pulls(p)) == 2
    for _ in range(6):
        p.tick(1.0)
    assert p.d.counts["kb_hold_leaks_in_flight"] == 1 and not p.d.counts.get(
        "kb_hold_timeout_drops"
    )
    assert p.seg(c, 0) is not None and not book(p).holds


def test_a_hold_that_lands_leaves_the_fifo_uncounted():
    p = pool(keep_budget_hold_floor_s=5.0)
    handed(p, "r0", 8)
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 58))})
    for m in pulls(p):
        landed(p, m)
    p.tick(10.0)
    assert not book(p).holds and not p.d.counts.get("kb_hold_leaks")


@pytest.mark.parametrize("budget", [False, True])
def test_pull_lazy_keep_flow_s_pause_is_off_with_the_budget(budget):
    """pull_lazy with keep_on_gen and keep_flow: rank 0's room says D 100 MiB/s, past 0.8 x E (1 MiB/s) -- keep_flow
    pauses its keep and a chain ending there is not kept (keeps_refused). With the budget on nothing pauses: kept."""
    p = pool(gen_writeback="pull_lazy", keep_on_gen=True, keep_budget=budget, demote_small_tokens=0)
    handed(p, "r0", 12)
    p.send(
        {
            "op": "room",
            "peer": "gen0",
            "total_pages": FA,
            "free_pages": FA,
            "need_pages": 0,
            "held_finished_pages": 0,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": 0,
            "admit_bps": 100 * MIB,
            "grow_bps": 0,
        }
    )
    p.gen_end("r0", generation=3, pages={"1": list(range(50, 62))})
    assert p.d.counts.get("keeps_refused", 0) == (0 if budget else 1)


def test_load_is_move_moves_nothing_at_moved_and_the_hand_off_decides_with_its_rank():
    """Load-is-move with the budget: r2 continues r1's 8 blocks (on the host). Its `moved` releases no host copy
    (kb_moves_deferred); handed to rank 0 (room for 12 pages) the prefix moves then -- the host copy goes, the rank owns
    it. r3 continues r1' the same way but its rank holds 30 dirty pages of its 40: the host keeps the prefix, its delta
    alone is the rank's. Until each hand-off, the context rank's book holds the prefix clean and the delta dirty."""
    p = pool(load_is_move=True)
    for rid, gen in (("r1", 0), ("s1", 1)):
        c = handed(p, rid, 8, gen=gen)
        p.gen_end(rid, gen=gen, generation=3, pages={"1": list(range(50, 58))})
        for m in [m for m in pulls(p) if m["rid"] == rid]:
            landed(p, m)
        assert p.seg(c, 0).owner == "host"
    c1, cs = chain("r1", 8), chain("s1", 8)
    c2 = chain("r2", 12, c1)
    b = p.prefill("r2", c2, max_new=1)
    assert b["hit"] == 8 and p.d._kb_ctx == {"ctx0": [4 * MIB, 8 * MIB]}
    p.send({"op": "moved", "peer": "ctx0", "rid": "r2", "grants": [b["grant"]]})
    assert (
        p.d.counts["kb_moves_deferred"] == 1
        and p.seg(c1, 0).owner == "host"
        and p.seg(c1, 0).host is not None
    )
    p.handoff("r2", c2, 8, gen=0)
    assert p.seg(c1, 0).owner == p.seg(c1, 4).owner == "gen" and p.seg(c1, 0).rid == "r2"
    handed(p, "r9", 30, gen=1)
    c3 = chain("s3", 12, cs)
    b = p.prefill("s3", c3, max_new=1)
    p.send({"op": "moved", "peer": "ctx0", "rid": "s3", "grants": [b["grant"]]})
    p.handoff("s3", c3, 8, gen=1)
    assert p.seg(cs, 0).owner == p.seg(cs, 4).owner == "host" and p.seg(c3, 8).owner == "gen"
    assert p.d.counts["kb_handoff_inclusive_chains"] == 1 and p.d._kb_ctx == {}
    p.tick(0.0)


def test_the_stats_line_shows_each_rank_s_book():
    p = pool()
    handed(p, "r0", 12)
    st = p.d.stats()["keep_budget"]
    r = st["ranks"]["g/0"]
    assert (
        st["on"]
        and r["dirty_gib"] == round(12 * MIB / GIB, 3)
        and r["budget_gib"] == round(28 * MIB / GIB, 3)
    )
    assert r["E_gibps"] == round(MIB / GIB, 3) and st["ctx"] == {} and st["host_dup_gib"] == 0.0
    assert "kv-pool directory" in kd.effective_line(
        p.d
    ) and '"keep_budget": true' in kd.effective_line(p.d)
