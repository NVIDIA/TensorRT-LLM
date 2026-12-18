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
"""kv_pool/directory.py's dirty-byte budget, formula 2 (`keep_budget_formula=2`,
TRTLLM_KV_POOL_KEEP_BUDGET_FORMULA=2; off -- formula 1 -- by default). One run showed formula 1's loop:
a rank over its budget makes the hand-off inclusive, the inclusive hand-off's bytes enter Q all the same, K grows, the
rank stays over its budget (B <= 0 in 32 % of the rank-samples, K p50 277 GiB against 7 GiB dirty). Formula 2:

- Q takes a hand-off's dirty bytes alone -- the backlog it gave its rank (the prefix that moved there and its delta);
  an inclusive hand-off's prefix stays on the host and adds nothing; D still takes every byte (a readout);
- K is capped at keep_budget_k_cap_share of the rank's FA pool;
- B = FA - min(K, cap): the clean bytes in decode take no budget.

Formula 1 is what it was (test_kv_pool_directory_keep_budget.py, unchanged)."""

__extra_import_path__ = ["."]

import math

import pytest
from directory_fakes import Pool, chain, kd

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
FA = 40  # each rank's FA pool, pages (1 MiB a page here)


def pool(**options) -> Pool:
    """As test_kv_pool_directory_keep_budget.py's pool: pull mode with the budget on, P = 1 MiB/s, no quiet part, D's
    kernel and E's EWMA over 1000 s, K's decay over 100 s, FA pools of 40 pages."""
    options.setdefault("gen_writeback", "pull")
    options.setdefault("keep_budget", True)
    options.setdefault("quiet_s", 0.0)
    options.setdefault("precopy_gibps", MIB / (1 << 30))
    options.setdefault("pullers", ("m0",))
    options.setdefault("keep_flow_tau_s", 1000.0)
    options.setdefault("keep_budget_tau_k_s", 100.0)
    p = Pool(wall=lambda: 5000.0, **options)
    for g in (0, 1):
        p.d.peers[f"gen{g}"]["fa_pool_pages"] = FA
    p.d._hold_budget_key = None
    return p


def book(p: Pool, g: int = 0):
    return p.d._kb[("g", g)]


def view(p: Pool, g: int = 0):
    return p.d._kb_view(("g", g), book(p, g), p.t)[:4]


def handed(p: Pool, rid: str, n: int, gen: int = 0, **bind) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c, max_new=1, **bind)
    p.handoff(rid, c, 0, gen=gen)
    return c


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


def test_formula_1_is_the_default_and_an_inclusive_chain_s_bytes_enter_q():
    """Default: formula 1. A chain the threshold predicts inclusive (12 pages, none the rank's): Q and K take its 12
    MiB, B = 40 - K 12 - clean 12 = 16 MiB -- as built."""
    p = pool()
    assert p.d.keep_budget_formula == 1
    p.d._state("g")["theta"] = 1e30
    handed(p, "r0", 12)
    _, _, q, k = view(p)
    assert q == k == 12 * MIB and p.d._kb_budget(("g", 0), book(p)) == 16 * MIB


def test_formula_2_an_inclusive_chain_adds_nothing_to_q_and_its_clean_bytes_take_no_budget():
    """Formula 2, the same inclusive chain: the rank owns nothing of it -- Q and K stay 0, B = 40 MiB (its 12 clean
    pages in decode take no budget); D still takes its 12 MiB (a readout)."""
    p = pool(keep_budget_formula=2)
    p.d._state("g")["theta"] = 1e30
    handed(p, "r0", 12)
    b0 = book(p)
    d, _, q, k = view(p)
    assert q == k == 0 and math.isclose(d * p.d.keep_flow_tau_s, 12 * MIB)
    assert p.d._kb_clean_live(("g", 0), b0) == 12 * MIB and p.d._kb_budget(("g", 0), b0) == 40 * MIB


def test_formula_2_an_exclusive_chain_s_bytes_are_its_rank_s_dirty_and_enter_q():
    """Formula 2, 10 new blocks handed to rank 0 (exclusive: all its): Q = K = 10 MiB, as formula 1; B = 40 - 10."""
    p = pool(keep_budget_formula=2)
    handed(p, "r0", 10)
    _, _, q, k = view(p)
    assert q == k == 10 * MIB and p.d._kb_dirty(("g", 0)) == 10 * MIB
    assert p.d._kb_budget(("g", 0), book(p)) == 30 * MIB


def test_formula_2_caps_k_at_its_share_of_the_fa_pool():
    """Formula 2 with the cap at 0.5: 30 pages handed to rank 1 -- K 30 MiB, capped at 20 in B: B = 40 - 20 = 20 MiB
    (formula 1: 10). A cap of 0.25: B = 30 MiB."""
    for share, want in ((0.5, 20), (0.25, 30)):
        p = pool(keep_budget_formula=2, keep_budget_k_cap_share=share)
        handed(p, "r9", 30, gen=1)
        _, _, _, k = view(p, 1)
        assert k == 30 * MIB and p.d._kb_budget(("g", 1), book(p, 1)) == want * MIB


def test_formula_2_a_hand_off_past_the_budget_puts_its_delta_alone_in_q():
    """Formula 2: r1's 8 blocks landed on the host; rank 1 holds 30 dirty pages (K 30, capped at 20: B = 20 MiB). r2's
    prefix (8 pages) and delta (4) would pass it -- inclusive: the host keeps the prefix; Q takes the delta's 4 MiB
    alone (formula 1 would take all 12)."""
    p = pool(keep_budget_formula=2)
    c1 = handed(p, "r1", 8, gen=0)
    p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
    for m in pulls(p):
        landed(p, m)
    c2 = chain("r2", 12, c1)
    p.prefill("r2", c2, max_new=1)
    handed(p, "r9", 30, gen=1)
    _, _, q0, _ = view(p, 1)
    p.handoff("r2", c2, 8, gen=1)
    _, _, q1, _ = view(p, 1)
    assert p.seg(c1, 0).owner == "host" and p.d.counts["kb_handoff_inclusive_chains"] == 1
    assert math.isclose(q1 - q0, 4 * MIB)
    p.tick(0.0)  # (the audit: every book is its requests')


def test_formula_2_a_moved_prefix_is_its_rank_s_dirty_and_enters_q():
    """Formula 2 with load-is-move: r2 continues r1's 8 blocks (on the host) and goes to rank 0 with room -- its prefix
    moves: the rank's backlog grows by 12 pages (8 + its delta 4) and Q by 12 MiB."""
    p = pool(keep_budget_formula=2, load_is_move=True)
    c1 = handed(p, "r1", 8, gen=1)
    p.gen_end("r1", gen=1, generation=3, pages={"1": list(range(50, 58))})
    for m in [m for m in pulls(p) if m["rid"] == "r1"]:
        landed(p, m)
    c2 = chain("r2", 12, c1)
    b = p.prefill("r2", c2, max_new=1)
    p.send({"op": "moved", "peer": "ctx0", "rid": "r2", "grants": [b["grant"]]})
    p.handoff("r2", c2, 8, gen=0)
    _, _, q, _ = view(p, 0)
    assert (
        p.seg(c1, 0).owner == "gen"
        and math.isclose(q, 12 * MIB)
        and p.d._kb_dirty(("g", 0)) == 12 * MIB
    )


def test_formula_2_s_option_checks_and_the_lines():
    """keep_budget_formula 3 or a cap share of 0 are refused; the stats line's keep_budget and the effective line name
    the formula and its cap (formula 1: no cap field). (TRTLLM_KV_POOL_KEEP_BUDGET_FORMULA / _K_CAP_SHARE are read by
    main(), as the other keep_budget switches; a run's effective line shows them.)"""
    with pytest.raises(ValueError):
        pool(keep_budget_formula=3)
    with pytest.raises(ValueError):
        pool(keep_budget_formula=2, keep_budget_k_cap_share=0.0)
    p = pool(keep_budget_formula=2, keep_budget_k_cap_share=0.4)
    handed(p, "r0", 12)
    st = p.d.stats()["keep_budget"]
    assert st["formula"] == 2 and st["k_cap_share"] == 0.4
    line = kd.effective_line(p.d)
    assert '"keep_budget_formula": 2' in line and '"keep_budget_k_cap_share": 0.4' in line
    st1 = pool().d.stats()["keep_budget"]
    assert st1["formula"] == 1 and "k_cap_share" not in st1


def test_the_admission_reserve_is_off_by_default_and_takes_the_largest_hand_off_and_the_low_water():
    """keep_budget_admit_reserve (off by default): B less the largest hand-off its rank took so far plus
    its low water. Formula 2, low water 5 MiB (1/8 of 40), hand-offs of 6 then 4 pages: B = 40 - K 10 - (6 + 5) = 19
    MiB (off: 30); formula 1 alike (clean bytes 0 here)."""
    for formula in (1, 2):
        off = pool(keep_budget_formula=formula)
        on = pool(
            keep_budget_formula=formula, keep_budget_admit_reserve=True, keep_low_water_share=5 / 40
        )
        for p in (off, on):
            handed(p, "r0", 6)
            handed(p, "r1", 4)
        assert (
            not off.d.keep_budget_admit_reserve
            and off.d._kb_budget(("g", 0), book(off)) == 30 * MIB
        )
        assert book(on).big == 6 * MIB and on.d._kb_budget(("g", 0), book(on)) == 19 * MIB
        st = on.d.stats()["keep_budget"]
        assert st["admit_reserve"] is True and st["ranks"]["g/0"]["big_gib"] == round(
            6 * MIB / (1 << 30), 3
        )
        assert (
            "admit_reserve" not in off.d.stats()["keep_budget"]
            and "big_gib" not in off.d.stats()["keep_budget"]["ranks"]["g/0"]
        )


def test_the_admission_reserve_makes_a_hand_off_inclusive_before_the_fa_fills():
    """Formula 2, the low water 0: rank 1 holds 10 dirty pages (K 10: B = 30 MiB without the reserve, 30 - 10 = 20 with
    it -- its largest hand-off, 10). r2's chain of 12 (its prefix of 8 on the host): 10 + 12 = 22 fits B 30 -- the
    prefix moves; with the reserve 22 > 20 -- inclusive, the host keeps the prefix."""
    for reserve, inclusive in ((False, 0), (True, 1)):
        p = pool(keep_budget_formula=2, keep_budget_admit_reserve=reserve, keep_low_water_share=0.0)
        c1 = handed(p, "r1", 8, gen=0)
        p.gen_end("r1", generation=3, pages={"1": list(range(50, 58))})
        for m in pulls(p):
            landed(p, m)
        handed(p, "r9", 10, gen=1)
        c2 = chain("r2", 12, c1)
        p.prefill("r2", c2, max_new=1)
        p.handoff("r2", c2, 8, gen=1)
        assert p.d.counts.get("kb_handoff_inclusive_chains", 0) == inclusive
        assert (p.seg(c1, 0).owner == "host") == bool(inclusive)
