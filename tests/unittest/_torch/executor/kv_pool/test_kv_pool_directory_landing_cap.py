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
"""landing_cap_share (kv_pool/directory.py, TRTLLM_KV_POOL_LANDING_CAP_SHARE, off by default): the host grains tasks
hold before they land -- allocated at plan, owned by no unit yet -- at most that share of the host pool. Past it no
new non-urgent task is planned: a predicted-inclusive bind writes no FA (its new blocks go to its generation rank and
are pulled after its decode), background pulls wait (urgent ones go), no pre-copy. In the replay of one recorded
run: ~30k context FA writes planned 34 s (p50) to minutes before their rank wrote
them held ~1 TiB of the 7.6 TiB pool; pulls landed in 0.08 s (p50)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = 1 << 30


def pool(**options) -> Pool:
    """test_kv_pool_directory_hold.py's: pull mode, the instance quiet, P = 1 MiB/s -- a rank's hold budget 2 MiB,
    so a second chain's bind is predicted inclusive (its context rank writes the new blocks: fa_write)."""
    options.setdefault("quiet_period_s", 100.0)
    options.setdefault("quiet_s", 99.0)
    options.setdefault("precopy_gibps", MIB / GIB)
    options.setdefault("gen_writeback", "pull")
    options.setdefault("pullers", ("m0",))
    return Pool(wall=lambda: 5000.0, **options)


def held_over(p: Pool) -> None:
    """r1 handed off and ended on rank 0: it holds 8 MiB there, past its budget."""
    c = chain("r1", 8)
    p.prefill("r1", c)
    p.handoff("r1", c, 0, gen=0)
    p.gen_end("r1", gen=0, generation=3, pages={"1": list(range(100, 108))})


def landing(p: Pool) -> int:
    p.d.check_invariants()
    return p.d.stats()["landing_bytes"]


def test_the_host_grains_tasks_hold_before_they_land_are_counted_until_they_land():
    p = pool()
    held_over(p)
    c2 = chain("r2", 8)
    p.lookup("r2", c2)
    before = landing(p)
    b, _ = p.bind("r2", 0, max_new=1)
    assert b["fa_write"] and b["write"], b
    fa = sum(t[3] for t in b["fa_write"]) * p.d.fa_page_bytes
    win = b["write"]["pages"] * p.d.win_grains * (p.d.fa_page_bytes // p.d.fa_grains)
    assert landing(p) - before == fa + win  # (its window and its FA writes: allocated, not landed)
    p.sign("r2", c2, 0, 8)
    p.win("r2", b["write"])
    for t in b["fa_write"]:
        p.send({"op": "copied", "peer": "ctx0", "rid": "r2", "tasks": [t[0]]})
        p.land(t[0])
    assert landing(p) == before  # (landed: the units own them)


def test_off_an_inclusive_bind_writes_its_fa_as_ever():
    p = pool()
    held_over(p)
    p.lookup("r2", chain("r2", 8))
    b, _ = p.bind("r2", 0, max_new=1)
    assert b["fa_write"] and not p.d.counts.get("landing_cap_fa_skipped")


def test_past_the_cap_an_inclusive_bind_writes_no_fa_and_its_new_blocks_go_to_its_rank():
    """r2's window and FA writes are still landing, past a tiny cap: r3's bind is predicted inclusive, but writes no
    FA -- its new blocks are its rank's at the hand-off, pulled after its decode; its window is written as ever, its
    end registers, and nothing it would have written stays allocated."""
    p = pool()
    held_over(p)
    p.lookup("r2", chain("r2", 8))
    b2, _ = p.bind("r2", 0, max_new=1)
    assert b2["fa_write"]
    p.d.landing_cap_share = 1e-6  # (r2's writes landing: past it)
    c3 = chain("r3", 8)
    p.lookup("r3", c3)
    b, _ = p.bind("r3", 0, max_new=1)
    assert b["write"] and not b["fa_write"], b
    assert (
        p.d.counts["landing_cap_fa_skipped"] == 1
        and p.d.counts["sel_predicted_inclusive_chains"] == 2
    )
    p.sign("r3", c3, 0, 8)
    p.win("r3", b["write"])
    p.handoff("r3", c3, 0, gen=1)
    rows = [s for s in p.d.segs.values() if s.rid == "r3"]
    assert rows and all(s.owner == "gen" for s in rows), [(s.start, s.n, s.owner) for s in rows]
    assert p.d.by_end.get(c3[-16:]) is not None  # (its end registered: window landed, rows whole)
    landing(p)


def test_a_pull_world_under_a_landing_cap_keeps_every_check():
    """The pull world planning at the tick, E' style (urgent pulls first, committed holds), with a 2 % landing cap on
    every seed: every check holds -- the books among them (`_landing_grains` = its tasks' sum, none of a retired task)
    --, every chain landed, and the cap bound: some binds wrote no FA and some plans held their background pulls."""
    import test_kv_pool_directory_world as W

    opts = {
        "pull_plan_on_tick": True,
        "pull_urgent_first": True,
        "hold_committed": True,
        "landing_cap_share": 0.02,
    }
    got = {"landing_cap_fa_skipped": 0, "landing_cap_pull_plans_held": 0}
    for seed in W.SEEDS:
        w = W.World(seed, pull=True, options=opts).run()
        w.d.check_invariants()
        for k in got:
            got[k] += w.d.counts.get(k, 0)
        assert w.d._landing_grains == 0 or w.d.tasks, (
            w.d._landing_grains
        )  # (nothing landing once nothing is)
    print(f"\n[landing cap] {got} on {len(W.SEEDS)} seeds")
    assert got["landing_cap_fa_skipped"] and got["landing_cap_pull_plans_held"], got
