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
"""The hold valve's bind form by each rank's own budget (kv_pool/directory.py, pull mode, `hold_bind_per_rank`,
TRTLLM_KV_POOL_HOLD_BIND_PER_RANK=1): a bind does not know its rank, so its chain is predicted inclusive -- the
context rank writes its new blocks itself, the generation rank will own nothing of it -- when no rank has room for
its private bytes within its own budget (none holds nothing and none has budget - held >= private), not by the summed
holds (in one run one rank held 151 GiB of pulls past its 8 GiB budget while the fleet sum stayed under 128 GiB
until 10 s before the crash). Counted: valve_bind_per_rank_chains / _bytes, the context write it costs (bytes, issue
to landing), and a valve chain whose context write found no room (dropped_on_hold_cap_*)."""

__extra_import_path__ = ["."]

import json

import pytest
from directory_fakes import Pool, chain, kd

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = 1 << 30


def pool(**options) -> Pool:
    """Pull mode, m0's mover pulling, the instance quiet the whole time (no pull goes out: what a rank owns stays
    held); P = 1 MiB/s, so each rank's budget is 2 MiB (2 FA pages here)."""
    options.setdefault("quiet_period_s", 100.0)
    options.setdefault("quiet_s", 99.0)
    options.setdefault("precopy_gibps", MIB / GIB)
    options.setdefault("gen_writeback", "pull")
    options.setdefault("pullers", ("m0",))
    return Pool(wall=lambda: 5000.0, **options)


def held_on(p: Pool, rid: str, n: int, gen: int = 0) -> None:
    """`rid`'s chain of `n` blocks handed to rank `gen` and ended there: held, not pulled."""
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen=gen, generation=3, pages={"1": list(range(100, 100 + n))})


def bind_new(p: Pool, rid: str, n: int):
    c = chain(rid, n)
    p.lookup(rid, c)
    b, _ = p.bind(rid, 0, max_new=1)
    return c, b


@pytest.mark.parametrize("per_rank", [True, False])
def test_a_bind_goes_inclusive_only_when_no_rank_has_room_for_its_chain(per_rank):
    """Rank 0 holds 3 MiB, past its 2 MiB; rank 1 holds 1 MiB: a 1-block chain fits rank 1's room (a candidate), a
    2-block one fits no rank's (inclusive, the context rank writes it). By the summed holds (the old rule) 4 MiB is not
    past the ranks' 4 MiB and both stay candidates."""
    p = pool(hold_bind_per_rank=per_rank)
    held_on(
        p, "r1", 3
    )  # (a chain larger than a budget may go to an empty rank: every rank held nothing)
    held_on(p, "r0", 1, gen=1)
    _, b2 = bind_new(p, "r2", 1)
    assert not b2.get("fa_write")
    _, b3 = bind_new(p, "r3", 2)
    c = p.d.counts
    if per_rank:
        assert b3["fa_write"] and c["sel_hold_predicted_chains"] == 1
        assert (c["valve_bind_per_rank_chains"], c["valve_bind_per_rank_bytes"]) == (1, 2 * MIB)
        assert p.d.stats()["valve_bind_per_rank"]["chains"] == 1
    else:
        assert not b3.get("fa_write") and not c.get("sel_hold_predicted_chains")
        assert "valve_bind_per_rank_chains" not in c and "valve_bind_per_rank" not in p.d.stats()


def test_the_rank_with_the_most_room_decides_and_an_empty_rank_takes_any_chain():
    """Rank 0 holds 1 MiB of its 2, rank 1 is at its budget: a 1-block chain fits rank 0 (a candidate) -- the most
    room any rank has decides, not the least. With every rank empty a chain larger than a budget is a candidate too."""
    p = pool(hold_bind_per_rank=True)
    _, b = bind_new(p, "r0", 5)
    assert not b.get("fa_write")
    held_on(p, "r1", 1, gen=0)
    held_on(p, "r2", 2, gen=1)  # rank 1 at its budget: no room there
    _, b = bind_new(p, "r3", 1)
    assert not b.get("fa_write") and not p.d.counts.get("valve_bind_per_rank_chains")


def test_a_valve_chain_s_context_write_is_timed_from_issue_to_landing():
    p = pool(hold_bind_per_rank=True)
    held_on(p, "r1", 3)
    held_on(p, "r9", 3, gen=1)
    c, b = bind_new(p, "r2", 4)
    assert b["fa_write"]
    p.sign("r2", c, 0, 4)
    p.win("r2", b["write"])
    p.t += 0.25
    for t in b["fa_write"]:
        p.send({"op": "copied", "peer": "ctx0", "rid": "r2", "tasks": [t[0]]})
        p.land(t[0])
    v = p.d.stats()["valve_bind_per_rank"]
    assert v["ctx_write_bytes"] == 4 * MIB and v["ctx_write_s"]["n"] == len(b["fa_write"])
    assert v["ctx_write_s"]["p50"] == 0.25 and v["dropped_on_hold_cap_bytes"] == 0
    p.handoff("r2", c, 0, gen=1)
    p.gen_end("r2", gen=1)
    assert (
        p.d.stats()["hold"]["g/1"]["held_bytes"] == 3 * MIB
    )  # (r9's alone: rank 1 owns nothing of r2)


def test_a_valve_chain_whose_context_write_finds_no_room_is_the_pools_loss():
    """A 40-block chain on a context machine of 32 FA pages: no rank has room for it (inclusive), and what of its
    context write does not fit is not written -- counted dropped_on_hold_cap_* beside fa_no_room."""
    p = pool(hold_bind_per_rank=True, segments=1, gps=64)
    held_on(p, "r8", 3)
    held_on(p, "r9", 3, gen=1)
    _, b = bind_new(p, "r1", 40)
    c = p.d.counts
    assert c["valve_bind_per_rank_chains"] == 1 and c["fa_no_room"] >= 1
    assert c["dropped_on_hold_cap_blocks"] == c["fa_no_room_blocks"] > 0
    assert (
        p.d.stats()["valve_bind_per_rank"]["dropped_on_hold_cap_bytes"]
        == c["dropped_on_hold_cap_blocks"] * MIB
    )
    assert len(b["fa_write"]) == (40 - c["dropped_on_hold_cap_blocks"]) // 4


# ---- keep_on_gen (pull_lazy): a rank's room is its watermark's, not the pull-mode hold budget


def lazy(**options) -> Pool:
    """pull_lazy with keep_on_gen: each rank's low water 4 FA pages and its early band 2 more (top 6 pages) -- shares of
    its 64 (`room`'s total)."""
    options.setdefault("gen_writeback", "pull_lazy")
    options.setdefault("keep_on_gen", True)
    options.setdefault("keep_low_water_share", 4 / 64)
    options.setdefault("keep_early_band_share", 2 / 64)
    options.setdefault("demote_small_tokens", 0)
    return pool(**options)


def room(p: Pool, gen: int, free: int, held_pages: int, total: int = 64):
    p.send(
        {
            "op": "room",
            "peer": f"gen{gen}",
            "total_pages": total,
            "free_pages": free,
            "need_pages": 0,
            "held_finished_pages": held_pages,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": 1 if held_pages else 0,
        }
    )


def test_with_keep_on_gen_a_rank_s_room_is_its_free_pages_above_the_early_band():
    """Rank 0 keeps 30 pages with 7 free (1 above its band's top of 6), rank 1 keeps 10 with 8 free (2 above): a
    2-block chain fits rank 1 (a candidate), a 3-block one fits no rank (inclusive) -- however far past the pull-mode
    hold budget (2 MiB) both ranks are: that budget is not used with keep_on_gen."""
    p = lazy(hold_bind_per_rank=True)
    room(p, 0, free=7, held_pages=30)
    room(p, 1, free=8, held_pages=10)
    _, b2 = bind_new(p, "r2", 2)
    assert not b2.get("fa_write") and not p.d.counts.get("valve_bind_per_rank_chains")
    _, b3 = bind_new(p, "r3", 3)
    assert b3["fa_write"] and p.d.counts["valve_bind_per_rank_chains"] == 1
    assert p.d.counts["valve_bind_per_rank_bytes"] == 3 * MIB


def test_with_keep_on_gen_an_empty_or_unreported_rank_takes_any_chain():
    p = lazy(hold_bind_per_rank=True)
    room(p, 0, free=7, held_pages=30)  # (rank 1 has sent no room yet: unknown, never decides)
    _, b = bind_new(p, "r2", 5)
    assert not b.get("fa_write")
    room(p, 1, free=0, held_pages=0)  # it keeps nothing: an empty rank takes any one chain
    _, b = bind_new(p, "r3", 5)
    assert not b.get("fa_write") and not p.d.counts.get("valve_bind_per_rank_chains")


def test_without_the_switch_keep_on_gen_binds_are_as_before():
    p = lazy()
    room(p, 0, free=0, held_pages=30)
    room(p, 1, free=0, held_pages=30)
    _, b = bind_new(p, "r2", 3)
    assert not b.get("fa_write") and not p.d.counts.get("sel_hold_predicted_chains")


def test_the_effective_startup_line_names_the_modes_in_effect(monkeypatch):
    """`[kv-pool directory] effective {json}` (main() prints it once before serving): the fields every component's
    line shares -- component, writeback, keep_on_gen, pull_gibps_fixed (null: not fixed), pool -- and the
    directory's own."""
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    line = kd.effective_line(lazy(hold_bind_per_rank=True, pull_gibps_fixed=4.0).d)
    assert line.startswith("[kv-pool directory] effective {")
    eff = json.loads(line[len("[kv-pool directory] effective ") :])
    assert (
        eff["component"],
        eff["writeback"],
        eff["keep_on_gen"],
        eff["keep_on"],
        eff["pull_gibps_fixed"],
        eff["pool"],
        eff["hold_bind_per_rank"],
    ) == ("directory", "pull_lazy", True, True, 4.0, "unique", True)
    eff = json.loads(kd.effective_line(pool().d)[len("[kv-pool directory] effective ") :])
    assert (
        eff["writeback"],
        eff["keep_on_gen"],
        eff["keep_on"],
        eff["pull_gibps_fixed"],
        eff["hold_bind_per_rank"],
    ) == ("pull", False, False, None, False)
