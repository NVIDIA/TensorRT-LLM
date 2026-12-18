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
"""kv_pool/directory.py's keep_policy watermark (phase 1; as a generation rank's keep policy computes its
`need` / marks / poll) and home_last_taker (phase 2):
- a generation rank keeps every chain whose decode ended until its free share in a pool group falls under
  max(lazy_low, need / total); then its oldest chains are taken, as many as bring it back to that + lazy_band; the keep
  low water, the early band, the age and share caps, keep_flow and keep_budget decide nothing;
- home_last_taker: a hand-off is exclusive whatever its score or a budget -- but on a rank the watermark is taking
  chains from (short), and in copy mode / to an unreadable rank;
- both off: as before (the budget policy's decisions unchanged)."""

__extra_import_path__ = ["."]

import json

import pytest
from directory_fakes import Pool, chain

from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd

pytestmark = pytest.mark.cpu_only


def pool(pullers=("m0",), **options) -> Pool:
    """pull_lazy with keep_on_gen, no quiet windows; the keep low water at 50 pages (half of a 100-page rank) so that
    the budget policy is short where the watermark is not."""
    options.setdefault("quiet_s", 0.0)
    options.setdefault("keep_on_gen", True)
    options.setdefault("demote_small_tokens", 0)
    options.setdefault("keep_low_water_share", 0.5)
    options.setdefault("keep_early_band_share", 0.0)
    return Pool(gen_writeback="pull_lazy", pullers=pullers, **options)


def finished(p: Pool, rid: str, n: int = 8, gen: int = 0, first_page: int = 0, **handoff) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen, **handoff)
    p.gen_end(rid, gen, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(p: Pool, gen: int = 0, *, total=100, free=50, need=0, held=0, held_pages=0):
    p.send(
        {
            "op": "room",
            "peer": f"gen{gen}",
            "total_pages": total,
            "free_pages": free,
            "need_pages": need,
            "held_finished_pages": held_pages,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": held,
        }
    )


def taken(p: Pool) -> list:
    return sorted({m["rid"] for d, m, _ in p.box if d.startswith("mv:") and m["op"] == "pull"})


def ten(p: Pool):
    """Ten chains of 8 pages kept on rank 0, one a second (c0 the oldest)."""
    for i in range(10):
        finished(p, f"c{i}", first_page=10 * i)
        p.t += 1.0


@pytest.mark.parametrize("policy", ["watermark", "budget"])
def test_the_watermark_keeps_down_to_the_low_share_then_takes_the_oldest_up_to_the_high_share(
    policy,
):
    """80 of 100 pages kept. At 15 free (>= 10 %) the watermark keeps everything, where the budget policy's 50-page
    keep low water is short already; at 5 free (< 10 %) the watermark takes the two oldest -- 5 + 2 x 8 = 21 >= 20 %
    -- and at 12 free (in [10 %, 20 %)) with those on their way nothing more."""
    p = pool(keep_policy=policy, home_last_taker=policy == "watermark", segments=8)
    ten(p)
    room(p, held=10, held_pages=80, free=15)
    if policy == "budget":
        assert taken(p), "the keep low water (50 pages) is short at 15 free"
        return
    assert taken(p) == [] and not p.d.counts.get("lazy_short_episodes")
    room(p, held=10, held_pages=80, free=5)
    assert taken(p) == ["c0", "c1"] and p.d.counts["keep_low_chains"] == 2
    room(p, held=10, held_pages=80, free=12)
    assert taken(p) == ["c0", "c1"]
    st = p.d.keep_stats()
    assert st["policy"] == "watermark" and st["low"] == 0.10 and st["band"] == 0.10


def test_a_refused_admission_s_need_raises_the_low_mark():
    """need 30 of 100 with 25 free (above 10 %, under the need): short; taken up to 30 % + 10 %: 2 chains."""
    p = pool(keep_policy="watermark", home_last_taker=True, segments=8)
    ten(p)
    room(p, held=10, held_pages=80, free=25, need=30)
    assert taken(p) == ["c0", "c1"]


def test_the_other_layers_decide_nothing_under_the_watermark():
    """keep_budget, keep_flow, an age cap of 300 s and a share cap of 0.5 set: none decides -- 400 s on, 80 of 100
    kept with 50 free, nothing is taken; the effective line says so."""
    p = pool(
        keep_policy="watermark",
        home_last_taker=True,
        keep_budget=True,
        keep_flow=True,
        keep_max_age_s=300.0,
        keep_max_share=0.5,
        segments=8,
    )
    assert not p.d._kb_on() and not p.d._keep_flow_on() and p.d._wm_on()
    ten(p)
    room(p, held=10, held_pages=80, free=50)
    p.tick(400.0)
    room(p, held=10, held_pages=80, free=50)
    assert (
        taken(p) == []
        and not p.d.counts.get("keep_age_chains")
        and not p.d.counts.get("keep_cap_chains")
    )
    eff = json.loads(kd.effective_line(p.d).split("effective ", 1)[1])
    assert (
        eff["watermark_on"] is True
        and eff["keep_budget_on"] is False
        and eff["keep_flow_on"] is False
    )
    assert eff["keep_policy"] == "watermark"


def test_the_options_are_checked():
    with pytest.raises(ValueError):
        pool(keep_policy="lru")
    with pytest.raises(ValueError, match="needs home_last_taker"):
        pool(
            keep_policy="watermark"
        )  # (the watermark alone: in simulation 60 % of the admissions waited)
    with pytest.raises(ValueError):
        pool(lazy_low=-0.1)
    pool(
        lazy_low=0.0
    )  # (short by a need alone: test_kv_pool_directory_keep_caps / gen_lazy_world use it)
    with pytest.raises(ValueError):
        pool(lazy_band=1.0)


@pytest.mark.parametrize("low,band,taken_rids", [(0.15, 0.10, ["c0", "c1"]), (0.10, 0.10, [])])
def test_the_marks_are_options(low, band, taken_rids):
    """lazy_low / lazy_band (TRTLLM_KV_POOL_LAZY_LOW / _BAND, the sweep's): at 12 free of 100, 15 / 25 is short and
    takes up to 25 (2 chains: 12 + 16 = 28), 10 / 20 is not."""
    p = pool(
        keep_policy="watermark", home_last_taker=True, lazy_low=low, lazy_band=band, segments=8
    )
    ten(p)
    room(p, held=10, held_pages=80, free=12)
    assert taken(p) == taken_rids
    with pytest.raises(ValueError):
        pool(home_last_taker=True)  # (needs keep_policy watermark)


@pytest.mark.parametrize("home", [True, False])
def test_home_last_taker_makes_an_unscored_hand_off_exclusive(home):
    """A hand-off without max_new is inclusive ("unscored") by the phase-1 rule; with home_last_taker it is the
    rank's (exclusive)."""
    opts = dict(keep_policy="watermark", home_last_taker=True) if home else {}
    p = pool(**opts)
    finished(p, "a", max_new=None)
    if home:
        assert p.d.counts.get("sel_release_chains") == 1 and not p.d.counts.get(
            "sel_unscored_chains"
        )
    else:
        assert p.d.counts.get("sel_unscored_chains") == 1 and not p.d.counts.get(
            "sel_release_chains"
        )


def test_home_last_taker_keeps_the_host_copy_for_a_rank_the_watermark_is_taking_from():
    """Rank 0 short (5 of 100 free with chains kept): a hand-off to it is inclusive ("short"); one to rank 1, not
    short, is exclusive."""
    p = pool(keep_policy="watermark", home_last_taker=True, segments=8)
    ten(p)
    room(p, 0, held=10, held_pages=80, free=5)
    room(p, 1, held=0, held_pages=0, free=100)
    assert "g/0" in p.d._lazy_short
    before = p.d.counts.get("sel_release_chains", 0)
    finished(p, "to0", gen=0, first_page=200)
    assert p.d.counts.get("sel_short_chains") == 1
    finished(p, "to1", gen=1, first_page=300)
    assert (
        p.d.counts.get("sel_release_chains", 0) == before + 1
        and p.d.counts.get("sel_short_chains") == 1
    )
