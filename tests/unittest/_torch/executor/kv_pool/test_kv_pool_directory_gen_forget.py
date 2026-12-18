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
"""kv_pool on CPU: a generation rank that leaves is forgotten by every table the directory keeps per rank (T9).

In one run every gen rank first builds a 75.1 GiB pool for TRT-LLM's KV sizing, says hello, reports its
room, and closes; then the real 188.9 GiB pool says hello as a new instance. The directory let the sizing round's
ranks go from its peers but kept their last room reports -- lazy_room had 32 ranks all run, 16 of them with 75 GiB
free and need 0 (age 3,320 s), and anything summing that room saw ~1.2 TiB that was not there. No decision read
them (the valve and the hold budgets look at live ranks only); the tables and the stats line did. Now a rank that
leaves goes from every table kept by rank, and the invariants hold every such table to live ranks and one live
instance per generation GPU."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import FP, Pool

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20


def lazy() -> Pool:
    return Pool(
        gen_writeback="pull_lazy",
        pullers=("m0",),
        quiet_s=0.0,
        keep_on_gen=True,
        keep_low_water_share=4 / 183744,
        keep_early_band_share=2 / 183744,
        demote_small_tokens=0,
        hold_bind_per_rank=True,
    )


def hello(p: Pool, peer: str, instance: str, rank: int, device: int):
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": peer,
            "role": "gen",
            "machine": "m1",
            "instance": instance,
            "rank": rank,
            "numa": 0,
            "device": device,
            "fingerprint": FP,
        }
    )
    assert a["status"] == "ok"


def room(p: Pool, peer: str, free: int, total: int):
    p.send(
        {
            "op": "room",
            "peer": peer,
            "total_pages": total,
            "free_pages": free,
            "need_pages": 0,
            "held_finished_pages": 0,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": 0,
        }
    )


def test_the_sizing_rounds_ranks_leave_every_table_kept_by_rank():
    """That run in small: two ranks of the sizing instance say hello on GPUs 2 and 3, report their room (all free),
    and leave; the real instance takes the same GPUs. lazy_room (and every table by rank) has the real ranks and the
    pool's own two, never the sizing ones; the invariants check it after every message (debug)."""
    p = lazy()
    for r in (0, 1):
        hello(p, f"sz{r}", "sizing", r, 2 + r)
        room(p, f"sz{r}", free=76311, total=76320)
    p.d.egress.take("sizing/0", MIB)  # (a bucket of its own too)
    assert set(p.d.lazy_stats()["lazy_room"]) == {"sizing/0", "sizing/1"}
    for r in (0, 1):
        p.d.peer_gone(f"sz{r}")
    for r in (0, 1):
        hello(p, f"re{r}", "real", r, 2 + r)
        room(p, f"re{r}", free=8291, total=183744)
    assert set(p.d.lazy_stats()["lazy_room"]) == {"real/0", "real/1"}
    assert p.d.counts["gen_forgotten"] == 2 and "sizing/0" not in p.d.egress.stats()["ranks"]
    for name in p.d.GEN_KEY_TABLES:
        assert not [k for k in getattr(p.d, name) if k.startswith("sizing/")], name
    p.d.check_invariants()


def test_a_second_live_instance_on_one_gpu_is_counted_and_breaks_the_invariant():
    p = lazy()
    hello(p, "re0", "real", 0, 2)
    with pytest.raises(AssertionError, match="two live instances on m1 GPU 2"):
        hello(p, "tw0", "twin", 0, 2)  # (debug: the invariants run after the hello)
    assert p.d.counts["gen_device_second_instance"] == 1


def test_the_invariant_names_a_table_that_keeps_a_rank_that_left():
    p = lazy()
    hello(p, "sz0", "sizing", 0, 2)
    p.d.peer_gone("sz0")
    p.d._room["sizing/0"] = {"at": 0.0}  # as the older code left it
    with pytest.raises(
        AssertionError, match="_room keeps generation ranks that left: \\['sizing/0'\\]"
    ):
        p.d.check_invariants()
