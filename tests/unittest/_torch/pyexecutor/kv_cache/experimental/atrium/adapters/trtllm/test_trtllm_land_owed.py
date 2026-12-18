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
"""What admitted requests owe the landing budget (TRTLLM_ATRIUM_LAND_OWED_HORIZON, ctxdemand._land_owed).

Counted whole, every admitted request's prompt is owed before a landing may start. On an attention-TP context server
tens of admitted requests run one chunk a pass: they owed more than the pool's capacity while most of it was free, and
every landing waited until it timed out and computed its prompt. With the switch, the started requests' rest is owed
whole and the others' only as far as the engine allocates within the claim horizon (the FREE reports' standing
demand), or the starving head's need if more.

Every scenario runs on the fake_clock fixture (conftest.py).
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import FA, TPB, WIN  # noqa: E402
from test_trtllm_flow import Deployment, _turn, toks  # noqa: E402


def _world(fake_clock, on):
    """Rank 1 with three misses admitted and not started (150 of its 160 FA pages owed whole) and the next turn of a
    conversation computed on rank 0 queued for its landing (a prefix of 10 blocks)."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, gpu_slots={FA: 160, WIN: 120}, clock=fake_clock)
    r0, r1, g = d.ctx(0), d.ctx(1), d.gen(0)
    conv = toks(900, 41)
    _turn(d, r0, g, conv)
    r1.land_owed_horizon = on
    r1.chunk_tokens = 4 * TPB  # (a pass computes 4 blocks: the horizon of 8 passes, 32 blocks)
    misses = []
    for i in range(3):
        t = np.asarray(toks(950 + i, 200), np.int64)
        d.rid += 1
        d.remember(t)
        r1.exec_admit(d.rid, f"m{i}", t, len(t), None, None, True)
        misses.append(d.rid)
        d.pump()
    assert all(r1._ctx[rid].state == "ready" and not r1._ctx[rid].started for rid in misses)
    nxt = np.asarray(conv + toks(990, 9), np.int64)
    d.rid += 1
    d.remember(nxt)
    r1.exec_admit(d.rid, "next", nxt, len(nxt), None, None, True)
    for _ in range(5):
        d.pump()
    return d, r1, misses, r1._ctx[d.rid]


@pytest.mark.parametrize("on", [False, True])
def test_admitted_misses_owe_a_landing_their_whole_prompts_or_the_claim_horizon(fake_clock, on):
    d, r1, misses, st = _world(fake_clock, on)
    page = r1.be.page_bytes(r1.fa_lg)
    b = r1._land_state()
    assert b["owed"] == (32 if on else 150) * page
    if on:
        assert st.state == "ready" and st.rs is not None and r1.counters["land_owed_horizon"] == 1
    else:
        assert st.state == "queued" and r1.counters["land_queue_waits"] > 0 and not r1.counters["land_owed_horizon"]
    d.check()


def test_a_started_request_owes_the_rest_of_its_prompt_whole(fake_clock):
    # its pages were admitted with its whole prompt by the engine's page budget: a landing must not take them
    d, r1, misses, st = _world(fake_clock, True)
    page = r1.be.page_bytes(r1.fa_lg)
    m = r1._ctx[misses[0]]
    m.started, m.pos_done = True, 4 * TPB  # (its first chunk ran: 46 of its 50 blocks to go)
    b = r1._land_state()
    assert b["owed_started"] == 46 * page and b["owed_rest"] > 32 * page
    assert b["owed"] == (46 + 32) * page
    # a landing that starts adds its prefill to the others' owed, still within the horizon
    r1._land_owed_add(b, 5 * page)
    assert b["owed"] == (46 + 32) * page and b["owed_all"] == r1._land_state()["owed_all"] + 5 * page


def test_a_starving_head_is_owed_its_whole_need(fake_clock):
    # the room the starvation guard's claim makes is for the head the engine's page budget refuses, not for landings
    d, r1, misses, st = _world(fake_clock, True)
    page = r1.be.page_bytes(r1.fa_lg)
    r1.ctx_starve_s = 5.0
    fake_clock.advance(6.0)
    r1._ctx[misses[1]].refused_t = fake_clock()  # (a pass just left its first chunk out for want of pages)
    b = r1._land_state()
    assert b["owed_starve"] == 50 * page and b["owed"] == 50 * page  # (more than the horizon's 32 blocks)
