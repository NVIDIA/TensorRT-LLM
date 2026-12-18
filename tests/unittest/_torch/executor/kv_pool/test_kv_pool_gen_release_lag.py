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
"""The release lag's readout on the generation side (always on, readout only), on CPU: a held
request's page is freeable once the pool has it elsewhere -- landed, or moved -- and not before the request's take;
landed_release_ms {landed, moved} is the page-weighted lag from then to its release (a partial release while held,
or the request's own), landed_unreleased_pages the freeable pages still held. GenWorld (pull: the movers' landings
are task-0 rows with cause pull) and the pool's own helpers on a request of its own (the moved kind, exact lags)."""

__extra_import_path__ = ["."]

import numpy as np
import pytest

pytest.importorskip("xxhash")
from gen_fakes import STEP_S, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

BLOCKS = 4


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def held_then_landed(world, n: int, **kw):
    """`n` pull requests of BLOCKS blocks held at their ends for their pulls; then every pull lands at once."""
    w = world(writeback="pull", pages_per_step=4, lead_s=0.0, slots=8 * n, **kw)
    for mover in w.movers.values():
        mover.hold = True
    reqs = [w.request(100 + i, blocks=BLOCKS, max_new=1) for i in range(n)]
    for req in reqs:
        w.receive(req)
    w.step(1)
    for req in reqs:
        assert not w.terminate(req)
    urids = {str(r.py_request_id) for r in reqs}
    w.until(lambda: {t["rid"] for m in w.movers.values() for t in m.pulls} >= urids)
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    assert not w.pool.stats()["landed_release_ms"]["landed"]["n"]
    for mover in w.movers.values():
        mover.hold = False
        mover.release()
    return w, reqs


def test_landed_pulls_released_at_once_have_a_lag_under_a_step(world):
    w, reqs = held_then_landed(world, 3)
    w.until(lambda: not w.pool._held)
    line = w.pool.stats()
    lag, un = line["landed_release_ms"]["landed"], line["landed_unreleased_pages"]
    assert lag["n"] == 3 * BLOCKS and line["landed_release_ms"]["moved"]["n"] == 0
    assert lag["p99"] <= 2 * STEP_S * 1e3 * 2  # (bins: powers of two in ms)
    assert un["now"] == 0 and un["max"] >= BLOCKS and un["p99"] >= 0
    assert sorted(w.freed_rids) == [r.py_request_id for r in reqs]


def test_the_close_budget_s_deferral_shows_in_the_lag_and_the_freeable_pages(world):
    """A budget of one request's close a step: the requests go one a step, the last ones held, freeable, for steps."""
    w, reqs = held_then_landed(
        world, 6, release_budget_s=1.5 * BLOCKS * 1e-4, close_s_per_block=1e-4
    )
    w.until(lambda: not w.pool._held, steps=60)
    line = w.pool.stats()
    lag, un = line["landed_release_ms"]["landed"], line["landed_unreleased_pages"]
    assert lag["n"] == 6 * BLOCKS and lag["p99"] > lag["p50"] >= 1
    assert un["now"] == 0 and un["max"] >= 4 * BLOCKS and un["p99"] >= BLOCKS
    assert w.pool.counts["release_budget_deferred"] >= 1


def test_a_request_s_freeable_pages_by_kind_and_their_exact_lags(world):
    w = world()
    pool, t = w.pool, [1.0]
    pool._clock = lambda: t[0]
    st = gs._Req(7, "7", None, None, None, 6, np.arange(6, dtype=np.int64), ["g", 0], 0.0)
    st.blocks_state = np.zeros(6, dtype=np.int8)
    with pool._lock:
        pool._mark_freeable_locked(st, 0, 4, 1)  # landed at t=1, while it still decodes
        t[0] = 2.0
        pool._mark_freeable_locked(st, 4, 6, 2)  # moved at t=2
        assert pool._unreleased == 0  # (not taken: not freeable yet)
        t[0] = 3.0
        st.taken, st.ended_at = True, 3.0
        pool._unreleased += pool._freeable_unreleased(st)
        assert pool._unreleased == 6
        t[0] = 3.5
        pool._note_released_locked(st, 0, 2)  # a partial release: 500 ms after its take
        st.released = np.zeros(6, dtype=bool)
        st.released[0:2] = True
        assert pool._unreleased == 4
        t[0] = 5.0
        pool._note_released_locked(st, 0, 6)  # the rest with the request: 2,000 ms
        assert pool._unreleased == 0
    lag = pool._lag_stats()
    assert lag["landed"]["hist"] == [[9, 2], [11, 2]] and lag["moved"]["hist"] == [[11, 2]]
    assert lag["landed"]["p50"] == 512 and lag["landed"]["p99"] == 2048 and lag["moved"]["n"] == 2


def test_the_readout_is_on_the_stats_line_from_the_start(world):
    line = world().pool.stats()
    assert line["landed_release_ms"]["landed"] == {"p50": None, "p99": None, "n": 0, "hist": []}
    assert line["landed_unreleased_pages"] == {"now": 0, "max": 0, "p50": 0, "p99": 0}
