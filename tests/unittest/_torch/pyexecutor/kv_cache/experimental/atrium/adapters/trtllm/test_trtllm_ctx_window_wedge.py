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
"""A ctx rank never waits for window pages that atrium holds on its GPU.

The freeze, measured on a DWDP context run (16k-token chunks): 4 of 8 servers stopped for an hour. The window
pool had 501 of 6,010 pages free, fewer than one chunk needs (512). 16.1 GiB of window snapshots sat at rest on the
GPU, while the FA pool had 77,845 pages free. Nothing gave the window pages back:
- the hold-and-wait breaker measured the FA pool only;
- the engine's page budget leaves out a window pool whose window is shorter than a chunk, so it never reports a
  window deficit;
- the directory keeps the window pool within its watermarks, and those were below one 16k chunk. A claim is demand
  on the FA pool, so a ctx GPU under FA claims has no room made in its window pool.

The rules:
- a rank whose window pool has less room than one chunk needs, with no chunk run for ctx_wedge_s, first lets its
  newest unstarted landings give up their receive caches' window pages. It then claims what is still lacking in the
  window pool (FREE "pool_short");
- the directory makes that room with the window pool's own units (the snapshots at rest there), through the usual
  demote / drop orders. The rank never drops a page the directory still counts;
- with room for one chunk, or chunks running, nothing changes: no claim, no message the DEP replay does not know.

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
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from fake_kvcm import FA, PAGE_BYTES, TPB, WIN  # noqa: E402
from test_trtllm_ctx_wedge import _admit, _chunk  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402


def _snapshots_at_rest(clock, turns=14):
    """A ctx rank whose window pool holds the snapshots of `turns` finished requests at rest (ctx pool on): the
    directory keeps the pool within its watermarks (12 of 60 pages free here) and the FA pool nearly empty."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=1, gpu_slots={FA: 400, WIN: 60},
                   arena_slots={FA: 400, WIN: 120}, clock=clock, ctx_pool=True)
    r, g = d.ctx(0), d.gen(0)
    for i in range(turns):
        conv = toks(4000 + i, 41)
        rid, ref, c, m = d.ctx_request(r, conv, expect_gen=True)
        grid, gc = d.handoff(r, c, g, ref, conv)
        d.ctx_free(r, rid, c)
        d.gen_end(g, grid, gc)
        d.hub.tick()
        d.pump()
    return d, r, g


def _win_pages(r):
    return r.be.room_bytes()[WIN] // PAGE_BYTES[WIN]


def _engine_waits(d, r, clock, pages):
    """The engine cannot schedule the next chunk of a started prefill until the window pool has `pages` free: its
    scheduler passes go on (exec_ctx_pass, no first-chunk candidate) while no chunk runs."""
    for _ in range(10):
        if _win_pages(r) >= pages:
            return
        clock.advance(r.ctx_wedge_s + 0.1)
        r.exec_ctx_pass({})
        clock.advance(0.1)
        d.pump()
        d.hub.tick()
        d.pump()
    assert _win_pages(r) >= pages


def _record(r):
    """The FREE reports r sends from now on."""
    sent = []
    send = r.ch.send

    def rec(msg):
        if msg.get("t") == P.FREE:
            sent.append(msg)
        send(msg)

    r.ch.send = rec
    return sent


def test_a_window_pool_without_a_chunk_of_room_is_claimed_and_made(fake_clock):
    """16-block chunks on a window pool the watermarks keep at 12 free pages: the waiting request cannot take its
    first chunk. After ctx_wedge_s with no chunk, the rank claims the 4 window pages it lacks, and the directory demotes
    snapshots of that GPU's window pool until a chunk fits. The request then runs, and every page holds its tokens."""
    d, r, g = _snapshots_at_rest(fake_clock)
    sent = _record(r)
    r.chunk_tokens = 16 * TPB
    snaps0 = len(r._win_tags)
    assert snaps0 >= 40 and _win_pages(r) < 16 and r.be.room_bytes()[FA] >= r._chunk_bytes()
    tokens = np.asarray(toks(4999, 40 * TPB + 1), np.int64)
    rid = _admit(d, r, tokens, "waits")
    assert not r.exec_pending([rid])  # (a chunk ran within ctx_wedge_s: no wedge yet)
    assert r.counters["ctx_wedge_win_claims"] == 0
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0  # no context chunk since
    assert not r.exec_pending([rid])  # (the request itself is not held: the engine lacks the pages)
    c = r.counters
    assert (c["ctx_wedge_win_breaks"], c["ctx_wedge_win_claims"]) == (1, 1)
    assert c["ctx_wedge_win_claim_bytes"] == (16 - _win_pages(r)) * PAGE_BYTES[WIN]
    assert c["ctx_wedge_breaks"] == 0  # (the FA breaker: nothing to do, the FA pool has room)
    fake_clock.advance(0.1)
    d.pump()
    d.hub.tick()
    d.pump()
    claims = [m for m in sent if m.get("pool_short")]
    assert len(claims) == 1 and set(claims[0]["pool_short"]) == {str(WIN)}
    assert d.svc.counters["pool_short_claims"] == 1
    assert _win_pages(r) >= 16 and len(r._win_tags) < snaps0
    # no second claim while the room is there
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    assert not r.exec_pending([rid]) and r.counters["ctx_wedge_win_claims"] == 1
    # the request runs and hands off; every page read afterwards holds its own tokens
    kv = r.be.k
    cache = kv.new_cache(tokens, len(tokens) - 1)
    pos = len(cache.fa) * TPB
    while pos < len(tokens):
        _engine_waits(d, r, fake_clock, 16)  # (the next chunk's window pages: claimed again while they lack)
        pos = min(len(tokens), pos + r.chunk_tokens)
        _chunk(r, rid, cache, tokens, pos, last=pos == len(tokens))
    r.exec_prefill_end(rid, cache)
    d.pump()
    grid, gc = d.handoff(r, cache, g, "waits", tokens)
    d.ctx_free(r, rid, cache)
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("chunk_blocks", [3, 12])
def test_no_window_claim_with_room_for_a_chunk(fake_clock, chunk_blocks):
    """Room for one chunk in the window pool (3 or 12 blocks against 12 free pages): no wedge, no claim, no new
    message field, however long no chunk ran."""
    d, r, g = _snapshots_at_rest(fake_clock)
    sent = _record(r)
    r.chunk_tokens = chunk_blocks * TPB
    assert _win_pages(r) >= chunk_blocks
    tokens = np.asarray(toks(4998, 20 * TPB + 1), np.int64)
    rid = _admit(d, r, tokens, "fits")
    r._t_ctx_chunk = fake_clock() - r.ctx_wedge_s - 1.0
    assert not r.exec_pending([rid])
    fake_clock.advance(2.0)
    d.pump()
    c = r.counters
    assert (c["ctx_wedge_win_breaks"], c["ctx_wedge_win_claims"], c["ctx_wedge_breaks"]) == (0, 0, 0)
    assert sent and not [m for m in sent if "pool_short" in m]
    assert d.svc.counters["pool_short_claims"] == 0


def test_the_window_claim_is_made_by_the_window_pool_alone(fake_clock):
    """The directory meets a window-pool claim by that pool's units only: snapshots go, FA main copies at rest on the
    same GPU stay (an FA claim, the other way round, is not met by snapshots: Directory._make_room)."""
    d, r, g = _snapshots_at_rest(fake_clock)
    core = d.svc.core
    st = core.ls[d.svc.parts[r.cfg.name].loc]
    pools = sorted(st.cap)
    win = st.lc_pool[d.svc.lc_of_lg[WIN]]
    fa = st.lc_pool[d.svc.lc_of_lg[FA]]
    assert win != fa and set(pools) == {win, fa}
    used_fa = st.used[fa]
    out = core.make_room_in(st.loc, d.svc.lc_of_lg[WIN], 4 * PAGE_BYTES[WIN], now=fake_clock())
    orders = [o for o in out if hasattr(o, "kind")]
    assert orders and all(o.kind == "snap" for o in orders)  # (demotes / drops of this GPU's snapshots only)
    assert sum(o.nbytes for o in orders) >= 4 * PAGE_BYTES[WIN]
    assert st.used[fa] == used_fa
