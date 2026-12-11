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
"""Cost bounds of the KV round trip context admission probe (CPU fakes, no GPU, no native bindings).

A probe walks the whole prompt, so the admission must not re-probe every waiting request each iteration:
decisions that hold nothing are memoized on the ledger's away epoch, and only the head of the queue is
probed (``KvRoundTripConfig.probe_head``).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6
NEXT_TURN = N_BLOCKS * 32 - 32  # virtual depth of a next turn of the planned chain


def _plan(ctx, rid, release=True):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    ctx.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ctx_snapshot(rid, {0: F.gen_peer(0, table)})
    if release:
        ctx.ctx_release(rid)
    return ctx.ledger.get(rid)


def _reqs(n, start=0):
    return [SimpleNamespace(py_request_id=i) for i in range(start, start + n)]


class _Probe:
    """Counts probes; requests in ``returning`` reach the chain ``tag`` one turn on, the rest find nothing."""

    def __init__(self):
        self.calls = []
        self.returning = {}

    def __call__(self, req):
        self.calls.append(req.py_request_id)
        tag = self.returning.get(req.py_request_id)
        if tag is None:
            return (0, 0, -1, 0)
        return (0, NEXT_TURN, 0, tag)

    def take(self):
        out, self.calls = self.calls, []
        return out


def _ctx(**config_kwargs):
    p = F.make_pair(config_kwargs=config_kwargs)
    return p, p.ctx[0]


def test_ledger_away_epoch_moves_only_on_bump_away():
    ledger = F.round_trip_module("ledger").CtxLedger()
    rec = SimpleNamespace(rid=1, tag=11)
    e0, v0 = ledger.away_epoch, ledger.version
    ledger.add(rec)
    ledger.bump()
    ledger.remove(1)
    assert ledger.away_epoch == e0 and ledger.version == v0 + 3
    ledger.bump_away()
    assert ledger.away_epoch == e0 + 1 and ledger.version == v0 + 4


def test_long_queue_with_a_ledger_change_every_iteration_probes_at_most_the_head():
    """200 waiting requests with a plan / READY / land every iteration: only the queue head is re-probed."""
    p, ctx = _ctx()
    _plan(ctx, 7)
    probe = _Probe()
    waiting = _reqs(200)
    for it in range(20):
        ctx.ctx_plan(1000 + it, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")  # ledger.add
        ctx.ledger.bump()  # what a READY lookup or a send-complete does
        ctx.ledger.remove(1000 + it)
        ctx.admission(waiting, probe)
        assert len(probe.take()) <= 16
    # Only the first pass probes (the head); the others reuse the memo.
    assert ctx.stats["probes"] == 16
    assert ctx.stats["probe_skipped_tail"] == 20 * (200 - 16)
    assert ctx.stats["admission_passes"] == 20


def test_record_changes_other_than_away_keep_the_memo():
    p, ctx = _ctx(probe_head=0)
    _plan(ctx, 7)
    probe = _Probe()
    waiting = _reqs(40)
    ctx.admission(waiting, probe)
    assert len(probe.take()) == 40
    ctx.ctx_plan(8, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    ctx.ledger.bump()
    ctx.ledger.remove(8)
    ctx.admission(waiting, probe)
    assert probe.take() == []


def test_a_release_reprobes_only_the_head():
    p, ctx = _ctx()
    rec = _plan(ctx, 7, release=False)
    probe = _Probe()
    waiting = _reqs(40)
    ctx.admission(waiting, probe)
    assert probe.take() == list(range(16))
    ctx.admission(waiting, probe)
    assert probe.take() == []
    ctx.ctx_release(7)
    assert rec.state is CtxState.AWAY
    ctx.admission(waiting, probe)
    assert probe.take() == list(range(16))


def test_a_release_that_moves_nothing_keeps_the_memo():
    p, ctx = _ctx(probe_head=0)
    rec = _plan(ctx, 7, release=False)
    probe = _Probe()
    waiting = _reqs(8)
    ctx.admission(waiting, probe)
    probe.take()
    epoch = ctx.ledger.away_epoch
    rec.handle.away = lambda *a, **k: {"first_away_ordinal": -1}
    ctx.ctx_release(7)
    assert rec.state is CtxState.CANCELLED and ctx.ledger.away_epoch == epoch
    ctx.admission(waiting, probe)
    assert probe.take() == []


def test_a_returning_chain_beyond_the_head_is_held_once_it_reaches_the_head():
    p, ctx = _ctx(hold_iters=4)
    rec = _plan(ctx, 7)
    probe = _Probe()
    probe.returning[20] = rec.tag
    waiting = _reqs(40)
    assert ctx.admission(waiting, probe) == set()
    assert 20 not in probe.take()
    # Requests 0..4 are scheduled: request 20 is now 16th in the queue.
    waiting = waiting[5:]
    assert ctx.admission(waiting, probe) == {20}
    assert probe.take() == [16, 17, 18, 19, 20]
    assert ctx.stats["holds_return"] == 1


def test_probe_head_zero_probes_every_waiting_request():
    p, ctx = _ctx(probe_head=0)
    _plan(ctx, 7)
    probe = _Probe()
    ctx.admission(_reqs(200), probe)
    assert len(probe.take()) == 200
    assert ctx.stats["probe_skipped_tail"] == 0


def test_held_requests_do_not_use_head_slots():
    p, ctx = _ctx(hold_iters=8)
    rec = _plan(ctx, 7)
    probe = _Probe()
    probe.returning[0] = rec.tag
    waiting = _reqs(21)
    assert ctx.admission(waiting, probe) == {0}
    # Request 0 was probed and held: it took a head slot this pass only.
    assert probe.take() == list(range(16))
    ctx.ctx_step()
    assert ctx.admission(waiting, probe) == {0}
    # Held, request 0 is not a candidate: the head is now requests 1..16.
    assert probe.take() == [16]
    assert ctx.stats["probe_skipped_tail"] == 5 + 4
