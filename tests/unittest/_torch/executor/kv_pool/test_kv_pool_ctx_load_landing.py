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
"""CtxPool.load's two hooks for an in-pass load (connectors/landing_gate.py), on CPU against the real directory, arenas,
mover and the copy stream that runs its copies only when an event after them is waited for
(dataplane_fakes.StreamOrderedCopies):

- `claim` comes once the copies are planned and before any is queued: refused, the load queues nothing and writes no
  page, fails re-offerable and gives its grants back; `issued` never comes;
- `issued` comes exactly once, when every copy of the load is queued and none has run yet (the host has not waited
  for them): the event the gate records there is the one the pass's forward waits for;
- a load whose copy fails never reports `issued`;
- without the hooks a load is the one test_kv_pool_ctx_side.py checks.
xxhash is required (the signatures are xxh3_64)."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, World, chain, snapshot_blocks  # noqa: E402
from dataplane_fakes import StreamOrderedCopies, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402


@pytest.fixture
def world():
    w = World()
    yield w
    w.close()


def bound_turn(w, rid, hashes, end):
    """The next turn of a stored chain, bound at end unit `end`: its pages FA [0, end) and the window at `end`."""
    w.pool.lookup_ahead(rid, None, hashes, len(hashes) - 1)
    w.pump()
    w.pool.note_unit(rid, len(hashes), snapshot_blocks(len(hashes)), bind=False)
    win = snapshot_blocks(end)
    w.pool.bind(rid, 0, end, {WIN: win}, snapshot=win)
    w.pump()
    placed = [(FA, b, b) for b in range(end)] + [(WIN, b, b) for b in win]
    return [(g, hashes[b], i) for g, b, i in placed], placed


def test_a_refused_claim_queues_nothing_writes_nothing_and_gives_the_grants_back(world):
    w = world
    hashes = chain(14, 1)
    w.store(hashes, 10)
    pages, placed = bound_turn(w, 1, hashes, 10)
    before = {(g, i): w.device.read(g, i) for g, _b, i in placed}
    issued = []
    queued_at_claim = []

    def claim():
        queued_at_claim.append(len(w.load_stream.issued))
        return False

    result = w.pool.load(1, pages, w.load_copier, claim=claim, issued=lambda: issued.append(1))
    assert not result.ok and result.reoffer
    assert queued_at_claim == [0] and issued == []
    assert w.load_stream.issued == []  # no copy of the load was ever queued
    assert {(g, i): w.device.read(g, i) for g, _b, i in placed} == before
    w.pump()
    assert w.reads_held() == 0  # the grants went back with its load_done
    assert w.pool.counts["load_failed"] == 1


def test_issued_comes_once_every_copy_is_queued_and_before_any_ran(world):
    w = world
    hashes = chain(14, 1)
    data = w.store(hashes, 10)
    pages, placed = bound_turn(w, 1, hashes, 10)
    seen = []

    def claim():
        seen.append(("claim", len(w.load_stream.issued)))
        return True

    def issued():
        seen.append(("issued", len(w.load_stream.issued), len(w.load_stream.pending)))

    result = w.pool.load(1, pages, w.load_copier, claim=claim, issued=issued)
    assert result.ok and result.pages == len(placed)
    assert [s[0] for s in seen] == ["claim", "issued"] and seen[0][1] == 0
    _name, queued, pending = seen[1]
    assert pending == queued  # none of them had run: the host had not waited for them yet
    # Every copy that writes one of the load's device pages was queued before `issued` (the read-back's copies, into
    # the check area, come after it).
    device = [(a, a + n) for g, _b, i in placed for a, n in w.device.regions(g, i)]
    writes = [
        k
        for k, (dst, _src, _n, _ran) in enumerate(w.load_stream.issued)
        if any(lo <= dst < hi for lo, hi in device)
    ]
    assert writes and max(writes) < queued
    assert all(w.device.read(g, i) == data[(g, b)] for g, b, i in placed) and w.violations() == []


def test_a_load_whose_copy_fails_never_reports_issued(monkeypatch):
    w = World()
    try:
        hashes = chain(14, 1)
        w.store(hashes, 10)
        pages, _placed = bound_turn(w, 1, hashes, 10)
        failing = StreamOrderedCopies(fail_on_call=1)
        copier = kr.BatchCopier(9, engine=failing, events=failing, max_inflight=64, limits=w.limits)
        issued = []
        result = w.pool.load(1, pages, copier, claim=lambda: True, issued=lambda: issued.append(1))
        assert not result.ok and issued == []
    finally:
        w.close()
