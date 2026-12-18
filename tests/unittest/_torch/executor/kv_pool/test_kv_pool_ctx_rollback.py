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
"""The rewind (mainline's TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL) on a context rank, on CPU against the real
in-process directory (ctx_fakes.World):

the context pool's lookups carry the connector's tail and window (TRTLLM_KV_POOL_REWIND_TAIL=0: neither -- exact ends
only); a resume inside a deeper end's tail binds naming that end and loads the point's own window out of that end's
snapshot -- the bytes that end's turn wrote; the stats line's rollback_* keys count it. The connector's leader side:
test_kv_pool_ctx_connector_hooks.py (the rewind tail section)."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, WINDOW_BLOCKS, World, chain, snapshot_blocks  # noqa: E402
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import REWIND_TAIL_ENV  # noqa: E402

TAIL = 3


def tail_snapshot(end: int):
    """An end's window snapshot with the rewind tail: its window and TAIL blocks below it (no sinks)."""
    return list(range(max(0, end - WINDOW_BLOCKS - TAIL), end))


def rewritten(a, keep: int, n: int, seed: int):
    """A prompt sharing the first `keep` blocks of `a`, then blocks of its own up to `n`."""
    return list(a[:keep]) + chain(n, seed)[keep:]


@pytest.fixture
def world(monkeypatch):
    monkeypatch.delenv(REWIND_TAIL_ENV, raising=False)
    w = World()
    yield w
    w.close()


def test_a_resume_inside_a_deeper_end_s_tail_loads_the_point_s_window_out_of_that_end_s_snapshot(
    world,
):
    w = world
    w.pool.set_rewind_tail(TAIL, WINDOW_BLOCKS)
    a = chain(12, 1)
    data = w.store(
        a, 12, win=tail_snapshot(12)
    )  # the end at 12: FA [0, 12), window pages of blocks 5-11
    b = rewritten(a, 10, 14, 2)  # the next turn rewrote the last two blocks
    w.pool.lookup_ahead(1, 501, b, 13)
    w.pump()
    (lookup,) = [f for f in w.sent("lookup") if f["rid"] == "501"]
    assert (lookup["tail"], lookup["window"]) == (TAIL, WINDOW_BLOCKS)
    answer = w.pool.answer(1)
    e = w.unit(a, 12)
    assert (answer.fa_blocks, answer.resume, answer.unit, answer.unit_end) == (10, 10, e.uid, 12)
    assert answer.end_unit(10) == (e.uid, 12, None) and answer.end_unit(8) == (
        None,
        8,
        None,
    )  # (no own tail)
    w.pool.note_unit(1, 14, tail_snapshot(14), bind=False)
    win = snapshot_blocks(10)  # the point's own window, blocks 6-9: a subset of the end's snapshot
    w.pool.bind(1, 0, 10, {WIN: win}, snapshot=tail_snapshot(12), unit=e.uid, unit_end=12)
    w.pump()
    (bind,) = [f for f in w.sent("bind") if f["rid"] == "501"]
    assert (bind["hit"], bind["unit"], bind["win_pages"]) == (10, e.uid, len(tail_snapshot(14)))
    placed = [(FA, x, x) for x in range(10)] + [(WIN, x, x) for x in win]
    result = w.pool.load(1, [(g, b[x], i) for g, x, i in placed], w.load_copier)
    assert result.ok and w.pool.verdict(1).ok and w.violations() == []
    assert all(
        w.device.read(g, i) == data[(g, x)] for g, x, i in placed
    )  # that end's turn's bytes, its order
    assert w.d.counts["rollback_binds"] == 1 and w.d.counts.get("bind_short", 0) == 0
    stats = w.pool.stats()
    assert (
        stats["rollback_on"],
        stats["rollback_tail_blocks"],
        stats["rollback_window_blocks"],
    ) == (True, TAIL, 4)
    assert stats["rollback_depth"]["le_2"] == 1 and sum(stats["rollback_depth"].values()) == 1
    assert (stats["counts"]["rollback_resumes"], stats["counts"]["rollback_blocks"]) == (1, 2)


def test_with_the_rewind_tail_off_lookups_carry_no_tail_and_resume_only_at_exact_ends(monkeypatch):
    monkeypatch.setenv(REWIND_TAIL_ENV, "0")
    w = World()
    try:
        w.pool.set_rewind_tail(TAIL, WINDOW_BLOCKS)  # the connector's tail: ignored (the ablation)
        a = chain(12, 1)
        w.store(a, 12, win=tail_snapshot(12))
        w.pool.lookup_ahead(1, 501, rewritten(a, 10, 14, 2), 13)
        w.pump()
        (lookup,) = [f for f in w.sent("lookup") if f["rid"] == "501"]
        assert "tail" not in lookup and "window" not in lookup
        answer = w.pool.answer(1)
        assert (answer.fa_blocks, answer.resume, answer.unit) == (10, 0, None)
        stats = w.pool.stats()
        assert (
            stats["rollback_on"],
            stats["rollback_tail_blocks"],
            stats["rollback_window_blocks"],
        ) == (False, 0, 0)
    finally:
        w.close()


def test_a_connector_without_a_tail_sends_none(world):
    """The tail off at the connector (no WINDOW_REWIND_TAIL): set_rewind_tail(0) -- lookups as before."""
    w = world
    w.pool.set_rewind_tail(0, WINDOW_BLOCKS)
    w.pool.lookup_ahead(1, 501, chain(6, 3), 5)
    w.pump()
    (lookup,) = [f for f in w.sent("lookup") if f["rid"] == "501"]
    assert "tail" not in lookup and "window" not in lookup and w.pool.rewind_window == 0
    assert w.pool.stats()["rollback_on"] is True  # (the switch is on; the connector has no tail)
