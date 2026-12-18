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
"""A context rank's per-request timeline (TRTLLM_KV_POOL_REQ_TIMELINE; ctx_side.Timeline) on the real CtxPool and the
real directory (ctx_fakes.World): one `timeline {json}` line a request when its life on the rank ends -- a hand-off, a
release, the pool's close -- written by the directory thread (pump_outbox), never by a hook. The line parses; a
continuing request's times come in its life's order (arrival, lookup, admission, bind, its load's start / bind ready
/ copies / done, its passes, the send gate's question, the hand-off and its send); its load's bytes are split by
source; the scheduler's hold reasons are counted; a run again (keep) is counted on the same timeline. Off: no line,
and the rank sends the directory exactly what it sends with the timeline on."""

__extra_import_path__ = ["."]

import json

import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, TPB, WIN, World, chain, snapshot_blocks  # noqa: E402
from test_kv_pool_ctx_side import save_pass, second_turn  # noqa: E402

pytestmark = pytest.mark.cpu_only

from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402

ORDER = (
    "arrival",
    "lookup_sent",
    "lookup_answer",
    "admission",
    "bind_sent",
    "bind_reply",
    "load.start",
    "load.bind_ready",
    "load.copied",
    "verdict",
    "load.done",
    "first_pass",
    "ctx_done",
    "handoff",
    "handoff_sent",
)


def lines_of(monkeypatch):
    """The pool's log lines, as they are written."""
    out = []
    monkeypatch.setattr(kc, "_log", lambda level, text: out.append(text))
    return out


def timelines(lines):
    return [json.loads(text.split(" timeline ", 1)[1]) for text in lines if " timeline " in text]


def life(w, t):
    """A stored chain, its next turn continued (a load at end 6, two passes, the gate's question, the hand-off), a
    request the scheduler holds twice and then releases (cancelled), and one that runs again (keep). `t`: the clock,
    stepped between the hooks. Returns what the rank sent the directory."""

    def step():
        t[0] += 0.01

    hashes = chain(12, 31)
    w.store(hashes, 6)
    step()
    result, _placed = second_turn(w, 10, hashes, 6, urid=110)
    assert result.ok, result
    step()
    w.pump()
    w.pool.note_admission([], [10], reasons={})
    step()
    save_pass(w, 10, hashes, range(6, 9), seed=7, base=20)
    w.pool.complete_saves()
    step()
    save_pass(w, 10, hashes, range(9, 12), seed=8, base=20)
    save_pass(w, 10, hashes, snapshot_blocks(12), seed=9, group=0, base=20)
    w.pool.complete_saves()
    w.pump()
    step()
    assert w.pool.verdict(10).ok
    step()
    assert w.pool.handoff(10, [("g", 0, 110)], max_new=64, isl=12 * TPB + 3)
    step()
    w.pump()
    other = chain(4, 50)
    w.pool.lookup_ahead(20, 120, other, 3)
    w.pump()
    for _ in range(2):
        step()
        w.pool.note_admission([], [], reasons={20: "started_bound"})
    w.pool.note_admission([20], [], reasons={20: "page_refused"})
    w.pool.note_unit(20, 4, snapshot_blocks(4))
    w.pump()
    step()
    assert w.pool.release(20, "cancelled")
    w.pump()
    w.pool.lookup_ahead(30, 130, chain(4, 60), 3)
    w.pump()
    assert w.pool.release(30, "restart", keep=True)
    w.pump()
    return [(op, {k: v for k, v in f.items()}) for op, f in w.client.calls]


def test_a_continuing_request_s_line_parses_and_its_times_come_in_order(monkeypatch):
    lines = lines_of(monkeypatch)
    t = [100.0]
    w = World(timeline=True, clock=lambda: t[0])
    try:
        life(w, t)
        got = {tl["drid"]: tl for tl in timelines(lines)}
        assert set(got) == {
            "9001",
            "110",
            "120",
        }  # the first turn, the continued one, the released one
        tl = got["110"]
        assert (tl["rank"], tl["machine"], tl["end"], tl["isl"], tl["isl_blocks"], tl["tpb"]) == (
            0,
            "m0",
            "handoff",
            12 * TPB + 3,
            12,
            w.pool.tokens_per_block,
        )
        times = dict(tl["t"])
        (load,) = tl["loads"]
        times.update({f"load.{k}": load[k] for k in ("start", "bind_ready", "copied", "done")})
        assert set(ORDER) <= set(times), sorted(set(ORDER) - set(times))
        seq = [times[k] for k in ORDER]
        assert seq == sorted(seq), list(zip(ORDER, seq))
        assert (
            times["first_scheduled"]
            <= times["first_pass"]
            <= times["last_pass"]
            <= times["ctx_done"]
        )
        assert times["arrival"] == 0.0 and times["handoff_sent"] > 0
        page = {g.group_id: g.page_bytes for g in w.layout.groups}
        assert load["ok"] and load["pages"] == 6 + len(snapshot_blocks(6))
        assert (
            load["remote"] == 6 * page[FA]
        )  # the chain's FA copy is the generation machine's (its pre-copy)
        assert (
            load["local"] == len(snapshot_blocks(6)) * page[0]
        )  # its window snapshot this machine wrote
        assert load["gen"] == 0 and load["bind_s"] >= 0
        assert (tl["bind_status"], tl["passes"], tl["restarts"], tl["held"]) == ("ok", 3, 0, {})
        first = got["9001"]
        assert first["end"] == "handoff" and first["loads"] == [] and first["binds"] == 1
        assert w.pool.counts["timelines"] == 3 and w.pool.counts["timeline_errors"] == 0
    finally:
        w.close()


def test_a_held_and_released_request_says_why_and_a_run_again_stays_open_until_the_close(
    monkeypatch,
):
    lines = lines_of(monkeypatch)
    t = [100.0]
    w = World(timeline=True, clock=lambda: t[0])
    life(w, t)
    gone = {tl["drid"]: tl for tl in timelines(lines)}["120"]
    assert gone["end"] == "cancelled" and gone["held"] == {"started_bound": 2, "page_refused": 1}
    assert 0 < gone["held_first"] < gone["held_last"] <= gone["t"]["end"]
    assert "130" not in {
        tl["drid"] for tl in timelines(lines)
    }  # ran again (keep): its life goes on
    w.close()
    still = {tl["drid"]: tl for tl in timelines(lines)}["130"]
    assert still["end"] == "open_at_close" and still["restarts"] == 1 and "restart" in still["t"]


def test_off_there_is_no_line_and_the_rank_sends_the_directory_the_same_messages(monkeypatch):
    lines = lines_of(monkeypatch)
    sent = {}
    for on in (False, True):
        t = [100.0]
        w = World(timeline=on, clock=lambda: t[0])
        try:
            sent[on] = life(w, t)
            assert ("timelines" in w.pool.counts) is on
            assert ("timeline" in json.dumps(w.pool.stats())) is on
        finally:
            w.close()
        if not on:
            assert not timelines(lines)
    assert sent[False] == sent[True]


def test_the_line_is_written_by_the_directory_thread_never_by_a_hook(monkeypatch):
    """Every timeline line comes out of pump_outbox (the directory thread) or the close: none while a hook runs."""
    lines = lines_of(monkeypatch)
    inside = []
    for name in ("handoff", "release", "snapshot", "note_admission", "verdict"):
        fn = getattr(kc.CtxPool, name)

        def wrapped(self, *a, _fn=fn, _name=name, **kw):
            before = len(timelines(lines))
            out = _fn(self, *a, **kw)
            if len(timelines(lines)) != before:
                inside.append(_name)
            return out

        monkeypatch.setattr(kc.CtxPool, name, wrapped)
    t = [100.0]
    w = World(timeline=True, clock=lambda: t[0])
    try:
        life(w, t)
    finally:
        w.close()
    assert inside == [] and len(timelines(lines)) == 4


# ---------------------------------------------------------------------------------------------------------------
# a load's breakdown: queued, bind ready, issue, the GPU's wait and copy (the loader's stamps), copied, done,
# schedulable


class Stamps:
    """The worker's _LoadStamps as CtxPool.load drives them: the marks in order (the wait for the pages' previous
    owner in between, `wait_ready`), and the GPU intervals `read` answers once the copies ran."""

    def __init__(self):
        self.calls = []

    def mark(self, name):
        self.calls.append(name)

    def read(self):
        self.calls.append("read")
        return {"gpu_wait_ms": 412.5, "gpu_copy_ms": 27.25}


def loaded_turn(w, t, stamps, queued_at):
    """A stored chain's next turn: its load at end unit 6 with the loader's stamps and the executor's queue time, the
    clock stepped between the bind and the load."""
    hashes = chain(12, 41)
    w.store(hashes, 6)
    w.pool.lookup_ahead(10, 110, hashes, 11)
    w.pump()
    w.pool.note_unit(10, 12, snapshot_blocks(12), bind=False)
    win = snapshot_blocks(6)
    w.pool.bind(10, 0, 6, {WIN: win}, snapshot=win)
    w.pump()
    t[0] += 0.05
    placed = [(FA, b, b) for b in range(6)] + [(WIN, b, b) for b in win]
    result = w.pool.load(
        10,
        [(g, hashes[b], i) for g, b, i in placed],
        w.load_copier,
        wait_ready=lambda: stamps.calls.append("wait"),
        stamps=stamps,
        queued_at=queued_at,
    )
    assert result.ok, result
    return hashes


def test_a_load_s_breakdown_comes_in_order_with_the_gpu_s_wait_and_copy_and_its_schedulable_time(
    monkeypatch,
):
    lines = lines_of(monkeypatch)
    t = [100.0]
    w = World(timeline=True, clock=lambda: t[0])
    try:
        stamps = Stamps()
        loaded_turn(w, t, stamps, queued_at=t[0] + 0.02)
        assert stamps.calls == [
            "issue",
            "wait",
            "start",
            "end",
            "read",
        ]  # the GPU's wait sits between issue / start
        t[0] += 0.1
        w.pool.note_schedulable(10)  # the connector resumed it (finish_prefix_loads)
        assert w.pool.verdict(10).ok
        assert w.pool.handoff(10, [("g", 0, 110)], max_new=8)
        w.pump()
        (tl,) = [x for x in timelines(lines) if x["drid"] == "110"]
        (load,) = tl["loads"]
        order = [
            load[k]
            for k in ("queued", "start", "bind_ready", "issue", "copied", "done", "schedulable")
        ]
        assert order == sorted(order) and load["schedulable"] > load["done"], load
        assert (load["gpu_wait_ms"], load["gpu_copy_ms"], load["gen_s"]) == (412.5, 27.25, 0.0)
        assert tl["t"]["schedulable"] == load["schedulable"]
    finally:
        w.close()


def test_off_the_loader_s_stamps_are_never_touched_and_schedulable_is_nothing():
    w = World(timeline=False)
    try:
        stamps = Stamps()
        loaded_turn(w, [100.0], stamps, queued_at=None)
        w.pool.note_schedulable(10)
        assert stamps.calls == ["wait"]  # only the wait for the pages' previous owner, as always
        assert w.pool._state(10).tl is None
    finally:
        w.close()


def test_the_loader_s_stamps_time_the_wait_and_the_copies_on_its_stream(monkeypatch):
    """The store worker's _LoadStamps (made at a pool loader's start with the timeline on): three timing events on its
    stream, gpu_wait_ms from issue to start and gpu_copy_ms from start to end, read once a load after the end event
    synchronized -- nothing while a mark is missing."""
    import torch

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as mw

    times = iter([0.0, 412.5, 439.75])  # each record's GPU time, ms: issue, start, end

    class FakeEvent:
        def __init__(self, enable_timing=False):
            self.timing, self.at, self.synced, self.stream = enable_timing, None, False, None

        def record(self, stream):
            self.at, self.stream = next(times), stream

        def synchronize(self):
            self.synced = True

        def elapsed_time(self, other):
            return other.at - self.at

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    stamps = mw._LoadStamps("load-stream")
    assert all(e.timing for e in stamps.events.values()) and stamps.read() == {}
    for name in ("issue", "start", "end"):
        stamps.mark(name)
    assert stamps.read() == {"gpu_wait_ms": 412.5, "gpu_copy_ms": 27.25}
    assert stamps.events["end"].synced and {e.stream for e in stamps.events.values()} == {
        "load-stream"
    }
    assert stamps.read() == {}  # once a load
