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
"""The generation side's hot-path budget, on CPU (once seen behind
~35 s context steps): every hook kv_pool/gen_side.py runs on the executor thread costs at most BUDGET_MS of CPU per
request -- per step for the step's note -- with O(blocks) work at most, on chains of 1k and 4k blocks, with the real
GenPool and its real data structures (the directory answering at once, a KV cache manager whose page tables are numpy
arrays as KVCacheManagerV2's views are).

Hooks: on_received (a request's prompt pages registered), take (its end: the hold, its first gen_end's pages; in
pull_lazy also its footprint), release_ready (the step's note: the tick, the step's pieces, the partial releases of
what landed and, RELEASE_AFTER_TICKS later, its window pages and IndexMapper slot -- release_block_pages calls),
report_deficit and the room report (pull_lazy), update_batch (py_executor's guard before every update_resources: a
batch of 40 decoding requests, the held ones' pages given back); and the pool thread's gen_end of each request (the
GIL it holds is the executor's too: timed against the same budget, its message JSON-encoded as the directory client
does).

Not flaky by construction: every hook is checked by counters that do not depend on the machine -- the KV cache
manager's calls a request bounded by constants, the directory's round trips a request the same at 1k and 4k blocks
(a request's asks go by time, not by blocks), room reports at most one a room tick -- and by CPU time of this thread
(time.thread_time: other processes do not count), its median over the requests, against BUDGET_MS, and its growth
from 1k to 4k blocks against SCALING (linear is 4, quadratic 16). `check` is what both the budget test and its proofs
run: a planted O(n^2) in a hook, or a per-block round trip, fails it."""

__extra_import_path__ = ["."]

import ctypes
import json
import statistics
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, FA_REGIONS, TPB, WIN, small_layout  # noqa: E402
from dataplane_fakes import FakeCudart, StreamOrderedCopies  # noqa: E402
from gen_fakes import gs, kr  # noqa: E402

pytestmark = pytest.mark.cpu_only

BUDGET_MS = 2.0  # executor-thread CPU per request (per step for the step's note)
SCALING = 8.0  # cost at 4k blocks over cost at 1k at most (O(blocks) is 4; O(blocks^2) is 16)
SIZES = (1024, 4096)
REQUESTS = 24
FA_PG, WIN_PG = 0, 1
WIN_PAGES = 66  # a Muse Spark request's window pages (window 2048, tokens_per_block 32)


class Directory:
    """GenDirectory's calls, answered at once: a plan with nothing to copy (the movers pull, or it is not due), a
    gen_end holding everything. Every round trip counted by op."""

    def __init__(self):
        self.calls = Counter()
        self.on_landed = None

    def request(self, op, **fields):
        self.calls[op] += 1
        json.dumps(
            fields, separators=(",", ":")
        )  # what the directory client does with every message
        if op == "precopy_plan":
            return {
                "status": "ok",
                "left": int(fields.get("pages") or 1),
                "tasks": [],
                "wait_s": 5.0,
                "quota_bytes": 4 << 20,
                "quota_epoch": 1,
                "quota_bps": 2.5 * (1 << 30),
            }
        if op == "gen_end":
            return {"status": "ok", "hold": [[0, 1 << 30]]}
        return {"status": "ok"}

    def send(self, op, **fields):
        self.calls[op] += 1
        json.dumps(fields, separators=(",", ":"))
        return True


class Path:
    """The data path's calls (D2HPush's), doing nothing: no copy runs here, only the pool's own work is measured."""

    batch_pages = 1 << 20
    kind = "budget"

    def start(self, pool):
        pass

    def prepare(self, t):
        pass

    def submit(self, pieces):
        pass

    def report(self, rid, tids):
        return "copied", {"rid": rid, "tasks": tids}

    def pump(self, wait=True):
        return 0

    def close(self, deadline):
        pass


class Cache:
    """A request's KV cache as KVCacheManagerV2 hands it out: page indices per layer group as numpy views, the
    release_block_pages (full-attention groups; window groups too), stop_committing.
    Every call counted on its manager."""

    def __init__(self, manager, rid, fa, win):
        self.manager, self.rid = manager, rid
        self.pages = {FA: fa, WIN: win}

    def get_base_page_indices(self, group):
        self.manager.calls["get_base_page_indices"] += 1
        return self.pages[group]

    def release_block_pages(self, group, begin, end):
        self.manager.calls["release_block_pages"] += 1
        view = self.pages[group]
        n = int(np.count_nonzero(view[begin:end] >= 0))
        view[begin:end] = -1
        return n

    def stop_committing(self):
        self.manager.calls["stop_committing"] += 1


class Manager:
    """`kv_cache_map` and the calls of a generation rank's KVCacheManagerV2 the pool makes; the storage statistics of
    its two pool groups (the room's)."""

    def __init__(self):
        self.kv_cache_map = {}
        self.calls = Counter()
        self._slot = 0

    def admit(self, rid, blocks):
        fa = np.arange(
            self._slot, self._slot + blocks + 2, dtype=np.int32
        )  # + its decode's own pages
        self._slot += blocks + 2
        win = np.full(blocks + 2, -1, dtype=np.int32)
        win[-WIN_PAGES:] = np.arange(WIN_PAGES, dtype=np.int32)
        self.kv_cache_map[rid] = Cache(self, rid, fa, win)

    def release_index_slot(self, rid):
        self.calls["release_index_slot"] += 1

    def stats(self):
        self.calls["stats"] += 1
        return {FA_PG: (1 << 20, 1 << 19), WIN_PG: (2611, 1000)}


def regions():
    """(base, stride, size) of the full-attention group's regions (no memory behind them: nothing is copied)."""
    return [(0x10_0000_0000 + (r << 32), n, n) for r, (n, _el) in enumerate(FA_REGIONS)]


def make_pool(writeback, clock, release_window=True):
    manager = Manager()
    directory = Directory()
    groups = (
        gs.PoolGroups(
            layers={FA: (FA_PG, False), WIN: (WIN_PG, True)},
            fa=FA_PG,
            win=(WIN_PG,),
            stats=manager.stats,
        )
        if writeback == "pull_lazy"
        else None
    )
    pool = gs.GenPool(
        directory=directory,
        layout=small_layout(),
        fa_regions=regions(),
        machine="m1",
        gen=("g", 0),
        arenas=None,
        copier=None,
        path=Path(),
        threads=False,
        clock=clock,
        wall=clock,
        tunables=gs.GenTunables(step_s=0.05),
        source=SimpleNamespace(
            kind="fake", spans=[], register_s=0.0, error=None, close=lambda: None
        ),
        writeback=writeback,
        groups=groups,
        release_window=release_window,
    )
    return pool, manager, directory


def request(rid, blocks):
    return SimpleNamespace(
        py_request_id=rid,
        py_prompt_len=blocks * TPB + 3,
        py_max_new_tokens=64,
        py_decoding_iter=1,
        is_generation_only_request=True,
        py_disaggregated_params=SimpleNamespace(disagg_request_id=rid),
    )


def cpu(fn, *args):
    """fn(*args) and this thread's CPU seconds for it."""
    t0 = time.thread_time()
    out = fn(*args)
    return out, time.thread_time() - t0


def run(blocks, writeback):
    """REQUESTS requests of `blocks` blocks through every executor-thread hook; per hook the median CPU ms per
    request (per step for release_ready), and the counters per request."""
    now = [100.0]
    pool, manager, directory = make_pool(writeback, lambda: now[0])
    ms = {
        k: []
        for k in (
            "on_received",
            "take",
            "release_ready",
            "report_deficit",
            "room",
            "gen_end",
            "update_batch",
        )
    }
    decoding = SimpleNamespace(
        generation_requests=[SimpleNamespace(py_request_id=1 << 20 | j) for j in range(40)]
    )
    reqs = []
    for i in range(REQUESTS):
        rid = 1000 + i
        manager.admit(rid, blocks)
        req = request(rid, blocks)
        reqs.append(req)
        _, dt = cpu(pool.on_received, req, manager)
        ms["on_received"].append(dt)
    pool.pump(now[0])  # (the pool thread: registered)
    for req in reqs:
        held, dt = cpu(pool.take, req, manager)
        assert held, "a request whose blocks did not land is held"
        ms["take"].append(dt)
    _, dt = cpu(
        pool.pump, now[0]
    )  # the pool thread: every request's gen_end (named pages), its answer: hold all
    ms["gen_end"] = [dt / REQUESTS]
    for req in reqs:  # what landed comes back in a few ranges a request (the receiver thread)
        third = blocks // 3
        pool.on_directory_message(
            {
                "op": "landed",
                "rid": str(req.py_request_id),
                "tasks": [[0, 0, third, False, False], [0, 2 * third, third, False, False]],
            }
        )
    for step in range(
        3 * REQUESTS + gs.RELEASE_AFTER_TICKS
    ):  # the steps' notes: partial and post-hold releases
        now[0] += 0.05
        if writeback == "pull_lazy" and step % 2:
            _, dt = cpu(pool.report_deficit, FA_PG, 128, None, 64)
            ms["report_deficit"].append(dt)
        _, dt = cpu(pool.release_ready)
        ms["release_ready"].append(dt)
        kept, dt = cpu(pool.update_batch, decoding)
        assert kept is decoding  # (none of them gave pages back)
        ms["update_batch"].append(dt)
        if writeback == "pull_lazy":
            now[0] += gs.ROOM_GAP_S
            _, dt = cpu(pool._room_tick, now[0])
            ms["room"].append(dt)
        pool.pump(now[0])
    out = {k: statistics.median(v) * 1e3 for k, v in ms.items() if v}
    per = {k: v / REQUESTS for k, v in (manager.calls + directory.calls).items() if k != "room"}
    per_tick = directory.calls["room"] / max(
        1, len(ms["room"])
    )  # room reports go by time, not by request
    pool.close(timeout_s=1.0)
    return out, per, per_tick


def check(writeback, sizes=SIZES):
    """The budget of every executor-thread hook (see the module doc); raises AssertionError on a breach."""
    results = {b: run(b, writeback) for b in sizes}
    small, big = (results[b][0] for b in sizes)
    for hook, ms in big.items():
        assert ms <= BUDGET_MS, (
            f"{writeback} {hook}: {ms:.3f} ms of executor CPU at {sizes[-1]} blocks > {BUDGET_MS}"
        )
        if small.get(hook, 0) > 0.05:  # (too small to time: its counters guard it)
            ratio = ms / small[hook]
            assert ratio <= SCALING, (
                f"{writeback} {hook}: {ratio:.1f} x the cost from {sizes[0]} to {sizes[-1]} "
                f"blocks (O(blocks) is {sizes[-1] / sizes[0]:.0f} x)"
            )
    rounds = {}
    for b in sizes:
        _ms, per, per_tick = results[b]
        lookups = per.get("get_base_page_indices", 0)
        assert lookups <= (4 if writeback == "pull_lazy" else 2), (
            f"{writeback} {b}: {lookups} page-table reads a request"
        )
        rounds[b] = sum(
            v for k, v in per.items() if k in ("gen_end", "precopy_plan", "lost", "copied")
        )
        assert rounds[b] <= 12, f"{writeback} {b}: {rounds[b]:.1f} directory round trips a request"
        releases = per.get("release_block_pages", 0)
        assert releases <= 4, f"{writeback} {b}: {releases} release_block_pages calls a request"
        assert per_tick <= 1, f"{writeback} {b}: {per_tick:.1f} room reports a room tick"
    assert rounds[sizes[-1]] <= rounds[sizes[0]] + 1, (
        f"{writeback}: {rounds} directory round trips a request at "
        f"{sizes} blocks: they grow with the blocks"
    )
    return results


@pytest.mark.parametrize("writeback", ["d2h", "pull_lazy"])
def test_every_generation_hot_path_hook_keeps_its_budget(writeback):
    results = check(writeback)
    for b, (ms, per, per_tick) in results.items():
        print(
            f"\n[budget {writeback} {b} blocks] ms {dict((k, round(v, 3)) for k, v in ms.items())} "
            f"per request {dict(per)} room reports a tick {per_tick:.2f}"
        )


def test_a_planted_quadratic_hook_breaks_the_budget(monkeypatch):
    """The check is a real one: a page-table read that does O(blocks^2) work fails it."""
    fa_pages = gs.GenPool._fa_pages

    def quadratic(self, cache, blocks):
        pages = fa_pages(self, cache, blocks)
        if pages is not None:
            listed = pages.tolist()
            for p in listed[:blocks]:  # every block looks itself up in the list: O(blocks^2)
                listed.index(p)
        return pages

    monkeypatch.setattr(gs.GenPool, "_fa_pages", quadratic)
    with pytest.raises(AssertionError, match="on_received|take"):
        check("d2h")


def test_a_planted_per_block_round_trip_breaks_the_budget(monkeypatch):
    """The check is a real one: a gen_end sent once per block fails it -- on the pool thread's time a request, and
    on its round-trip counter."""
    send_end = gs.GenPool._send_end

    def per_block(self, st, now):
        for _ in range(st.blocks):
            self.directory.request("gen_end", rid=st.urid, gen=list(st.gen))
        send_end(self, st, now)

    monkeypatch.setattr(gs.GenPool, "_send_end", per_block)
    with pytest.raises(AssertionError, match="gen_end|round trips"):
        check("d2h")


# ---------------------------------------------------------------------------------------------------------------
# the pre-copy path's CUDA events (a context engine once destroyed one per batch at seconds a call)

STEPS = 300
STEP_PAGES = 64


def pre_copy_events(steps: int = STEPS) -> tuple:
    """The pre-copy path as create_for_executor builds it -- D2HPush over a BatchCopier whose events are
    remote.CudaEvents (on FakeCudart here), max_inflight 2 -- for `steps` steps of one batch each: its copy thread's
    issue and wait (`pump`). Returns (events.stats(), FakeCudart)."""
    stream = StreamOrderedCopies()
    rt = FakeCudart(stream, not_ready=1)
    events = kr.CudaEvents(runtime=rt, sleep=lambda s: None)
    copier = kr.BatchCopier(7, engine=stream, events=events, batch_pages=STEP_PAGES, max_inflight=2)
    path = gs.D2HPush(copier, None, SimpleNamespace(copies_per_page=1), threads=False)
    ran = []
    path.start(
        SimpleNamespace(
            _pieces_ran=ran.append,
            _pieces_failed=lambda pieces, exc: None,
            _pieces_unissued=lambda pieces: None,
        )
    )
    page = 4096
    src, dst = (ctypes.c_ubyte * (STEP_PAGES * page))(), (ctypes.c_ubyte * (STEP_PAGES * page))()
    offsets = np.arange(STEP_PAGES, dtype=np.int64) * page
    task = SimpleNamespace(
        dsts=ctypes.addressof(dst) + offsets,
        srcs=ctypes.addressof(src) + offsets,
        sizes=np.full(STEP_PAGES, page, dtype=np.int64),
    )
    for _ in range(steps):
        path.submit([(task, 0, STEP_PAGES)])
        path.pump(wait=True)
    assert len(ran) == steps, f"{len(ran)} of {steps} steps' batches ran"
    return events.stats(), rt


def check_events(stats: dict, rt: FakeCudart, steps: int) -> None:
    """Per step: no event created once the batches in flight have theirs (max_inflight + 1 at most, ever), none
    destroyed; every event DisableTiming without BlockingSync, waits polled."""
    assert stats["created"] <= 3, f"{stats['created']} events created over {steps} steps"
    assert stats["destroyed"] == 0 and rt.calls.get("destroy", 0) == 0, (
        f"{stats['destroyed']} events destroyed"
    )
    assert (
        set(rt.created_flags) == {rt.cudaEventDisableTiming} and rt.calls.get("synchronize", 0) == 0
    )


def test_the_pre_copy_path_makes_no_cuda_event_per_step():
    stats, rt = pre_copy_events()
    check_events(stats, rt, STEPS)
    assert stats["reused"] >= STEPS - 3 and stats["waits"] == STEPS


def test_the_gen_stats_line_carries_the_pre_copy_copier_s_events():
    events = kr.CudaEvents(runtime=FakeCudart(StreamOrderedCopies()))
    events.release(events.record(7))
    line = gs.GenPool._event_counts(
        SimpleNamespace(path=SimpleNamespace(copier=SimpleNamespace(_events=events)))
    )
    assert line == {
        "flags": "disable_timing",
        "created": 1,
        "reused": 0,
        "destroyed": 0,
        "waits": 0,
        "polls": 0,
        "thread_binds": 0,
        "free": 1,
    }
    assert (
        gs.GenPool._event_counts(SimpleNamespace(path=Path())) is None
    )  # a stand-in path: nothing to report


def test_with_an_event_made_per_batch_put_back_the_event_check_fails(monkeypatch):
    monkeypatch.setattr(
        kr.CudaEvents, "release", lambda self, event: self._rt.cudaEventDestroy(event)
    )
    stats, rt = pre_copy_events()
    with pytest.raises(AssertionError, match="created|destroyed"):
        check_events(stats, rt, STEPS)
