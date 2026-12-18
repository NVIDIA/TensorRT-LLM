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
"""A held request's pages go back only after its cache's last resize (in a pull_lazy smoke run every generation
rank's executor died on "LogicError: resize: this cache's window pages were released (releaseBlockPages); it may only
be closed").

The order in the overlap executor (py_executor's loop): iteration i ends request R inside `_process_previous_batch`
-- `_handle_responses` terminates it (the pool's `take`) -- and only then runs that batch's update_resources, which
resizes every generation request of the batch, finished ones too; the batch launched in iteration i may hold R as
well (scheduled before its end was known): iteration i+1's update_resources resizes it once more. The pool's tick
(`release_ready`) runs at the end of each iteration. Here: the real GenPool (pull_lazy, its window release on) and
the real KVCacheManagerV2.update_resources over a KvCache stand-in whose resize raises exactly that LogicError once
any of its pages were released. Before the fix the window pages went back in `take` and the first update_resources
raised; now every release of a held request (its window pages, its IndexMapper slot, its partial releases) waits
RELEASE_AFTER_TICKS ticks and until no launched, unprocessed batch holds the request (`in_flight`), past those
resizes. And the guard, with KVCacheManagerV2 unchanged (its file stays the image's): py_executor hands update_resources
the pool's `update_batch`, which leaves out a request some of whose pages went back -- counted, never a crash."""

__extra_import_path__ = ["."]

import __future__

import ast
import os
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, FA_REGIONS, TPB, WIN, small_layout  # noqa: E402
from gen_fakes import gs  # noqa: E402

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState  # noqa: E402

pytestmark = pytest.mark.cpu_only


def real_update_resources():
    """KVCacheManagerV2.update_resources, the real source (kv_cache/kv_cache_manager_v2.py; the CPU harness's module of
    that name is a stand-in), compiled on its own: what it reads of its manager is Manager below."""
    path = os.path.join(
        os.path.dirname(os.path.dirname(gs.__file__)), "kv_cache", "kv_cache_manager_v2.py"
    )
    with open(path) as f:
        src = f.read()
    (cls,) = [
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "KVCacheManagerV2"
    ]
    (fn,) = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "update_resources"]
    from tensorrt_llm.logger import logger

    ns = {
        "LlmRequestState": LlmRequestState,
        "logger": logger,
        "ScheduledRequests": object,
        "_update_kv_cache_draft_token_location": lambda *a, **k: None,
    }
    # Postponed annotations: Python 3.12 evaluates a def's annotations as it runs (stand-ins may not be subscriptable);
    # 3.14 defers them -- read once here, as 3.12 would.
    code = compile(
        textwrap.dedent(ast.get_source_segment(src, fn)),
        path,
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, ns)  # noqa: S102
    getattr(ns["update_resources"], "__annotations__", None)
    return ns["update_resources"]


RELEASED = (
    "resize: this cache's window pages were released (releaseBlockPages); it may only be closed"
)


class LogicError(RuntimeError):
    """tensorrt_llm's C++ LogicError as the KvCache binding raises it."""


class Cache:
    """The KvCache calls the pool and update_resources make; every call in order (`calls`)."""

    def __init__(self, blocks):
        self.pages = {
            FA: np.arange(blocks + 2, dtype=np.int32),
            WIN: np.arange(blocks + 2, dtype=np.int32),
        }
        self.pages[WIN][:-4] = -1  # its window's last pages only
        self.calls = []
        self.released = False
        self.is_active = True
        self.capacity = (blocks + 2) * TPB

    def get_base_page_indices(self, group):
        return self.pages[group]

    def stop_committing(self):
        self.calls.append("stop_committing")

    def release_block_pages(self, group, begin, end):
        view = self.pages[group]
        n = int(np.count_nonzero(view[begin:end] >= 0))
        view[begin:end] = -1
        self.released = True
        self.calls.append(f"release:{'window' if group == WIN else 'fa'}")
        return n

    def resize(self, capacity, history):
        self.calls.append("resize")
        if self.released:
            raise LogicError(RELEASED)
        return True


class Manager:
    """KVCacheManagerV2's state its update_resources reads, and the release_index_slot the pool calls."""

    update_resources = real_update_resources()

    def __init__(self):
        self.is_draft = True  # (the draft-token location update is another path: not in this order)
        self.kv_cache_map = {}
        self._allocated_draft_lens = {}
        self._step_draft_lens = {}
        self._kv_reserve_draft_tokens = 0
        self.kv_compression_manages_history = False
        self._has_cp_helix = False
        self._kvcm_timer = None
        self.slots = []

    def release_index_slot(self, rid):
        self.kv_cache_map[rid].calls.append("release_index_slot")
        self.slots.append(rid)

    def stats(self):
        return {0: (1 << 16, 1 << 15), 1: (2611, 1000)}


class Directory:
    def request(self, op, **fields):
        if op == "precopy_plan":
            return {"status": "ok", "left": 1, "tasks": [], "wait_s": 5.0}
        if op == "gen_end":
            return {"status": "ok", "hold": [[0, 1 << 30]]}
        return {"status": "ok"}

    def send(self, op, **fields):
        return True


class Path:
    batch_pages = 1 << 20
    kind = "none"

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


def rig(release_window=True, busy=None):
    """The pool under test; `busy`: the set the executor's launched, unprocessed batch holds (its `in_flight`)."""
    manager = Manager()
    groups = gs.PoolGroups(
        layers={FA: (0, False), WIN: (1, True)}, fa=0, win=(1,), stats=manager.stats
    )
    now = [100.0]
    regions = [(0x10_0000_0000 + (r << 32), n, n) for r, (n, _el) in enumerate(FA_REGIONS)]
    pool = gs.GenPool(
        directory=Directory(),
        layout=small_layout(),
        fa_regions=regions,
        machine="m1",
        gen=("g", 0),
        arenas=None,
        copier=None,
        path=Path(),
        threads=False,
        clock=lambda: now[0],
        wall=lambda: now[0],
        source=SimpleNamespace(
            kind="fake", spans=[], register_s=0.0, error=None, close=lambda: None
        ),
        writeback="pull_lazy",
        groups=groups,
        release_window=release_window,
        in_flight=None if busy is None else (lambda: busy),
    )
    return pool, manager, now


def finished(manager, rid, blocks=8):
    manager.kv_cache_map[rid] = Cache(blocks)
    return SimpleNamespace(
        py_request_id=rid,
        py_prompt_len=blocks * TPB + 3,
        py_max_new_tokens=16,
        py_decoding_iter=4,
        is_generation_only_request=True,
        state=LlmRequestState.GENERATION_COMPLETE,
        py_num_accepted_draft_tokens=0,
        py_rewind_len=0,
        max_beam_num_tokens=blocks * TPB + 7,
        py_disaggregated_params=SimpleNamespace(disagg_request_id=rid),
    )


def batch(*reqs):
    return SimpleNamespace(generation_requests=list(reqs))


def iteration(pool, manager, now, prev, launched, busy):
    """The overlap loop's end of an iteration: `_process_previous_batch` hands update_resources batch `prev` through
    the pool's guard, the batch `launched` becomes the unprocessed one, the pool ticks."""
    manager.update_resources(pool.update_batch(prev))
    busy.clear()
    busy.update(int(r.py_request_id) for r in launched.generation_requests)
    pool.release_ready()
    now[0] += 0.05


def test_a_held_request_gives_its_pages_back_only_after_its_cache_s_last_resize():
    busy = set()
    pool, manager, now = rig(busy=busy)
    try:
        r = finished(manager, 7)
        pool.on_received(r, manager)
        pool.pump(now[0])
        # iteration i: R ends inside _process_previous_batch (batch i-1), whose update_resources follows; the batch
        # launched in i holds R too (scheduled before its end was known)
        assert pool.take(r, manager)
        iteration(pool, manager, now, batch(r), batch(r), busy)
        iteration(
            pool, manager, now, batch(r), batch(), busy
        )  # i+1: that batch's update_resources resizes it again
        for _ in range(gs.RELEASE_AFTER_TICKS):
            iteration(pool, manager, now, batch(), batch(), busy)
        calls = manager.kv_cache_map[7].calls
        assert calls[:2] == ["resize", "resize"], (
            calls
        )  # both resizes before anything was given back
        assert "release:window" in calls and "release_index_slot" in calls, calls
        assert calls.index("release:window") > calls.index("resize") + 1
        assert pool.counts["window_release_pages"] == 4 and manager.slots == [7]
        assert (
            pool.stats()["resizes_skipped_after_release"] == 0
        )  # the order itself, not the guard: what the smoke's
        #                                                           readout must show
    finally:
        pool.close(timeout_s=1.0)


def test_a_request_the_unprocessed_batch_still_holds_is_released_only_once_it_left_whatever_the_ticks():
    busy = {8}
    pool, manager, now = rig(busy=busy)
    try:
        r = finished(manager, 8)
        pool.on_received(r, manager)
        pool.pump(now[0])
        assert pool.take(r, manager)
        for _ in range(
            4 * gs.RELEASE_AFTER_TICKS
        ):  # far past the lag, but a launched batch holds it
            pool.release_ready()
            now[0] += 0.05
        assert "release:window" not in manager.kv_cache_map[8].calls and not manager.slots
        assert pool.counts["release_deferred_in_flight"] >= 1
        busy.clear()
        pool.release_ready()
        assert "release:window" in manager.kv_cache_map[8].calls and manager.slots == [8]
    finally:
        pool.close(timeout_s=1.0)


def test_the_release_waits_its_ticks_even_when_nothing_resizes_and_then_goes():
    pool, manager, now = rig()
    try:
        r = finished(manager, 8)
        pool.on_received(r, manager)
        pool.pump(now[0])
        assert pool.take(r, manager)
        for tick in range(gs.RELEASE_AFTER_TICKS):
            assert "release:window" not in manager.kv_cache_map[8].calls, tick
            now[0] += 0.05
            pool.release_ready()
        assert "release:window" in manager.kv_cache_map[8].calls and manager.slots == [8]
        lazy = pool.stats()["lazy"]
        assert lazy["held_window_pages"] == 0 and lazy["window_release"]["pages"] == {str(WIN): 4}
    finally:
        pool.close(timeout_s=1.0)


def test_a_batch_that_still_holds_a_released_request_leaves_it_out_counted_never_a_crash():
    """The guard, without a line of KVCacheManagerV2 changed (its file stays the image's): the pool's update_batch
    hands update_resources the batch without a request some of whose pages went back -- counted on the stats line --
    and the same batch object when nothing of it was released."""
    busy = set()
    pool, manager, now = rig(busy=busy)
    try:
        r, other = finished(manager, 9), finished(manager, 10)
        pool.on_received(r, manager)
        pool.pump(now[0])
        assert pool.take(r, manager)
        for _ in range(gs.RELEASE_AFTER_TICKS):
            iteration(pool, manager, now, batch(), batch(), busy)
        assert manager.kv_cache_map[9].released  # given back: a resize of it would raise now
        with pytest.raises(
            LogicError, match="releaseBlockPages"
        ):  # (the manager itself has no guard)
            manager.update_resources(batch(r))
        manager.kv_cache_map[9].calls.clear()
        late = batch(r, other)  # as if a batch still held it: the lag was not enough
        kept = pool.update_batch(late)
        assert kept is not late and [q.py_request_id for q in kept.generation_requests] == [10]
        manager.update_resources(kept)  # no raise: only the other request is resized
        assert manager.kv_cache_map[9].calls == [] and manager.kv_cache_map[10].calls == ["resize"]
        assert pool.stats()["resizes_skipped_after_release"] == 1
        clean = batch(other)
        assert pool.update_batch(clean) is clean
    finally:
        pool.close(timeout_s=1.0)


def test_the_executor_hands_update_resources_the_pool_s_batch():
    """py_executor's `_process_previous_batch`: update_resources gets what the pool's update_batch returns."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    seen, mine = [], SimpleNamespace(generation_requests=[])
    executor = SimpleNamespace(
        _handle_canceled_requests=lambda: None,
        _handle_responses=lambda **kw: [],
        enable_early_first_token_response=True,
        previous_batch=SimpleNamespace(
            scheduled_requests=SimpleNamespace(generation_requests=["r"])
        ),
        model_engine=SimpleNamespace(),
        enable_kv_cache_events=False,
        enable_iter_perf_stats=False,
        resource_manager=SimpleNamespace(update_resources=lambda sched, *a: seen.append(sched)),
        _kv_pool_gen=SimpleNamespace(update_batch=lambda sched: mine),
    )
    py_executor.PyExecutor._process_previous_batch(executor)
    assert seen == [mine]
    executor._kv_pool_gen = None
    py_executor.PyExecutor._process_previous_batch(executor)
    assert seen[-1] is executor.previous_batch.scheduled_requests  # pool off: the batch as it is
