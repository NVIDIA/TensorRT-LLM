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
"""Increment 8's context side on CPU (CTX_COPY_ENV, the readable ctx copy), against the real directory: the copy's
source told the directory once before serving (the victim lender's when it lends, else its own of the same shape,
never on a failure), each hand-off's `copy` -- its FA pages and their generation words as they were then -- and the
reuse-tree priority of those pages: raised to 90 at the hand-off, lowered to 35 at `copy_done` or after CTX_COPY_S,
a bounded number a gap. Off: nothing of it."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import numpy as np
import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, World, chain  # noqa: E402
from dataplane_fakes import FakeClock, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import CTX_COPY_ENV  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(CTX_COPY_ENV, "1")


class Manager:
    """A KV cache manager as the copy calls it: `impl` with the FA words (one per slot, numbered) and
    reprioritize_committed_blocks (every call in `calls`; `matched`: what it says the tree still holds)."""

    def __init__(self, slots: int = 128):
        self.impl = self
        self.words = np.arange(5000, 5000 + slots, dtype=np.uint64)
        self.calls = []
        self.matched = None

    def external_page_generations(self, life_cycle):
        self.calls.append(("gens", life_cycle))
        return self.words.ctypes.data, self.words.size

    def reprioritize_committed_blocks(self, scope, tokens, ranges, priority):
        self.calls.append(("prio", scope, list(tokens), list(ranges), priority))
        n = ranges[1] - ranges[0]
        matched = n if self.matched is None else self.matched
        return {
            "matched_blocks": matched,
            "requeued": matched,
            "held": 0,
            "unqueued": 0,
            "unchanged": 0,
        }

    def prios(self):
        return [c[1:] for c in self.calls if c[0] == "prio"]


class Source:
    """NixlGenSource's interface, registered at once (or failing)."""

    made = []

    def __init__(self, kv_cache_manager, *, regions, dram, fail=False):
        self.regions, self.dram, self.error = regions, dram, "refused" if fail else None
        Source.made.append(self)

    def ready(self):
        return True

    def describe(self, timeout_s=0.0):
        if self.error:
            return None
        return {
            "kind": "nixl",
            "name": "kvpool-copy-m0-0",
            "desc": "ab",
            "spans": [[4096, 1 << 20, 0]],
            "register_s": 0.0,
        }


def started(w, manager, **source_kw):
    """The pool's copy started as PyExecutor does (start_ctx_copy), its own source; the ctx_source it sent."""
    Source.made = []
    w.pool.copy_source_factory = lambda m, *, regions, dram: Source(
        m, regions=regions, dram=dram, **source_kw
    )
    w.pool.start_copy(manager)
    w.pump()
    return w.sent("ctx_source")


def capture(w):
    """Every message the context rank sends from now on, with its payload: [(op, fields, payload)]."""
    got, send = [], w.client.send

    def recording(op, payload=b"", **fields):
        got.append((op, dict(fields), bytes(payload)))
        return send(op, payload, **fields)

    w.client.send = recording
    return got


def handed(got, rid):
    out = [(f, p) for op, f, p in got if op == "handoff" and f["rid"] == str(rid)]
    assert len(out) == 1, out
    return out[0]


def key_of(hashes, n, pages):
    return lambda: ("scope", [bytes(h) for h in hashes[:n]], n, np.asarray(pages, dtype=np.int64))


def test_off_the_hand_off_carries_no_copy_and_nothing_is_raised():
    w = World()
    try:
        assert (
            not w.pool.ctx_copy
            and w.pool.copy_state == "off"
            and "copy_handoffs" not in w.pool.counts
        )
        manager = Manager()
        w.pool.start_copy(manager)
        kc.start_ctx_copy(manager)
        asked = []
        got = capture(w)
        hashes = chain(8, 1)
        w.store(hashes, 8, copy=lambda: asked.append(1))
        fields, payload = handed(got, 9001)
        assert "copy" not in fields and payload == b"" and not asked and not manager.calls
        assert not w.sent("ctx_source") and "ctx_copy" not in w.pool.stats()
    finally:
        w.close()


def test_the_source_is_told_once_with_the_fa_regions_and_words_before_serving(on):
    w = World()
    try:
        manager = Manager()
        sources = started(w, manager)
        assert w.pool.copy_state == "on" and manager.calls == [("gens", FA)]
        (source,) = sources
        first, second = w.device.regions(FA, 0), w.device.regions(FA, 1)
        regions = {str(FA): [[a0, a1 - a0, n] for (a0, n), (a1, _) in zip(first, second)]}
        assert source["ctx_source"]["regions"] == regions and source["ctx_source"]["desc"] == "ab"
        assert source["ctx_source"]["gens"] == {
            str(FA): [manager.words.ctypes.data, manager.words.size]
        }
        (made,) = Source.made
        assert (
            made.dram == [(manager.words.ctypes.data, 8 * manager.words.size)]
            and made.regions == regions
        )
        w.pool.start_copy(manager)  # once
        w.pump()
        assert len(w.sent("ctx_source")) == 1
    finally:
        w.close()


def test_with_a_lender_its_source_is_the_copy_s_and_nothing_else_is_registered(on):
    w = World()
    try:
        lent = {
            "kind": "nixl",
            "name": "kvpool-lend-m0-0",
            "desc": "cd",
            "spans": [[1, 2, 0]],
            "regions": {str(FA): [[0, 64, 64]], str(WIN): [[0, 64, 64]]},
            "page_bytes": {str(FA): 64},
            "gens": {str(FA): [1, 2], str(WIN): [3, 4]},
            "register_s": 1.0,
        }
        w.pool.lender = SimpleNamespace(source=lent)
        (source,) = started(w, Manager())
        assert source["ctx_source"] == lent and not Source.made
    finally:
        w.pool.lender = None
        w.close()


def test_a_source_that_fails_turns_the_copy_off_and_hand_offs_carry_none(on):
    w = World()
    try:
        manager = Manager()
        assert started(w, manager, fail=True) == []
        assert w.pool.copy_state == "off" and w.pool.counts["copy_source_errors"] == 1
        got = capture(w)
        hashes = chain(8, 2)
        w.store(hashes, 8, seed=2, copy=key_of(hashes, 8, range(8)))
        fields, payload = handed(got, 9002)
        assert "copy" not in fields and payload == b"" and not manager.prios()
    finally:
        w.close()


def test_a_hand_off_carries_its_pages_and_their_words_and_raises_them(on):
    w = World()
    try:
        manager = Manager()
        started(w, manager)
        got = capture(w)
        hashes = chain(8, 3)
        pages = [40, 41, 42, -1, 44, 45, 46, 47]  # block 3: no page
        w.store(hashes, 8, seed=3, copy=key_of(hashes, 8, pages))
        fields, payload = handed(got, 9003)
        assert fields["copy"] == {"blocks": 8} and len(payload) == 8 * 4 + 8 * 8
        sent_pages = np.frombuffer(payload[:32], dtype=np.int32)
        words = np.frombuffer(payload[32:], dtype=np.uint64)
        assert sent_pages.tolist() == pages
        assert words.tolist() == [int(manager.words[p]) if p >= 0 else 0 for p in pages]
        assert manager.prios() == [
            ("scope", [bytes(h) for h in hashes[:8]], [0, 8], kc.CTX_COPY_HIGH)
        ]
        counts = w.pool.counts
        assert (
            counts["copy_handoffs"],
            counts["copy_blocks"],
            counts["copy_absent_pages"],
            counts["copy_raised"],
        ) == (1, 8, 1, 1)
        assert w.pool.stats()["copies_open"] == 1
    finally:
        w.close()


def test_a_copy_is_lowered_once_at_its_copy_done_in_the_next_gap(on):
    w = World()
    try:
        manager = Manager()
        started(w, manager)
        hashes = chain(8, 4)
        w.store(hashes, 8, seed=4, copy=key_of(hashes, 8, range(40, 48)))
        w.directory.pushed({"op": "copy_done", "rid": "9004"})
        assert len(manager.prios()) == 1  # not on the directory's thread
        w.pool.after_launch(manager)
        assert (
            manager.prios()[-1][2:] == ([0, 8], kc.CTX_COPY_LOW)
            and w.pool.counts["copy_lowered_done"] == 1
        )
        w.directory.pushed({"op": "copy_done", "rid": "9004"})  # again: lowered already
        w.pool.after_launch(manager)
        assert len(manager.prios()) == 2 and w.pool.counts["copy_done_unknown"] == 1
        assert w.pool.stats()["copies_open"] == 0
    finally:
        w.close()


def test_a_copy_the_directory_never_closes_is_lowered_after_ctx_copy_s(on):
    clock = FakeClock()
    w = World(clock=clock)
    try:
        manager = Manager()
        started(w, manager)
        hashes = chain(8, 5)
        w.store(hashes, 8, seed=5, copy=key_of(hashes, 8, range(40, 48)))
        w.pool.after_launch(manager)
        assert len(manager.prios()) == 1
        clock.t += kc.CTX_COPY_S + 0.1
        w.pool.after_launch(manager)
        assert (
            manager.prios()[-1][3] == kc.CTX_COPY_LOW and w.pool.counts["copy_lowered_timeout"] == 1
        )
    finally:
        w.close()


def test_a_gap_lowers_a_bounded_number_of_copies_and_counts_those_the_tree_lost(on):
    w = World(segments=24)
    try:
        manager = Manager()
        started(w, manager)
        n = kc.CTX_COPY_PER_GAP + 3
        for i in range(n):
            hashes = chain(4, 100 + i)
            w.store(
                hashes,
                4,
                seed=100 + i,
                rid=200 + i,
                copy=key_of(hashes, 4, range(4 * i, 4 * i + 4)),
            )
        for i in range(n):
            w.directory.pushed({"op": "copy_done", "rid": str(9000 + 100 + i)})
        manager.matched = 0  # the tree gave those pages up meanwhile
        w.pool.after_launch(manager)
        assert w.pool.counts["copy_lowered_done"] == kc.CTX_COPY_PER_GAP
        w.pool.after_launch(manager)
        assert w.pool.counts["copy_lowered_done"] == n and w.pool.counts["copy_lowered_gone"] == n
    finally:
        w.close()


def test_past_the_open_cap_the_oldest_copy_is_lowered_early(on, monkeypatch):
    monkeypatch.setattr(kc, "CTX_COPY_OPEN", 2)
    w = World()
    try:
        manager = Manager()
        started(w, manager)
        for i in range(3):
            hashes = chain(4, 300 + i)
            w.store(
                hashes,
                4,
                seed=300 + i,
                rid=400 + i,
                copy=key_of(hashes, 4, range(4 * i, 4 * i + 4)),
            )
        w.pool.after_launch(manager)
        assert w.pool.counts["copy_lowered_early"] == 1 and w.pool.stats()["copies_open"] == 2
        assert manager.prios()[-1][1] == [bytes(h) for h in chain(4, 300)[:4]]  # the oldest
    finally:
        w.close()


def test_copy_key_reads_the_fa_pages_of_the_request_s_cache_and_none_without_it(monkeypatch):
    monkeypatch.setattr(kc, "chain_key", lambda manager, request: ("scope", [1, 2, 3, 4, 5, 6], 3))
    view = np.array([7, 8, 9, 10], dtype=np.int32)
    cache = SimpleNamespace(get_base_page_indices=lambda group: view if group == FA else None)
    manager = SimpleNamespace(kv_cache_map={11: cache})
    scope, tokens, blocks, pages = kc.copy_key(manager, SimpleNamespace(py_request_id=11), FA)
    assert (scope, blocks, pages.tolist()) == ("scope", 3, [7, 8, 9])
    view[0] = -1  # a copy: the view dies with the cache
    assert pages[0] == 7
    assert kc.copy_key(manager, SimpleNamespace(py_request_id=12), FA) is None
