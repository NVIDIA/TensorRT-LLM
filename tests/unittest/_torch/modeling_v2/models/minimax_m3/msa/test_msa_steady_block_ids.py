# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The steady MSA decode block-id table (``MsaRuntimePolicy.steady_decode_step`` / ``incremental_block_table``)
against a full rebuild (CPU, no model).

The KV cache manager is the real ``MiniMaxM3KVCacheManagerV2`` block-id code on stand-in page-index rows; the device
table, the H2D skip cache's shadow and the step-input pack are host stand-ins with the same contract. Randomized step
sequences (page boundaries, evictions and resumes, draft rewinds, page moves, batch changes, row-length changes,
foreign writes of the device table, failed steps) check after every step that the kept or updated table equals
``get_block_ids_per_seq`` and that the device table holds it once the pack lands.
"""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    MiniMaxM3KVCacheManagerV2,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import steady_block_ids as sbi
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy, RuntimeHooks

pytestmark = pytest.mark.cpu_only

BAD = -1


class _Cache:
    """A request's KV cache as the block-id code reads it: one int32 page-index row (BAD past its pages)."""

    def __init__(self, pages, capacity):
        self.row = np.full(capacity, BAD, dtype=np.int32)
        self.row[: len(pages)] = pages

    def get_base_page_indices(self, pool_id):
        assert pool_id == 0
        return self.row


class _Manager:
    """The manager's block-id methods, unchanged, over stand-in caches."""

    tokens_per_block = 4
    get_block_ids_per_seq = MiniMaxM3KVCacheManagerV2.get_block_ids_per_seq
    block_id_sources = MiniMaxM3KVCacheManagerV2.block_id_sources
    block_ids_per_seq_unchanged = MiniMaxM3KVCacheManagerV2.block_ids_per_seq_unchanged
    block_id_column_updates = MiniMaxM3KVCacheManagerV2.block_id_column_updates

    def __init__(self):
        self.kv_cache_map = {}


class _Device:
    """The device block table, the skip cache's shadow of it and the step-input pack (host stand-ins).

    A shadow entry is a fresh object per write, as in ``h2d_cache``: a token holds while its entry is current and
    was taken for the same view.
    """

    def __init__(self, rows, cols):
        self.table = torch.full((rows, cols), 7777, dtype=torch.int32)
        self.entry = None  # (view key, host values)
        self.pending = []
        self.open = False
        self.full_copies = 0
        self.span_copies = 0

    @staticmethod
    def key(view):
        return (view.storage_offset(), tuple(view.shape), tuple(view.stride()))

    def writer(self):
        return sbi.BlockTableWriter(
            holds=self.holds,
            copy_if_changed=self.copy_if_changed,
            pack_open=lambda: self.open,
            pack_copy=self.pack_copy,
            note_written=self.note_written,
            token=self.token,
        )

    def holds(self, view, token):
        return token is not None and token is self.entry and token[0] == self.key(view)

    def token(self, view):
        entry = self.entry
        return entry if entry is not None and entry[0] == self.key(view) else None

    def _write(self, dst, src, pack):
        if pack and self.open:
            self.pending.append((dst, src.clone()))
        else:
            dst.copy_(src)

    def copy_if_changed(self, view, host, pack):
        entry = self.entry
        if entry is not None and entry[0] == self.key(view) and torch.equal(entry[1], host):
            return False
        self._write(view, host, pack)
        self.full_copies += 1
        self.entry = (self.key(view), host.clone())
        return True

    def pack_copy(self, dst, src):
        assert self.open
        self.span_copies += 1
        self._write(dst, src, True)

    def note_written(self, view, host):
        self.entry = (self.key(view), host.clone())

    def begin(self):
        self.open = True

    def flush(self):
        for dst, src in self.pending:
            dst.copy_(src)
        self.pending.clear()
        self.open = False

    def fail(self):
        """A failed step: its pack is discarded and the skip cache cleared."""
        self.pending.clear()
        self.open = False
        self.entry = None

    def foreign_write(self, rows, cols):
        """Another metadata's copy through the cache into the same storage."""
        view = self.table[:rows, :cols]
        view.fill_(-5)
        self.entry = (self.key(view), view.clone())


def _rebuild(manager, ids):
    return manager.get_block_ids_per_seq(list(ids))


def _step(tracker, manager, device, ids, *, incremental, pack=True):
    step = tracker.begin(manager, ids, incremental=incremental)
    expected = _rebuild(manager, ids)
    assert torch.equal(step.table, expected), step.mode
    rows, cols = expected.shape
    view = device.table[:rows, :cols]
    sbi.upload(tracker, step, view, step.table, pack=pack, writer=device.writer())
    return step, expected


class _Fleet:
    """Requests and their page-index rows, mutated as an engine would between decode steps."""

    def __init__(self, rng, capacity):
        self.rng = rng
        self.capacity = capacity
        self.manager = _Manager()
        self.next_page = 100
        self.next_id = 0
        for _ in range(6):
            self.add()

    def fresh(self, count):
        pages = list(range(self.next_page, self.next_page + count))
        self.next_page += count
        self.rng.shuffle(pages)
        return pages

    def add(self):
        rid = self.next_id
        self.next_id += 1
        self.manager.kv_cache_map[rid] = _Cache(self.fresh(self.rng.randint(1, 4)), self.capacity)
        return rid

    def live(self, rid):
        row = self.manager.kv_cache_map[rid].row
        return int(np.count_nonzero(row != BAD))

    def mutate(self, ids):
        rng = self.rng
        for rid in ids:
            cache = self.manager.kv_cache_map[rid]
            n = self.live(rid)
            op = rng.choices(
                ["none", "append", "rewind", "move", "evict_resume", "grow_capacity"],
                weights=[10, 4, 2, 1, 1, 0.3],
            )[0]
            if op == "append" and n < len(cache.row):
                cache.row[n] = self.fresh(1)[0]
            elif op == "rewind" and n > 1:
                cache.row[n - 1] = BAD
            elif op == "move" and n > 0:
                cache.row[rng.randrange(n)] = self.fresh(1)[0]
            elif op == "evict_resume":
                # A resumed request gets a new cache object whose pages may all differ.
                self.manager.kv_cache_map[rid] = _Cache(self.fresh(max(n, 1)), len(cache.row))
            elif op == "grow_capacity":
                pages = cache.row[cache.row != BAD].tolist()
                self.manager.kv_cache_map[rid] = _Cache(pages, len(cache.row) + 4)


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_kept_table_matches_rebuild_over_random_steps(seed, incremental):
    rng = random.Random(seed)
    fleet = _Fleet(rng, capacity=rng.choice([6, 9, 16]))
    device = _Device(rows=16, cols=64)
    tracker = sbi.SteadyBlockIds()
    ids = list(fleet.manager.kv_cache_map)[: rng.randint(1, 6)]
    previous = []
    for _ in range(300):
        event = rng.random()
        if event < 0.06:
            # Batch change: a finished request leaves, a new one joins, or the order changes.
            choice = rng.random()
            if choice < 0.4 and len(ids) > 1:
                ids.pop(rng.randrange(len(ids)))
            elif choice < 0.8 and len(ids) < 12:
                ids.append(fleet.add())
            else:
                rng.shuffle(ids)
        fleet.mutate(ids)
        if rng.random() < 0.05:
            rows, cols = _rebuild(fleet.manager, ids).shape
            device.foreign_write(rows, cols)
        device.begin()
        step, expected = _step(
            tracker, fleet.manager, device, ids, incremental=incremental, pack=rng.random() > 0.1
        )
        if not incremental:
            assert step.mode != sbi.COLUMNS
        if rng.random() < 0.04:
            device.fail()
            continue
        device.flush()
        rows, cols = expected.shape
        assert torch.equal(device.table[:rows, :cols], expected)
        # A table handed to a copy is never modified afterwards.
        for table, snapshot in previous:
            assert torch.equal(table, snapshot)
        previous = (previous + [(step.table, step.table.clone())])[-4:]
    assert tracker.counts[sbi.UNCHANGED] > 0
    if incremental:
        assert tracker.counts[sbi.COLUMNS] > 0


def test_unchanged_step_keeps_the_table_and_skips_the_upload():
    fleet = _Fleet(random.Random(0), capacity=8)
    device = _Device(rows=8, cols=16)
    tracker = sbi.SteadyBlockIds()
    ids = [0, 1, 2]
    device.begin()
    first, _ = _step(tracker, fleet.manager, device, ids, incremental=True)
    device.flush()
    assert first.mode == sbi.REBUILT and device.full_copies == 1
    device.begin()
    second, _ = _step(tracker, fleet.manager, device, ids, incremental=True)
    device.flush()
    assert second.mode == sbi.UNCHANGED and second.table is first.table
    assert device.full_copies == 1 and device.span_copies == 0


def test_page_boundary_stages_only_the_changed_column():
    fleet = _Fleet(random.Random(1), capacity=8)
    device = _Device(rows=8, cols=16)
    tracker = sbi.SteadyBlockIds()
    ids = [0, 1, 2]
    device.begin()
    _step(tracker, fleet.manager, device, ids, incremental=True)
    device.flush()
    cache = fleet.manager.kv_cache_map[1]
    n = fleet.live(1)
    cache.row[n] = 4242
    device.begin()
    step, expected = _step(tracker, fleet.manager, device, ids, incremental=True)
    device.flush()
    assert step.mode == sbi.COLUMNS
    assert [(row, lo, hi) for row, lo, hi, _ in step.spans] == [(1, n, n + 1)]
    assert device.full_copies == 1 and device.span_copies == 1
    assert tracker.columns_staged == 1
    assert torch.equal(device.table[: expected.shape[0], : expected.shape[1]], expected)


@pytest.mark.parametrize("why", ["foreign_write", "failed_step", "pack_closed", "no_pack"])
def test_changed_columns_upload_the_whole_table_unless_the_device_holds_the_kept_one(why):
    fleet = _Fleet(random.Random(2), capacity=8)
    device = _Device(rows=8, cols=16)
    tracker = sbi.SteadyBlockIds()
    ids = [0, 1]
    device.begin()
    _, first = _step(tracker, fleet.manager, device, ids, incremental=True)
    if why == "failed_step":
        device.fail()
    else:
        device.flush()
    if why == "foreign_write":
        device.foreign_write(*first.shape)
    fleet.manager.kv_cache_map[0].row[fleet.live(0)] = 999
    if why != "pack_closed":
        device.begin()
    step, expected = _step(
        tracker, fleet.manager, device, ids, incremental=True, pack=why != "no_pack"
    )
    device.flush()
    assert step.mode == sbi.COLUMNS
    assert device.span_copies == 0
    assert torch.equal(device.table[: expected.shape[0], : expected.shape[1]], expected)


def test_other_requests_or_a_row_length_change_rebuild():
    fleet = _Fleet(random.Random(3), capacity=8)
    device = _Device(rows=8, cols=32)
    tracker = sbi.SteadyBlockIds()
    device.begin()
    _step(tracker, fleet.manager, device, [0, 1], incremental=True)
    device.flush()
    device.begin()
    assert _step(tracker, fleet.manager, device, [1, 0], incremental=True)[0].mode == sbi.REBUILT
    device.flush()
    cache = fleet.manager.kv_cache_map[0]
    fleet.manager.kv_cache_map[0] = _Cache(cache.row[cache.row != BAD].tolist(), 12)
    device.begin()
    step, expected = _step(tracker, fleet.manager, device, [1, 0], incremental=True)
    device.flush()
    assert step.mode == sbi.REBUILT
    assert torch.equal(device.table[: expected.shape[0], : expected.shape[1]], expected)
    other = _Manager()
    other.kv_cache_map = dict(fleet.manager.kv_cache_map)
    assert tracker.begin(other, [1, 0], incremental=True).mode == sbi.REBUILT


def test_drop_and_a_failed_prepare_keep_nothing():
    fleet = _Fleet(random.Random(4), capacity=8)
    tracker = sbi.SteadyBlockIds()
    tracker.begin(fleet.manager, [0, 1], incremental=True)
    # No commit: the step failed before its upload.
    assert tracker.begin(fleet.manager, [0, 1], incremental=True).mode == sbi.REBUILT
    tracker.commit(None)
    tracker.drop()
    assert tracker.begin(fleet.manager, [0, 1], incremental=True).mode == sbi.REBUILT


def test_manager_column_updates_report_bad_pages_as_zero():
    manager = _Manager()
    manager.kv_cache_map = {7: _Cache([5, 6, 8], 6)}
    sources = manager.block_id_sources([7])
    manager.kv_cache_map[7].row[2] = BAD
    manager.kv_cache_map[7].row[3] = 9
    new_sources, spans = manager.block_id_column_updates([7], sources)
    assert [(row, lo, hi, values.tolist()) for row, lo, hi, values in spans] == [(0, 2, 4, [0, 9])]
    assert np.array_equal(new_sources[0], manager.kv_cache_map[7].row)
    # Sources are copies, not views of the live row.
    manager.kv_cache_map[7].row[0] = 77
    assert new_sources[0][0] == 5
    assert not manager.block_ids_per_seq_unchanged([7], new_sources)
    assert manager.block_id_column_updates([7, 7], new_sources) is None


def test_policy_fields_default_off():
    policy = MsaRuntimePolicy()
    assert policy.steady_decode_step is False and policy.incremental_block_table is False
    assert RuntimeHooks().msa == policy


def test_metadata_serves_only_pure_decode_steps_with_the_skip_cache(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_backend

    Meta = msa_backend.MiniMaxM31MsaSparseAttentionMetadata
    fleet = _Fleet(random.Random(5), capacity=8)
    md = Meta.__new__(Meta)
    md.beam_width = 1
    monkeypatch.setattr(msa_backend.h2d_cache, "enabled", lambda: True)

    def serve(policy, num_contexts=0):
        md.msa_policy = policy
        md._num_contexts = num_contexts  # the field behind the num_contexts property
        return md._steady_block_id_step(fleet.manager, [0, 1])

    on = MsaRuntimePolicy(steady_decode_step=True, incremental_block_table=True)
    assert serve(MsaRuntimePolicy()) is None
    step = serve(on)
    assert step is not None and step.mode == sbi.REBUILT
    md._msa_steady_block_ids.commit(None)
    assert serve(on).mode == sbi.UNCHANGED
    md._msa_steady_block_ids.commit(None)
    # A step with context rows is not served and forgets the kept table.
    assert serve(on, num_contexts=1) is None
    assert serve(on).mode == sbi.REBUILT
    # A manager without block-id sources is not served.
    assert md._steady_block_id_step(SimpleNamespace(tokens_per_block=4), [0]) is None
    # Nor a step without the H2D skip cache.
    monkeypatch.setattr(msa_backend.h2d_cache, "enabled", lambda: False)
    assert serve(on) is None
