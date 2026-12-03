# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native CSA2 host preparation bindings and Python wrappers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import host_prep
from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
    BAD_PAGE_INDEX,
    CSA2CacheManager,
    CSA2CacheRole,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams

pytestmark = pytest.mark.cpu_only

BAD_PAGE = -1
I64_MIN = np.iinfo(np.int64).min
I64_MAX = np.iinfo(np.int64).max


def _require_native():
    assert host_prep.available(), "tensorrt_llm.bindings.internal.csa2_host_prep must be built"
    from tensorrt_llm.bindings.internal import csa2_host_prep

    return csa2_host_prep


def _ref_page_check(
    starts,
    lengths,
    floors,
    allocated,
    owner_starts,
    owner_ends,
    ratios,
    group_pools,
    group_of,
    batch_rows,
    host,
    page_count,
    block,
    bad,
) -> bool:
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    floors = np.asarray(floors, dtype=np.int64)
    allocated = np.asarray(allocated, dtype=np.int64)
    owner_starts = np.asarray(owner_starts, dtype=np.int64)
    owner_ends = np.asarray(owner_ends, dtype=np.int64)
    batch_rows = np.asarray(batch_rows, dtype=np.int64)
    if np.any(lengths < 0):
        return False
    clipped = np.minimum(lengths, np.maximum(0, allocated - starts))
    active = clipped > 0
    begin = starts // block
    end = (starts + clipped - 1) // block + 1
    if np.any(active & ((starts < np.maximum(0, floors)) | (end > page_count))):
        return False
    groups = [(begin, np.where(active, end - begin, 0))]
    has_ratio_two = False
    for ratio in ratios:
        ratio_i = int(ratio)
        has_ratio_two = has_ratio_two or ratio_i == 2
        page_size = block // ratio_i
        g_starts = owner_starts // ratio_i
        g_ends = np.minimum(owner_ends // ratio_i, -(-allocated // ratio_i))
        g_first = g_starts // page_size
        g_counts = np.where(g_ends > g_starts, (g_ends - 1) // page_size + 1 - g_first, 0)
        groups.append((g_first, g_counts))
    if has_ratio_two:
        s_first = (owner_starts - owner_starts % 2) // block
        s_last = np.minimum((np.minimum(owner_ends, allocated) - 1) // block + 1, page_count)
        s_counts = np.where(owner_ends > owner_starts, np.maximum(s_last - s_first, 0), 0)
        groups.append((s_first, s_counts))

    limit = min(page_count, host.shape[3])
    for pool, g_idx in zip(group_pools, group_of):
        g_begin, g_counts = groups[int(g_idx)]
        for r in range(starts.size):
            for c in range(int(g_begin[r]), int(g_begin[r] + g_counts[r])):
                if c >= limit or host[int(pool), int(batch_rows[r]), 0, c] == bad:
                    return False
    return True


def test_page_check_parity_and_boundaries() -> None:
    _require_native()
    block = 128
    page_count = 16
    host = np.arange(4 * 6 * 1 * page_count, dtype=np.int32).reshape(4, 6, 1, page_count)
    ratios = np.array([2, 4], dtype=np.int64)
    # Groups: 0=SWA, 1=ratio-2 GLOBAL, 2=ratio-4 GLOBAL, 3=ratio-2 compressor state.
    group_pools = np.array([0, 1, 2, 3], dtype=np.int64)
    group_of = np.array([0, 1, 2, 3], dtype=np.int64)
    batch_rows = [4, 1, 5]
    starts = [10, 128, 300]
    lengths = [200, 64, 0]
    floors = [0, 64, 0]
    allocated = [512, 384, 512]
    owner_starts = [0, 64, 100]
    owner_ends = [256, 320, 100]

    args = (
        starts,
        lengths,
        floors,
        allocated,
        owner_starts,
        owner_ends,
        ratios,
        group_pools,
        group_of,
        batch_rows,
        host,
        page_count,
        block,
        BAD_PAGE,
    )
    assert host_prep.page_check(*args) == int(_ref_page_check(*args)) == 1

    # Unmapping one page in each group must flip result to 0.
    for pool, row, col in [(0, 4, 1), (1, 1, 1), (2, 4, 0), (3, 1, 2)]:
        mutated = host.copy()
        mutated[pool, row, 0, col] = BAD_PAGE
        mut_args = (*args[:10], mutated, *args[11:])
        assert host_prep.page_check(*mut_args) == int(_ref_page_check(*mut_args)) == 0

    # Empty batch succeeds; invalid layouts/shapes/overflows decline cleanly to 0.
    empty = np.empty(0, dtype=np.int64)
    assert (
        host_prep.page_check(
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            ratios,
            group_pools,
            group_of,
            empty,
            host,
            page_count,
            block,
            BAD_PAGE,
        )
        == 1
    )
    zero_kv_factor = np.empty((4, 6, 0, page_count), dtype=np.int32)
    assert host_prep.page_check(*args[:10], zero_kv_factor, *args[11:]) == 0
    assert host_prep.page_check(*args[:10], host[::-1], *args[11:]) == 0
    # Negative pool or row indices decline cleanly rather than wrapping.
    assert host_prep.page_check(*args[:7], np.array([-1, 1, 2, 3], dtype=np.int64), *args[8:]) == 0
    assert host_prep.page_check(*args[:9], [-1, 1, 5], *args[10:]) == 0
    assert (
        host_prep.page_check(
            [I64_MIN],
            [1],
            [0],
            [I64_MAX],
            [0],
            [1],
            ratios,
            group_pools,
            group_of,
            [0],
            host,
            page_count,
            block,
            BAD_PAGE,
        )
        == 0
    )

    # Exercise SmallInt64View heap spill (>256 entries) with int32 indices and kv_factor=2.
    big_n = 300
    big_host = np.arange(2 * big_n * 2 * 4, dtype=np.int32).reshape(2, big_n, 2, 4)
    # Mark K/V slot 1 as BAD_PAGE to verify page_check inspects slot 0 only.
    big_host[:, :, 1, :] = BAD_PAGE
    big_rows = np.arange(big_n, dtype=np.int32)
    big_starts = np.zeros(big_n, dtype=np.int32)
    big_lengths = np.full(big_n, block, dtype=np.int32)
    big_alloc = np.full(big_n, block * 2, dtype=np.int32)
    big_ratios = np.array([1], dtype=np.int64)
    big_pools = np.array([0, 1], dtype=np.int64)
    big_groups = np.array([0, 1], dtype=np.int64)
    assert (
        host_prep.page_check(
            big_starts,
            big_lengths,
            big_starts,
            big_alloc,
            big_starts,
            big_lengths,
            big_ratios,
            big_pools,
            big_groups,
            big_rows,
            big_host,
            4,
            block,
            BAD_PAGE,
        )
        == 1
    )
    big_host[1, big_n - 1, 0, 0] = BAD_PAGE
    assert (
        host_prep.page_check(
            big_starts,
            big_lengths,
            big_starts,
            big_alloc,
            big_starts,
            big_lengths,
            big_ratios,
            big_pools,
            big_groups,
            big_rows,
            big_host,
            4,
            block,
            BAD_PAGE,
        )
        == 0
    )


def test_mirror_uploads_parity_and_boundaries() -> None:
    _require_native()
    rng = np.random.default_rng(7)
    host = rng.integers(0, 1000, size=(3, 8, 1, 12), dtype=np.int32)
    pools = np.array([2, 0], dtype=np.int64)
    # Row 5 appears non-stale at idx 0, then stale twice at idx 2 and 4 -> idx 2 must win.
    rows = np.array([5, 1, 5, 3, 5, 1], dtype=np.int64)
    epochs = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    versions = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    live = np.array([4, 3, 7, 2, 9, 5], dtype=np.int64)
    stale = np.array([False, True, True, False, True, False], dtype=bool)
    owner = SimpleNamespace()
    # Shrink initial scratch data buffer to exercise the (-2, needed_words) retry path.
    host_prep.scratch(owner).data = np.empty(4, dtype=np.int32)

    result = host_prep.mirror_uploads(owner, rows, epochs, versions, live, stale, 8, pools, host)
    assert result is not None
    upload_rows, data, meta, records = result
    assert np.array_equal(upload_rows, np.array([1, 0, 1, -1, 1, 0], dtype=np.int64))
    assert records is not None
    assert np.array_equal(records[0], np.array([1, 5], dtype=np.int64))
    assert np.array_equal(records[1], np.array([20, 30], dtype=np.int64))
    assert np.array_equal(records[2], np.array([2, 3], dtype=np.int64))
    assert np.array_equal(records[3], np.array([3, 7], dtype=np.int64))
    assert np.array_equal(meta, np.array([[1, 3, 0], [5, 7, 6]], dtype=np.int32))
    expected_data = np.concatenate(
        [host[2, 1, 0, :3], host[0, 1, 0, :3], host[2, 5, 0, :7], host[0, 5, 0, :7]]
    )
    assert np.array_equal(data, expected_data)

    # Zero stale rows fast path and large mirror_size (binary-search path, no O(mirror_size) alloc).
    no_stale = np.zeros_like(stale)
    res_none = host_prep.mirror_uploads(
        owner, rows, epochs, versions, live, no_stale, 8, pools, host
    )
    assert res_none is not None and res_none[1] is None
    assert np.array_equal(res_none[0], np.full(rows.size, -1, dtype=np.int64))

    sparse_host = np.arange(4100 * 2, dtype=np.int32).reshape(1, 4100, 1, 2)
    sparse_rows = np.array([4099, 5, 4099], dtype=np.int64)
    sparse_stale = np.array([False, True, True], dtype=bool)
    res_sparse = host_prep.mirror_uploads(
        owner,
        sparse_rows,
        np.array([1, 2, 3], dtype=np.int64),
        np.array([1, 2, 3], dtype=np.int64),
        np.array([2, 2, 2], dtype=np.int64),
        sparse_stale,
        1 << 40,
        np.array([0], dtype=np.int64),
        sparse_host,
    )
    assert res_sparse is not None
    assert np.array_equal(res_sparse[0], np.array([1, 0, 1], dtype=np.int64))
    assert np.array_equal(
        res_sparse[1], np.concatenate([sparse_host[0, 5, 0, :2], sparse_host[0, 4099, 0, :2]])
    )

    # Boundary & fail-closed checks: empty batch, negative mirror_size, zero beams, non-contiguous.
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_bool = np.empty(0, dtype=bool)
    res_empty = host_prep.mirror_uploads(
        owner, empty_i64, empty_i64, empty_i64, empty_i64, empty_bool, 0, pools, host
    )
    assert res_empty is not None and res_empty[0].size == 0 and res_empty[1:] == (None, None, None)
    assert (
        host_prep.mirror_uploads(
            owner, empty_i64, empty_i64, empty_i64, empty_i64, empty_bool, -1, pools, host
        )
        is None
    )
    zero_beams = np.empty((3, 8, 0, 12), dtype=np.int32)
    assert (
        host_prep.mirror_uploads(owner, rows, epochs, versions, live, stale, 8, pools, zero_beams)
        is None
    )
    assert (
        host_prep.mirror_uploads(owner, rows[::-1], epochs, versions, live, stale, 8, pools, host)
        is None
    )


def test_row_changes_tasks_parity_and_boundaries() -> None:
    _require_native()
    owner = SimpleNamespace()
    records = SimpleNamespace(
        epoch=np.array([1, 2, 3, 4, 5], dtype=np.int64),
        version=np.array([10, 20, 30, 40, 50], dtype=np.int64),
        live=np.array([4, 6, 8, 5, 0], dtype=np.int64),
    )
    # count=3: row 0 unchanged, row 1 version changed, row 2 live shrunk, row 3 cleared, row 4 idle.
    epochs = np.array([1, 2, 3], dtype=np.int64)
    versions = np.array([10, 21, 30], dtype=np.int64)
    live = np.array([4, 9, 3], dtype=np.int64)
    mirror_rows = np.array([11, 12, 13], dtype=np.int64)
    upload_rows = np.array([-1, 0, -1], dtype=np.int64)

    tasks = host_prep.row_changes_tasks(
        owner, "k", records, 3, epochs, versions, live, mirror_rows, upload_rows
    )
    expected = np.array(
        [
            [1, 12, 9, 9, 0],
            [2, 13, 8, 3, -1],
            [3, 0, 5, 0, -1],
        ],
        dtype=np.int32,
    )
    assert tasks is not None and np.array_equal(tasks, expected)

    # Empty batch with live tail rows must decline atomically.
    empty = np.empty(0, dtype=np.int64)
    assert (
        host_prep.row_changes_tasks(owner, "k", records, 0, empty, empty, empty, empty, empty)
        is None
    )
    # Late int32 overflow on row 2 (after valid change on row 1) must leave buffer untouched.
    task_buf = host_prep.scratch(owner).task_buffer("k", records.live.size)
    task_buf.fill(777)
    big_live = np.array([4, 9, 1 << 40], dtype=np.int64)
    assert (
        host_prep.row_changes_tasks(
            owner, "k", records, 3, epochs, versions, big_live, mirror_rows, upload_rows
        )
        is None
    )
    assert np.all(task_buf == 777)


def test_pack_launch_parity_and_bounds() -> None:
    native = _require_native()
    header = np.arange(16, dtype=np.int64) + 100
    tables = np.arange(3 * 4, dtype=np.int64).reshape(3, 4)
    order = np.array([2, 0, 1], dtype=np.int64)
    lanes = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    tasks = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    uploads = np.array([[7, 2, 0]], dtype=np.int32)
    data = np.array([42, 43], dtype=np.int32)

    tables_at = header.size * 2
    lanes_at = tables_at + tables.size * 2
    tasks_at = lanes_at + lanes.size
    uploads_at = tasks_at + tasks.size
    data_at = uploads_at + uploads.size
    words = data_at + data.size

    out = np.full(words, -99, dtype=np.int32)
    ok = native.pack_launch(
        out,
        header,
        tables,
        order,
        lanes,
        tasks,
        uploads,
        data,
        tables_at,
        lanes_at,
        tasks_at,
        uploads_at,
        data_at,
        words,
    )
    assert ok == 1
    expected = np.concatenate(
        [
            header.view(np.int32),
            tables[order].reshape(-1).view(np.int32),
            lanes.reshape(-1),
            tasks.reshape(-1),
            uploads.reshape(-1),
            data,
        ]
    )
    assert np.array_equal(out, expected)

    # Bounds and atomicity checks: bad order, truncated words, uploads/data mismatch.
    sentinel = np.full(words, 777, dtype=np.int32)
    bad_order = np.array([0, 3, 1], dtype=np.int64)
    assert (
        native.pack_launch(
            sentinel,
            header,
            tables,
            bad_order,
            lanes,
            tasks,
            uploads,
            data,
            tables_at,
            lanes_at,
            tasks_at,
            uploads_at,
            data_at,
            words,
        )
        == 0
    )
    assert np.all(sentinel == 777)
    assert (
        native.pack_launch(
            sentinel,
            header,
            tables,
            order,
            lanes,
            tasks,
            uploads,
            data,
            tables_at,
            lanes_at,
            tasks_at,
            uploads_at,
            data_at,
            words - 1,
        )
        == 0
    )
    assert (
        native.pack_launch(
            sentinel,
            header,
            tables,
            order,
            lanes,
            tasks,
            None,
            data,
            tables_at,
            lanes_at,
            tasks_at,
            uploads_at,
            uploads_at,
            uploads_at,
        )
        == 0
    )
    assert np.all(sentinel == 777)

    # Output overlapping an input buffer must decline atomically without mutating output.
    aliased_out = np.full(words, -55, dtype=np.int32)
    aliased_header = aliased_out[: header.size * 2].view(np.int64)
    assert (
        native.pack_launch(
            aliased_out,
            aliased_header,
            tables,
            order,
            lanes,
            tasks,
            uploads,
            data,
            tables_at,
            lanes_at,
            tasks_at,
            uploads_at,
            data_at,
            words,
        )
        == 0
    )
    assert np.all(aliased_out == -55)

    # Exercise host_prep.pack_page_table_writes wrapper end-to-end (header, payload, and 0 fallback).
    fallback_calls: list[object] = []

    def _fallback_pack(*args, out=None):
        fallback_calls.append(out)
        return np.array([99], dtype=np.int32), (1, 1)

    stub_kernel = SimpleNamespace(
        FUSED_HEADER_WORDS=16,
        _fused_lanes=lambda _tables: (order, lanes),
        pack_page_table_writes=_fallback_pack,
    )
    stub_mirror = SimpleNamespace(
        shape=(2, 4),
        data_ptr=lambda: 0x1000,
        stride=lambda dim: 8 if dim == 0 else 2,
    )
    wrapped = host_prep.pack_page_table_writes(
        stub_kernel, stub_mirror, tables, tasks, uploads, data, BAD_PAGE, out=None
    )
    assert wrapped is not None
    packed_buf, grid = wrapped
    assert grid == (1, lanes.shape[0] + stub_mirror.shape[0])
    expected_header = np.array(
        (
            0x1000,
            8,
            2,
            tasks.shape[0],
            tables.shape[0],
            uploads.shape[0],
            tasks_at * 4,
            tables_at * 4,
            uploads_at * 4,
            data_at * 4,
            BAD_PAGE,
            stub_mirror.shape[0],
            lanes_at * 4,
            lanes.shape[0],
            0,
            0,
        ),
        dtype=np.int64,
    )
    assert np.array_equal(packed_buf[:tables_at].view(np.int64), expected_header)
    assert np.array_equal(packed_buf[tables_at:], expected[tables_at:])

    # When out returns a short buffer, native pack_launch returns 0 and wrapper delegates with out.
    def _short_out(_words: int) -> np.ndarray:
        return np.empty(1, dtype=np.int32)

    fb = host_prep.pack_page_table_writes(
        stub_kernel, stub_mirror, tables, tasks, uploads, data, BAD_PAGE, out=_short_out
    )
    assert fb is not None and np.array_equal(fb[0], np.array([99], dtype=np.int32))
    assert fallback_calls == [_short_out]


def test_host_lengths_parity_and_boundaries() -> None:
    _require_native()
    prompt_lens = [128, 512, 1, 1, 1]
    cached = [64, 0, 1024, 2048, 300]
    seq_kv = np.array([64, 512, 6, 6, 1], dtype=np.int32)
    num_contexts = 2
    extra = 3
    n = len(prompt_lens)

    out_prompt = np.empty(n + 2, dtype=np.int32)
    out_kv = np.empty(n + 2, dtype=np.int32)
    out_host_kv = np.empty(n + 2, dtype=np.int32)
    out_totals = np.empty(2, dtype=np.int32)
    out_types = np.empty(n + 2, dtype=np.int32)

    max_kv = host_prep.host_lengths(
        prompt_lens,
        cached,
        seq_kv,
        num_contexts,
        extra,
        out_prompt,
        out_kv,
        out_host_kv,
        out_totals,
        out_types,
    )
    kv_ref = np.asarray(cached, dtype=np.int32) + seq_kv
    host_kv_ref = kv_ref + np.int32(extra)
    assert max_kv == int(host_kv_ref.max())
    assert np.array_equal(out_prompt[:n], np.asarray(prompt_lens, dtype=np.int32))
    assert np.array_equal(out_kv[:n], kv_ref)
    assert np.array_equal(out_host_kv[:n], host_kv_ref)
    assert int(out_totals[0]) == int(kv_ref[:num_contexts].sum())
    assert int(out_totals[1]) == int(kv_ref[num_contexts:].sum())
    assert np.array_equal(out_types[:n], np.array([0, 0, 1, 1, 1], dtype=np.int32))

    # Negative-stride slice input via sequence path still produces exact results.
    rev_prompt = np.array(prompt_lens, dtype=np.int64)[::-1]
    max_rev = host_prep.host_lengths(
        rev_prompt,
        tuple(cached),
        seq_kv,
        num_contexts,
        extra,
        out_prompt,
        out_kv,
        out_host_kv,
        out_totals,
        out_types,
    )
    assert max_rev == int(host_kv_ref.max())
    assert np.array_equal(out_prompt[:n], np.asarray(prompt_lens[::-1], dtype=np.int32))

    # Reentrant __index__ mutating the source list must stay memory-safe via immutable snapshot.
    mutating_prompt: list[object] = []

    class _ClearOnIndex:
        def __init__(self, value: int) -> None:
            self._value = value

        def __index__(self) -> int:
            mutating_prompt.clear()
            return self._value

    mutating_prompt.extend([128, _ClearOnIndex(512), 1, 1, 1])
    max_mut = host_prep.host_lengths(
        mutating_prompt,
        cached,
        seq_kv,
        num_contexts,
        extra,
        out_prompt,
        out_kv,
        out_host_kv,
        out_totals,
        out_types,
    )
    assert max_mut == int(host_kv_ref.max())
    assert np.array_equal(out_prompt[:n], np.asarray(prompt_lens, dtype=np.int32))

    # Reject empty batch, bytes input, and int32 total overflow atomically (outputs untouched).
    guard = np.full(n, -5, dtype=np.int32)
    totals_guard = np.full(2, -5, dtype=np.int32)
    assert (
        host_prep.host_lengths(
            [], [], np.empty(0, dtype=np.int32), 0, 0, guard, guard, guard, totals_guard, guard
        )
        is None
    )
    assert (
        host_prep.host_lengths(
            b"\x01\x02",
            [1, 2],
            np.array([1, 2], dtype=np.int32),
            1,
            0,
            guard,
            guard,
            guard,
            totals_guard,
            guard,
        )
        is None
    )
    big = [1 << 30, 1 << 30]
    assert (
        host_prep.host_lengths(
            [1, 1],
            big,
            np.array([1 << 29, 1 << 29], dtype=np.int32),
            2,
            0,
            guard,
            guard,
            guard,
            totals_guard,
            guard,
        )
        is None
    )
    assert np.all(guard == -5) and np.all(totals_guard == -5)


def test_rng_offsets_parity_and_boundaries() -> None:
    _require_native()
    counts = [3, 0, 5, 1]
    rows = 6
    base = (1 << 62) + 17
    step = 11
    window = (1 << 61) + 9
    span = 13
    mirror = np.full(32, -1, dtype=np.int64)

    end = host_prep.rng_offsets(counts, mirror, rows, base, step, window, span)
    counts_arr = np.array(counts, dtype=np.int64)
    with np.errstate(over="ignore"):
        req_ref = np.int64(base) + (
            np.int64(step) + np.arange(counts_arr.size, dtype=np.int64)
        ) * np.int64(window)
        row_in_req = np.arange(int(counts_arr.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(counts_arr) - counts_arr, counts_arr
        )
        flat_ref = np.repeat(req_ref, counts_arr) + row_in_req * np.int64(span)
    assert end == rows + flat_ref.size
    assert np.array_equal(mirror[: counts_arr.size], req_ref)
    assert np.array_equal(mirror[rows:end], flat_ref)

    # Empty batch succeeds; negative count, insufficient capacity, or overlapping counts/mirror
    # must decline atomically without modifying mirror.
    sentinel = np.full(8, 99, dtype=np.int64)
    assert host_prep.rng_offsets([], sentinel, 4, 0, 0, 1, 1) == 4
    assert host_prep.rng_offsets([2, -1], sentinel, 4, 0, 0, 1, 1) is None
    assert host_prep.rng_offsets([3, 3], sentinel, 4, 0, 0, 1, 1) is None
    assert np.all(sentinel == 99)

    overlap_mirror = np.array([1, 1, 7, 7, 7, 7], dtype=np.int64)
    assert host_prep.rng_offsets(overlap_mirror[:2], overlap_mirror, 2, 1000, 0, 50, 7) is None
    assert np.array_equal(overlap_mirror, np.array([1, 1, 7, 7, 7, 7], dtype=np.int64))


def _ref_logits_block_splits(rows, positions, widths, ratio: int, num_sms: int) -> tuple[int, int]:
    rows_a = np.asarray(rows, dtype=np.int64)
    pos_a = np.asarray(positions, dtype=np.int64)
    wid_a = np.asarray(widths, dtype=np.int64)
    row_starts = np.concatenate(([0], np.cumsum(rows_a)[:-1]))
    key_offsets = np.concatenate(([0], np.cumsum(wid_a)[:-1]))
    count = int(rows_a.sum())
    nblocks = -(-count // 4)
    blocks = np.arange(nblocks, dtype=np.int64)
    first = blocks * 4
    last = np.minimum(first + 3, count - 1)
    if rows_a.size == 1:
        begin = 0
        end = np.minimum(wid_a[0], (pos_a[0] + last + 1) // ratio)
    else:
        fp = np.searchsorted(row_starts, first, side="right") - 1
        lp = np.searchsorted(row_starts, last, side="right") - 1
        begin = key_offsets[fp] // 4 * 4
        visible_last = (pos_a[lp] + (last - row_starts[lp]) + 1) // ratio
        end = key_offsets[lp] + np.minimum(wid_a[lp], visible_last)
    splits = np.where(end > begin, -(-(end - begin) // 256), 0)
    per_sm = np.pad(splits, (0, -nblocks % num_sms)).reshape(-1, num_sms).sum(axis=0)
    return int(per_sm.max()), int(splits.sum())


def test_logits_block_splits_parity_and_boundaries() -> None:
    _require_native()
    cases = [
        ([17], [1024], [600], 2, 148),
        ([0, 7, 0, 29, 5], [0, 512, 0, 4096, 128], [16, 300, 32, 2048, 90], 2, 8),
        ([100, 100], [8192, 0], [4096, 1024], 4, 160),
    ]
    for rows, positions, widths, ratio, num_sms in cases:
        assert host_prep.logits_block_splits(
            rows, positions, widths, ratio, num_sms
        ) == _ref_logits_block_splits(rows, positions, widths, ratio, num_sms)

    # Boundary & overflow rejections (INT64_MIN positions decline cleanly).
    assert host_prep.logits_block_splits([], [], [], 2, 148) is None
    assert host_prep.logits_block_splits([0, 0], [0, 0], [10, 10], 2, 148) is None
    assert host_prep.logits_block_splits([4], [I64_MIN], [10], 2, 148) is None
    assert host_prep.logits_block_splits([4, I64_MAX], [0, 0], [10, 10], 2, 148) is None
    assert host_prep.logits_block_splits([4], [0], [10], 0, 148) is None


def test_intervals_mapped_parity_and_boundaries() -> None:
    _require_native()
    host = np.arange(3 * 4 * 1 * 8, dtype=np.int32).reshape(3, 4, 1, 8)
    host[1, 2, 0, 3] = BAD_PAGE
    host[1, 2, 0, 4] = BAD_PAGE
    batch_rows = np.array([2, 0, 3], dtype=np.int64)
    host_pools = np.array([0, 1], dtype=np.int64)
    scratch_pools = np.array([0, 1], dtype=np.int64)
    row_ids = np.array([0, 1, 2], dtype=np.int64)
    begin = np.array([1, 0, 2], dtype=np.int64)
    counts = np.array([5, 4, 3], dtype=np.int64)

    # Without scratch, hole at pool 1 row 2 cols [3, 5) is unmapped.
    assert not host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, row_ids, begin, counts, 8, BAD_PAGE, None
    )

    # SWA scratch covering [3, 5) makes row 0 mapped; leaving col 4 uncovered keeps it unmapped.
    scratch = np.zeros((2, 3, 2), dtype=np.int32)
    scratch[1, 0] = [3, 5]
    assert host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, row_ids, begin, counts, 8, BAD_PAGE, scratch
    )
    scratch[1, 0] = [3, 4]
    assert not host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, row_ids, begin, counts, 8, BAD_PAGE, scratch
    )
    # Scratch covering columns >= limit passes; inverted scratch [5, 3) is empty and fails.
    scratch[1, 0] = [3, 10]
    scratch[0, 0] = [8, 10]
    assert host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, [0], [1], [9], 8, BAD_PAGE, scratch
    )
    scratch[1, 0] = [5, 3]
    assert not host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, [0], [1], [5], 8, BAD_PAGE, scratch
    )

    # Safety boundaries: empty intervals, zero dims, bad scratch width, int64 overflow, huge count.
    assert host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, [0], [0], [0], 8, BAD_PAGE, None
    )
    assert not host_prep.intervals_mapped(
        np.empty((3, 4, 1, 0), dtype=np.int32),
        host_pools,
        scratch_pools,
        batch_rows,
        [0],
        [0],
        [1],
        8,
        BAD_PAGE,
        None,
    )
    assert not host_prep.intervals_mapped(
        np.empty((3, 4, 0, 8), dtype=np.int32),
        host_pools,
        scratch_pools,
        batch_rows,
        [0],
        [0],
        [1],
        8,
        BAD_PAGE,
        None,
    )
    assert not host_prep.intervals_mapped(
        host,
        host_pools,
        scratch_pools,
        batch_rows,
        [0],
        [0],
        [1],
        8,
        BAD_PAGE,
        np.zeros((2, 3, 1), dtype=np.int32),
    )
    assert not host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, [0], [I64_MAX - 1], [10], 8, BAD_PAGE, None
    )
    assert not host_prep.intervals_mapped(
        host, host_pools, scratch_pools, batch_rows, [0], [0], [10**15], 8, BAD_PAGE, None
    )
    assert not host_prep.intervals_mapped(
        host[::-1], host_pools, scratch_pools, batch_rows, [0], [0], [1], 8, BAD_PAGE, None
    )


def test_trtllm_metadata_native_host_lengths_wiring(monkeypatch) -> None:
    _require_native()
    assert TrtllmAttentionMetadata._native_host_lengths is False
    assert CSA2TrtllmMetadata._native_host_lengths is True
    n = 3

    def _run_prepare(
        disable_native: bool, num_extra_kv_tokens: int = 0, enable_opt_in: bool = True
    ) -> SimpleNamespace:
        uploads: dict[str, torch.Tensor] = {}
        recorded_max_blocks: list[int | None] = []
        native_returns: list[int | None] = []

        class _Recorder:
            def upload(self, key: str, value: torch.Tensor, _dest: torch.Tensor) -> None:
                uploads[key] = value.clone()

        class _StubKvManager:
            max_seq_len = 8192
            tokens_per_block = 64

            def copy_batch_block_offsets(
                self, _offsets, _req_ids, _beam_width, _num_ctx, _num_seqs, max_blocks=None
            ) -> None:
                recorded_max_blocks.append(max_blocks)

        meta = object.__new__(TrtllmAttentionMetadata)
        meta._native_host_lengths = enable_opt_in
        meta.kv_cache_manager = _StubKvManager()
        meta.draft_kv_cache_manager = None
        meta.kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[33, 10, 64],
            num_extra_kv_tokens=num_extra_kv_tokens,
        )
        meta.host_uploader = _Recorder()
        meta.enable_flash_mla = False
        meta.enable_helix = False
        meta.enable_context_mla_with_cached_kv = False
        meta.fp4_mla_state = None
        meta.is_spec_decoding_enabled = False
        meta.runtime_features = None
        meta.locality_domain_enabled = False
        meta.is_cuda_graph = False
        meta.beam_width = 1
        meta.beam_shared_prefix_enabled = False
        meta.mamba_metadata = False
        meta.locality_domain_cute_dsl_mla_split_plans = None
        meta.mixed_precision_high_block_table = None
        meta.mixed_precision_low_block_offsets = None
        meta.draft_mixed_precision_high_block_table = None
        meta.draft_mixed_precision_low_block_offsets = None
        meta.draft_kv_cache_block_offsets = None
        meta.ragged_verify_lens = None
        meta.request_ids = [10, 11, 12]
        meta.kv_cache_block_offsets = None
        meta.helix_context_local_slots = torch.tensor([1], dtype=torch.int32)
        meta._num_contexts = 1
        meta._num_generations = 2
        meta._seq_lens = torch.tensor([32, 1, 1], dtype=torch.int32)
        meta._seq_lens_kv = None
        meta.prompt_lens = [32, 10, 64]
        meta.prompt_lens_cpu = torch.empty(n + 1, dtype=torch.int32)
        meta.prompt_lens_cuda = torch.empty(n + 1, dtype=torch.int32)
        meta.kv_lens = torch.empty(n + 1, dtype=torch.int32)
        meta.kv_lens_cuda = torch.empty(n + 1, dtype=torch.int32)
        meta.host_total_kv_lens = torch.empty(2, dtype=torch.int32)
        meta.host_request_types = torch.empty(n + 1, dtype=torch.int32)

        real_host_lengths = host_prep.host_lengths
        with monkeypatch.context() as mp:
            if disable_native:
                mp.setattr(host_prep, "host_lengths", lambda *a, **kw: None)
            else:

                def _spy(*a, **kw):
                    ret = real_host_lengths(*a, **kw)
                    native_returns.append(ret)
                    return ret

                mp.setattr(host_prep, "host_lengths", _spy)
            meta.prepare()

        return SimpleNamespace(
            uploads=uploads,
            max_blocks=recorded_max_blocks,
            native_returns=native_returns,
            prompt_lens_cpu=meta.prompt_lens_cpu[:n].clone(),
            kv_lens=meta.kv_lens[:n].clone(),
            host_total_kv_lens=meta.host_total_kv_lens.clone(),
            host_request_types=meta.host_request_types[:n].clone(),
            kv_lens_runtime=meta.kv_lens_runtime.clone(),
            prompt_lens_cpu_runtime=meta.prompt_lens_cpu_runtime.clone(),
            helix_context_local_slots=meta.helix_context_local_slots,
            meta=meta,
        )

    native_out = _run_prepare(disable_native=False, num_extra_kv_tokens=0)
    fallback_out = _run_prepare(disable_native=True, num_extra_kv_tokens=0)
    assert native_out.native_returns == [65]

    # 65-token KV extent across 64-token page boundary requires max_blocks == 2 in both paths.
    expected_kv = torch.tensor([65, 11, 65], dtype=torch.int32)
    expected_prompt = torch.tensor([32, 10, 64], dtype=torch.int32)
    for out in (native_out, fallback_out):
        assert out.max_blocks == [2]
        assert torch.equal(out.kv_lens, expected_kv)
        assert torch.equal(out.uploads["prompt_lens"], expected_prompt)
        assert torch.equal(out.uploads["kv_lens"], expected_kv)
        assert torch.equal(out.kv_lens_runtime, expected_kv)
        assert torch.equal(out.prompt_lens_cpu_runtime, expected_prompt)
        assert out.host_total_kv_lens.tolist() == [65, 76]
        assert out.host_request_types.tolist() == [0, 1, 1]
        assert out.helix_context_local_slots is None

    # Nonzero extra KV capacity must keep host reservation lengths separate from runtime KV lengths
    # and pass max_blocks=None for the full-width copy.
    extra_native = _run_prepare(disable_native=False, num_extra_kv_tokens=3)
    extra_fallback = _run_prepare(disable_native=True, num_extra_kv_tokens=3)
    assert extra_native.native_returns == [68]
    expected_host_kv = torch.tensor([68, 14, 68], dtype=torch.int32)
    for out in (extra_native, extra_fallback):
        assert out.max_blocks == [None]
        assert torch.equal(out.kv_lens, expected_host_kv)
        assert torch.equal(out.uploads["kv_lens"], expected_kv)
        assert torch.equal(out.kv_lens_runtime, expected_kv)
        assert out.host_total_kv_lens.tolist() == [65, 76]
        assert out.host_request_types.tolist() == [0, 1, 1]
        assert out.helix_context_local_slots is None

    # Repeat prepare() on the same metadata instance to exercise cached NumPy views.
    native_out.meta.prepare()
    assert torch.equal(native_out.meta.kv_lens[:n], expected_kv)

    # Default-off base TrtllmAttentionMetadata must stay on the PyTorch path without calling native.
    opt_out = _run_prepare(disable_native=False, num_extra_kv_tokens=0, enable_opt_in=False)
    assert opt_out.native_returns == []
    assert torch.equal(opt_out.kv_lens, expected_kv)

    # Exercise SmallInt64View heap spill (>1024 entries) and seq_lens_kv/output overlap rejection.
    big_n = 1100
    big_prompt = list(range(1, big_n + 1))
    big_cached = [i % 17 for i in range(big_n)]
    big_seq = np.ones(big_n, dtype=np.int32)
    out_p = np.empty(big_n, dtype=np.int32)
    out_kv = np.empty(big_n, dtype=np.int32)
    out_hkv = np.empty(big_n, dtype=np.int32)
    out_tot = np.empty(2, dtype=np.int32)
    out_typ = np.empty(big_n, dtype=np.int32)
    big_max = host_prep.host_lengths(
        big_prompt, big_cached, big_seq, 500, 2, out_p, out_kv, out_hkv, out_tot, out_typ
    )
    assert big_max == int(max(big_cached) + 1 + 2)
    assert np.array_equal(out_hkv, out_kv + 2)
    aliased_seq = np.array([1, 2, 3], dtype=np.int32)
    assert (
        host_prep.host_lengths(
            [1, 2, 3],
            [0, 0, 0],
            aliased_seq,
            1,
            0,
            aliased_seq,
            out_kv[:3],
            out_hkv[:3],
            out_tot,
            out_typ[:3],
        )
        is None
    )
    assert aliased_seq.tolist() == [1, 2, 3]

    # When helix is enabled, native fast path must decline cleanly.
    native_out.meta.enable_helix = True
    assert native_out.meta._try_native_host_lengths() is None


def test_csa2_metadata_native_page_wiring() -> None:
    _require_native()
    block = 128
    page_count = 8
    # Production host layout [pools, rows, kv_factor=2, columns] with BAD_PAGE_INDEX in slot 1
    # so checks must read slot 0 only.
    host = torch.arange(6 * 4 * 2 * page_count, dtype=torch.int32).reshape(6, 4, 2, page_count)
    host[:, :, 1, :] = BAD_PAGE_INDEX
    spec_to_pool = {
        (0, CSA2CacheRole.SWA): 0,
        (0, CSA2CacheRole.GLOBAL): 1,
        (0, CSA2CacheRole.COMPRESSOR_KV): 2,
        (0, CSA2CacheRole.COMPRESSOR_SCORE): 3,
        (1, CSA2CacheRole.SWA): 4,
        (1, CSA2CacheRole.GLOBAL): 5,
    }
    # Non-identity compact->host pool mapping:
    # compact 0 (SWA 0)->host 2, 1 (GLOBAL 0)->host 3, 2 (COMP_KV 0)->host 4,
    # 3 (COMP_SCORE 0)->host 5, 4 (SWA 1)->host 0, 5 (GLOBAL 1)->host 1.
    compact_to_host = np.array([2, 3, 4, 5, 0, 1], dtype=np.int64)

    class _StubManager(CSA2CacheManager):
        def __init__(self) -> None:
            self.tokens_per_block = block
            self.host_kv_cache_block_offsets = host
            self._batch_rows = np.array([2, 0], dtype=np.int32)
            self._scratch_pools = compact_to_host
            self._batch_scratch = None
            self.layout = SimpleNamespace(compress_ratios=(2, 1), kv_source_layer_ids=(0, 1))
            self.fallback_calls = 0

        def _batch_pools(self, specs):
            raw = np.array([spec_to_pool[s] for s in specs], dtype=np.int64)
            pools, inverse = np.unique(raw, return_inverse=True)
            return pools, inverse

        def batch_pages_allocated(self, specs, rows, columns, width: int) -> np.ndarray:
            self.fallback_calls += 1
            return super().batch_pages_allocated(specs, rows, columns, width)

    manager = _StubManager()
    meta = object.__new__(CSA2TrtllmMetadata)
    meta.kv_cache_manager = manager
    meta._csa2_swa_specs = [(0, CSA2CacheRole.SWA)]

    starts = np.array([0, 128], dtype=np.int64)
    lengths = np.array([128, 64], dtype=np.int64)
    floors = np.array([0, 0], dtype=np.int64)
    allocated = np.array([256, 256], dtype=np.int64)
    owners = (0, 1)

    # All mapped -> native intervals_mapped & page_check bypass Python fallback completely.
    meta._check_swa_write_pages(starts, lengths, floors, allocated, page_count)
    meta._check_owner_pages(owners, starts, starts + lengths, allocated, page_count)
    assert manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts,
        lengths,
        floors,
        allocated,
        starts,
        starts + lengths,
        page_count,
    )
    assert manager.fallback_calls == 0

    # Non-leading row selection (rows=[1], batch row 0 stays mapped): unmapping and restoring
    # row 1's host row (host_row=0) must flip rejection and success.
    row1 = np.array([1], dtype=np.int64)
    assert manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts[1:2],
        lengths[1:2],
        floors[1:2],
        allocated[1:2],
        starts[1:2],
        (starts + lengths)[1:2],
        page_count,
        rows=row1,
    )
    host[2, 0, 0, 1] = BAD_PAGE_INDEX
    assert not manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts[1:2],
        lengths[1:2],
        floors[1:2],
        allocated[1:2],
        starts[1:2],
        (starts + lengths)[1:2],
        page_count,
        rows=row1,
    )
    host[2, 0, 0, 1] = 0
    assert manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts[1:2],
        lengths[1:2],
        floors[1:2],
        allocated[1:2],
        starts[1:2],
        (starts + lengths)[1:2],
        page_count,
        rows=row1,
    )

    # Plant one hole in each page group and assert both native and real Python fallback reject:
    # SWA 0 (host 2), GLOBAL ratio-2 (host 3), COMP_KV (host 4), COMP_SCORE (host 5),
    # GLOBAL ratio-1 (host 1).
    group_holes = [
        (2, 2, 0, "swa", "writable SWA pages"),
        (3, 0, 1, "owner", "GLOBAL"),
        (4, 2, 0, "owner", "compressor state"),
        (5, 2, 0, "owner", "compressor state"),
        (1, 0, 1, "owner", "GLOBAL"),
    ]
    for h_pool, h_row, h_col, kind, match in group_holes:
        saved = int(host[h_pool, h_row, 0, h_col])
        host[h_pool, h_row, 0, h_col] = BAD_PAGE_INDEX
        assert not manager.batch_step_pages_mapped(
            meta._csa2_swa_specs,
            owners,
            starts,
            lengths,
            floors,
            allocated,
            starts,
            starts + lengths,
            page_count,
        )
        prev_calls = manager.fallback_calls
        with pytest.raises(ValueError, match=match):
            if kind == "swa":
                meta._check_swa_write_pages(starts, lengths, floors, allocated, page_count)
            else:
                meta._check_owner_pages(owners, starts, starts + lengths, allocated, page_count)
        assert manager.fallback_calls == prev_calls + 1
        host[h_pool, h_row, 0, h_col] = saved

    # Covering an SWA hole in host pool 2 via scratch on compact pool 0 must accept via native
    # AND agree with real Python batch_pages_allocated.
    host[2, 2, 0, 0] = BAD_PAGE_INDEX
    scratch = np.zeros((6, 2, 2), dtype=np.int32)
    scratch[0, 0] = [0, 1]
    manager._batch_scratch = scratch
    prev_calls = manager.fallback_calls
    meta._check_swa_write_pages(starts, lengths, floors, allocated, page_count)
    assert manager.fallback_calls == prev_calls
    assert bool(
        np.all(
            CSA2CacheManager.batch_pages_allocated(
                manager, [(0, CSA2CacheRole.SWA)], np.array([0]), np.array([0]), page_count
            )
        )
    )
    host[2, 2, 0, 0] = 0
    manager._batch_scratch = None

    # Swapping _csa2_swa_specs must rebuild the cached page-check plan (SWA 1 -> host pool 0).
    meta._csa2_swa_specs = [(1, CSA2CacheRole.SWA)]
    host[0, 2, 0, 0] = BAD_PAGE_INDEX
    assert not manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts,
        lengths,
        floors,
        allocated,
        starts,
        starts + lengths,
        page_count,
    )
    host[0, 2, 0, 0] = 0
    assert manager.batch_step_pages_mapped(
        meta._csa2_swa_specs,
        owners,
        starts,
        lengths,
        floors,
        allocated,
        starts,
        starts + lengths,
        page_count,
    )

    # Bounded replay cached GLOBAL prefix check via batch_intervals_mapped.
    global_spec = (0, CSA2CacheRole.GLOBAL)
    prefix_pages = np.array([1, 2], dtype=np.int64)
    assert manager.batch_intervals_mapped(
        [global_spec], np.zeros_like(prefix_pages), prefix_pages, page_count
    )
    host[3, 0, 0, 1] = BAD_PAGE_INDEX
    assert not manager.batch_intervals_mapped(
        [global_spec], np.zeros_like(prefix_pages), prefix_pages, page_count
    )
    host[3, 0, 0, 1] = 0
