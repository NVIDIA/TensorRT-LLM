# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native CSA2 host preparation bindings and Python wrappers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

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
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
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


def _decode_snapshot(
    ids: list[int], start: list[int], capacity: list[int], version: list[int]
) -> tuple:
    return (
        tuple(ids),
        tuple(ids),
        (6,) * len(ids),
        np.array(start, dtype=np.int64),
        np.array(capacity, dtype=np.int64),
        np.full(len(ids), 6, dtype=np.int64),
        np.array(version, dtype=np.uint64),
    )


@pytest.mark.parametrize("block", [128, 256, -128])
@pytest.mark.parametrize(
    "current",
    [
        _decode_snapshot([1, 2, 3, 4], [249, 123, 253, 1018], [255, 129, 259, 1024], [3, 5, 0, 9]),
        _decode_snapshot([2, 2, 3, 5], [123, 123, 253, 0], [129, 129, 259, 6], [5, 5, 0, 1]),
        _decode_snapshot([1, 2, 3, 4], [247, 123, 253, 1018], [253, 129, 259, 1024], [2, 5, 0, 9]),
        _decode_snapshot([1, 2, 3, 4], [254, 123, 253, 1018], [260, 129, 259, 1024], [2, 5, 0, 9]),
        _decode_snapshot([1, 2, 3, 4], [255, 123, 253, 1018], [261, 129, 259, 1024], [2, 5, 0, 9]),
    ],
    ids=["version", "remap", "backward", "full_advance", "excess_advance"],
)
def test_decode_page_changes_matches_numpy(
    monkeypatch: pytest.MonkeyPatch, block: int, current: tuple
) -> None:
    _require_native()
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import _BANK_WRITER

    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata.num_contexts = 0
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=block, layout=SimpleNamespace(window_size=256), max_seq_len=1024
    )
    metadata._csa2_buffers = {_BANK_WRITER: 1}
    metadata._csa2_forward_serial = 1
    metadata._csa2_steady_snapshot = _decode_snapshot(
        [1, 2, 3, 4], [248, 122, 252, 1017], [254, 128, 258, 1023], [2, 5, 0, 9]
    )
    native = host_prep.decode_page_changes
    calls = []

    def checked(*args) -> np.ndarray | bool:
        result = native(*args)
        assert result is not None
        calls.append(result is not False)
        return result

    monkeypatch.setattr(host_prep, "decode_page_changes", checked)
    actual = metadata._steady_generation_step(current)
    monkeypatch.setattr(host_prep, "decode_page_changes", lambda *args: None)
    expected = metadata._steady_generation_step(current)
    assert calls == [expected is not None]
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        np.testing.assert_array_equal(actual[0], expected[0])
        assert actual[1].tobytes() == expected[1].tobytes()


def test_decode_page_changes_declines_unaligned_inputs() -> None:
    native = _require_native()
    starts, capacities, lengths, versions = _decode_snapshot([1], [0], [6], [0])[3:]
    rows = np.array([0], dtype=np.int64)
    inputs = [starts, capacities, lengths, versions, starts, capacities, versions, rows]
    moved = np.ones(1, dtype=np.bool_)
    assert native.decode_page_changes(*inputs, 128, 256, 1024, moved) == 1
    assert not moved[0]

    for index, array in enumerate(inputs):
        unaligned = np.ndarray(
            array.shape, array.dtype, buffer=bytearray(array.nbytes + 1), offset=1
        )
        unaligned[:] = array
        assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
        args = inputs.copy()
        args[index] = unaligned
        moved[0] = True
        assert native.decode_page_changes(*args, 128, 256, 1024, moved) == -1, index
        assert moved[0]


def test_decode_page_changes_declines_excess_capacity() -> None:
    _require_native()
    previous = _decode_snapshot([1], [1017], [1023], [9])
    current = _decode_snapshot([1], [1018], [1025], [9])
    assert (
        host_prep.decode_page_changes(current[3:], previous[3:], slice(None), 128, 256, 1024)
        is None
    )


def test_decode_page_changes_empty_batch() -> None:
    _require_native()
    empty = _decode_snapshot([], [], [], [])
    result = host_prep.decode_page_changes(empty[3:], empty[3:], slice(None), 128, 256, 1024)
    assert isinstance(result, np.ndarray) and result.size == 0


def test_decode_page_changes_independent_boundaries() -> None:
    _require_native()
    block, window = 256, 128
    lengths = np.full(4, 6, dtype=np.int64)
    versions = np.zeros(4, dtype=np.uint64)
    # Query-end crossing, SWA-only crossing, capacity-only crossing, and no crossing.
    previous = (
        np.array([250, 378, 30, 48], dtype=np.int64),
        np.array([300, 500, 256, 256], dtype=np.int64),
        lengths,
        versions,
    )
    current = (
        np.array([251, 379, 31, 49], dtype=np.int64),
        np.array([300, 500, 257, 256], dtype=np.int64),
        lengths,
        versions,
    )
    metadata = object.__new__(CSA2TrtllmMetadata)
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=block, layout=SimpleNamespace(window_size=window)
    )
    metadata._csa2_steady_snapshot = (None, None, None, *previous)
    rows = slice(None)
    expected = metadata._steady_pages_moved((None, None, None, *current), rows)
    np.testing.assert_array_equal(expected, [True, True, True, False])
    actual = host_prep.decode_page_changes(current, previous, rows, block, window, 1024)
    assert isinstance(actual, np.ndarray)
    assert actual.tobytes() == expected.tobytes()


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
                if not 0 <= c < limit or host[int(pool), int(batch_rows[r]), 0, c] == bad:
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
    # A negative compressed start must floor to page -1 even at the ratio boundary.
    negative = (*args[:4], [-1, 64, 100], [0, 320, 100], *args[6:])
    assert host_prep.page_check(*negative) == int(_ref_page_check(*negative)) == 0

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


@pytest.mark.parametrize(
    "lengths,owners,use_native",
    [((), 2, False), ((5,), 1, False), ((5,), 2, True), ((0, 5, 1, 0, 257), 2, True)],
)
def test_ctx_shared_tables_bitwise(
    monkeypatch: pytest.MonkeyPatch, lengths: tuple[int, ...], owners: int, use_native: bool
) -> None:
    native = _require_native()
    meta = object.__new__(CSA2TrtllmMetadata)
    meta.kv_cache_manager = SimpleNamespace(layout=SimpleNamespace(window_size=128))
    meta.csa2_num_context_requests = len(lengths)
    meta.csa2_request_lengths = lengths
    counts = [(9, (11, 16, 17, 19, 22)), (2, (99, 0, 500, 1, 21))]
    meta._csa2_main_domain_counts = {owner: row[: len(lengths)] for owner, row in counts[:owners]}
    direct = native.shared_tables(
        np.asarray(lengths, dtype=np.int64),
        np.asarray(tuple(meta._csa2_main_domain_counts.values()), dtype=np.int64),
        128,
    )
    assert direct is not None
    calls = []
    copied_rows: list[np.ndarray] = []
    dispatched: list[np.ndarray] = []

    def copy(key: str, array: np.ndarray) -> torch.Tensor:
        calls.append(key)
        copied_rows.append(array)
        return torch.from_numpy(array)

    def dispatch(
        lengths: np.ndarray, counts: np.ndarray, window: int
    ) -> tuple[np.ndarray, int, list[int]]:
        result = native.shared_tables(lengths, counts, window)
        assert result is not None
        dispatched.append(result[0])
        return result

    monkeypatch.setattr(host_prep, "_module", SimpleNamespace(shared_tables=dispatch))
    meta._prepare_shared_tables(copy)
    native_tables = meta._csa2_shared_tables
    assert len(dispatched) == int(use_native)
    assert calls == ["shared_plan:None", *(f"shared_plan:{owner}" for owner, _ in counts[:owners])]
    if use_native:
        assert all(np.shares_memory(row, dispatched[0]) for row in copied_rows)
    monkeypatch.setattr(host_prep, "_module", SimpleNamespace())
    meta._prepare_shared_tables(copy)
    for owner, expected in meta._csa2_shared_tables.items():
        actual = native_tables[owner]
        assert actual[3:] == expected[3:]
        for data, reference in zip(actual[:3], expected[:3]):
            assert data.dtype == reference.dtype == torch.int64
            assert torch.equal(data, reference)
    assert native.shared_tables(np.array([I64_MAX]), np.empty((0, 1), dtype=np.int64), 2) is None


@pytest.mark.parametrize("owner_count", [2, 16])
def test_ctx_shared_tables_bitwise_in_mixed_batch(
    monkeypatch: pytest.MonkeyPatch, owner_count: int
) -> None:
    native = _require_native()
    manager = object.__new__(CSA2CacheManager)
    manager.tokens_per_block = 128
    manager.max_seq_len = 509
    owners = tuple(range(owner_count))
    ratios = (1,) * (owner_count - 1) + (2,)
    manager.layout = CSA2Layout(ratios, owners, owners)
    # The GLOBAL owners share a physical pool. The final batch row is generation.
    pages = torch.tensor([[1, -1, -1, -1], [2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.int32)
    host = torch.full((1, 3, 2, 4), BAD_PAGE_INDEX, dtype=torch.int32)
    host[0, :, 0] = pages
    manager.host_kv_cache_block_offsets = host
    manager._batch_rows = np.array([2, 0, 1], dtype=np.int32)
    manager._scratch_pools = np.zeros(1, dtype=np.int32)
    manager._batch_scratch = None
    specs = [(owner, CSA2CacheRole.GLOBAL) for owner in owners]
    specs.extend(
        [(owners[-1], CSA2CacheRole.COMPRESSOR_KV), (owners[-1], CSA2CacheRole.COMPRESSOR_SCORE)]
    )
    manager._batch_page_index = {spec: index for index, spec in enumerate(specs)}
    manager._batch_page_params = np.zeros((len(specs), 5), dtype=np.int32)
    manager._batch_page_pools = {}
    manager._batch_page_tables = pages[manager._batch_rows].repeat(len(specs), 1, 1)
    manager._table_live = np.array([4, 1, 4], dtype=np.int64)
    # Only the compressor page tables are used when resolving write slots.
    state_pool = torch.empty(0)
    manager.get_buffers = lambda *_: state_pool

    meta = object.__new__(CSA2TrtllmMetadata)
    meta.kv_cache_manager = manager
    meta.num_contexts = meta.csa2_num_context_requests = 2
    lengths = meta.csa2_request_lengths = (5, 9, 1)
    meta.csa2_request_query_ranges = ((0, 5), (5, 14), (14, 15))
    meta.csa2_replay_mode = None
    meta._check_owner_pages = lambda *_: None
    meta._get_csa2_buffer = lambda _, shape, dtype: torch.empty(shape, dtype=dtype)
    meta._csa2_main_domain_counts = {}
    meta._csa2_source_geometry = {}
    meta.csa2_global_page_tables = {}
    meta.csa2_global_page_sizes = {}
    meta.csa2_global_max_positions = {}
    meta.csa2_main_write_slots = {}
    meta._csa2_compressed_positions = {}
    meta._csa2_compression = {}
    meta._csa2_query_lengths = torch.tensor(lengths, dtype=torch.int32)
    meta._csa2_query_base = torch.zeros(3, dtype=torch.int32)
    meta._csa2_query_offsets = torch.arange(sum(lengths), dtype=torch.int32)
    meta.csa2_token_requests = torch.arange(3).repeat_interleave(torch.tensor(lengths))

    def copy(
        _name: str, value: np.ndarray | torch.Tensor, live: np.ndarray | None = None
    ) -> torch.Tensor:
        return torch.as_tensor(value).clone()

    starts = np.zeros(3, dtype=np.int64)
    ends = np.asarray(lengths, dtype=np.int64)
    scan = Mock(wraps=native.batch_last_pages)
    monkeypatch.setattr(host_prep, "_module", SimpleNamespace(batch_last_pages=scan))
    meta._prepare_owner_tables(copy, starts, lengths, starts, lengths, ends, ends)
    scan.assert_called_once()
    assert scan.call_args is not None
    np.testing.assert_array_equal(scan.call_args.args[3], [2, 0])
    assert scan.call_args.args[-1] is None
    meta._resolve_owner_slots(torch.from_numpy(ends))
    # The first context reaches a partial final page. The second has one mapped page.
    expected_counts = [
        [
            min(last_page * (manager.tokens_per_block // ratio), manager.max_seq_len // ratio)
            for last_page in (4, 1)
        ]
        for ratio in ratios
    ]
    for owner, expected in zip(owners, expected_counts, strict=True):
        counts = meta._csa2_main_domain_counts[owner]
        if owner_count == 16:
            assert isinstance(counts, np.ndarray)
        np.testing.assert_array_equal(counts, expected)
        assert torch.equal(meta.csa2_global_page_tables[owner][-1], pages[1])
        assert meta.csa2_main_write_slots[owner].shape == (sum(lengths),)
        # The single generation token cannot complete a ratio-two output group.
        assert meta.csa2_main_write_slots[owner][-1].item() == (256 if ratios[owner] == 1 else -1)

    dispatched = []

    def dispatch(
        ctx_lengths: np.ndarray, counts: np.ndarray, window: int
    ) -> tuple[np.ndarray, int, list[int]]:
        assert ctx_lengths.tolist() == [5, 9]
        assert counts.tolist() == expected_counts
        if owner_count == 16:
            assert np.shares_memory(counts, meta._csa2_main_domain_counts[owners[-1]])
        result = native.shared_tables(ctx_lengths, counts, window)
        assert result is not None
        dispatched.append(True)
        return result

    monkeypatch.setattr(host_prep, "_module", SimpleNamespace(shared_tables=dispatch))
    meta._prepare_shared_tables(copy)
    assert len(dispatched) == 1
    native_tables = meta._csa2_shared_tables
    monkeypatch.setattr(host_prep, "_module", SimpleNamespace())
    meta._prepare_shared_tables(copy)
    assert native_tables.keys() == meta._csa2_shared_tables.keys()
    for owner, expected in meta._csa2_shared_tables.items():
        actual = native_tables[owner]
        assert actual[3:] == expected[3:]
        for data, reference in zip(actual[:3], expected[:3], strict=True):
            assert data.dtype == reference.dtype == torch.int64
            assert torch.equal(data, reference)


@pytest.mark.parametrize("width", [0, 4, 12, 257])
def test_ctx_batch_last_pages_bitwise(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    native = _require_native()
    manager = object.__new__(CSA2CacheManager)
    columns = 256 if width == 257 else 8
    host = torch.full((4, 4, 2, columns), BAD_PAGE_INDEX, dtype=torch.int32)
    host[:, :, 1, :] = 0
    host[3, 3, 0, [0, 4]] = 31
    host[1, 1, 0, 6] = 11
    if width == 257:
        host[3, 3, 0, 129] = 31
        host[1, 1, 0, 255] = 11
    # Physical pool 2 belongs to embedded DSpark and sits between the target pools.
    host[2, :, 0, :] = 42
    manager.host_kv_cache_block_offsets = host
    manager._batch_rows = np.array([3, 1, 0], dtype=np.int32)
    manager._scratch_pools = np.array([1, 2, 3], dtype=np.int32)
    manager._batch_scratch = np.zeros((3, 3, 2), dtype=np.int32)
    manager._batch_scratch[0, 2] = (3, 10)
    manager._batch_scratch[2, 1] = (4, 4)
    specs = [(layer, CSA2CacheRole.GLOBAL) for layer in (7, 0, 3)]
    manager._batch_page_index = {spec: i for i, spec in enumerate(specs)}
    manager._batch_page_params = np.array(
        [[3, 0, 0, 2, 0], [1, 0, 0, 0, 0], [3, 0, 0, 2, 0]], dtype=np.int32
    )
    manager._batch_page_pools = {}
    snapshot = host.clone()
    cached_host = manager._host_block_offsets_np()
    dispatched: list[np.ndarray] = []

    def dispatch(
        host: np.ndarray,
        host_pool_of: np.ndarray,
        pools: np.ndarray,
        rows: np.ndarray,
        inverse: np.ndarray,
        width: int,
        bad: int,
        scratch: np.ndarray | None,
    ) -> np.ndarray:
        assert host is cached_host
        result = native.batch_last_pages(
            host, host_pool_of, pools, rows, inverse, width, bad, scratch
        )
        assert result is not None
        dispatched.append(result)
        return result

    monkeypatch.setattr(host_prep, "_module", SimpleNamespace(batch_last_pages=dispatch))
    actual = manager.batch_last_pages(specs, 3, width)
    assert manager.batch_last_pages(specs, 0, width).shape == (3, 0)
    assert len(dispatched) == int(width > 0)
    if width > 0:
        assert actual is dispatched[0]
    if width == 12:
        assert not np.shares_memory(actual, manager.batch_last_pages(specs, 3, width))
    monkeypatch.setattr(host_prep, "_module", SimpleNamespace())
    expected = manager.batch_last_pages(specs, 3, width)
    assert actual.dtype == expected.dtype == np.int64
    assert actual.flags.writeable and expected.flags.writeable
    np.testing.assert_array_equal(actual, expected)
    assert torch.equal(host, snapshot)
    if width == 12:
        assert not np.shares_memory(expected, manager.batch_last_pages(specs, 3, width))
        np.testing.assert_array_equal(actual, [[5, 0, 0], [0, 7, 10], [5, 0, 0]])
        strided_rows = np.repeat(manager._batch_rows, 2)[::2]
        pools, inverse = manager._batch_pools(specs)
        args = (
            host.numpy(),
            manager._scratch_pools,
            pools,
            strided_rows,
            inverse.reshape(-1),
            width,
            BAD_PAGE_INDEX,
            manager._batch_scratch,
        )
        with pytest.raises(TypeError):
            native.batch_last_pages(*args)
        monkeypatch.setattr(host_prep, "_module", native)
        assert host_prep.batch_last_pages(*args) is None
        manager._batch_rows = strided_rows
        np.testing.assert_array_equal(manager.batch_last_pages(specs, 3, width), expected)
        host[1, 1, 0, -1] = 11
        np.testing.assert_array_equal(
            manager.batch_pages_allocated(
                [specs[1]], [1, 1, 1], [-1, -columns - 1, columns - 1], width
            ),
            [[False, False, True]],
        )
    if width == 257:
        np.testing.assert_array_equal(actual, [[130, 0, 0], [0, 256, 10], [130, 0, 0]])
    assert (
        native.batch_last_pages(
            host.numpy(),
            manager._scratch_pools,
            np.array([0], dtype=np.int32),
            np.array([4], dtype=np.int32),
            np.array([0], dtype=np.int64),
            8,
            BAD_PAGE_INDEX,
            None,
        )
        is None
    )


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
    # Use disjoint sentinel outputs with one valid context row and overflowing generation total
    # so this specifically tests total-overflow rejection (not buffer-overlap rejection).
    p_guard = np.full(3, -5, dtype=np.int32)
    kv_guard = np.full(3, -5, dtype=np.int32)
    hkv_guard = np.full(3, -5, dtype=np.int32)
    tot_guard = np.full(2, -5, dtype=np.int32)
    typ_guard = np.full(3, -5, dtype=np.int32)
    assert (
        host_prep.host_lengths(
            [16, 1, 1],
            [8, 1 << 30, 1 << 30],
            np.array([8, 1 << 29, 1 << 29], dtype=np.int32),
            1,
            0,
            p_guard,
            kv_guard,
            hkv_guard,
            tot_guard,
            typ_guard,
        )
        is None
    )
    assert all(np.all(buf == -5) for buf in (p_guard, kv_guard, hkv_guard, tot_guard, typ_guard))
    assert np.all(guard == -5) and np.all(totals_guard == -5)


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

    # Repeated prepare() calls with active native spy: first update a cached length to verify
    # cached views write new values, then rebind kv_lens to verify the view cache invalidates.
    repeat_returns: list[int | None] = []
    real_host_lengths = host_prep.host_lengths

    def _repeat_spy(*a, **kw):
        ret = real_host_lengths(*a, **kw)
        repeat_returns.append(ret)
        return ret

    with monkeypatch.context() as mp:
        mp.setattr(host_prep, "host_lengths", _repeat_spy)
        native_out.meta.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[33, 10, 70], num_extra_kv_tokens=0
        )
        native_out.meta.prepare()
        assert repeat_returns == [71]
        assert native_out.meta.kv_lens[:n].tolist() == [65, 11, 71]

        old_kv_lens = native_out.meta.kv_lens
        native_out.meta.kv_lens = torch.full((n + 1,), -7, dtype=torch.int32)
        native_out.meta.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[33, 10, 72], num_extra_kv_tokens=0
        )
        native_out.meta.prepare()
        assert repeat_returns == [71, 73]
        assert native_out.meta.kv_lens[:n].tolist() == [65, 11, 73]
        assert old_kv_lens[:n].tolist() == [65, 11, 71]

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

    # Non-1D numpy arrays (including 0-D scalars) must decline cleanly to None rather than raising.
    native_out.meta.prompt_lens = np.array(32, dtype=np.int64)
    assert native_out.meta._try_native_host_lengths() is None
    native_out.meta.prompt_lens = [32, 10, 64]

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

    # Bounded replay cached GLOBAL prefix readiness through _prepare_owner_tables:
    # block=128, ratio=2 -> group_page=64; 256 cached replay tokens span 2 prefix pages [0, 1].
    manager.max_seq_len = block * page_count
    manager._batch_page_tables = torch.full((6, 2, page_count), 17, dtype=torch.int32)
    manager.batch_table_live = lambda: np.full(2, page_count, dtype=np.int64)
    manager.batch_live_columns = lambda: page_count
    manager.batch_page_table = lambda spec, width: manager._batch_page_tables[
        spec_to_pool[spec], :, :width
    ]
    manager.get_buffers = lambda owner, role: (None, None)
    meta.num_contexts = 0
    meta.csa2_replay_mode = "encoder"
    meta.csa2_replay_cached_lengths = [256, 0]
    meta.csa2_request_query_ranges = [(0, 64), (64, 128)]
    meta.csa2_global_source_indices = {}
    meta._csa2_source_geometry = {}
    meta._csa2_main_domain_counts = {}
    meta.csa2_global_page_tables = {}
    meta.csa2_global_page_sizes = {}
    meta.csa2_global_max_positions = {}
    meta.csa2_main_write_slots = {}
    meta._csa2_compressed_positions = {}
    meta._csa2_compression = {}
    meta._get_csa2_buffer = lambda _name, shape, dtype: torch.zeros(shape, dtype=dtype)

    def _replay_copy(_name, value, live=None):
        return value.clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)

    # Row 0 maps to host row 2; owner 0 GLOBAL maps to host pool 3.
    # Removing the 2nd prefix page (col 1) must reject; restoring it must allow prepare to proceed.
    host[3, 2, 0, 1] = BAD_PAGE_INDEX
    with pytest.raises(
        ValueError, match="CSA2 bounded replay requires the cached GLOBAL prefix pages to be ready"
    ):
        meta._prepare_owner_tables(
            _replay_copy,
            starts,
            lengths,
            starts,
            lengths,
            starts + lengths,
            allocated,
        )
    host[3, 2, 0, 1] = 0
    meta._prepare_owner_tables(
        _replay_copy,
        starts,
        lengths,
        starts,
        lengths,
        starts + lengths,
        allocated,
    )
    assert 0 in meta.csa2_global_page_tables

    # Non-leading row-1-only steady refresh through _refresh_steady_page_tables:
    # row 0 stays on its page (length=0), row 1 crosses into col 1 (host_row=0, host pool 2).
    from contextlib import nullcontext

    meta._csa2_swa_specs = [(0, CSA2CacheRole.SWA)]
    meta.kv_cache_block_offsets = None
    meta._csa2_steady_refresh = None
    meta.csa2_global_page_tables = {}
    meta._csa2_compression = {}
    swa_target = torch.full((2, page_count), -9, dtype=torch.int32)
    meta._csa2_swa_page_tables = {0: swa_target}
    manager._get_swa_publication = lambda *_a, **_kw: None
    manager.compute_batch_page_tables = lambda *_a, **_kw: None
    manager._write_swa_page_tables = lambda _targets: nullcontext()
    meta._copy_page_tables = lambda _name, targets, sources, *_a, **_kw: [
        t.copy_(s) for t, s in zip(targets, sources)
    ]

    row1_starts = np.array([0, 128], dtype=np.int64)
    row1_lengths = np.array([0, 64], dtype=np.int64)
    # Plant a hole in row 1's SWA page (host pool 2, host row 0, col 1) while row 0 stays mapped.
    host[2, 0, 0, 1] = BAD_PAGE_INDEX
    # With scratch covering compact pool 0, batch row 1 col [1, 2): native check accepts & copies.
    scratch_row1 = np.zeros((6, 2, 2), dtype=np.int32)
    scratch_row1[0, 1] = [1, 2]
    manager._batch_scratch = scratch_row1
    prev_calls = manager.fallback_calls
    meta._refresh_steady_page_tables(
        None, [10, 11], row1_starts, row1_lengths, floors, allocated, page_count, np.zeros(2)
    )
    assert manager.fallback_calls == prev_calls
    assert torch.equal(swa_target, manager._batch_page_tables[0, :, :page_count])

    # Without scratch, the same row-1 hole must raise SWA error BEFORE copying into swa_target.
    manager._batch_scratch = None
    swa_target.fill_(-9)
    with pytest.raises(ValueError, match="writable SWA pages"):
        meta._refresh_steady_page_tables(
            None, [10, 11], row1_starts, row1_lengths, floors, allocated, page_count, np.zeros(2)
        )
    assert torch.all(swa_target == -9)
    host[2, 0, 0, 1] = 0


def test_batch_step_pages_mapped_matches_python_checks(monkeypatch) -> None:
    """Directly cross-check native batch_step_pages_mapped against real Python checks."""
    _require_native()
    block = 128
    page_count = 6
    # 3 owners with ratios (2, 1, 4): SWA(0), GLOBAL(0..2), COMP_KV(0), COMP_SCORE(0).
    spec_to_pool = {
        (0, CSA2CacheRole.SWA): 0,
        (0, CSA2CacheRole.GLOBAL): 1,
        (0, CSA2CacheRole.COMPRESSOR_KV): 2,
        (0, CSA2CacheRole.COMPRESSOR_SCORE): 3,
        (1, CSA2CacheRole.GLOBAL): 4,
        (2, CSA2CacheRole.GLOBAL): 5,
    }
    compact_to_host = np.array([3, 5, 1, 4, 0, 2], dtype=np.int64)
    owners = (0, 1, 2)

    class _ParityManager(CSA2CacheManager):
        def __init__(self, host_table: torch.Tensor, batch_rows: np.ndarray) -> None:
            self.tokens_per_block = block
            self.host_kv_cache_block_offsets = host_table
            self._batch_rows = batch_rows
            self._scratch_pools = compact_to_host
            self._batch_scratch = None
            self.layout = SimpleNamespace(compress_ratios=(2, 1, 4), kv_source_layer_ids=owners)

        def _batch_pools(self, specs):
            raw = np.array([spec_to_pool[s] for s in specs], dtype=np.int64)
            pools, inverse = np.unique(raw, return_inverse=True)
            return pools, inverse

    def _python_accepts(
        meta: CSA2TrtllmMetadata,
        starts: np.ndarray,
        lengths: np.ndarray,
        floors: np.ndarray,
        allocated: np.ndarray,
        rows: np.ndarray | None,
    ) -> bool:
        with monkeypatch.context() as mp:
            mp.setattr(host_prep, "available", lambda: False)
            try:
                meta._check_swa_write_pages(starts, lengths, floors, allocated, page_count, rows)
                meta._check_owner_pages(
                    owners, starts, starts + lengths, allocated, page_count, rows
                )
            except ValueError:
                return False
            return True

    rng = np.random.default_rng(2026)
    host_full = torch.arange(6 * 6 * 2 * page_count, dtype=torch.int32).reshape(6, 6, 2, page_count)
    host_full[:, :, 1, :] = BAD_PAGE_INDEX
    batch_rows = np.array([4, 1, 5, 0], dtype=np.int32)

    # Boundary cases: zero lengths, overlap-clipped tail, floor violation, negative length,
    # end > page_count, and non-leading row subset.
    boundary_cases = [
        ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [256, 256, 256, 256], None),
        ([120, 250, 0, 600], [32, 64, 10, 200], [0, 128, 0, 0], [128, 256, 0, 640], None),
        ([64, 128, 0, 0], [64, 64, 0, 0], [128, 0, 0, 0], [256, 256, 256, 256], None),
        ([0, 64, 0, 0], [-1, 32, 0, 0], [0, 0, 0, 0], [256, 256, 256, 256], None),
        ([0, block * page_count - 16, 0, 0], [16, 32, 0, 0], [0, 0, 0, 0], [2048] * 4, None),
        ([128, 256], [64, 128], [64, 128], [256, 512], np.array([1, 3], dtype=np.int64)),
    ]
    for starts_l, lengths_l, floors_l, alloc_l, rows in boundary_cases:
        manager = _ParityManager(host_full.clone(), batch_rows)
        meta = object.__new__(CSA2TrtllmMetadata)
        meta.kv_cache_manager = manager
        meta._csa2_swa_specs = [(0, CSA2CacheRole.SWA)]
        s = np.array(starts_l, dtype=np.int64)
        l_arr = np.array(lengths_l, dtype=np.int64)
        f = np.array(floors_l, dtype=np.int64)
        a = np.array(alloc_l, dtype=np.int64)
        native_ok = manager.batch_step_pages_mapped(
            meta._csa2_swa_specs, owners, s, l_arr, f, a, s, s + l_arr, page_count, rows
        )
        py_ok = _python_accepts(meta, s, l_arr, f, a, rows)
        assert native_ok == py_ok

    # Randomized cases with optional random holes across all 6 host pools and row subsets.
    seen_accept = 0
    seen_reject = 0
    for step in range(60):
        host = host_full.clone()
        if step % 3 != 0:
            for _ in range(int(rng.integers(1, 5))):
                hp = int(rng.integers(0, 6))
                hr = int(rng.integers(0, 6))
                hc = int(rng.integers(0, page_count))
                host[hp, hr, 0, hc] = BAD_PAGE_INDEX
        use_subset = step % 2 == 1
        rows = (
            np.sort(rng.choice(batch_rows.size, size=int(rng.integers(1, 4)), replace=False))
            if use_subset
            else None
        )
        k = batch_rows.size if rows is None else rows.size
        s = rng.integers(0, block * (page_count - 1), size=k, dtype=np.int64)
        l_arr = rng.integers(0, block * 2, size=k, dtype=np.int64)
        f = np.where(rng.random(k) < 0.15, s + rng.integers(1, 32, size=k), np.maximum(0, s - 64))
        a = s + rng.integers(0, block * 2 + 16, size=k, dtype=np.int64)
        manager = _ParityManager(host, batch_rows)
        meta = object.__new__(CSA2TrtllmMetadata)
        meta.kv_cache_manager = manager
        meta._csa2_swa_specs = [(0, CSA2CacheRole.SWA)]
        native_ok = manager.batch_step_pages_mapped(
            meta._csa2_swa_specs, owners, s, l_arr, f, a, s, s + l_arr, page_count, rows
        )
        py_ok = _python_accepts(meta, s, l_arr, f, a, rows)
        assert native_ok == py_ok, f"drift at step {step}: native={native_ok}, py={py_ok}"
        seen_accept += int(py_ok)
        seen_reject += int(not py_ok)
    assert seen_accept > 0 and seen_reject > 0
