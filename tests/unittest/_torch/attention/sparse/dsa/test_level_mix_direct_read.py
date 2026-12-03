# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix direct read of DSA (GLM-5.2), on the two-level manager of test_level_mix_read.py.

Direct read: attention gets, for every selected token, a row index counted from one base pointer. A token whose
block is in level 0 names its FP8 row in the level-0 pool (read in place, nothing copied); a token whose block is
in the read-in-place level names a scratch row its record was dequantized into. The indexer reads the keys of both
levels in one pass, through one strided view and one page table. Every result is compared with what was written
(level 0), with a numpy dequantization of the record bytes (read-in-place level) and with the convert read.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer, IndexerParams
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read as lm_read
from tensorrt_llm._utils import get_sm_version

from . import test_level_mix_read as base
from .test_level_mix_read import (  # noqa: F401  (two_levels is the module-scoped manager fixture)
    INDEX_BYTES,
    INDEX_LAYERS,
    LATENT,
    TOKENS,
    TOPK,
    two_levels,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _metadata(state, request_ids, num_contexts, rows, monkeypatch, mode=lm_read.READ_DIRECT, check=True):
    # base._metadata lets the module's reader decide again from the environment (the connection, the check).
    monkeypatch.setenv(lm_read.LEVEL_MIX_READ_ENV, mode)
    metadata = base._metadata(state, request_ids, num_contexts, rows, monkeypatch, check=check)
    assert metadata.level_mix.mode == mode == state.reader.read_mode
    return metadata


def _needs_one_lattice(unified):
    """The one-pass tests need the two key pools on one page lattice with an int32 page index. The pools of a
    manager built late in a long test process can lie too far apart (the driver hands out address ranges
    further and further up); the readers then keep one pass per level, which test_level_mix_read.py checks."""
    if unified is None:
        pytest.skip(
            "the level-0 and the read-in-place key pools of this process are too far apart for one page "
            "lattice (the readers fall back to one pass per level); run this file alone"
        )


def _rows_at(base_pointer, indices):
    """The 576 bytes of every row ``indices`` names from ``base_pointer`` (only those rows are touched)."""
    indices = torch.as_tensor(indices, dtype=torch.int64, device="cuda").reshape(-1)
    span = lm_read.span_view(base_pointer, (int(indices.max()) + 1) * LATENT).view(-1, LATENT)
    return span[indices].cpu().numpy()


def _pool_range(metadata):
    metadata._ensure_pool_view_cached()
    pool = metadata._cached_pool_view
    return pool.data_ptr(), pool.shape[0]


# ---- the addressing helpers -------------------------------------------------------------------------------------


def test_lattice_and_scratch_placement():
    assert lm_read.common_lattice([(4096, 512), (1024, 2048)], 512) == lm_read.AddressLattice(
        base=1024, stride=512, offsets=(6, 0), units=7
    )
    assert lm_read.common_lattice([(4096, 512), (1000, 2048)], 512) is None  # off the lattice
    assert lm_read.common_lattice([(0, 512), (512 * 10, 512)], 512, max_units=10) is None  # too far apart
    with pytest.raises(ValueError, match="TRTLLM_KV_LEVEL_MIX_READ"):
        import os

        os.environ[lm_read.LEVEL_MIX_READ_ENV] = "fast"
        try:
            lm_read.level_mix_read_mode()
        finally:
            del os.environ[lm_read.LEVEL_MIX_READ_ENV]

    # A scratch above and one below the pool: both are reached from one base with non-negative row indices.
    buffer = torch.zeros(64 * LATENT + 4096, dtype=torch.uint8, device="cuda")
    low, high = buffer[: 20 * LATENT + 7], buffer[40 * LATENT + 13 :]
    pool_base, pool_rows = buffer.data_ptr() + 22 * LATENT + 5, 10
    for raw in (low, high):
        scratch, start, pool_bias, scratch_bias, rows = lm_dsa.place_scratch(pool_base, pool_rows, raw, LATENT)
        assert start == min(pool_base, scratch.data_ptr()) and min(pool_bias, scratch_bias) == 0
        assert start + pool_bias * LATENT == pool_base
        assert start + scratch_bias * LATENT == scratch.data_ptr()
        assert 0 <= scratch.data_ptr() - raw.data_ptr() < LATENT
        assert rows == scratch.numel() // LATENT and rows >= raw.numel() // LATENT - 1
    assert lm_dsa.place_scratch(pool_base, 2**31, low, LATENT) is None


def test_near_scratch_is_mapped_next_to_the_pool(monkeypatch):
    """Device memory mapped at a chosen address (CUDA VMM), in reach of a pool reserved after the early range."""
    torch.zeros(1, device="cuda")
    device = torch.cuda.current_device()
    early = lm_read.reserve_scratch_range()
    assert early is not None and lm_read.reserve_scratch_range() == early
    # A manager built now reserves its pools above the early range (the driver gives the lowest free range).
    state = base._TwoLevels()
    try:
        metadata = _metadata(state, [7], 0, 1, monkeypatch)
        pool_base, pool_rows = _pool_range(metadata)
        reach = lm_read.MAX_INDEX // 2 * LATENT  # what an int32 row index of 576-byte rows can span
        mapping = lm_read.NearScratch.near(pool_base, 3 * LATENT + 5, reach, device)
        assert mapping is not None, (hex(pool_base), hex(early), lm_read.NearScratch.last_failure)
        try:
            assert mapping.nbytes >= 3 * LATENT + 5
            assert abs(mapping.address - pool_base) < reach
            mapping.tensor.zero_()
            mapping.tensor[:1000].copy_(torch.arange(1000, device="cuda").to(torch.uint8))
            assert mapping.tensor[:1000].cpu().tolist() == [value % 256 for value in range(1000)]
            assert int(mapping.tensor.sum()) == sum(value % 256 for value in range(1000))
        finally:
            mapping.close()
        # The reader's scratch: one per pool and size, on the pool's row lattice, shared by every metadata.
        placed = state.reader.near_scratch(pool_base, pool_rows, LATENT, 4096, torch.device("cuda", device))
        assert placed is not None, lm_read.NearScratch.last_failure
        scratch, pointer, pool_bias, scratch_bias, rows = placed
        assert rows >= 4096 and (scratch.data_ptr() - pool_base) % LATENT == 0
        assert pointer + pool_bias * LATENT == pool_base and pointer + scratch_bias * LATENT == scratch.data_ptr()
        assert state.reader.near_scratch(pool_base, pool_rows, LATENT, 4096, torch.device("cuda", device)) is placed
        # The metadata's read state took its scratch from the reader, not from torch's allocator.
        assert metadata.level_mix._direct_raw is None
        print(
            f"near scratch: early range at {early:#x}, pool at {pool_base:#x}, scratch at "
            f"{scratch.data_ptr():#x} ({abs(scratch.data_ptr() - pool_base) >> 20} MiB away), "
            f"row of the pool from the base pointer {pool_bias}"
        )
    finally:
        state.close()


def test_real_manager_gets_a_scratch_next_to_its_level0_pool(monkeypatch):
    """A real ``DSACacheManagerV2`` built with the switch on: its constructor holds the early address range, and
    the reader maps the scratch of the read-in-place rows within an int32 row index of the level-0 pool."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX", "first_last_n:64:64")
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_LOW_FRACTION", "0.5")
    monkeypatch.setenv(lm_read.LEVEL_MIX_READ_ENV, lm_read.READ_DIRECT)
    manager = DSACacheManagerV2(
        kv_cache_config=KvCacheConfig(max_tokens=131072, enable_block_reuse=True, host_cache_size=0),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=2,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=32,
        max_seq_len=2048,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.FP8,
        enable_stats=True,
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
        pretrained_config=SimpleNamespace(num_hidden_layers=2),
        cold_page_codec_provider=base.codec.LevelMixRecordCodecProvider(),
    )
    try:
        device = torch.cuda.current_device()
        assert device in lm_read._early_ranges, "DSACacheManagerV2.__init__ holds the early address range"
        reader = manager.level_mix_reader
        pool = manager.get_unique_primary_pool().squeeze(2).view(-1, 1, LATENT)
        placed = reader.near_scratch(pool.data_ptr(), pool.shape[0], LATENT, 2 * 256 + 128, pool.device)
        print(
            f"real manager: level-0 pool at {pool.data_ptr():#x}, {pool.shape[0]} rows ({manager.num_blocks} "
            f"slots); early range {[hex(v) for v in lm_read._early_ranges[device]]}; "
            f"near scratch: {'none: ' + reader.near_scratch_failure if placed is None else hex(placed[0].data_ptr())}"
        )
        assert placed is not None, reader.near_scratch_failure
        scratch, pointer, pool_bias, scratch_bias, rows = placed
        assert rows >= 2 * 256 + 128 and max(pool_bias + pool.shape[0], scratch_bias + rows) <= lm_read.MAX_INDEX
        # Scratch slots of the level-0 pool itself: at most 1/128 of the pool, grown in place, given back.
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        def available():
            group = manager.impl.get_life_cycle_pool_group_indices(CacheLevel(0))[reader.layout.layer_group_id]
            stats = manager.impl.get_storage_statistics(CacheLevel(0))[group]
            return int(stats.available), int(stats.total)

        free_before, total = available()
        slot_rows = manager.get_primary_pool_page_index_params(0)[0] * manager.tokens_per_block
        limit = max(1, total // 128)
        assert reader.pool_scratch(slot_rows, 10**9, slot_rows * limit + 1, pool.device) is None  # too small a pool
        reader._scratch_refused = False
        first = reader.pool_scratch(slot_rows, slot_rows, 1, pool.device)
        assert first is not None and first.numel() == 1 and available()[0] == free_before - 1
        grown = reader.pool_scratch(slot_rows, 10**9, 1, pool.device)
        assert grown.numel() == limit and int(grown[0]) == int(first[0])
        assert len(set(grown.tolist())) == limit and all(0 <= slot < total for slot in grown.tolist())
        assert available()[0] == free_before - limit
        print(f"real manager: {limit} of {total} level-0 slots as scratch ({limit * slot_rows} rows): {grown.tolist()}")
        reader.release()
        assert available()[0] == free_before
    finally:
        manager.shutdown()


def test_unified_view_names_the_pages_of_both_levels(two_levels):
    state = two_levels
    for layer in INDEX_LAYERS:
        level0 = state.manager.get_indexer_k_cache_buffers(layer)
        level1 = state.reader.buffer_view(layer, "index_key", INDEX_BYTES)
        unified = state.reader.unified_view(layer, "index_key", INDEX_BYTES, level0)
        _needs_one_lattice(unified)
        view = unified.view
        assert view.shape[1:] == level0.shape[1:] and view.stride()[1:] == level0.stride()[1:]
        assert view.stride(0) % 16 == 0 and view.shape[0] <= lm_read.MAX_INDEX
        for page in (0, 1, level0.shape[0] - 1):
            address = view.data_ptr() + (page * unified.scale0 + unified.offset0) * view.stride(0)
            assert address == level0.data_ptr() + page * level0.stride(0)
        for slot in (0, 1, level1.shape[0] - 1):
            address = view.data_ptr() + (slot * unified.scale1 + unified.offset1) * view.stride(0)
            assert address == level1.data_ptr() + slot * level1.stride(0)
    print(
        f"unified key view: stride {view.stride(0)} bytes, {view.shape[0]} lattice pages, level 0 x"
        f"{unified.scale0}+{unified.offset0}, read-in-place x{unified.scale1}+{unified.offset1}"
    )


# ---- attention rows ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer", [0, 3])
@pytest.mark.parametrize("query_rows_per_request", [1, 3])
def test_generation_rows_are_read_where_they_lie(two_levels, monkeypatch, layer, query_rows_per_request):
    state = two_levels
    request_ids = [9, 7, 8]
    metadata = _metadata(state, request_ids, 0, query_rows_per_request, monkeypatch)
    batch = metadata.level_mix
    rng = np.random.default_rng(layer * 10 + query_rows_per_request)
    topk = np.stack(
        [
            base._selection(rng, state.kv_lens[request], count=TOPK - 9 * row)
            for request in request_ids
            for row in range(query_rows_per_request)
        ]
    )
    forward_args = base._forward_args()
    indices = batch.gather_rows(
        base._attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, True
    )
    torch.cuda.synchronize()
    pointer = forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr
    pool_base, pool_rows = _pool_range(metadata)
    # One base pointer: the lower of the pool and the scratch, a whole number of rows below the pool.
    assert pointer <= pool_base and (pool_base - pointer) % LATENT == 0
    pool_bias = (pool_base - pointer) // LATENT
    indices = indices.cpu().numpy()
    assert (indices[topk < 0] == -1).all() and (indices[topk >= 0] >= 0).all()
    got = _rows_at(pointer, indices[topk >= 0])
    page_scale, layer_offset = state.manager.get_primary_pool_page_index_params(layer)
    seen = {0: 0, 1: 0}
    cursor = 0
    for query in range(topk.shape[0]):
        request = request_ids[query // query_rows_per_request]
        blocks = state.level_of_block(request)
        for column in range(TOPK):
            token = int(topk[query, column])
            if token < 0:
                continue
            expected, level = state.expected_row(request, layer, token)
            index = int(indices[query, column])
            in_pool = pool_bias <= index < pool_bias + pool_rows
            if level == 0:
                # Read in place: the index is the token's own row of the level-0 pool.
                slot = blocks[token // TOKENS][1]
                row = (slot * page_scale + layer_offset) * TOKENS + token % TOKENS
                assert index == pool_bias + row, (request, token)
            else:
                assert not in_pool, (request, token)
            assert np.array_equal(got[cursor], expected), (request, token, level)
            cursor += 1
            seen[level] += 1
    assert seen[0] > 100 and seen[1] > 100, seen
    counts = batch.read_counts()
    assert (counts["generation_level0_rows"], counts["generation_level1_rows"]) == (seen[0], seen[1])

    # The convert read gives every token the same bytes (through its scratch).
    convert = _metadata(state, request_ids, 0, query_rows_per_request, monkeypatch, lm_read.READ_CONVERT)
    convert_args = base._forward_args()
    compact = convert.level_mix.gather_rows(
        base._attention(layer), convert, torch.from_numpy(topk).cuda(), convert_args, True
    )
    reference = _rows_at(
        convert_args.sparse_runtime_params.aux_kv_cache_pool_ptr, compact.cpu().numpy()[topk >= 0]
    )
    assert np.array_equal(got, reference)
    print(
        f"generation layer {layer}: {seen[0]} rows read in place in level 0 (index = pool row), {seen[1]} "
        f"dequantized from records; equal to the convert read; base {pointer:#x}, pool at row {pool_bias}"
    )


@pytest.mark.parametrize("layer", [1, 2])
@pytest.mark.parametrize("rows_per_request", [5, 1])
def test_context_rows_are_read_where_they_lie(two_levels, monkeypatch, layer, rows_per_request):
    """5 query rows per request: one scratch row per KV token (shared); 1 row: one per (query row, entry)."""
    state = two_levels
    request_ids = [7, 8, 9]
    width = TOPK if rows_per_request == 5 else 64
    metadata = _metadata(state, request_ids, 2, rows_per_request, monkeypatch)
    batch = metadata.level_mix
    rng = np.random.default_rng(layer + 31 * rows_per_request)
    topk = np.stack(
        [
            base._selection(rng, state.kv_lens[request], count=width - 11 * row, width=width)
            for request in request_ids[:2]
            for row in range(rows_per_request)
        ]
    )
    # An entry a kernel must ignore: a position past the request's KV (it must not reach another request's row).
    past = (0, width - 1)
    topk[past] = state.kv_lens[7] + 3
    packed = metadata.num_ctx_mla_kv_tokens <= topk.size
    assert packed == (rows_per_request == 5)
    forward_args = base._forward_args()
    # (gather_rows sends a prefill over read-in-place blocks through the convert read, see there; the kernel
    # itself is checked here for both ways it numbers its scratch rows.)
    indices = batch._read_rows_direct(
        base._attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, False
    )
    torch.cuda.synchronize()
    pointer = forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr
    pool_base, pool_rows = _pool_range(metadata)
    pool_bias = (pool_base - pointer) // LATENT
    indices = indices.cpu().numpy()
    valid = topk >= 0
    valid[past] = False  # packed rows know the KV length (-1); pair rows give what main would give
    if packed:
        assert indices[past] == -1
    assert (indices[topk < 0] == -1).all() and (indices[valid] >= 0).all()
    got = _rows_at(pointer, indices[valid])
    row_of_token, seen, cursor = {}, {0: 0, 1: 0}, 0
    for query in range(topk.shape[0]):
        request = request_ids[query // rows_per_request]
        for column in range(width):
            if not valid[query, column]:
                continue
            token = int(topk[query, column])
            expected, level = state.expected_row(request, layer, token)
            index = int(indices[query, column])
            assert (pool_bias <= index < pool_bias + pool_rows) == (level == 0)
            if packed:
                # Query rows that selected the same token share its row; different tokens never do.
                assert row_of_token.setdefault((request, token), index) == index
            assert np.array_equal(got[cursor], expected), (request, token, level)
            cursor += 1
            seen[level] += 1
    assert seen[0] > 20 and seen[1] > 20, seen
    counts = batch.read_counts()
    if not packed:
        # The position past the KV lies in the request's last block (level 0): one more level-0 row, as on main.
        assert pool_bias <= indices[past] < pool_bias + pool_rows
        seen[0] += 1
    # Direct read: a context row is one (query row, entry) pair.
    assert (counts["context_level0_rows"], counts["context_level1_rows"]) == (seen[0], seen[1])
    print(
        f"context layer {layer}, {rows_per_request} query rows per request ({'one scratch row per KV token' if packed else 'one per pair'}): "
        f"{seen[0]} pairs read in place in level 0, {seen[1]} from records"
    )


def test_prefill_reads_level0_as_main_and_read_in_place_blocks_through_the_scratch(two_levels, monkeypatch):
    """What gather_rows does for a prefill: requests with every block in level 0 get the rows of the level-0
    pool (main's own read, nothing copied); a request with a read-in-place block goes through the scratch."""
    state = two_levels
    layer = 1
    rng = np.random.default_rng(5)
    # Request 9 has all its blocks in level 0.
    metadata = _metadata(state, [9], 1, 2, monkeypatch)
    assert not metadata.level_mix.ctx_has_level1
    topk = np.stack([base._selection(rng, state.kv_lens[9], TOPK - 20 * row) for row in range(2)])
    forward_args = base._forward_args()
    indices = metadata.level_mix.gather_rows(
        base._attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, False
    )
    pool_base, _ = _pool_range(metadata)
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == pool_base
    page_scale, layer_offset = state.manager.get_primary_pool_page_index_params(layer)
    blocks = state.level_of_block(9)
    indices = indices.cpu().numpy()
    got = _rows_at(pool_base, indices[topk >= 0])
    cursor = 0
    for query in range(2):
        for column in range(TOPK):
            token = int(topk[query, column])
            if token < 0:
                assert indices[query, column] == -1
                continue
            row = (blocks[token // TOKENS][1] * page_scale + layer_offset) * TOKENS + token % TOKENS
            assert indices[query, column] == row
            assert np.array_equal(got[cursor], state.latent[(9, layer)][token // TOKENS, token % TOKENS])
            cursor += 1
    counts = metadata.level_mix.read_counts()
    assert (counts["context_level0_rows"], counts["context_level1_rows"]) == (cursor, 0)
    # Request 7 has read-in-place blocks: the convert read (compact scratch rows).
    mixed = _metadata(state, [7], 1, 2, monkeypatch)
    assert mixed.level_mix.ctx_has_level1
    topk7 = np.stack([base._selection(rng, state.kv_lens[7], TOPK) for _ in range(2)])
    mixed_args = base._forward_args()
    compact = mixed.level_mix.gather_rows(
        base._attention(layer), mixed, torch.from_numpy(topk7).cuda(), mixed_args, False
    )
    scratch = mixed.nvfp4_mla_context_fp8_scratch
    assert mixed_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    rows = scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
    compact = compact.cpu().numpy()
    for query in range(2):
        for column in range(TOPK):
            expected, _ = state.expected_row(7, layer, int(topk7[query, column]))
            assert np.array_equal(rows[compact[query, column]], expected)


def test_generation_rows_with_a_scratch_made_of_pool_slots(two_levels, monkeypatch):
    """The scratch of the read-in-place rows as slots of the level-0 pool itself: the base pointer is the pool's
    (as on main), level-0 tokens keep main's row index, read-in-place tokens name rows of the scratch slots."""
    state = two_levels
    layer, request = 2, 7
    stream = torch.cuda.Stream()
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX", "first_last_n:64:64")
    state.reader.bind(state.native, stream.cuda_stream)
    try:
        # A step without a read-in-place block (request 9) takes nothing from the pool: the CUDA graph
        # warm-up finds the whole pool free. The slot table exists and is not read.
        idle = _metadata(state, [9], 0, 1, monkeypatch)
        assert idle.level_mix._slot_table is not None and not idle.level_mix._slots_ready
        assert state.reader._scratch_slots is None
        metadata = _metadata(state, [request], 0, 1, monkeypatch)
        batch = metadata.level_mix
        slots = state.reader._scratch_slots
        assert batch._slots_ready and slots is not None and slots.numel() == 1
        assert batch._slot_table.tolist() == slots.tolist()
        slot = int(slots[0])
        # The slot is a page of the level-0 pool that no request holds.
        held = {
            int(page)
            for kv_cache in state.kv_caches.values()
            for page in kv_cache.get_base_page_indices(state.layer_group)
        }
        assert slot >= 0 and slot not in held
        rng = np.random.default_rng(11)
        topk = base._selection(rng, state.kv_lens[request], TOPK)[None]
        forward_args = base._forward_args()
        indices = batch.gather_rows(
            base._attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, True
        )
        torch.cuda.synchronize()
        pool_base, pool_rows = _pool_range(metadata)
        assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == pool_base
        page_scale, layer_offset = state.manager.get_primary_pool_page_index_params(layer)
        slot_rows = page_scale * TOKENS
        indices = indices.cpu().numpy()
        got = _rows_at(pool_base, indices[0])
        blocks = state.level_of_block(request)
        seen = {0: 0, 1: 0}
        for column in range(TOPK):
            token = int(topk[0, column])
            expected, level = state.expected_row(request, layer, token)
            if level == 0:
                row = (blocks[token // TOKENS][1] * page_scale + layer_offset) * TOKENS + token % TOKENS
                assert indices[0, column] == row
            else:
                # Scratch row of pair (0, column) is row `column` of the scratch slot.
                assert indices[0, column] == slot * slot_rows + column
            assert np.array_equal(got[column], expected), (token, level)
            seen[level] += 1
        assert seen[0] > 10 and seen[1] > 10
        # A step that needs more rows than the slots hold uses another scratch (or converts).
        wide = _metadata(state, [9, 7, 8], 0, 1, monkeypatch)
        more = np.stack([base._selection(rng, state.kv_lens[r], TOPK) for r in (9, 7, 8)])
        wide_args = base._forward_args()
        wide_indices = wide.level_mix.gather_rows(
            base._attention(layer), wide, torch.from_numpy(more).cuda(), wide_args, True
        )
        pointer = wide_args.sparse_runtime_params.aux_kv_cache_pool_ptr
        rows = _rows_at(pointer, wide_indices.cpu().numpy().reshape(-1))
        for query, wide_request in enumerate((9, 7, 8)):
            for column in range(TOPK):
                expected, _ = state.expected_row(wide_request, layer, int(more[query, column]))
                assert np.array_equal(rows[query * TOPK + column], expected)
        print(
            f"pool-slot scratch: slot {slot} of the level-0 pool, {seen[0]} rows read in place, {seen[1]} "
            f"dequantized into the slot; base pointer = the pool base {pool_base:#x}"
        )
    finally:
        if state.reader._scratch_cache is not None:
            state.reader._scratch_cache.close()
        state.reader._scratch_cache = state.reader._scratch_slots = state.reader._native = None


def test_a_token_in_neither_level_fails_loudly(two_levels, monkeypatch):
    state = two_levels
    metadata = _metadata(state, [7], 0, 1, monkeypatch)
    metadata.level_mix.block_table[0, 2] = -1  # block 2 of request 7 is in the read-in-place level
    topk = np.full((1, TOPK), -1, dtype=np.int32)
    topk[0, :3] = [5, 2 * TOKENS + 9, 400]
    with pytest.raises(RuntimeError, match=r"KV position 137 .*block 2.*no page in level 0"):
        metadata.level_mix.gather_rows(
            base._attention(0), metadata, torch.from_numpy(topk).cuda(), base._forward_args(), True
        )
    # Without the device check the token gets no row (-1): it is never read from a wrong page.
    metadata = _metadata(state, [7], 0, 1, monkeypatch, check=False)
    metadata.level_mix.block_table[0, 2] = -1
    indices = metadata.level_mix.gather_rows(
        base._attention(0), metadata, torch.from_numpy(topk).cuda(), base._forward_args(), True
    )
    assert indices[0, :3].tolist()[1] == -1 and indices[0, 0] >= 0 and indices[0, 2] >= 0


def test_scratch_too_far_from_the_pool_falls_back_to_convert(two_levels, monkeypatch):
    """When a row index could not reach both the pool and the scratch, every row goes through the scratch."""
    state = two_levels
    monkeypatch.setattr(state.reader, "near_scratch", lambda *args: None)
    monkeypatch.setattr(lm_dsa, "place_scratch", lambda *args: None)
    metadata = _metadata(state, [7], 0, 1, monkeypatch)
    topk = torch.from_numpy(base._selection(np.random.default_rng(3), state.kv_lens[7], TOPK)[None]).cuda()
    forward_args = base._forward_args()
    compact = metadata.level_mix.gather_rows(base._attention(0), metadata, topk, forward_args, True)
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == metadata.nvfp4_mla_fp8_scratch.data_ptr()
    assert compact[0].tolist() == list(range(TOPK))


# ---- indexer keys -----------------------------------------------------------------------------------------------


def _key_tables(state, metadata, request_ids):
    """The unified page table the batch must hold for the requests: per block, the page of its own level."""
    batch = metadata.level_mix
    assert len(batch._key_groups) == 1
    scale0, offset0, scale1, offset1 = batch._key_groups[0]
    expected = np.zeros((len(request_ids), state.manager.max_blocks_per_seq), dtype=np.int64)
    expected[:] = offset0  # padding: page 0 of level 0, as on main
    for row, request in enumerate(request_ids):
        for block, (level, slot) in enumerate(state.level_of_block(request)):
            page = slot * state.manager.indexer_k_cache_page_scale
            expected[row, block] = page * scale0 + offset0 if level == 0 else slot * scale1 + offset1
    return expected


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="the CuTe DSL paged MQA logits kernel needs SM100/103")
@pytest.mark.parametrize("layer", INDEX_LAYERS)
@pytest.mark.parametrize("next_n", [1, 2])
def test_generation_logits_in_one_pass(two_levels, monkeypatch, layer, next_n):
    """ONE pass of the real kernel over the unified view equals one pass over a contiguous copy of the keys."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state = two_levels
    manager = state.manager
    request_ids = [8, 9, 7]
    metadata = _metadata(state, request_ids, 0, next_n, monkeypatch)
    batch = metadata.level_mix
    indexer = SimpleNamespace(layer_idx=layer, use_cute_dsl_paged_mqa_logits=True)
    _needs_one_lattice(batch.key_views.get(layer))
    assert batch.reads_keys_in_one_pass(indexer, metadata)
    assert not batch.reads_keys_in_one_pass(SimpleNamespace(layer_idx=layer), metadata)  # DeepGEMM kernel
    assert np.array_equal(
        batch.key_tables[0, : len(request_ids)].cpu().numpy(), _key_tables(state, metadata, request_ids)
    )
    num_requests, num_heads, max_len = len(request_ids), 64, manager.max_seq_len
    torch.manual_seed(layer * 7 + next_n)
    q = torch.randn(num_requests, next_n, num_heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(num_requests * next_n, num_heads, device="cuda", dtype=torch.float32)
    context_lens = torch.tensor([state.kv_lens[r] for r in request_ids], dtype=torch.int32, device="cuda")
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)
    calls = []

    def run_logits(key_view, page_table):
        calls.append((key_view.data_ptr(), tuple(key_view.shape), key_view.stride(0)))
        return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
            q, key_view, weights, context_lens, page_table, schedule, max_len
        )

    # Reference: every block's key page as it was written, contiguous, one pass.
    pages, table = [], torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request in enumerate(request_ids):
        for block in range(state.REQUESTS[request][0] + 1):
            table[row, block] = len(pages)
            pages.append(state.index[(request, layer)][block])
    reference_keys = torch.from_numpy(np.stack(pages)).cuda().view(len(pages), TOKENS, 1, INDEX_BYTES)
    reference = run_logits(reference_keys, table.cuda()).clone()
    calls.clear()

    level0_table = torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32, device="cuda")
    logits = batch.decode_logits(
        indexer, metadata, run_logits, manager.get_indexer_k_cache_buffers(layer), level0_table
    )
    torch.cuda.synchronize()
    assert len(calls) == 1, "the logits kernel must run once"
    unified = batch.key_views[layer].view
    assert calls[0] == (unified.data_ptr(), tuple(unified.shape), unified.stride(0))
    compared = 0
    for row in range(num_requests):
        for n in range(next_n):
            length = int(context_lens[row])
            assert torch.equal(logits[row * next_n + n, :length], reference[row * next_n + n, :length])
            compared += length
    print(
        f"indexer layer {layer}, next_n {next_n}: one pass over the unified view ({unified.shape[0]} lattice "
        f"pages, stride {unified.stride(0)} B) bit-equal to the contiguous reference on {compared} logits"
    )


@pytest.mark.parametrize("layer", INDEX_LAYERS)
def test_prefill_key_gather_in_one_pass(two_levels, monkeypatch, layer):
    """The chunk gather of the prefill indexer: one gather through the unified view returns every key written."""
    state = two_levels
    request_ids = [7, 8, 9]
    metadata = _metadata(state, request_ids, 3, 1, monkeypatch)
    batch = metadata.level_mix
    kv_lens = [state.kv_lens[request] for request in request_ids]
    req_indices = torch.repeat_interleave(torch.arange(3), torch.tensor(kv_lens))
    kv_positions = torch.cat([torch.arange(length) for length in kv_lens])
    metadata.enable_context_mla_with_cached_kv = True
    metadata.skip_indexer_for_ctx_reqs = False
    metadata.slot_mapping_fp8 = metadata.slot_mapping_scale = None
    cached = [state.REQUESTS[request][0] * TOKENS for request in request_ids]
    Indexer.recompute_context_kv_gather_mappings(
        metadata,
        IndexerParams(
            num_contexts=3,
            num_generations=0,
            num_ctx_tokens=sum(kv_lens) - sum(cached),
            head_dim=128,
            quant_block_size=128,
            tokens_per_block=TOKENS,
            compress_ratio=1,
            request_ids=request_ids,
            num_past_tokens=cached,
            seq_lens=torch.tensor([length - past for length, past in zip(kv_lens, cached)], dtype=torch.int32),
        ),
    )
    _needs_one_lattice(batch.key_views.get(layer))
    assert batch.ctx_unified_mapping is not None and batch.ctx_keys_in_level1 is None
    indexer = SimpleNamespace(layer_idx=layer)
    total = len(kv_positions)
    gathered_keys, gathered_scales = [], []
    for start, count in ((0, 300), (300, total - 300)):
        k_fp8, k_scale = batch.gather_context_keys(indexer, metadata, start, count, 128)
        assert k_fp8.dtype == torch.float8_e4m3fn and k_scale.dtype == torch.float32
        gathered_keys.append(k_fp8.view(torch.uint8).cpu().numpy())
        gathered_scales.append(k_scale.cpu().numpy())
    keys, scales = np.concatenate(gathered_keys), np.concatenate(gathered_scales)
    in_level1 = 0
    for index, (row, position) in enumerate(zip(req_indices.tolist(), kv_positions.tolist())):
        page = state.index[(request_ids[row], layer)][position // TOKENS]
        offset = position % TOKENS
        assert np.array_equal(keys[index], page[offset * 128 : (offset + 1) * 128])
        expected_scale = page[TOKENS * 128 + 4 * offset : TOKENS * 128 + 4 * offset + 4].view(np.float32)
        assert scales[index, 0] == expected_scale[0]
        in_level1 += state.level_of_block(request_ids[row])[position // TOKENS][0] == 1
    # A later step without cached KV must not reuse this step's mapping.
    again = _metadata(state, request_ids, 3, 1, monkeypatch)
    assert again.level_mix.ctx_unified_mapping is None
    assert again.level_mix.gather_context_keys(indexer, again, 0, 10, 128) is None
    print(f"prefill indexer layer {layer}: {total} keys in one gather, {in_level1} of them read in place")
