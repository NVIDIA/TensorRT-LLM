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

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import (
    HostHistoryReservations,
    LifeCyclePage,
    SparseArenaShape,
    SparseBatchShape,
    life_cycle_pages,
    plan_host_history_bytes,
    request_page_bytes,
    solve_sparse_offload_capacity,
    sparse_arena_bytes,
    sparse_arena_shapes,
    sparse_batch_shape,
    sparse_cache_cells,
    sparse_cache_config,
    sparse_history_bytes_per_block,
    sparse_history_floor_bytes,
    sparse_units_per_page,
    validate_sparse_max_seq_len,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    AttnLifeCycle,
    Batch,
    BatchDesc,
    BufferConfig,
    BufferId,
    CacheTier,
    CudaStream,
    DataRole,
    GpuCacheTierConfig,
    KVCacheDesc,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerId,
    SparseCacheConfig,
    SsmLayerConfig,
    _introspection,
    sparse_resolve_shared_bytes,
)

TOKENS_PER_BLOCK = 128
# A V4-Flash NVFP4 compressed row covers four tokens: 288 data bytes and 36 scale bytes.
V4_FLASH_HOST_BYTES_PER_BLOCK = 21 * 32 * (288 + 36)
V4_FLASH_ARENA = SparseArenaShape(
    num_layers=21,
    num_selections=21,
    cells_per_buffer=33,
    units_per_cell=32,
    cell_bytes=(32 * 288, 32 * 36) * 21,
)
# 256 rows of up to 1M tokens: a table of 8,196 pages for each of three life
# cycles, a converted index table for each of the history's two sparse buffers,
# and one fetch of 512 rows.
V4_FLASH_BATCH = SparseBatchShape(
    num_life_cycles=3,
    max_batch_size=256,
    max_blocks_per_seq=8196,
    selection_widths=(512,),
    layer_counts=(2,),
    flush_capacities=(256,),
    index_table_entries=2,
    in_flight_units=(1,),
    copy_descriptors=4,
    index_table_count=2,
)
# The Batch and DeepSeek-V4's attention metadata offload state, of which the eager
# and the CUDA graph metadata each hold one: 64 MiB of dequantized NVFP4 rows and
# 1.5 MiB of indices.
V4_FLASH_BATCH_BUFFER_BYTES = V4_FLASH_BATCH.device_bytes + 2 * 68_685_828


def _layer(
    layer_id: int,
    *buffers: tuple[str, int, bool],
    window: int | None = None,
    sparse_cache: SparseCacheConfig | None = None,
) -> AttentionLayerConfig:
    return AttentionLayerConfig(
        layer_id=LayerId(layer_id),
        buffers=[
            BufferConfig(role=DataRole(role), size=size, is_sparse=is_sparse)
            for role, size, is_sparse in buffers
        ],
        sliding_window_size=window,
        sparse_cache=sparse_cache,
    )


def _sparse_layer(
    layer_id: int,
    max_cached_units: int = 33 * 32,
    *,
    fetched: bool = True,
    selection_id: int | None = None,
) -> AttentionLayerConfig:
    """A V4-Flash CSA layer: offloaded NVFP4 rows beside the GPU-resident fp4 indexer.

    One compressed row covers four tokens, 32 rows to a page.
    """
    return _layer(
        layer_id,
        ("data", 32 * 288, True),
        ("scale", 32 * 36, True),
        ("indexer", 32 * 68, False),
        sparse_cache=SparseCacheConfig(
            num_selected_blocks=512,
            max_cached_units=max_cached_units,
            unit_tokens=4,
            selection_id=selection_id,
        )
        if fetched
        else None,
    )


def _config(layers, constraints) -> KVCacheManagerConfig:
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=[GpuCacheTierConfig(quota=1 << 30)],
        layers=layers,
        constraints=constraints,
    )


def _v4_flash_like_layers() -> list:
    return [
        _layer(0, ("swa", 65_536, False), window=128),
        _sparse_layer(1),
        # A ratio-128 layer keeps its one compressed row per page on the GPU.
        _layer(2, ("data", 288, False), ("scale", 36, False)),
        AttentionLayerConfig(
            layer_id=LayerId(3),
            buffers=[
                BufferConfig(role=DataRole("state"), size=16_384),
                # A page of eight-token blocks expands to 16 of them.
                BufferConfig(role=DataRole("score"), size=25, tokens_per_block_override=8),
            ],
            sliding_window_size=8,
        ),
        _sparse_layer(4),
    ]


# Native layout


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("unit_tokens", "units_per_page"), [(4, 32), (1, 128), (TOKENS_PER_BLOCK, 1), (None, 1)]
)
def test_units_per_page(unit_tokens: int | None, units_per_page: int) -> None:
    assert sparse_units_per_page(unit_tokens, TOKENS_PER_BLOCK) == units_per_page


@pytest.mark.cpu_only
@pytest.mark.parametrize("unit_tokens", [1, 4, 128])
@pytest.mark.parametrize("window", [None, 128])
def test_sparse_max_seq_len_includes_the_in_flight_ordinal(
    unit_tokens: int, window: int | None
) -> None:
    layer = _layer(
        7,
        ("data", 128 * 576, True),
        window=window,
        sparse_cache=SparseCacheConfig(
            num_selected_blocks=2, max_cached_units=128, unit_tokens=unit_tokens
        ),
    )
    assert layer.sparse_cache.max_unit_ordinal == 16_777_214
    last_supported_length = 16_777_215 * unit_tokens - 1
    # Partial units use floor division, and a window does not rebase ordinals.
    for length in (16_777_214 * unit_tokens, last_supported_length):
        validate_sparse_max_seq_len([layer], max_seq_len=length)
    for length in (last_supported_length + 1, 16_777_216 * unit_tokens):
        with pytest.raises(ValueError, match=f"layer 7 with unit_tokens={unit_tokens}") as exc:
            validate_sparse_max_seq_len([layer], max_seq_len=length)
        assert f"max_seq_len={length}" in str(exc.value)
        assert f"Set max_seq_len <= {last_supported_length}" in str(exc.value)


@pytest.mark.cpu_only
def test_sparse_max_seq_len_checks_each_layers_unit_size() -> None:
    compressed = _sparse_layer(0)
    token_sparse = _sparse_layer(1)
    token_sparse.sparse_cache = SparseCacheConfig(
        num_selected_blocks=2, max_cached_units=128, unit_tokens=1
    )

    validate_sparse_max_seq_len([compressed, token_sparse], max_seq_len=1_048_576)
    validate_sparse_max_seq_len([compressed], max_seq_len=1 << 24)
    with pytest.raises(ValueError, match="layer 1 with unit_tokens=1"):
        validate_sparse_max_seq_len([compressed, token_sparse], max_seq_len=1 << 24)


@pytest.mark.cpu_only
@pytest.mark.parametrize("max_input_tokens", [1, 10])
def test_sparse_max_seq_len_clamps_to_int32_max(max_input_tokens: int) -> None:
    # For unit_tokens >= 129, (max_unit_ordinal + 1) * unit_tokens exceeds INT32_MAX;
    # Python sizing must match native KvCacheManager::_computeSparseCacheShape clamping.
    layer = _layer(
        7,
        ("data", 129 * 576, True),
        sparse_cache=SparseCacheConfig(
            num_selected_blocks=2,
            max_cached_units=128,
            unit_tokens=129,
            max_input_tokens=max_input_tokens,
        ),
    )
    last_supported_length = ((1 << 31) - 1) - max_input_tokens
    validate_sparse_max_seq_len([layer], max_seq_len=last_supported_length)
    with pytest.raises(ValueError, match="layer 7 with unit_tokens=129") as exc:
        validate_sparse_max_seq_len([layer], max_seq_len=last_supported_length + 1)
    assert f"max_seq_len={last_supported_length + 1}" in str(exc.value)
    assert f"Set max_seq_len <= {last_supported_length}" in str(exc.value)


@pytest.mark.cpu_only
def test_sparse_max_seq_len_ignores_layers_without_a_fetch_path() -> None:
    validate_sparse_max_seq_len([], max_seq_len=1 << 30)
    validate_sparse_max_seq_len(
        [_layer(0, ("key", 4096, False)), _sparse_layer(1, fetched=False)],
        max_seq_len=1 << 30,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cells", "lease_bytes"),
    [
        # 21 layers x cells x (9216 B data + 1152 B scale), plus one int32 word and
        # one validity byte per cached entry. A lease holds the reservation and
        # nothing of the step: the work lists belong to the Batch, sized by the batch
        # rather than by whoever is seated.
        (17, 3_758_720),
        (32, 7_074_816),
        (33, 7_296_128),
    ],
)
def test_lease_matches_native_layout(cells: int, lease_bytes: int) -> None:
    shape = SparseArenaShape(
        num_layers=21,
        num_selections=21,
        cells_per_buffer=cells,
        units_per_cell=32,
        cell_bytes=(9216, 1152) * 21,
    )

    assert shape.lease_bytes == lease_bytes
    # Shared tables and region alignment are paid once, not per lease.
    assert shape.layout_bytes(513) - shape.layout_bytes(512) == pytest.approx(lease_bytes, abs=512)


@pytest.mark.cpu_only
@pytest.mark.parametrize("units_per_cell", [1, 32, 64, 128, 256])
@pytest.mark.parametrize("max_leases", [0, 1, 3])
@pytest.mark.parametrize("row_bytes", [(576, 36), (3, 1)])
def test_arena_reserves_one_tile_per_pool(
    units_per_cell: int, max_leases: int, row_bytes: tuple[int, int]
) -> None:
    shape = SparseArenaShape(
        num_layers=2,
        num_selections=2,
        cells_per_buffer=3,
        units_per_cell=units_per_cell,
        cell_bytes=tuple(units_per_cell * size for size in row_bytes) * 2,
    )

    def aligned(size: int) -> int:
        return (size + 255) // 256 * 256

    # Each pool holds two layers of three cells per lease, followed by 128 rows
    # total. Zero leases isolates the fixed layout overhead.
    usable_rows = max_leases * 2 * 3 * units_per_cell
    pool_bytes = sum(aligned((usable_rows + 128) * size) for size in row_bytes)
    # An int32 word and a validity byte per entry, each array aligned on its own.
    metadata_bytes = aligned(2 * 3 * units_per_cell * 4) + aligned(2 * 3 * units_per_cell)
    assert shape.layout_bytes(max_leases) == pool_bytes + 3 * 256 + max_leases * metadata_bytes
    assert shape.entries == 2 * 3 * units_per_cell
    assert shape.lease_bytes == 2 * 3 * units_per_cell * sum(row_bytes) + metadata_bytes


@pytest.mark.cpu_only
def test_arena_follows_the_batch_rows() -> None:
    layers = [_layer(0, ("key", 65_536, False), window=128)]
    layers += [_sparse_layer(i) for i in range(1, 22)]
    config = _config(
        layers,
        [
            BatchDesc([KVCacheDesc(capacity=4096, history_length=4095)] * 6),
            BatchDesc([KVCacheDesc(capacity=0, history_length=0)] * 513),
        ],
    )

    (shape,) = sparse_arena_shapes(config.layers, tokens_per_block=TOKENS_PER_BLOCK)

    assert shape == V4_FLASH_ARENA
    assert shape.lease_bytes == 7_296_128
    # This layout selects 4 MiB chunks; the final chunk is only partially occupied.
    assert shape.layout_bytes(513) == 3_742_956_032
    assert sparse_arena_bytes(config, 513) == shape.arena_bytes(513) == 893 * (4 << 20)


@pytest.mark.cpu_only
def test_layers_of_one_arena_must_agree_on_the_cache() -> None:
    layers = [_sparse_layer(0, 17 * 32), _sparse_layer(1, 33 * 32)]

    with pytest.raises(ValueError, match="same sparse_cache"):
        sparse_arena_shapes(layers, tokens_per_block=TOKENS_PER_BLOCK)


@pytest.mark.cpu_only
def test_layers_without_a_fetch_path_join_no_arena() -> None:
    # A layer whose life cycle has an arena, but which reads nothing through it.
    layers = [_sparse_layer(0), _sparse_layer(1, 17 * 32, fetched=False)]

    (shape,) = sparse_arena_shapes(layers, tokens_per_block=TOKENS_PER_BLOCK)

    assert shape.num_layers == 1
    assert shape.cell_bytes == (32 * 288, 32 * 36)


@pytest.mark.cpu_only
def test_layers_sharing_a_selection_share_a_metadata_row() -> None:
    """The arena's metadata is sized by selections, so sharing one shrinks it."""
    apart = sparse_arena_shapes(
        [_sparse_layer(0), _sparse_layer(1)], tokens_per_block=TOKENS_PER_BLOCK
    )
    together = sparse_arena_shapes(
        [_sparse_layer(0), _sparse_layer(1, selection_id=0)], tokens_per_block=TOKENS_PER_BLOCK
    )

    (apart_shape,) = apart
    (shared_shape,) = together
    assert (apart_shape.num_layers, apart_shape.num_selections) == (2, 2)
    assert (shared_shape.num_layers, shared_shape.num_selections) == (2, 1)
    # The cells are per layer and unchanged; only the residency and recency rows merge.
    assert shared_shape.cell_bytes == apart_shape.cell_bytes
    assert shared_shape.entries == apart_shape.entries // 2
    assert shared_shape.lease_bytes < apart_shape.lease_bytes


@pytest.mark.cpu_only
def test_layers_with_different_windows_get_separate_arenas() -> None:
    windowed = _sparse_layer(1)
    windowed.sliding_window_size = 4096

    config = _config([_sparse_layer(0), windowed], [])
    shapes = sparse_arena_shapes(config.layers, tokens_per_block=TOKENS_PER_BLOCK)

    assert [shape.num_layers for shape in shapes] == [1, 1]
    # The two layouts together fit one chunk, but each arena needs its own mapping.
    assert sum(shape.layout_bytes(1) for shape in shapes) < 2 << 20
    assert sparse_arena_bytes(config, 1) == 2 * (2 << 20)


@pytest.mark.cpu_only
def test_no_arena_without_a_fetch_path_or_leases() -> None:
    lease_constraint = [BatchDesc([KVCacheDesc(capacity=0, history_length=0)] * 4)]

    assert (
        sparse_arena_bytes(_config([_layer(0, ("key", 65_536, False))], lease_constraint), 4) == 0
    )
    # A sparse buffer without a fetch path has no cache to lease.
    unfetched = _sparse_layer(0, fetched=False)
    assert sparse_arena_bytes(_config([unfetched], lease_constraint), 4) == 0
    # A zero-size sparse buffer is not fetched and needs no arena or block size.
    zero_sized = _layer(
        0,
        ("data", 0, True),
        ("indexer", 4096, False),
        sparse_cache=SparseCacheConfig(num_selected_blocks=2, max_cached_units=32, unit_tokens=4),
    )
    assert sparse_arena_bytes(_config([zero_sized], lease_constraint), 4) == 0
    # No rows to seat means no leases, whatever the layers declare.
    assert sparse_arena_bytes(_config([_sparse_layer(0)], []), 0) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("quota", "granule_bytes"),
    [
        (512 << 20, 2 << 20),
        (1 << 30, 2 << 20),
        (3 << 30, 4 << 20),
        (16 << 30, 32 << 20),
        (1 << 40, 32 << 20),
    ],
)
def test_gpu_pool_granule_follows_the_quota(quota: int, granule_bytes: int) -> None:
    assert _introspection.tier_allocation_granularity(CacheTier.GPU_MEM, quota) == granule_bytes


@pytest.mark.cpu_only
def test_host_history_holds_a_page_of_every_sparse_buffer() -> None:
    layers = [_sparse_layer(layer_id) for layer_id in range(21)]
    layers.append(_layer(21, ("key", 8704, False)))

    assert sparse_history_bytes_per_block(layers) == V4_FLASH_HOST_BYTES_PER_BLOCK
    # A sparse buffer without a fetch path still keeps its history on the host.
    assert (
        sparse_history_bytes_per_block([_layer(0, ("key", 4096, True), ("value", 4096, False))])
        == 4096
    )


@pytest.mark.cpu_only
def test_life_cycles_follow_native_numbering_and_split_bytes_by_memory() -> None:
    life_cycles = life_cycle_pages(_v4_flash_like_layers(), TOKENS_PER_BLOCK)

    assert life_cycles == [
        LifeCyclePage(
            window_size=128,
            num_sink_tokens=0,
            is_state=False,
            device_bytes=65_536,
            host_bytes=0,
            device_pool_bytes=(65_536,),
        ),
        # Both compressed layers and the ratio-128 layer share the no-window life
        # cycle, and the two indexers of one page size share a pool.
        LifeCyclePage(
            window_size=None,
            num_sink_tokens=0,
            is_state=False,
            device_bytes=2 * 2176 + 288 + 36,
            host_bytes=2 * (9216 + 1152),
            device_pool_bytes=(2 * 2176, 288, 36),
        ),
        LifeCyclePage(
            window_size=8,
            num_sink_tokens=0,
            is_state=False,
            device_bytes=16_384 + 400,
            host_bytes=0,
            device_pool_bytes=(16_384, 400),
        ),
    ]
    ssm = SsmLayerConfig(
        layer_id=LayerId(5), buffers=[BufferConfig(role=DataRole("ssm"), size=4096)]
    )
    (state,) = life_cycle_pages([ssm], TOKENS_PER_BLOCK)
    assert state.is_state and state.device_bytes == 4096
    assert state.device_pool_bytes == (4096,)


@pytest.mark.cpu_only
def test_life_cycle_with_only_sparse_buffers_is_rejected() -> None:
    with pytest.raises(ValueError, match="must also hold a dense buffer"):
        life_cycle_pages([_layer(0, ("history", 4096, True))], TOKENS_PER_BLOCK)


@pytest.mark.cpu_only
def test_batch_matches_native_layout() -> None:
    # The step clock occupies one aligned array between the two watermarks and leases.
    assert V4_FLASH_BATCH.block_bytes == 4 * 256 * (3 * 8196 + 3) + 16
    assert V4_FLASH_BATCH.mirror_bytes == 3 * 256 * 4 + 16
    assert V4_FLASH_BATCH.staging_bytes == 25_182_208
    # Slot arrays, fetch/flush lists, both banks of counters, flush counts and ranges.
    work = 256 * (512 + 2) + 4 * 256 * (512 + 2) + 2 * 2 + 256 * 2 + 4 * 256 * 3
    # One hit/miss counter, four copy descriptors and two tables with one offset each.
    assert V4_FLASH_BATCH.fetch_scratch_bytes == 4 * work + 24 + 4 * 64 + 2 * (64 + 4)
    assert V4_FLASH_BATCH.index_table_bytes == 4 * 2 * 256 * 8196 == 16_785_408
    assert V4_FLASH_BATCH.device_bytes == 25_181_200 + 3_088 + 16_785_408 + 2_646_448


@pytest.mark.cpu_only
def test_verify_workspace_and_overlap_capacity() -> None:
    cache = sparse_cache_config(
        num_selected_units=8192,
        unit_tokens=1,
        tokens_per_block=32,
        gpu_cache_factor=1.5,
        selection_id=-69,
        max_input_tokens=10,
    )
    assert cache.max_input_tokens == 10
    assert cache.max_cached_units == 385 * 32
    layers = [
        _layer(i, ("key", 32 * 656, True), ("index", 4096, False), sparse_cache=cache)
        for i in range(68, 71)
    ]
    for max_seq_len in (1 << 20, 1_048_581, 1_048_584):
        validate_sparse_max_seq_len(layers, max_seq_len=max_seq_len)
    with pytest.raises(ValueError, match="ordinal"):
        validate_sparse_max_seq_len(layers, max_seq_len=(1 << 24) - 10)
    (arena,) = sparse_arena_shapes(layers, tokens_per_block=32)
    assert arena.num_selections == 1 and arena.num_layers == 3
    assert arena.layout_bytes(0) == 128 * 656 + 3 * 256

    # 16,384 split probe buckets, entries and flags, aligned misses, age histogram.
    needed = 16_384 * 6 + 12_320 * 5 + 32_816 + 16_416 + 256 * 4
    assert sparse_resolve_shared_bytes(12_320, 8192, 10, False) == needed == 210_160
    assert sparse_resolve_shared_bytes(12_320, 8192, 10, True) == 288_128

    def batch(limit: int, budget: int | None = None) -> SparseBatchShape:
        return sparse_batch_shape(
            layers,
            tokens_per_block=32,
            max_batch_size=3,
            max_blocks_per_seq=32_772,
            max_total_input_tokens=budget,
            resolve_shared_limit_bytes=limit,
        )

    shared, fallback = batch(needed), batch(needed - 1)
    assert shared.selection_widths == (8192,) and shared.in_flight_units == (10,)
    assert shared.flush_capacities == (30,)
    assert batch(needed, 30).flush_capacities == (33,)
    p_cfg = SparseCacheConfig(2, 16, 128, 0, True, 4)
    p = _layer(0, ("key", 8192, True), ("index", 1024, False), sparse_cache=p_cfg)
    assert sparse_batch_shape(
        [p],
        tokens_per_block=128,
        max_batch_size=4,
        max_blocks_per_seq=64,
        max_total_input_tokens=128,
        resolve_shared_limit_bytes=needed,
    ).flush_capacities == (9,)
    with pytest.raises(ValueError, match="int32 limit"):
        batch(needed, 1 << 31)
    assert shared.index_table_entries == shared.index_table_count == 1
    assert shared.block_bytes == 3 * 32_772 * 4 + 64
    assert shared.mirror_bytes == 60
    assert shared.resolve_workspace_bytes == 0
    assert fallback.resolve_workspace_bytes == 3 * needed + 12
    assert fallback.device_bytes - shared.device_bytes == 3 * needed + 12
    assert fallback.staging_bytes == shared.staging_bytes
    layers[1].sparse_cache = SparseCacheConfig(8192, 12_320, 1, -69, False, 6)
    with pytest.raises(ValueError, match="same sparse_cache"):
        batch(needed)


@pytest.mark.cpu_only
def test_sparse_batch_shape_requires_uniform_unit_chunks() -> None:
    cache = sparse_cache_config(
        num_selected_units=8192,
        unit_tokens=1,
        tokens_per_block=32,
        gpu_cache_factor=1.5,
        selection_id=-69,
        max_input_tokens=10,
    )

    def make_layer(layer_id: int, *chunks: int) -> AttentionLayerConfig:
        buffers = [
            BufferConfig(
                role=DataRole(f"key_{idx}"), size=32 * 656, is_sparse=True, sparse_unit_chunks=c
            )
            for idx, c in enumerate(chunks)
        ]
        buffers.append(BufferConfig(role=DataRole("index"), size=4096, is_sparse=False))
        return AttentionLayerConfig(layer_id=LayerId(layer_id), buffers=buffers, sparse_cache=cache)

    multi_chunk_needed = sparse_resolve_shared_bytes(12_320, 8192, 10, True)
    uniform_layers = [make_layer(68, 2, 2), make_layer(69, 2)]
    shared = sparse_batch_shape(
        uniform_layers,
        tokens_per_block=32,
        max_batch_size=3,
        max_blocks_per_seq=32_772,
        resolve_shared_limit_bytes=multi_chunk_needed,
    )
    fallback = sparse_batch_shape(
        uniform_layers,
        tokens_per_block=32,
        max_batch_size=3,
        max_blocks_per_seq=32_772,
        resolve_shared_limit_bytes=multi_chunk_needed - 1,
    )
    assert shared.resolve_workspace_bytes == 0
    assert fallback.resolve_workspace_bytes == 3 * multi_chunk_needed + 12

    # Mismatched chunks across buffers of one layer or across layers of one life cycle.
    for mismatched in ([make_layer(68, 1, 2)], [make_layer(68, 1), make_layer(69, 2)]):
        with pytest.raises(ValueError, match="chunk count per unit"):
            sparse_batch_shape(
                mismatched,
                tokens_per_block=32,
                max_batch_size=3,
                max_blocks_per_seq=32_772,
                resolve_shared_limit_bytes=multi_chunk_needed,
            )


@pytest.mark.parametrize("entries", [12_320, 32_768])
def test_native_verify_slots_and_long_history(entries: int) -> None:
    """Check shared and oversized layouts against the expected absolute ordinals."""
    import torch

    stream = torch.cuda.current_stream()
    handle = CudaStream(stream.cuda_stream)
    # Reach the expanded overlap watermark on one layout and cross a page on the other.
    history = 1_048_584 if entries == 12_320 else (1 << 20) - 35
    capacity = history + 10
    layer = _layer(
        0,
        ("key", 512, True),
        ("index", 512, False),
        sparse_cache=SparseCacheConfig(8192, entries, 1, max_input_tokens=10),
    )
    manager = KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(64 << 20)],
            layers=[layer],
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity, history)])],
        )
    )
    cache = manager.create_kv_cache()
    try:
        assert cache.max_input_length == 10
        assert cache.resume(handle)
        assert cache.resize(history + 4, history)
        batch = Batch(
            manager,
            handle,
            max_batch_size=2,
            max_blocks_per_seq=32_772,
            index_tables=manager.sparse_index_table_specs(),
        )
        batch.add_kv_cache(cache)
        batch.publish()
        buffers = [BufferId(LayerId(0), DataRole("key"))]
        out = torch.empty((2, 1, 10), dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match="10 write positions"):
            batch.prepare_sparse_write_indices(buffers, out.flatten()[:2].view(2, 1), handle)
        batch.prepare_sparse_write_indices(buffers, out, handle)
        first = out.clone()
        batch.wait_published()
        assert cache.resize(capacity, history)
        batch.publish()
        batch.prepare_sparse_write_indices(buffers, out, handle)
        before = out.clone()
        selected = torch.full((2, 8192), -1, dtype=torch.int32, device="cuda")
        # The first four collide in the probe and have identical low 18 bits.
        wanted = [0, 1 << 18, 2 << 18, 3 << 18, history - 1]
        selected[0, : len(wanted)] = torch.tensor(wanted, dtype=torch.int32, device="cuda")
        fetched = torch.empty((2, 1, 8192), dtype=torch.int32, device="cuda")
        batch.fetch_sparse_pages(buffers, selected, fetched, handle)
        batch.prepare_sparse_write_indices(buffers, out, handle)
        stream.synchronize()
        assert torch.equal(first[0, 0, :4], out[0, 0, :4])
        assert (first[0, 0, 4:] == -1).all()
        assert torch.equal(before, out)
        assert (out[1] == -1).all() and (fetched[1] == -1).all()
        assert (fetched[0, 0, len(wanted) :] == -1).all()
        slots = out[0, 0].tolist() + fetched[0, 0, : len(wanted)].tolist()
        assert len(set(slots)) == len(slots) and min(slots) >= 0 and max(slots) < entries
        group = manager.get_layer_group_id(LayerId(0))
        resident = _introspection.sparse_cache_resident_ordinals(cache, group)
        assert [resident[i] for i in slots] == list(range(history, capacity)) + wanted
        batch.wait_published()
        batch.remove_kv_cache(cache)
    finally:
        cache.close()
        manager.shutdown()


@pytest.mark.cpu_only
def test_partial_blocks_reserve_a_prefix_fetch_per_batch_row() -> None:
    def shape(partial):
        return sparse_batch_shape(
            [
                _layer(
                    0,
                    ("key", 16384, True),
                    ("value", 16384, True),
                    ("indexer", 16384, False),
                    sparse_cache=sparse_cache_config(
                        num_selected_units=32,
                        unit_tokens=128,
                        tokens_per_block=128,
                        gpu_cache_factor=1.0,
                        include_partial_units=partial,
                    ),
                )
            ],
            tokens_per_block=128,
            max_batch_size=4,
            max_blocks_per_seq=1024,
        )

    partial, complete = shape(True), shape(False)
    assert partial.partial_unit_groups == 1
    # Only the write-preparation list holds a missing partial block; the fetch copies history.
    # Four rows of a row, an ordinal, a slot and a (never read) chunk mask.
    assert partial.fetch_scratch_bytes - complete.fetch_scratch_bytes == 4 * 4 * 4
    assert partial.device_bytes - complete.device_bytes == 4 * 4 * 4
    assert partial.flush_capacities == complete.flush_capacities == (4,)


@pytest.mark.cpu_only
def test_the_token_budget_sizes_the_write_back_list() -> None:
    """A row advancing t tokens crosses at most t/unit_tokens + 1 units."""
    layers = _v4_flash_like_layers()
    shape = sparse_batch_shape(
        layers,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_batch_size=256,
        max_blocks_per_seq=8196,
        max_total_input_tokens=8192,
    )

    # Four tokens to a unit, and one partial unit per row at the start of its move.
    assert shape.flush_capacities == (8192 // 4 + 256,)
    # The bound is an aggregate: it does not multiply by rows, which is what makes it
    # affordable. Per row it would have to allow for one row taking the whole budget.
    assert shape.flush_capacities[0] * 2 < 256 * (8192 // 4 + 1)
    assert shape.fetch_scratch_bytes > V4_FLASH_BATCH.fetch_scratch_bytes

    # Left unset it assumes a decode step: one token per row, so one unit boundary.
    assert V4_FLASH_BATCH.flush_capacities == (256,)


@pytest.mark.cpu_only
def test_batch_has_a_page_table_per_life_cycle_and_a_fetch_per_sparse_one() -> None:
    layers = _v4_flash_like_layers()

    assert (
        sparse_batch_shape(
            layers, tokens_per_block=TOKENS_PER_BLOCK, max_batch_size=256, max_blocks_per_seq=8196
        )
        == V4_FLASH_BATCH
    )
    # Layers without a fetch path still get page tables, but no fetch work arrays.
    layers = [_layer(0, ("swa", 4096, False), window=128), _sparse_layer(1, fetched=False)]
    batch = sparse_batch_shape(
        layers, tokens_per_block=TOKENS_PER_BLOCK, max_batch_size=4, max_blocks_per_seq=8
    )
    assert batch.num_life_cycles == 2
    assert batch.selection_widths == ()
    assert batch.fetch_scratch_bytes == 0


# Sizing policy


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cache_factor", "num_selected_blocks", "units_per_cell", "cells"),
    [
        # The smallest cache holds 512 selected rows plus the row being written.
        (1.0, 512, 32, 17),
        # The factor scales the selection; the row being written stays one row.
        (1.5, 512, 32, 25),
        (2.0, 512, 32, 33),
        (3.0, 512, 32, 49),
        # A selection that does not fill whole cells rounds up once, at the end.
        (2.0, 500, 32, 32),
        (1.0, 512, 64, 9),
        (1.0, 1, 32, 1),
        # Float error from a computed factor does not add a unit.
        (0.1 * 3 / 0.3, 512, 32, 17),
    ],
)
def test_sparse_cache_cells_scale_the_selection(
    cache_factor: float, num_selected_blocks: int, units_per_cell: int, cells: int
) -> None:
    assert sparse_cache_cells(cache_factor, num_selected_blocks, units_per_cell) == cells


@pytest.mark.cpu_only
def test_sparse_cache_cells_reject_less_than_one_selection() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        sparse_cache_cells(0.5, 512, 32)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("unit_tokens", "num_selected_units", "units_per_page", "cells"),
    [
        # Two selections of 512 rows plus the one being written fill 33 cells of 32 rows.
        (4, 512, 32, 33),
        # Two selections of 2048 tokens plus one fill 33 cells of 128 tokens.
        (1, 2048, 128, 33),
        # Two selections of 128 pools of 16 tokens plus one fill 33 cells of 8 pools.
        (16, 128, 8, 33),
        # Two selections of 64 pages plus one, a unit given as a page or left unset.
        (TOKENS_PER_BLOCK, 64, 1, 129),
        (None, 64, 1, 129),
    ],
    ids=["compressed_row", "token", "token_pool", "page", "unset"],
)
def test_sparse_cache_config_sizes_the_cache_for_any_selection_unit(
    unit_tokens: int | None, num_selected_units: int, units_per_page: int, cells: int
) -> None:
    cache = sparse_cache_config(
        num_selected_units=num_selected_units,
        unit_tokens=unit_tokens,
        tokens_per_block=TOKENS_PER_BLOCK,
        gpu_cache_factor=2.0,
    )

    assert cache.num_selected_blocks == num_selected_units
    # The config names a definite unit size: a caller passing none means a whole page,
    # and the helper resolves that rather than storing the absence.
    assert cache.unit_tokens == (TOKENS_PER_BLOCK if unit_tokens is None else unit_tokens)
    # The default cache holds two selections plus the unit being written, in whole cells.
    assert cache.max_cached_units == cells * units_per_page
    (arena,) = sparse_arena_shapes(
        [_layer(0, ("history", 64 * units_per_page, True), ("key", 64, False), sparse_cache=cache)],
        tokens_per_block=TOKENS_PER_BLOCK,
    )
    assert arena.units_per_cell == units_per_page
    assert arena.cells_per_buffer == cells
    assert arena.cell_bytes == (64 * units_per_page,)


@pytest.mark.cpu_only
def test_sparse_cache_config_rejects_a_unit_that_does_not_divide_a_page() -> None:
    with pytest.raises(ValueError, match="must divide tokens_per_block"):
        sparse_cache_config(
            num_selected_units=8,
            unit_tokens=48,
            tokens_per_block=TOKENS_PER_BLOCK,
            gpu_cache_factor=1.0,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("host_history_size", "pinnable_host_bytes", "budget"),
    [
        # An explicit size covers the staging buffers too, whatever automatic
        # sizing may pin.
        (1 << 30, 0.0, (1 << 30) - 4096),
        # Otherwise the pools may take all that automatic sizing may pin beside the
        # staging buffers, whatever max_batch_size or the request lengths.
        (None, 1_004_096.0, 1_000_000),
    ],
)
def test_host_budget(
    host_history_size: int | None, pinnable_host_bytes: float, budget: int
) -> None:
    assert (
        plan_host_history_bytes(
            host_history_size=host_history_size,
            offloads_history=True,
            pinnable_host_bytes=pinnable_host_bytes,
            staging_bytes=4096,
        )
        == budget
    )


@pytest.mark.cpu_only
def test_automatic_host_budget_leaves_the_host_tier_its_reserve() -> None:
    # The pools take what staging and the host tier's 300,000-byte reserve leave.
    assert (
        plan_host_history_bytes(
            host_history_size=None,
            offloads_history=True,
            pinnable_host_bytes=1_004_096.0,
            staging_bytes=4096,
            floor_bytes=300_000,
            host_tier_reserve_bytes=300_000,
        )
        == 700_000
    )
    # The reserve counts against the floor: 200,000 bytes would be left for history.
    with pytest.raises(ValueError, match="automatically leaves 0.2MiB .* less than the 0.3MiB"):
        plan_host_history_bytes(
            host_history_size=None,
            offloads_history=True,
            pinnable_host_bytes=504_096.0,
            staging_bytes=4096,
            floor_bytes=300_000,
            host_tier_reserve_bytes=300_000,
        )
    # An explicit size is the user's to split; the reserve does not apply.
    assert (
        plan_host_history_bytes(
            host_history_size=1 << 30,
            offloads_history=True,
            pinnable_host_bytes=0.0,
            staging_bytes=4096,
            host_tier_reserve_bytes=300_000,
        )
        == (1 << 30) - 4096
    )


@pytest.mark.cpu_only
def test_automatic_host_budget_needs_a_bound_on_host_memory() -> None:
    with pytest.raises(ValueError, match="Set .*host_history_size"):
        plan_host_history_bytes(
            host_history_size=None,
            offloads_history=True,
            pinnable_host_bytes=float("inf"),
            staging_bytes=4096,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("host_history_size", "pinnable_host_bytes", "match"),
    [
        (200_000, float("inf"), "host_history_size .* less than the 0.3MiB"),
        (None, 200_000.0, "automatically leaves 0.2MiB .* less than the 0.3MiB"),
    ],
    ids=["explicit", "automatic"],
)
def test_host_budget_below_the_floor_is_refused(
    host_history_size: int | None, pinnable_host_bytes: float, match: str
) -> None:
    # The native manager refuses a budget below the floor at construction; refusing it
    # here says what to change.
    with pytest.raises(ValueError, match=match):
        plan_host_history_bytes(
            host_history_size=host_history_size,
            offloads_history=True,
            pinnable_host_bytes=pinnable_host_bytes,
            staging_bytes=4096,
            floor_bytes=300_000,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("host_history_size", "pinnable_host_bytes", "match"),
    [
        (4096, float("inf"), "host_history_size .* leaves no host memory for offloaded history"),
        (None, 4096.0, "automatically leaves no host memory for offloaded history"),
    ],
)
def test_host_budget_must_leave_the_pools_room(
    host_history_size: int | None, pinnable_host_bytes: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        plan_host_history_bytes(
            host_history_size=host_history_size,
            offloads_history=True,
            pinnable_host_bytes=pinnable_host_bytes,
            staging_bytes=4096,
        )


@pytest.mark.cpu_only
def test_host_floor_holds_the_largest_constraint_batch() -> None:
    layers = _v4_flash_like_layers()
    shorter = BatchDesc([KVCacheDesc(capacity=1 << 16, history_length=0)])
    # DeepSeek-V4's constraint: one max_seq_len request beside short decode requests.
    longest = BatchDesc(
        [KVCacheDesc(capacity=1 << 17, history_length=(1 << 17) - 1)]
        + [KVCacheDesc(capacity=1, history_length=0)] * 15
    )

    floor = sparse_history_floor_bytes(
        layers, [shorter, longest], tokens_per_block=TOKENS_PER_BLOCK, max_util_for_resume=0.95
    )

    # The longest request spans 1,024 pages and each short one a page: 1,039 slots, or
    # 1,094 under the 0.95 utilization the manager keeps. Each slot holds a page of both
    # sparse layers' data and scales, and each of those two pools rounds up to a 2 MiB
    # grain.
    assert sparse_history_bytes_per_block(layers) == 2 * (32 * 288 + 32 * 36)
    assert floor == 1094 * 20_736 + 2 * (2 << 20) == 26_879_488
    # A manager without constraints, or without host-backed pools, keeps no floor.
    assert (
        sparse_history_floor_bytes(
            layers, [], tokens_per_block=TOKENS_PER_BLOCK, max_util_for_resume=0.95
        )
        == 0
    )
    assert (
        sparse_history_floor_bytes(
            [_layer(0, ("key", 4096, False))],
            [longest],
            tokens_per_block=TOKENS_PER_BLOCK,
            max_util_for_resume=0.95,
        )
        == 0
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("window", [1, 8, 127, 128, 129, 300, 1 << 20])
@pytest.mark.parametrize("num_sink_tokens", [0, 129])
@pytest.mark.parametrize("headroom", [1, 3])
def test_request_pages_are_the_most_a_window_holds_at_any_decode_step(
    window: int, num_sink_tokens: int, headroom: int
) -> None:
    num_tokens = 8 * TOKENS_PER_BLOCK + 5
    layer = AttentionLayerConfig(
        layer_id=LayerId(0),
        buffers=[BufferConfig(role=DataRole("key"), size=1)],
        sliding_window_size=window,
        num_sink_tokens=num_sink_tokens,
    )
    life_cycle = AttnLifeCycle.make(window, num_sink_tokens, TOKENS_PER_BLOCK)

    def held_pages(capacity: int) -> int:
        stale = life_cycle.get_stale_range(capacity - headroom, TOKENS_PER_BLOCK)
        return -(-capacity // TOKENS_PER_BLOCK) - len(stale)

    # A page of one byte: the bytes are the pages the native life cycle keeps live at the
    # step where a request of num_tokens tokens holds the most.
    assert request_page_bytes(
        [layer],
        tokens_per_block=TOKENS_PER_BLOCK,
        num_tokens=num_tokens,
        generation_capacity_headroom=headroom,
    ) == max(held_pages(capacity) for capacity in range(headroom, num_tokens + 1))


@pytest.mark.cpu_only
def test_request_pages_keep_all_history_but_only_a_windows_live_pages() -> None:
    # At 128K tokens the history life cycle holds 1,024 pages, and each window the two
    # its live tokens can straddle. Host-backed buffers count, and expanded ones in full.
    assert request_page_bytes(
        _v4_flash_like_layers(),
        tokens_per_block=TOKENS_PER_BLOCK,
        num_tokens=1 << 17,
        generation_capacity_headroom=1,
    ) == (2 * 65_536 + 1024 * (2 * 2176 + 288 + 36 + 2 * (9216 + 1152)) + 2 * (16_384 + 400))
    # A state life cycle holds one slot whatever the length.
    ssm = SsmLayerConfig(
        layer_id=LayerId(5), buffers=[BufferConfig(role=DataRole("ssm"), size=4096)]
    )
    assert (
        request_page_bytes(
            [ssm],
            tokens_per_block=TOKENS_PER_BLOCK,
            num_tokens=1 << 17,
            generation_capacity_headroom=1,
        )
        == 4096
    )


@pytest.mark.cpu_only
def test_host_budget_is_empty_on_a_rank_without_offloaded_history() -> None:
    assert (
        plan_host_history_bytes(
            host_history_size=None,
            offloads_history=False,
            pinnable_host_bytes=0.0,
            staging_bytes=0,
        )
        == 0
    )


# Capacity report and host admission


def _v4_flash_capacity(**overrides):
    # 128K-token requests on a disaggregated decode worker with max_batch_size 256.
    kwargs = dict(
        num_tokens=1 << 17,
        max_batch_size=256,
        gpu_pool_bytes=100 << 30,
        # The host pool holds 4,096 blocks: four requests of 128K tokens.
        host_pool_bytes=4096 * V4_FLASH_HOST_BYTES_PER_BLOCK,
        host_budget_bytes=50 << 30,
        # Every window spans two pages, plus 52,176 GPU bytes per 128 tokens.
        gpu_bytes_per_request=81_657_856 + 1024 * 52_176,
        fixed_gpu_bytes_per_request=81_657_856,
        host_bytes_per_request=1024 * V4_FLASH_HOST_BYTES_PER_BLOCK,
        arenas=[V4_FLASH_ARENA],
        # One lease per Batch row.
        num_leases=256,
        batch_buffer_bytes=V4_FLASH_BATCH_BUFFER_BYTES,
    )
    kwargs.update(overrides)
    return solve_sparse_offload_capacity(**kwargs)


@pytest.mark.cpu_only
def test_capacity_names_the_binding_limit_and_the_batch_that_fits() -> None:
    capacity = _v4_flash_capacity()

    assert capacity.by_limit == {"max_batch_size": 256, "host": 4, "gpu": 794}
    assert capacity.limited_by == "host"
    assert capacity.fits == 4
    assert capacity.lease_bytes == 7_296_128
    assert capacity.arena_bytes == V4_FLASH_ARENA.arena_bytes(256)
    # The 50 GiB host budget holds 240 requests of 128K tokens; the GPU budget
    # would hold more.
    assert capacity.recommended_max_batch_size == 240
    report = capacity.describe()
    assert "4 by host" in report
    assert "limited by host" in report
    assert "256 leases" in report
    assert "offload buffers 173.6MiB for 256 rows" in report
    assert "A max_batch_size of 240 fits" in report


@pytest.mark.cpu_only
@pytest.mark.parametrize("padding_leases", [0, 1])
def test_capacity_recommendation_charges_a_batch_slot_one_lease(padding_leases: int) -> None:
    # A cache holds a lease only while it is seated in the Batch, so each slot
    # holds one, even on a disaggregated or overlap worker where the index mapper
    # admits two requests per slot.
    gpu_bytes_per_request = 81_657_856 + 1024 * 52_176
    # Leave exactly enough for ten rows including their whole arena chunks.
    budget = (
        10 * gpu_bytes_per_request
        + V4_FLASH_ARENA.arena_bytes(10 + padding_leases)
        - V4_FLASH_ARENA.arena_bytes(16 + padding_leases)
    )
    capacity = _v4_flash_capacity(
        max_batch_size=16,
        gpu_pool_bytes=budget,
        host_budget_bytes=1 << 50,
        num_leases=16 + padding_leases,
        batch_buffer_bytes=0,
    )
    assert capacity.recommended_max_batch_size == 10

    short = _v4_flash_capacity(
        max_batch_size=16,
        gpu_pool_bytes=budget - 1,
        host_budget_bytes=1 << 50,
        num_leases=16 + padding_leases,
        batch_buffer_bytes=0,
    )
    assert short.recommended_max_batch_size == 9


@pytest.mark.cpu_only
def test_capacity_recommendation_charges_every_batch_slot_its_rows_of_offload_buffers() -> None:
    gpu_bytes_per_request = 81_657_856 + 1024 * 52_176
    # 1 MiB of offload buffers per row, sized for 16 rows.
    slot_bytes = gpu_bytes_per_request + (1 << 20)
    # Ten requests, their rows of offload buffers, and their mapped arena.
    budget = 10 * slot_bytes + V4_FLASH_ARENA.arena_bytes(10)
    gpu_pool_bytes = budget - V4_FLASH_ARENA.arena_bytes(16) - (16 << 20)
    capacity = _v4_flash_capacity(
        max_batch_size=16,
        gpu_pool_bytes=gpu_pool_bytes,
        host_budget_bytes=1 << 50,
        num_leases=16,
        batch_buffer_bytes=16 << 20,
    )

    assert capacity.recommended_max_batch_size == 10


@pytest.mark.cpu_only
def test_capacity_ties_go_to_the_batch_limit_then_host() -> None:
    capacity = _v4_flash_capacity(max_batch_size=4, gpu_pool_bytes=4 * (81_657_856 + 1024 * 52_176))
    assert capacity.by_limit == {"max_batch_size": 4, "host": 4, "gpu": 4}
    assert capacity.limited_by == "max_batch_size"

    capacity = _v4_flash_capacity(gpu_pool_bytes=4 * (81_657_856 + 1024 * 52_176))
    assert capacity.limited_by == "host"


@pytest.mark.cpu_only
def test_host_reservations_replace_and_release() -> None:
    reservations = HostHistoryReservations(capacity_blocks=10)

    assert reservations.can_reserve(1, 6)
    reservations.reserve(1, 6)
    assert not reservations.can_reserve(2, 5)
    # A request's new reservation replaces the one it holds.
    assert reservations.can_reserve(1, 10)
    reservations.reserve(1, 2)
    assert reservations.can_reserve(2, 5)
    reservations.reserve(2, 5)
    assert reservations.reserved_blocks == 7

    reservations.release(1)
    reservations.release(9)
    assert reservations.reserved_blocks == 5
