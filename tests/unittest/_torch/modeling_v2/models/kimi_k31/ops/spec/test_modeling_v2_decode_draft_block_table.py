# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 decode_draft_block_table entry (integer ops: exact)."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.decode_draft_block_table import (
    alloc_decode_draft_block_extents,
    decode_draft_block_table,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
    UnifiedDraftCacheWorkerMixin,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_spec_inputs import on_sm103, seed_of  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

pytestmark = on_sm103


def _table_inputs(spec: dict, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, blocks, divisor = spec["rows"], spec["blocks"], spec["divisor"]
    block_offset = spec.get("block_offset", 0)
    used = torch.randint(0, blocks + 1, (rows,), generator=gen, device="cuda")
    encoded = (
        torch.randint(0, 1 << 20, (rows, blocks), generator=gen, device="cuda") * divisor
        + block_offset
    )
    cols = torch.arange(blocks, device="cuda")
    # Encoded offsets as the TRTLLM metadata lays them out: a [pools, rows, 2, blocks] int32 tensor,
    # read through the plane-0 slice of one pool (strided rows), -1 past each row's used blocks.
    offsets = torch.full((2, spec["table_rows"], 2, blocks), -7, dtype=torch.int32, device="cuda")
    offsets[1, :rows, 0] = torch.where(cols[None, :] < used[:, None], encoded, -1).to(torch.int32)
    src = offsets[1, :rows, 0]
    table = torch.full((spec["table_rows"], blocks), 12345, dtype=torch.int32, device="cuda")
    counts = torch.full((spec["table_rows"],), 777, dtype=torch.long, device="cuda")
    return src, table, counts


# Keep the sampled base cells plus the tiled single-row cell so both paths are certified.
_SAMPLED = list(sample_cells(decode_draft_block_table.CELLS, size_key="rows")[:2])
_TILED_CELL = decode_draft_block_table.CELLS[-1]
CELLS = tuple(_SAMPLED if _TILED_CELL in _SAMPLED else [*_SAMPLED, _TILED_CELL])


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells_decode_draft_block_table(cell, certifying) -> None:  # noqa: F811
    certifying(decode_draft_block_table)
    spec = cell.spec
    block_offset = spec.get("block_offset", 0)
    src, table, counts = _table_inputs(spec, seed_of(cell))
    extents = alloc_decode_draft_block_extents(spec["blocks"], src.device)
    ref_table, ref_counts = table.clone(), counts.clone()
    src_before = src.clone()
    decode_draft_block_table(
        src, spec["divisor"], table, counts, block_offset=block_offset, extents=extents
    )
    decode_draft_block_table.reference(
        src, spec["divisor"], ref_table, ref_counts, block_offset=block_offset
    )
    assert torch.equal(table, ref_table)
    assert torch.equal(counts, ref_counts), "rows past `rows` must stay untouched as well"
    assert torch.equal(src, src_before)


@pytest.mark.parametrize("last", [-1, 0, 127, 128, 4096, 16387])
def test_decode_draft_block_table_tiled_single_row_edges(last: int) -> None:
    columns, divisor, offset = 16388, 5, 3
    # Non-contiguous inner stride (stride=2) and nonzero storage offset.
    backing = torch.full((1, columns, 2), -1, dtype=torch.int32, device="cuda")
    src = backing[:, :, 1]
    if last >= 0:
        src[0, :last:7] = 2 * divisor + offset
        src[0, last] = offset
    table = torch.full((2, columns), 12345, dtype=torch.int32, device="cuda")
    counts = torch.full((2,), 9999, dtype=torch.int64, device="cuda")
    extents = alloc_decode_draft_block_extents(columns, src.device)
    ref_table, ref_counts = table.clone(), counts.clone()

    decode_draft_block_table(src, divisor, table, counts, block_offset=offset, extents=extents)
    decode_draft_block_table.reference(src, divisor, ref_table, ref_counts, block_offset=offset)

    assert torch.equal(table, ref_table)
    assert torch.equal(counts, ref_counts)
    assert counts.tolist() == [last + 1, 9999]


def test_decode_draft_block_table_zero_dims_and_int64_min() -> None:
    # Zero rows / zero columns must match reference without launching invalid Triton blocks.
    empty_rows = torch.empty((0, 64), dtype=torch.int32, device="cuda")
    table0 = torch.full((2, 64), 7, dtype=torch.int32, device="cuda")
    counts0 = torch.full((2,), 99, dtype=torch.int64, device="cuda")
    decode_draft_block_table(empty_rows, 2, table0, counts0, block_offset=3)
    assert (table0 == 7).all() and counts0.tolist() == [99, 99]

    empty_cols = torch.empty((2, 0), dtype=torch.int32, device="cuda")
    table_c = torch.empty((3, 0), dtype=torch.int32, device="cuda")
    counts_c = torch.full((3,), 99, dtype=torch.int64, device="cuda")
    decode_draft_block_table(empty_cols, 2, table_c, counts_c, block_offset=3)
    assert counts_c.tolist() == [0, 0, 99]

    # Signed int64 minimum sentinel must not underflow when subtracting a positive block_offset.
    columns, divisor, offset = 4096, 2, 3
    src = torch.full((1, columns), torch.iinfo(torch.int64).min, dtype=torch.int64, device="cuda")
    table = torch.full((2, columns), 123, dtype=torch.int32, device="cuda")
    counts = torch.full((2,), 9999, dtype=torch.int64, device="cuda")
    decode_draft_block_table(src, divisor, table, counts, block_offset=offset)
    assert (table[0] == 0).all()
    assert (table[1] == 123).all()
    assert counts.tolist() == [0, 9999]


def test_worker_refresh_ctx_block_tables_cuda_graph_shrinking_extents() -> None:
    """Capture UnifiedDraftCacheWorkerMixin._refresh_ctx_block_tables on a long single-row table
    with a positive sentinel count and replay shrinking extents 500 -> 10 -> 0."""
    columns, divisor, offset = 16388, 2, 3
    worker = object.__new__(UnifiedDraftCacheWorkerMixin)
    worker._ctx_kv_manager = None
    worker._ctx_unified_cache = True
    worker._ctx_pool_idx = 1
    worker._ctx_block_divisor = divisor
    worker._ctx_block_offset = offset
    worker._ctx_block_counts_host = [1234]
    worker._ctx_block_tables = torch.full((2, columns), 12345, dtype=torch.int32, device="cuda")
    worker._ctx_block_counts = torch.full((2,), 9999, dtype=torch.int64, device="cuda")
    worker._ctx_block_extents = alloc_decode_draft_block_extents(columns, torch.device("cuda"))

    offsets = torch.full((2, 2, 2, columns), -1, dtype=torch.int32, device="cuda")
    meta = SimpleNamespace(kv_cache_block_offsets=offsets)

    def _fill_extent(extent: int) -> None:
        offsets[1, 0, 0].fill_(-1)
        if extent > 0:
            cols = torch.arange(extent, dtype=torch.int32, device="cuda")
            offsets[1, 0, 0, :extent] = cols * divisor + offset

    # Warmup outside CUDA-graph capture, then capture.
    _fill_extent(500)
    assert worker._refresh_ctx_block_tables(meta, 1)
    assert worker._ctx_block_counts_host is None
    torch.cuda.synchronize()

    worker._ctx_block_tables.fill_(12345)
    worker._ctx_block_counts.fill_(9999)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert worker._refresh_ctx_block_tables(meta, 1)

    for extent in (500, 10, 0):
        _fill_extent(extent)
        ref_table = torch.full((2, columns), 12345, dtype=torch.int32, device="cuda")
        ref_counts = torch.full((2,), 9999, dtype=torch.int64, device="cuda")
        decode_draft_block_table.reference(
            offsets[1, :1, 0], divisor, ref_table, ref_counts, block_offset=offset
        )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(worker._ctx_block_tables, ref_table), f"extent={extent} table mismatch"
        assert torch.equal(worker._ctx_block_counts, ref_counts), f"extent={extent} count mismatch"
        assert worker._ctx_block_counts.tolist() == [extent, 9999]
