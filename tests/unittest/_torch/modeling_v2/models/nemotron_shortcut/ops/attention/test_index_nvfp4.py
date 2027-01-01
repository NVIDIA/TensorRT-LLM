# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and GPU parity tests for IndexKeyStoreNvfp4 and IndexScoresNvfp4 OpWrappers."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_nvfp4 import (
    _quantize_nvfp4_rows_ref,
    compute_effective_splits,
    compute_target_ctas,
    index_key_store_nvfp4,
    index_scores_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

_NEEDS_BLACKWELL = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires Blackwell SM100/SM103/SM107 (e2m1 / tcgen05)",
)


def _build_layout(
    tpb: int,
    d: int,
    rows_per_req: Sequence[int],
    past: Sequence[int],
    slot_scale: int,
    dev: torch.device,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Generator,
]:
    gen = torch.Generator(device=dev).manual_seed(seed)
    bpt = d // 2 + d // 16
    totals = [p + r for p, r in zip(past, rows_per_req)]
    pages_per_req = [(t + tpb - 1) // tpb for t in totals]
    max_pages = max(pages_per_req)
    total_slots = sum(pages_per_req) + 4  # extra sentinel slots left unmapped
    perm = torch.randperm(total_slots, generator=gen, device=dev).to(torch.int32)
    offsets = torch.full((len(totals), max_pages), -1, dtype=torch.int32, device=dev)
    cursor = 0
    for b, n_pg in enumerate(pages_per_req):
        offsets[b, :n_pg] = perm[cursor : cursor + n_pg] * slot_scale
        cursor += n_pg
    sentinel_slots = perm[cursor:].long()
    cache = torch.full((total_slots, tpb, 1, bpt), 0xA5, dtype=torch.uint8, device=dev)

    row_req, row_pos, row_len = [], [], []
    for b, (p, r) in enumerate(zip(past, rows_per_req)):
        for i in range(r):
            row_req.append(b)
            row_pos.append(p + i)
            row_len.append(p + i + 1)
    return (
        cache,
        offsets,
        sentinel_slots,
        torch.tensor(row_req, dtype=torch.int32, device=dev),
        torch.tensor(row_pos, dtype=torch.int32, device=dev),
        torch.tensor(row_len, dtype=torch.int32, device=dev),
        gen,
    )


@pytest.mark.cpu_only
def test_index_nvfp4_cpu_contracts() -> None:
    assert compute_target_ctas(128, tile_n=16, num_tiles=32, is_decode=True) == 512
    assert compute_target_ctas(128, tile_n=16, num_tiles=32, is_decode=False) == 3840
    assert compute_target_ctas(256, tile_n=16, num_tiles=32, is_decode=True) == 444
    # Floor division keeps num_tiles * eff_splits strictly within the CTA cap.
    assert compute_effective_splits(128, tile_n=16, num_tiles=300, splits=4, is_decode=True) == 1
    assert compute_effective_splits(128, tile_n=16, num_tiles=96, splits=8, is_decode=True) == 5
    assert compute_effective_splits(128, tile_n=16, num_tiles=64, splits=8, is_decode=True) == 8

    # Negative zero preserves its sign bit in reference NVFP4 quantization.
    neg_zero = torch.full((1, 16), -0.0, dtype=torch.float32)
    packed_nz, _ = _quantize_nvfp4_rows_ref(neg_zero)
    assert bool((packed_nz == 0x88).all())

    # Validate baseline inputs for both ops before checking contract rejections.
    q = torch.zeros((4, 128), dtype=torch.bfloat16)
    cache = torch.zeros((2, 32, 1, 72), dtype=torch.uint8)
    offsets = torch.zeros((2, 2), dtype=torch.int32)
    row_req = torch.zeros((4,), dtype=torch.int32)
    row_pos = torch.arange(4, dtype=torch.int32)
    row_len = torch.full((4,), 16, dtype=torch.int32)
    tile_row0 = torch.tensor([0], dtype=torch.int32)
    tile_rows = torch.tensor([4], dtype=torch.int32)
    ok_logits = torch.zeros((4, 32), dtype=torch.float16)
    index_key_store_nvfp4.is_valid(q, cache, offsets, 1, row_req, row_pos)
    index_scores_nvfp4.is_valid(
        q, cache, offsets, 1, row_req, row_len, tile_row0, tile_rows, ok_logits
    )
    row_req[-1] = 1
    with pytest.raises(AssertionError, match="mixes multiple requests"):
        index_scores_nvfp4.is_valid(
            q, cache, offsets, 1, row_req, row_len, tile_row0, tile_rows, ok_logits
        )
    row_req[-1] = 0
    row_len[-1] -= 1
    with pytest.raises(AssertionError, match="non-decreasing row_len"):
        index_scores_nvfp4.is_valid(
            q, cache, offsets, 1, row_req, row_len, tile_row0, tile_rows, ok_logits
        )


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", index_key_store_nvfp4.CELLS, ids=lambda c: c.why)
def test_index_key_store_nvfp4_certified_cells(cell: Cell, certifying: Callable) -> None:  # noqa: F811
    certifying(index_key_store_nvfp4)
    spec = cell.spec
    dev = torch.device("cuda")
    cache, offsets, sentinel, row_req, row_pos, _, gen = _build_layout(
        spec["tpb"], spec["d"], spec["rows"], spec["past"], spec["slot_scale"], dev, seed=101
    )
    keys = torch.randn(
        (row_req.numel(), spec["d"]), dtype=torch.bfloat16, device=dev, generator=gen
    )
    ref = index_key_store_nvfp4.reference(
        keys, cache, offsets, spec["slot_scale"], row_req, row_pos
    )
    index_key_store_nvfp4(keys, cache, offsets, spec["slot_scale"], row_req, row_pos)
    assert bool((cache[sentinel] == 0xA5).all()), "unmapped sentinel slots must stay untouched"
    assert torch.equal(cache, ref)


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", index_scores_nvfp4.CELLS, ids=lambda c: c.why)
def test_index_scores_nvfp4_certified_cells(cell: Cell, certifying: Callable) -> None:  # noqa: F811
    certifying(index_scores_nvfp4)
    spec = cell.spec
    dev = torch.device("cuda")
    tpb, d = spec["tpb"], spec["d"]
    slot_scale = 2
    cache, offsets, _, row_req, row_pos, row_len, gen = _build_layout(
        tpb, d, spec["rows"], spec["past"], slot_scale, dev, seed=sum(map(ord, cell.why))
    )
    # Populate every causal position [0, past[b] + rows[b]) into paged NVFP4 cache.
    all_req, all_pos = [], []
    for b, (p, r) in enumerate(zip(spec["past"], spec["rows"])):
        for pos in range(p + r):
            all_req.append(b)
            all_pos.append(pos)
    all_req_t = torch.tensor(all_req, dtype=torch.int32, device=dev)
    all_pos_t = torch.tensor(all_pos, dtype=torch.int32, device=dev)
    all_keys = torch.randn((all_req_t.numel(), d), dtype=torch.bfloat16, device=dev, generator=gen)
    index_key_store_nvfp4(all_keys, cache, offsets, slot_scale, all_req_t, all_pos_t)

    # Tile rows into runs of <= block_m per request.
    block_m = spec["block_m"]
    tile_row0, tile_rows = [], []
    cursor = 0
    for r in spec["rows"]:
        for start in range(0, r, block_m):
            tile_row0.append(cursor + start)
            tile_rows.append(min(block_m, r - start))
        cursor += r
    t_row0 = torch.tensor(tile_row0, dtype=torch.int32, device=dev)
    t_rows = torch.tensor(tile_rows, dtype=torch.int32, device=dev)

    q = torch.randn((row_req.numel(), d), dtype=torch.bfloat16, device=dev, generator=gen)
    max_len = int(row_len.max()) + 16
    sentinel_val = -777.0
    logits = torch.full(
        (row_req.numel(), max_len), sentinel_val, dtype=spec["logits_dtype"], device=dev
    )
    index_scores_nvfp4(
        q,
        cache,
        offsets,
        slot_scale,
        row_req,
        row_len,
        t_row0,
        t_rows,
        logits,
        splits=spec["splits"],
        block_m=block_m,
        is_decode=spec["is_decode"],
    )
    ref_exact = index_scores_nvfp4.reference(
        q,
        cache,
        offsets,
        slot_scale,
        row_req,
        row_len,
        t_row0,
        t_rows,
        torch.full_like(logits, sentinel_val),
    )
    for r, n in enumerate(row_len.tolist()):
        assert bool((logits[r, n:] == logits.new_tensor(sentinel_val)).all()), (
            "positions past row_len must remain untouched"
        )
        atol = 5e-2 if spec["logits_dtype"] == torch.float16 else 2e-2
        assert torch.allclose(logits[r, :n].float(), ref_exact[r, :n].float(), atol=atol, rtol=1e-2)


@_NEEDS_BLACKWELL
def test_index_scores_nvfp4_strided_q_slice() -> None:
    """Verify non-contiguous 16-byte aligned query slices match the reference."""
    dev = torch.device("cuda")
    tpb, d, rows = 32, 128, 12
    cache, offsets, _, row_req, _, row_len, gen = _build_layout(
        tpb, d, (rows,), (192,), 1, dev, seed=88
    )
    all_pos = torch.arange(192 + rows, dtype=torch.int32, device=dev)
    all_req = torch.zeros_like(all_pos)
    keys = torch.randn((all_pos.numel(), d), dtype=torch.bfloat16, device=dev, generator=gen)
    index_key_store_nvfp4(keys, cache, offsets, 1, all_req, all_pos)
    # Emulate fused Q/K projection slice: stride(0) = d + 32 (16-byte aligned, non-contiguous).
    q_full = torch.randn((rows, d + 32), dtype=torch.bfloat16, device=dev, generator=gen)
    q = q_full[:, :d]
    t_row0 = torch.tensor([0], dtype=torch.int32, device=dev)
    t_rows = torch.tensor([rows], dtype=torch.int32, device=dev)
    logits = torch.full((rows, 256), -1.0, dtype=torch.float16, device=dev)

    index_scores_nvfp4(
        q, cache, offsets, 1, row_req, row_len, t_row0, t_rows, logits, splits=2, block_m=16
    )
    ref = index_scores_nvfp4.reference(
        q, cache, offsets, 1, row_req, row_len, t_row0, t_rows, torch.full_like(logits, -1.0)
    )
    for r, n in enumerate(row_len.tolist()):
        assert bool((logits[r, n:] == -1.0).all()), "positions past row_len must remain untouched"
        assert torch.allclose(logits[r, :n].float(), ref[r, :n].float(), atol=5e-2, rtol=1e-2)


@_NEEDS_BLACKWELL
def test_index_scores_nvfp4_cuda_graph_capture_and_replay() -> None:
    """Verify IndexScoresNvfp4 captures cleanly and replays with mutated device inputs."""
    dev = torch.device("cuda")
    tpb, d = 32, 128
    cache, offsets, _, row_req, _, row_len, gen = _build_layout(
        tpb, d, (4,), (160,), 1, dev, seed=123
    )
    all_pos = torch.arange(164, dtype=torch.int32, device=dev)
    all_req = torch.zeros_like(all_pos)
    keys1 = torch.randn((164, d), dtype=torch.bfloat16, device=dev, generator=gen)
    index_key_store_nvfp4(keys1, cache, offsets, 1, all_req, all_pos)
    q = torch.randn((4, d), dtype=torch.bfloat16, device=dev, generator=gen)
    t_row0 = torch.tensor([0], dtype=torch.int32, device=dev)
    t_rows = torch.tensor([4], dtype=torch.int32, device=dev)
    logits = torch.full((4, 192), -1.0, dtype=torch.float16, device=dev)

    # Warm up compilation before graph capture.
    index_scores_nvfp4(
        q, cache, offsets, 1, row_req, row_len, t_row0, t_rows, logits, splits=2, block_m=16
    )
    torch.cuda.synchronize(dev)

    stream = torch.cuda.Stream(device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            index_scores_nvfp4(
                q,
                cache,
                offsets,
                1,
                row_req,
                row_len,
                t_row0,
                t_rows,
                logits,
                splits=2,
                block_m=16,
                is_decode=True,
            )
    stream.synchronize()

    # Mutate q, cached keys, and row_len in place, then replay without recapturing.
    q.copy_(torch.randn((4, d), dtype=torch.bfloat16, device=dev, generator=gen))
    keys2 = torch.randn((164, d), dtype=torch.bfloat16, device=dev, generator=gen)
    index_key_store_nvfp4(keys2, cache, offsets, 1, all_req, all_pos)
    row_len.copy_(torch.tensor([96, 112, 128, 144], dtype=torch.int32, device=dev))
    logits.fill_(-1.0)
    torch.cuda.synchronize(dev)

    graph.replay()
    torch.cuda.synchronize(dev)

    ref = index_scores_nvfp4.reference(
        q, cache, offsets, 1, row_req, row_len, t_row0, t_rows, torch.full_like(logits, -1.0)
    )
    for r, n in enumerate(row_len.tolist()):
        assert bool((logits[r, n:] == -1.0).all())
        assert torch.allclose(logits[r, :n].float(), ref[r, :n].float(), atol=5e-2, rtol=1e-2)
