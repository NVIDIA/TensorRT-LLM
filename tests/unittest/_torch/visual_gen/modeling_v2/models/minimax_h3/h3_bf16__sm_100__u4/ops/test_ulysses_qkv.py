# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import (
    ulysses_qkv,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.ulysses_qkv_all_to_all.CELLS, ids=lambda c: c.why)
def test_u4_ulysses_qkv_all_to_all_cells_reference(cell) -> None:
    torch.manual_seed(0)
    heads, dim, dtype = cell.spec["heads"], cell.spec["dim"], cell.spec["dtype"]
    per_rank = [
        tuple(torch.randn(1, 3, heads, dim, dtype=dtype) for _ in range(3)) for _ in range(2)
    ]
    g0 = ulysses_qkv.ulysses_qkv_all_to_all.reference(per_rank, rank=0, hnd=False)
    assert g0[0].shape == (1, 6, heads // 2, dim)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.h3_ulysses_p2p_qkv.CELLS, ids=lambda c: c.why)
def test_u4_ulysses_p2p_qkv_and_out_cells_reference(cell) -> None:
    torch.manual_seed(1)
    heads, dim, ws = cell.spec["heads"], cell.spec["dim"], cell.spec["world_size"]
    heads_first = cell.spec["heads_first"]
    per_rank = [
        tuple(torch.randn(1, 3, heads, dim, dtype=torch.bfloat16) for _ in range(3))
        for _ in range(ws)
    ]
    gathered = [
        ulysses_qkv.h3_ulysses_p2p_qkv.reference(per_rank, rank=r, heads_first=heads_first)[0]
        for r in range(ws)
    ]
    for r in range(ws):
        scattered = ulysses_qkv.h3_ulysses_p2p_out.reference(
            gathered, rank=r, heads_first=heads_first, local_rows=3
        )
        assert torch.equal(scattered, per_rank[r][0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.h3_ulysses_p2p_out.CELLS, ids=lambda c: c.why)
def test_u4_ulysses_p2p_out_cells_reference(cell) -> None:
    torch.manual_seed(2)
    lh, dim, ws = cell.spec["local_heads"], cell.spec["dim"], cell.spec["world_size"]
    heads_first = cell.spec["heads_first"]
    local_rows = 3
    seq = local_rows * ws
    if heads_first:
        gathered = [torch.randn(1, lh, seq, dim, dtype=torch.bfloat16) for _ in range(ws)]
    else:
        gathered = [torch.randn(1, seq, lh, dim, dtype=torch.bfloat16) for _ in range(ws)]
    out0 = ulysses_qkv.h3_ulysses_p2p_out.reference(
        gathered, rank=0, heads_first=heads_first, local_rows=local_rows
    )
    assert out0.shape == (1, local_rows, ws * lh, dim)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.h3_ulysses_p2p_out_overlap.CELLS, ids=lambda c: c.why)
def test_u4_ulysses_p2p_out_overlap_cells_reference(cell) -> None:
    torch.manual_seed(3)
    ws = cell.spec["world_size"]
    lh = cell.spec["local_heads"]
    tail = cell.spec["tail_heads"]
    dim = cell.spec["dim"]
    local_rows = 4
    seq = ws * local_rows
    per_rank_chunks = [
        (
            torch.randn(3, 1, seq, lh - tail, dim, dtype=torch.bfloat16) * 0.2,
            torch.randn(3, 1, seq, tail, dim, dtype=torch.bfloat16) * 0.2,
        )
        for _ in range(ws)
    ]
    out0 = ulysses_qkv.h3_ulysses_p2p_out_overlap.reference(
        per_rank_chunks,
        rank=0,
        local_rows=local_rows,
        valid_seq_len=seq - 1,
        scale=1.0 / math.sqrt(dim),
    )
    assert out0.shape == (1, local_rows, ws * lh, dim)
    assert torch.isfinite(out0).all()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", ulysses_qkv.ulysses_unscatter_qkv.CELLS, ids=lambda c: c.why)
def test_u4_ulysses_unscatter_qkv_cells_cuda(cell) -> None:
    torch.manual_seed(4)
    dev = torch.device("cuda")
    heads, dim, dtype = cell.spec["heads"], cell.spec["dim"], cell.spec["dtype"]
    stride = cell.spec.get("stride", 1)
    raw = torch.randn(3, 2, 1, 5, heads, dim * stride, device=dev, dtype=dtype)[..., ::stride]
    q, k, v = raw.unbind(0)
    for hnd in (False, True):
        ulysses_qkv.ulysses_unscatter_qkv.is_valid(q, k, v, hnd=hnd)
        actual = ulysses_qkv.ulysses_unscatter_qkv(q, k, v, hnd=hnd)
        expected = ulysses_qkv.ulysses_unscatter_qkv.reference(q, k, v, hnd=hnd)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
