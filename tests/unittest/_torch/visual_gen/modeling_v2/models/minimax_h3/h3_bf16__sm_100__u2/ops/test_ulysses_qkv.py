# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
    ulysses_qkv,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.ulysses_qkv_all_to_all.CELLS, ids=lambda c: c.why)
def test_u2_ulysses_qkv_all_to_all_cells_reference(cell) -> None:
    torch.manual_seed(0)
    heads, dim, dtype = cell.spec["heads"], cell.spec["dim"], cell.spec["dtype"]
    per_rank = [
        tuple(torch.randn(1, 4, heads, dim, dtype=dtype) for _ in range(3)) for _ in range(2)
    ]
    g0 = ulysses_qkv.ulysses_qkv_all_to_all.reference(per_rank, rank=0, hnd=False)
    g1 = ulysses_qkv.ulysses_qkv_all_to_all.reference(per_rank, rank=1, hnd=False)
    assert g0[0].shape == (1, 8, heads // 2, dim)
    assert g1[0].shape == (1, 8, heads // 2, dim)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", ulysses_qkv.ulysses_out_all_to_all.CELLS, ids=lambda c: c.why)
def test_u2_ulysses_out_all_to_all_cells_reference(cell) -> None:
    torch.manual_seed(1)
    heads, dim, dtype = cell.spec["heads"], cell.spec["dim"], cell.spec["dtype"]
    r0_qkv = tuple(torch.randn(1, 4, 2 * heads, dim, dtype=dtype) for _ in range(3))
    r1_qkv = tuple(torch.randn(1, 4, 2 * heads, dim, dtype=dtype) for _ in range(3))
    g0 = ulysses_qkv.ulysses_qkv_all_to_all.reference([r0_qkv, r1_qkv], rank=0, hnd=False)
    g1 = ulysses_qkv.ulysses_qkv_all_to_all.reference([r0_qkv, r1_qkv], rank=1, hnd=False)
    s0 = ulysses_qkv.ulysses_out_all_to_all.reference([g0[0], g1[0]], rank=0)
    s1 = ulysses_qkv.ulysses_out_all_to_all.reference([g0[0], g1[0]], rank=1)
    assert torch.equal(s0, r0_qkv[0]) and torch.equal(s1, r1_qkv[0])


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", ulysses_qkv.ulysses_unscatter_qkv.CELLS, ids=lambda c: c.why)
def test_u2_ulysses_unscatter_qkv_cells_cuda(cell) -> None:
    torch.manual_seed(2)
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
