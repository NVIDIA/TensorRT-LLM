# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops import (
    dit_attn_cute,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u8_dit_attn_cute_contract_and_cpu_reference() -> None:
    q = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    k = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    v = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    with pytest.raises(AssertionError):
        dit_attn_cute.h3_dit_attn_cute.is_valid(q, k, v)
    da_ref = dit_attn_cute.h3_dit_attn_cute.reference(q, k, v)
    assert da_ref.shape == q.shape and da_ref.dtype == torch.bfloat16


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", dit_attn_cute.h3_dit_attn_cute.CELLS, ids=lambda c: c.why)
def test_u8_dit_attn_cute_cells_cuda(cell) -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    q_len, kv_len, heads = cell.spec["q_len"], cell.spec["kv_len"], cell.spec["heads"]
    q = torch.randn(1, q_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, kv_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, kv_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25
    dit_attn_cute.h3_dit_attn_cute.is_valid(q, k, v)
    torch.testing.assert_close(
        dit_attn_cute.h3_dit_attn_cute(q, k, v),
        dit_attn_cute.h3_dit_attn_cute.reference(q, k, v),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
