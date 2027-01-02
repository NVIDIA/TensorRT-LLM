# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
    dit_attn_cute as dit_attn_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.ops import (
    dit_attn_cute,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u1_dit_attn_cute_contracts_and_reference() -> None:
    op = dit_attn_cute.h3_dit_attn_cute
    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)

    with pytest.raises(AssertionError):
        op.is_valid(q, k, v)
    with pytest.raises(AssertionError):
        op.is_valid(q.float(), k.float(), v.float())
    with pytest.raises(AssertionError):
        op.is_valid(q, k[:, :, :2, :], v[:, :, :2, :])

    assert op.can_use(enabled=False, q=q, k=k, v=v) is False
    assert (
        op.can_use(
            enabled=True,
            q=q,
            k=k,
            v=v,
            key_padding_mask=torch.ones(1, 12, dtype=torch.bool),
        )
        is False
    )
    assert op.can_use(enabled=True, q=q, k=k, v=v) is False

    ref = op.reference(q, k, v)
    expected = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    torch.testing.assert_close(ref, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", dit_attn_cute.h3_dit_attn_cute.CELLS, ids=lambda cell: cell.why)
def test_u1_dit_attn_cute_cells_cuda(cell) -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    q_len = cell.spec["q_len"]
    kv_len = cell.spec["kv_len"]
    heads = cell.spec["heads"]
    q = torch.randn(1, q_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, kv_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, kv_len, heads, 128, device=dev, dtype=torch.bfloat16) * 0.25

    dit_attn_k._compiled.clear()
    dit_attn_cute.h3_dit_attn_cute.is_valid(q, k, v)
    out = dit_attn_cute.h3_dit_attn_cute(q, k, v)
    assert len(dit_attn_k._compiled) > 0
    ref = dit_attn_cute.h3_dit_attn_cute.reference(q, k, v)
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)
