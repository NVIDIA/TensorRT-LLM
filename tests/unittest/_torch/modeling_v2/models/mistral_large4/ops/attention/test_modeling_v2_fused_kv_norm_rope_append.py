# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the SM103 fused_kv_norm_rope_append entry."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    DIM_NOPE,
    ROW_BYTES,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fused_kv_norm_rope_append import (  # noqa: E501
    fused_kv_norm_rope_append as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    t, heads, rope = spec["tokens"], spec["heads"], spec["rope"]
    owners, blocks, tpb, row = spec["owners"], spec["blocks"], spec["tpb"], spec["row"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    kv = (torch.randn(t, 576, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    kv_norm = (torch.randn(DIM_NOPE, device="cuda", generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    fq = (torch.randn(t, heads, 576, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    width = math.ceil((blocks * tpb) / tpb)
    pos = torch.randint(0, blocks * tpb, (t,), device="cuda", generator=g, dtype=torch.int32)
    # Assign distinct physical pages per token so concurrent positions never alias.
    perm = torch.randperm(blocks, device="cuda", generator=g, dtype=torch.int32)
    req_idx = torch.arange(t, device="cuda", dtype=torch.int32)
    block_table = torch.zeros(t, width, device="cuda", dtype=torch.int32)
    block_table[req_idx.long(), (pos // tpb).long()] = perm[:t]
    ang = (
        torch.arange(blocks * tpb, device="cuda", dtype=torch.float32)[:, None]
        * torch.linspace(0.005, 0.05, 32, device="cuda", dtype=torch.float32)[None, :]
    )
    rope_table = torch.cat([ang.cos(), ang.sin()], dim=1).to(torch.bfloat16).float()
    pool = torch.randint(0, 256, (blocks, owners, tpb, ROW_BYTES), device="cuda", dtype=torch.uint8)

    pool_ref, fq_ref = op.reference(
        kv, kv_norm, 1e-5, fq, pos, rope_table, req_idx, block_table, pool, row, rope
    )
    op(kv, kv_norm, 1e-5, fq, pos, rope_table, req_idx, block_table, pool, row, rope)

    torch.testing.assert_close(pool[..., :DIM_NOPE], pool_ref[..., :DIM_NOPE], rtol=0, atol=0)
    torch.testing.assert_close(
        pool[..., DIM_NOPE : DIM_NOPE + 16], pool_ref[..., DIM_NOPE : DIM_NOPE + 16], rtol=0, atol=0
    )
    rope_out = pool[..., DIM_NOPE + 16 :].view(torch.bfloat16)
    rope_exp = pool_ref[..., DIM_NOPE + 16 :].view(torch.bfloat16)
    torch.testing.assert_close(rope_out, rope_exp, rtol=1e-2, atol=1e-2, equal_nan=True)
    assert fq_ref is not None
    torch.testing.assert_close(fq, fq_ref, rtol=1e-2, atol=1e-2)
