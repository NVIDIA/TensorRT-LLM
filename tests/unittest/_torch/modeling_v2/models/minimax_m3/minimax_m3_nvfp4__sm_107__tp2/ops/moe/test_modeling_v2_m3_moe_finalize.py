# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's MoE finalize entry (m3_moe_finalize, the family's Triton kernel): the routed sum in k
order with the shared expert added, against the reference within the tolerance derived below."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.moe.m3_moe_finalize import (  # noqa: E501
    m3_moe_finalize as op,
)

__extra_import_path__ = ["../../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_moe_finalize requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    tokens, topk, hidden = spec["tokens"], spec["topk"], spec["hidden"]
    fc2 = torch.randn(tokens * topk, hidden, generator=g, device="cuda").to(torch.bfloat16)
    weights = torch.rand(tokens, topk, generator=g, device="cuda").to(torch.bfloat16)
    idx = (
        torch.randperm(tokens * topk, generator=g, device="cuda").to(torch.int32).view(tokens, topk)
    )
    if spec.get("dropped"):
        idx[torch.rand(tokens, topk, generator=g, device="cuda") < 0.05] = -1
    shared = torch.randn(tokens, hidden, generator=g, device="cuda").to(torch.bfloat16)
    args = (fc2, weights, idx.contiguous(), shared)
    with validating(op):
        out = op(*args)
    assert out.shape == (tokens, hidden) and out.dtype == torch.bfloat16
    # Tolerance: atol=2**-15, rtol=2**-7 (one bf16 ulp). With bf16 weights and rows every product is exact in fp32
    # (8 x 8 significant bits), so the kernel's fused multiply-adds and the reference's multiply-then-add round the
    # same sums; both add in k order (the op's contract), round the routed sum once to bf16, then add the shared
    # expert in fp32 and round once more: no rounding should differ (M3TOL should read 0). The band allows only an
    # fp32 reassociation of the <= 8 routed terms (|weight x row| < 4.5, so 8 * 2**-24 * 8 * 4.5 ~ 1.7e-5 < atol)
    # and the one bf16 rounding it can flip (rtol); a dropped or misindexed route is ~0.5 off.
    assert_close_to_reference(out, op.reference(*args), atol=2**-15, rtol=2**-7, what=cell.why[:40])
