# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m31_dep_router_split_gemm entry of the MiniMax-M3.1-Flash sm_107 dep target: the MoE router
GEMM on the BF16-split FP32 weight, on the norm's replicated operand and on rows it replicates itself."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops.gemm.m31_dep_router_split_gemm import (  # noqa: E501
    m31_dep_router_split_gemm as op,
)
from tensorrt_llm._torch.models.modeling_minimaxm3 import split_router_weight_bf16

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """BF16 x BF16 products are exact in FP32 on both sides; the GEMM and the reference differ only in the order of
    the FP32 accumulation over K = terms * H = 18432 products. With x ~ N(0, 1) and W ~ 0.02 N(0, 1) a row's sum of
    |products| is about 6144 * 0.02 * 2 / pi = 78, so an order change moves a logit by about sqrt(K) * 2^-24 * 78 = 6e-4
    at most in the usual (random-walk) estimate; measured on Rubin, at most 2.8e-5 over 4096 x 128 logits. Gated at 2e-4
    absolute and no relative term (logits near zero make any relative band meaningless)."""
    rows, hidden, experts, terms = (cell.spec[k] for k in ("rows", "hidden", "experts", "terms"))
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn((rows, hidden), generator=g, device="cuda").to(torch.bfloat16)
    weight = torch.randn((experts, hidden), generator=g, device="cuda") * 0.02
    split = split_router_weight_bf16(weight, terms)
    operand = torch.cat([x] * terms, dim=-1).contiguous() if cell.spec["operand"] else None
    args = (x, operand, split)
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    assert out.dtype == torch.float32 and out.shape == (rows, experts)
    torch.testing.assert_close(out, ref, rtol=0.0, atol=2e-4)
