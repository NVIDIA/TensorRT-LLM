# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""m31_bf16_cublaslt (the BF16 x BF16 cuBLASLt GEMM at a pinned configuration) over its CELLS: at the first three
heuristic configurations the plain GEMM is bit for bit torch.mm (no split-K) and the batched K-chunk form with fp32
output is within 1e-3 of the per-chunk fp64 reference."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    m31_bf16_cublaslt as lt,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@needs_cuda
@torch.inference_mode()
@pytest.mark.parametrize("cell", lt.M31Bf16CublasLt.CELLS, ids=lambda c: c.why[:40])
def test_op_cells(cell):
    s = cell.spec
    m, n, k, splits = s["m"], s["n"], s["k"], s["splits"]
    fp32 = s["out"] == "fp32"
    gen = torch.Generator(device="cuda").manual_seed(m + splits)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02
    configs = lt.heuristic(m, n, k, splits=splits, out_fp32=fp32)
    assert configs, lt.failure()
    op = lt.m31_bf16_cublaslt
    for cfg in configs[:3]:
        assert len(cfg) == 9 and cfg[3] == 1
        if fp32:
            out = torch.full((splits, m, n), float("nan"), device="cuda", dtype=torch.float32)
        else:
            out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        op(a, b, out, cfg, splits)
        torch.cuda.synchronize()
        if fp32:
            ref = op.reference(a, b, out, cfg, splits)
            assert float((out.double() - ref).abs().max() / ref.abs().max()) < 1e-3, cfg
        else:
            assert torch.equal(out.view(torch.int16), torch.mm(a, b.t()).view(torch.int16)), cfg
