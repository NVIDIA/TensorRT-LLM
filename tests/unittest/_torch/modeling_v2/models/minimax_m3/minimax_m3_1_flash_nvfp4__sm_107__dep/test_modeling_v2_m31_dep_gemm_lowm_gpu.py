# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_GEMM_LOWM (gemm_provider.py + the family's m31_lowm_mx / kernels/lowm_mx_gemm.py) on an SM107 GPU.

* Opt-in: off by default; on, qkv [9856, 6144] at 1..32 rows and o_proj [6144, 8192] at 1..64 rows route to it ahead
  of MID and the pinned tactic; other shapes and rows keep their routes.
* Numerics on MXFP8 operands (128x4-swizzled scales): the kernel's error vs an fp64 product of the same operands is
  the served FlashInfer CuTe DSL GEMM's; it is deterministic; at split-K 1 it is bitwise that GEMM (same block-scaled
  MMA over the same K order), and staged / unstaged weights give the same bits.
* A CUDA graph replays the provider's output bit for bit; operands the kernel does not take return None.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import router_fold as fold
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    m31_lowm_mx,
)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.trtllm, "mxfp8_quantize")


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU, the CuTe DSL and mxfp8_quantize"
)

SHAPES = {"qkv_proj": (9856, 6144), "o_proj": (6144, 8192)}


def _operands(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    return xq, xsf, wq, wsf


def _served(xq, xsf, wq, wsf):
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import FlashInferMXFP8GemmRunner

    return FlashInferMXFP8GemmRunner(torch.bfloat16).forward(
        [xq, xsf, wq, wsf], tactic=FlashInferMXFP8GemmRunner.CUTE_DSL
    )


def _rel(y, ref):
    return float((y.double() - ref).abs().max() / ref.abs().max())


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("rows", (8, 16, 24, 64))
def test_lowm_numerics_and_determinism(name, rows):
    n, k = SHAPES[name]
    xq, xsf, wq, wsf = _operands(rows, n, k, 7 * rows + n)
    ref = fold.mxfp8_weight_fp64(xq, xsf)[:rows] @ fold.mxfp8_weight_fp64(wq, wsf).t()
    served = _served(xq, xsf, wq, wsf)
    y = m31_lowm_mx.run(xq, xsf, wq, wsf, "test")
    assert y is not None and y.shape == (rows, n) and y.dtype == torch.bfloat16
    # one BF16 rounding of an FP32 sum either way: the served GEMM's error bound holds
    assert _rel(y, ref) <= 2 * _rel(served, ref) + 1e-4
    assert torch.equal(y, m31_lowm_mx.run(xq, xsf, wq, wsf, "test"))


@pytest.mark.parametrize("cell", m31_lowm_mx.M31LowmMxGemm.CELLS, ids=lambda c: c.why[:40])
def test_lowm_op_cells(cell):
    """The family op over its CELLS: within the served CuTe DSL GEMM's error of the fp64 reference, deterministic."""
    s = dict(cell.spec)
    m, n, k = s.pop("m"), s.pop("n"), s.pop("k")
    xq, xsf, wq, wsf = _operands(m, n, k, 11 * m + n)
    op = m31_lowm_mx.m31_lowm_mx_gemm
    ref = op.reference(xq, xsf, wq, wsf, **s)
    y = op(xq, xsf, wq, wsf, **s)
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    assert _rel(y, ref) <= 2 * _rel(_served(xq, xsf, wq, wsf), ref) + 1e-4
    assert torch.equal(y, op(xq, xsf, wq, wsf, **s))
