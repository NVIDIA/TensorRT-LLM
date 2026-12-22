# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_block_scale_mm entry: cells against the dequantized fp32 product."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm.fp8_block_scale_mm import (  # noqa: E501
    BLOCK,
    dequantize_weight,
    kernel_scale,
    resmooth_weight,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm.fp8_block_scale_mm import (  # noqa: E501
    fp8_block_scale_mm as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.5-27B fp8 sm_120 tp4 entries are certified on sm_120"
)

DEV = "cuda"


def _checkpoint_style_weight(n: int, k: int, seed: int):
    """A bf16 matrix block-quantized the way the checkpoint is (fp32, non-power-of-two scales)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(n, k, generator=g, device=DEV) * 0.02
    nb, kb = -(-n // BLOCK), k // BLOCK
    wp = torch.zeros(nb * BLOCK, k, device=DEV)
    wp[:n] = w
    blocks = wp.view(nb, BLOCK, kb, BLOCK)
    scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-8) / 448.0
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(nb * BLOCK, k)[:n]
    return q.contiguous(), scale.contiguous()


def _inputs(m: int, n: int, k: int, seed: int):
    wq, ws = _checkpoint_style_weight(n, k, seed)
    wq, ws = resmooth_weight(wq, ws)
    ws = kernel_scale(wq, ws)
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    x = (torch.randn(m, k, generator=g, device=DEV) * (0.5, 1.0, 4.0)[seed % 3]).to(torch.bfloat16)
    return x, wq, ws


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


def test_resmooth_gives_power_of_two_scales() -> None:
    wq, ws = _checkpoint_style_weight(512, 1024, seed=5)
    before = dequantize_weight(wq, ws)
    wq2, ws2 = resmooth_weight(wq, ws)
    mant, _ = torch.frexp(ws2)
    assert torch.all(mant == 0.5), "every scale is an exact power of two"
    assert _rel_rms(dequantize_weight(wq2, ws2), before) < 0.04


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    x, wq, ws = _inputs(s["m"], s["n"], s["k"], zlib.crc32(cell.why.encode()) % 2**31)
    out = op(x, wq, ws)
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16
    # The activation's per-token e4m3 rounding dominates: a few percent of the output RMS.
    assert _rel_rms(out, op.reference(x, wq, ws)) < 0.05


def test_guard_refuses_unaligned_k() -> None:
    x, wq, ws = _inputs(4, 256, 5120, seed=2)
    with validating(op), pytest.raises(AssertionError, match="multiple of 128"):
        op(x[:, :5000].contiguous(), wq, ws)
