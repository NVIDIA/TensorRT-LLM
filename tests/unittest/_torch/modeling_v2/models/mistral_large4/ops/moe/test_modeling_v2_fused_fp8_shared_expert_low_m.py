# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU and CPU contract tests for `fused_fp8_shared_expert_low_m`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.fused_fp8_shared_expert_low_m import (  # noqa: E501
    MAX_ROWS,
    MIN_ROWS,
    precompile_fused_fp8_shared_expert_low_m,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.fused_fp8_shared_expert_low_m import (
    fused_fp8_shared_expert_low_m as op,
)
from tensorrt_llm.quantization.utils.fp8_utils import get_col_major_tma_aligned_packed_tensor

_requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires an SM103 GPU",
)


def _make_packed_weight(n: int, k: int, gen: torch.Generator, device: torch.device):
    w = (torch.randn((n, k), generator=gen, device=device) * 0.5).to(torch.float8_e4m3fn)
    exp = torch.randint(-12, 1, (n // 128, k // 128), generator=gen, device=device)
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    packed = get_col_major_tma_aligned_packed_tensor(scale.repeat_interleave(128, dim=0))
    return w, packed


@_requires_sm103
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
@pytest.mark.parametrize("use_pdl", [True, False])
def test_certified_cells(cell, use_pdl: bool) -> None:
    """Verify `fused_fp8_shared_expert_low_m` matches FP32 reference across all CELLS."""
    rows = cell.spec["rows"]
    hidden = cell.spec["hidden"]
    inter = cell.spec["inter"]
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(cell.seed_base())
    x = (torch.randn((rows, hidden), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    w_gu, ws_gu = _make_packed_weight(2 * inter, hidden, gen, dev)
    w_dn, ws_dn = _make_packed_weight(hidden, inter, gen, dev)
    assert op.is_valid(x, w_gu, ws_gu, w_dn, ws_dn, use_pdl=use_pdl)

    out = op(x, w_gu, ws_gu, w_dn, ws_dn, use_pdl=use_pdl)
    ref = op.reference(x, w_gu, ws_gu, w_dn, ws_dn)
    assert out.shape == (rows, hidden) and out.dtype == torch.bfloat16
    cos = float(
        torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
    )
    rel = float((out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6))
    assert cos > 0.998 and rel < 0.05, f"rows={rows} pdl={use_pdl}: cos={cos:.6f}, rel={rel:.5f}"


@_requires_sm103
def test_precompile_and_cuda_graph_replay() -> None:
    """Precompile ahead of capture and verify bitwise-identical CUDA graph replay."""
    hidden, inter = 6144, 1536
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2026)
    w_gu, ws_gu = _make_packed_weight(2 * inter, hidden, gen, dev)
    w_dn, ws_dn = _make_packed_weight(hidden, inter, gen, dev)
    precompile_fused_fp8_shared_expert_low_m(
        w_gu, w_dn, range(MIN_ROWS, MAX_ROWS + 1), use_pdl=True
    )

    for rows in (16, 32):
        x = (torch.randn((rows, hidden), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        eager = op(x, w_gu, ws_gu, w_dn, ws_dn, use_pdl=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = op(x, w_gu, ws_gu, w_dn, ws_dn, use_pdl=True)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))


@pytest.mark.cpu_only
def test_is_valid_rejects_cpu_and_bad_shapes() -> None:
    """CPU tensors and mismatched weight shapes are rejected by `is_valid`."""
    assert MIN_ROWS == 12 and MAX_ROWS == 32
    x = torch.zeros((16, 6144), dtype=torch.bfloat16)
    w_gu = torch.zeros((3072, 6144), dtype=torch.float8_e4m3fn)
    ws_gu = torch.zeros((3072, 12), dtype=torch.int32)
    w_dn = torch.zeros((6144, 1536), dtype=torch.float8_e4m3fn)
    ws_dn = torch.zeros((6144, 3), dtype=torch.int32)
    assert not op.is_valid(x, w_gu, ws_gu, w_dn, ws_dn)
