# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_block_scale_low_m_gemm catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_block_scale_low_m_gemm import (
    _unpack_weight_scales,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_block_scale_low_m_gemm import (
    fp8_block_scale_low_m_gemm as op,
)
from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "fp8_block_scale_low_m_gemm requires a CUDA device"


def _make_inputs(m: int, n: int, k: int, use_gate: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").bfloat16()
    gate = torch.randn(m, k, generator=g, device="cuda").bfloat16() if use_gate else None
    w_raw = torch.randn(n, k, generator=g, device="cuda") * 0.05
    blocks = w_raw.view(n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).float()
    w = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(n, k)
    packed = transform_sf_into_required_layout(scale, mn=n, k=k, recipe=(1, 128, 128), is_sfa=False)
    return x, w, packed, gate


def _mxfp8_emulated_ref(x, w, packed, gate, sigmoid):
    m, k = x.shape
    n = w.shape[0]
    inp = x.float() if gate is None else (x * gate).float()
    groups = inp.view(m, k // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True).clamp(min=1.0014e-4)
    exp = torch.ceil(torch.log2(amax / 448.0))
    xq = ((groups / torch.exp2(exp)).to(torch.float8_e4m3fn).float() * torch.exp2(exp)).view(m, k)
    out = xq @ (w.float() * _unpack_weight_scales(packed, n, k)).t()
    return (torch.sigmoid(out) if sigmoid else out).to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    use_gate = bool(s.get("use_gate", False))
    use_sigmoid = bool(s.get("use_sigmoid", False))
    x, w, packed, gate = _make_inputs(
        s["m"], s["n"], s["k"], use_gate, zlib.crc32(cell.why.encode()) % 2**31
    )
    out = op(x, w, packed, gate=gate, sigmoid=use_sigmoid)
    ref = op.reference(x, w, packed, gate=gate, sigmoid=use_sigmoid)
    emu = _mxfp8_emulated_ref(x, w, packed, gate, use_sigmoid)
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16
    rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
    assert rel < 5e-2, f"rel err vs unquantized ref {rel:.3e}"
    rel_emu = ((out.float() - emu.float()).norm() / emu.float().norm().clamp_min(1e-6)).item()
    assert rel_emu < 1e-2, f"rel err vs MXFP8 emulation {rel_emu:.3e}"


def test_guards_refuse_too_many_rows_and_bad_gate_shape() -> None:
    x, w, packed, _ = _make_inputs(4, 256, 512, False, 17)
    with pytest.raises(AssertionError, match="1 <= M <= 256"):
        with validating(op):
            op(torch.randn(257, 512, dtype=torch.bfloat16, device="cuda"), w, packed)
    with pytest.raises(AssertionError, match="gate.shape"):
        with validating(op):
            op(x, w, packed, gate=torch.randn(4, 256, dtype=torch.bfloat16, device="cuda"))
