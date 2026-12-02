# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_ctx_qk_norm_rope_fp8 entry of the MiniMax-M3.1-Flash sm_107 dep2ctx and tp2ctx
targets:
the out-of-place FP8 per-head Gemma RMSNorm + partial NeoX RoPE at the attention-DP heads against the in-place kernel
followed by the E4M3 cast (the entry's reference). V is one cast of the same BF16 value on both sides; Q and K round
once from fp32 where the composition rounds through bf16 first; each element is within one E4M3 step of it."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_ctx_qk_norm_rope_fp8 import (  # noqa: E501
    m31_ctx_qk_norm_rope_fp8 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 dep2ctx and tp2ctx targets run on SM107 only", allow_module_level=True)

HEAD_DIM, ROTARY_DIM, EPS, THETA, MAX_POSITION = 128, 64, 1e-6, 1e7, 16384


def _e4m3_steps(a, b) -> int:
    """The largest distance between two E4M3 tensors in representable values (E4M3 codes order by magnitude)."""

    def signed(t):
        c = t.view(torch.uint8).int()
        return torch.where(c >= 128, 128 - c, c)

    if a.numel() == 0:  # a cell without V heads (the index branch)
        return 0
    return int((signed(a) - signed(b)).abs().max())


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    q, k, v = spec["q"], spec["k"], spec["v"]
    qkv = torch.randn(spec["m"], (q + k + v) * HEAD_DIM, generator=g, device="cuda").bfloat16()
    qw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).bfloat16()
    kw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).bfloat16()
    pos = torch.randint(
        0, MAX_POSITION, (spec["m"],), generator=g, device="cuda", dtype=torch.int32
    )
    args = (qkv, q, k, v, HEAD_DIM, ROTARY_DIM, EPS, qw, kw, THETA, True, pos,
            1.0, 0.0, 0.0, 1.0, True, True, False, 0, 0)  # fmt: skip
    before = qkv.clone()
    certifying(op)
    out = op(*args)
    assert torch.equal(qkv, before), "the FP8 form must leave qkv untouched"
    ref = op.reference(*args)
    assert out.dtype == torch.float8_e4m3fn and out.shape == ref.shape
    v_start = (q + k) * HEAD_DIM
    # Tolerance: one E4M3 step. V: each side rounds the same BF16 value to E4M3 once (the same code under round to
    # nearest even; one step covers a cast that rounds otherwise). Q and K: the op rounds the fp32 result once, the
    # reference rounds it to BF16 first (half a BF16 ulp, 2**-9 relative) and then to E4M3, which moves the E4M3
    # rounding by at most one step.
    assert _e4m3_steps(out[:, v_start:], ref[:, v_start:]) <= 1
    assert _e4m3_steps(out[:, :v_start], ref[:, :v_start]) <= 1
