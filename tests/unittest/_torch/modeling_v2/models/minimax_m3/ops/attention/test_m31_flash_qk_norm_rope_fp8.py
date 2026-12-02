# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_qk_norm_rope_fp8 entry of the MiniMax-M3.1-Flash sm_107 targets: the out-of-place
FP8 form of the fused per-head Gemma RMSNorm + partial NeoX RoPE against the in-place kernel followed by the E4M3
cast. V is a cast, so it matches bit for bit; Q and K round once from fp32 where the composition rounds through bf16
first, so each element is within one E4M3 step of it."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_qk_norm_rope_fp8 import (  # noqa: E501
    m3_qk_norm_rope_fp8 as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

HEAD_DIM, ROTARY_DIM, EPS, THETA = 128, 64, 1e-6, 5e6
# The targets share most cells; each distinct one runs once.
CELLS = list({repr(c): c for c in op.CELLS}.values())


def _args(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, kv = spec["q"], spec["kv"]
    qkv = torch.randn(spec["m"], (q + 2 * kv) * HEAD_DIM, generator=g, device="cuda").to(
        torch.bfloat16
    )
    qw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    kw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    pos = torch.randint(0, 200000, (spec["m"],), generator=g, device="cuda", dtype=torch.int32)
    return (qkv, q, kv, kv, HEAD_DIM, ROTARY_DIM, EPS, qw, kw, THETA, True, pos,
            1.0, 0.0, 0.0, 1.0, True, True, False, 0, 0)  # fmt: skip


def _e4m3_steps(a, b) -> int:
    """The largest distance between two E4M3 tensors in representable values (E4M3 codes order by magnitude)."""

    def signed(t):
        c = t.view(torch.uint8).int()
        # Sign-magnitude to a line: -0 and +0 both map to 0.
        return torch.where(c >= 128, 128 - c, c)

    if a.numel() == 0:  # a cell without these heads
        return 0
    return int((signed(a) - signed(b)).abs().max())


@pytest.mark.parametrize("cell", CELLS, ids=[f"{c.why[:40]}-q{c.spec['q']}" for c in CELLS])
def test_certified_cells(cell) -> None:
    args = _args(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    before = args[0].clone()
    with validating(op):
        out = op(*args)
    assert torch.equal(args[0], before), "the FP8 form must leave qkv untouched"
    ref = op.reference(*args)
    assert out.dtype == torch.float8_e4m3fn and out.shape == ref.shape
    v_start = (cell.spec["q"] + cell.spec["kv"]) * HEAD_DIM
    # Tolerance: V exact: the op and the reference each convert the same bf16 V once to E4M3 with round-to-nearest-
    # even (|v| < 448 for these inputs), and that conversion has one result.
    assert torch.equal(out[:, v_start:].view(torch.uint8), ref[:, v_start:].view(torch.uint8))
    # Tolerance: Q and K within one E4M3 code: the op rounds the fp32 norm + RoPE once to E4M3, the reference
    # rounds it to bf16 first (relative 2**-9) and then to E4M3, so the two E4M3 roundings can land on adjacent
    # codes; a wrong rotation, weight or head layout moves many elements by many codes.
    assert _e4m3_steps(out[:, :v_start], ref[:, :v_start]) <= 1
