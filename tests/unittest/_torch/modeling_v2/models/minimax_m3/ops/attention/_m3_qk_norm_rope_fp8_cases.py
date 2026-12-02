# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference test body of the m3_qk_norm_rope_fp8 entries (the out-of-place FP8 form of the fused per-head Gemma
RMSNorm + partial NeoX RoPE against the in-place kernel followed by the E4M3 cast): the family's (sm_107 targets) and
the sm_103 targets' own copies, which differ only in their cells.

Tolerance: V exact, Q and K within one E4M3 code (derived at the comparisons in ``check_certified_cell``).
"""

import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "../.."]
from _m3_test_inputs import gen, seed_of  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402

HEAD_DIM, ROTARY_DIM, EPS, THETA = 128, 64, 1e-6, 5e6


def _args(spec, seed):
    g = gen(seed)
    q, kv = spec["q"], spec["kv"]
    qkv = torch.randn(spec["m"], (q + 2 * kv) * HEAD_DIM, generator=g, device="cuda").to(
        torch.bfloat16
    )
    qw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    kw = (torch.randn(HEAD_DIM, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    pos = torch.randint(0, 200000, (spec["m"],), generator=g, device="cuda", dtype=torch.int32)
    return (
        qkv,
        q,
        kv,
        kv,
        HEAD_DIM,
        ROTARY_DIM,
        EPS,
        qw,
        kw,
        THETA,
        True,
        pos,
        1.0,
        0.0,
        0.0,
        1.0,
        True,
        True,
        False,
        0,
        0,
    )


def _e4m3_steps(a, b) -> int:
    """The largest distance between two E4M3 tensors in representable values (E4M3 codes order by magnitude)."""

    def signed(t):
        c = t.view(torch.uint8).int()
        # Sign-magnitude to a line: -0 and +0 both map to 0.
        return torch.where(c >= 128, 128 - c, c)

    if a.numel() == 0:  # a cell without these heads
        return 0
    return int((signed(a) - signed(b)).abs().max())


def check_certified_cell(op, cell) -> None:
    args = _args(cell.spec, seed_of(cell.why))
    before = args[0].clone()
    with validating(op):
        out = op(*args)
    assert torch.equal(args[0], before), "the FP8 form must leave qkv untouched"
    ref = op.reference(*args)
    assert out.dtype == torch.float8_e4m3fn and out.shape == ref.shape
    v_start = (cell.spec["q"] + cell.spec["kv"]) * HEAD_DIM
    # Tolerance: V exact. Both sides cast the same bf16 V to E4M3 once, with the same rounding and no other step: the
    # kernel copy-casts V heads (fusedQKNormRopeKernel.cu, "V heads are copy-cast only": the bf16 value widened
    # exactly to fp32, then __nv_fp8x2_e4m3(float2), round to nearest even, saturating), the reference casts the bf16
    # with .to(torch.float8_e4m3fn) (round to nearest even). The two differ only past 448 (saturate vs NaN); these
    # inputs are unit normal (|v| < 8), so each V element has one result on both sides.
    assert torch.equal(out[:, v_start:].view(torch.uint8), ref[:, v_start:].view(torch.uint8))
    # Tolerance: Q and K within one E4M3 code: the op rounds the fp32 norm + RoPE once to E4M3, the reference
    # rounds it to bf16 first (relative 2**-9) and then to E4M3, so the two E4M3 roundings can land on adjacent
    # codes; a wrong rotation, weight or head layout moves many elements by many codes.
    assert _e4m3_steps(out[:, :v_start], ref[:, :v_start]) <= 1
