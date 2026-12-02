# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference test body of the m3_bf16_linear entries (the drafter's projections): the family's (sm_107 targets)
and the sm_103 targets' own copies, which differ only in their cells."""

import zlib

import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above


def check_certified_cell(op, cell) -> None:
    """Accumulation order (cuBLAS split-K) then one bf16 rounding on both sides: at most 2 units of ULP[bf16] of the
    row, RMS well under one; measured on GB300: worst 0.5 unit."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(spec["n"], spec["k"], generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    with validating(op):
        out = op(x, w)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(x, w), element_ulp=2.0, rms_ulp=0.25)
