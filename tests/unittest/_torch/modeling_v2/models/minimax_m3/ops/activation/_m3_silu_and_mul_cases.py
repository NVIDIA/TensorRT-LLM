# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference test body of the m3_silu_and_mul entries (SwiGLU-OAI and plain SwiGLU): the family's (sm_107
targets) and the sm_103 targets' own copies, which differ only in their cells."""

import zlib

import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

OAI = (7.0, 1.702, 1.0)


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Gate and up spread past the clamp (|x| up to ~12) so both clamps engage.
    x = (torch.randn(spec["m"], 2 * spec["inter"], generator=g, device="cuda") * 4.0).to(
        torch.bfloat16
    )
    return (x, *OAI) if spec["oai"] else (x, None, None, None)


def check_certified_cell(op, cell) -> None:
    """fp32 arithmetic and one bf16 rounding on both sides: the kernel's fast sigmoid moves the fp32 value by a few
    fp32 ulps, which flips the bf16 rounding of an element by at most one step (1 unit of ULP[bf16] of the row);
    measured on GB300: worst element 0.5 unit, relative RMS 0.01."""
    args = _build(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = op(*args)
    assert out.shape == (cell.spec["m"], cell.spec["inter"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(*args), element_ulp=1.0, rms_ulp=0.1)
