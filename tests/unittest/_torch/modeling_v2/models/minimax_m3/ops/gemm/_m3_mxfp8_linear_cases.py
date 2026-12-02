# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference test body of the m3_mxfp8_linear entries (MXFP8 quantize + GEMM on each backend the engine selects:
native CUTLASS, FlashInfer, the per-bucket tuned quantize + GEMM): the family's (sm_107 targets) and the sm_103
targets' own copies, which differ only in their cells."""

import zlib

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

_FLAGS = {
    "native": (False, False, False, False),
    "flashinfer": (False, False, True, False),
    "tuned": (True, False, False, False),
}


def check_certified_cell(op, cell) -> None:
    """The activation's MXFP8 round trip is exact on both sides (same block rule); then the accumulation order and
    one bf16 rounding: at most 2 units of ULP[bf16] of the row, RMS well under one."""
    spec = cell.spec
    if (
        spec["path"] == "flashinfer"
        and getattr(torch.ops.trtllm, "flashinfer_mm_mxfp8", None) is None
    ):
        pytest.skip("this build has no trtllm::flashinfer_mm_mxfp8")
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    w, w_sf = mxfp8(spec["n"], spec["k"], g)
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    args = (x, w, w_sf, alpha, torch.bfloat16, *_FLAGS[spec["path"]])
    with validating(op):
        out = op(*args)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, op.reference(*args), element_ulp=2.0, rms_ulp=0.25)
