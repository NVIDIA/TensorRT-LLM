# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m31_mxfp8_pinned_gemm entry of the MiniMax-M3.1-Flash sm_107 targets (the decode-graph
MXFP8 GEMM at the pinned FlashInfer tactic)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.custom_ops.torch_custom_ops import FlashInferMXFP8GemmRunner
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m31_mxfp8_pinned_gemm import (  # noqa: E501
    m3_mxfp8_pinned_gemm as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets run on SM107 only", allow_module_level=True)

# The targets' MXFP8_DECODE_GEMM_TACTIC.
TACTIC = FlashInferMXFP8GemmRunner.CUTE_DSL


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Same E4M3 operands and power-of-two scales on both sides; accumulation order then one bf16 rounding: at most
    2 units of ULP[bf16] of the row, RMS well under one."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    act, act_sf = mxfp8(spec["m"], spec["k"], g)
    w, w_sf = mxfp8(spec["n"], spec["k"], g)
    with validating(op):
        out = op(act, act_sf, w, w_sf, torch.bfloat16, TACTIC)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(
        out,
        op.reference(act, act_sf, w, w_sf, torch.bfloat16, TACTIC),
        element_ulp=2.0,
        rms_ulp=0.25,
    )
