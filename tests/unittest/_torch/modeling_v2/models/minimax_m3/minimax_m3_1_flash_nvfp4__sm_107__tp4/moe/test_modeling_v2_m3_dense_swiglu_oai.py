# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's dense MLP activation entry (ops/activation/m3_dense_swiglu_oai): the C++ swiglu_oai
launch up to its certified rows, the family silu_and_mul beyond, each within one bf16 step of the fp32 reference.
(Under moe/: the CI list runs this target's attention/, moe/ and spec/ directories.)"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.activation.m3_dense_swiglu_oai import (  # noqa: E501
    m3_dense_swiglu_oai as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

# The dense layers' SwiGLU-OAI constants (the target's swiglu_limit / alpha / beta).
LIMIT, ALPHA, BETA = 7.0, 1.702, 1.0


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Within one bf16 step of the fp32 reference (``m31_silu_and_mul``'s band)."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    gu = (torch.randn(spec["rows"], 2 * spec["d"], generator=g, device="cuda") * 3).to(
        torch.bfloat16
    )
    args = (gu, LIMIT, ALPHA, BETA, True)
    with validating(op):
        out = op(*args)
    assert out.shape == (spec["rows"], spec["d"]) and out.dtype == torch.bfloat16
    # Tolerance: element_ulp=1, rms_ulp=0.1 (bf16 ulps of the row): the kernel and the reference both compute the
    # clamp, sigmoid and products of exact bf16 inputs in fp32 (the kernel's fast exp is a few fp32 ulps off) and
    # round once to bf16, so an element differs by at most the one rounding step it lands on either side of; such
    # flips are rare, so the RMS stays far below one ulp. A wrong alpha / limit or a swapped gate and up is many ulps.
    assert_within_ulp(out, op.reference(*args), element_ulp=1.0, rms_ulp=0.1)
