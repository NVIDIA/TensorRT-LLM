# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's SwiGLU-OAI entry (m31_swiglu_oai): the native activation at each vector count by rows
and the Triton kernel it falls back to, both against the fp32 reference within one bf16 step. (The
entry lives in ops/activation; the test sits with the projections' because the CI lists name this target's test
directories one by one.)"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.activation.m31_swiglu_oai import (  # noqa: E501
        NATIVE_CONSTANTS,
        native_takes,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.activation.m31_swiglu_oai import (  # noqa: E501
        m31_swiglu_oai as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()))
    gu = (torch.randn((spec["rows"], 2 * spec["inter"]), device="cuda", generator=g) * 4).to(
        torch.bfloat16
    )
    args = (gu, *NATIVE_CONSTANTS, True)
    assert native_takes(gu, *NATIVE_CONSTANTS), "the native activation is not built here"
    out = op(*args)
    ref = op.reference(*args)
    # One bf16 step of the fp32 reference (the fast sigmoid's last bits).
    torch.testing.assert_close(out, ref, rtol=2**-7, atol=2**-7)
    triton = torch.ops.trtllm.silu_and_mul(
        gu,
        swiglu_limit=NATIVE_CONSTANTS[0],
        swiglu_alpha=NATIVE_CONSTANTS[1],
        swiglu_beta=NATIVE_CONSTANTS[2],
    )
    # The fallback kernel (operands the native activation does not take), same tolerance.
    torch.testing.assert_close(triton, ref, rtol=2**-7, atol=2**-7)
