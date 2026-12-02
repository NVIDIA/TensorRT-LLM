# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's SWQ entry (ops/activation/m3_swq): the shared expert's SwiGLU-OAI written in MXFP8 for
its down projection, the native producer up to 16 rows, the Triton producer above."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.activation.m3_swq import (  # noqa: E501
    cpp_serves,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.activation.m3_swq import (  # noqa: E501
    m3_swq as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

LIMIT, ALPHA, BETA = 7.0, 1.702, 1.0


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The valid rows' MXFP8 values (E4M3 codes times their UE8M0 block scales) against the reference's
    (silu_and_mul + mxfp8_quantize)."""
    spec = cell.spec
    m, inter = spec["m"], spec["inter"]
    cpp = spec["cpp"] and cpp_serves(inter, LIMIT, ALPHA, BETA)
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    gu = (torch.randn(m, 2 * inter, generator=g, device="cuda") * 3).to(torch.bfloat16)
    args = (gu, LIMIT, ALPHA, BETA, cpp)
    with validating(op):
        q, sf = op(*args)
    ref_q, ref_sf = op.reference(*args)
    # The scale bytes of the valid rows (the 128x4 swizzle puts row r's 4-block groups at r % 32 * 16 + ...); padding
    # rows are left as each producer leaves them.
    nb_pad = (inter // 32 + 3) // 4 * 4
    rows = torch.arange(m, device="cuda").view(-1, 1)
    cols = torch.arange(inter // 32, device="cuda").view(1, -1)
    index = (
        (cols % 4)
        + (cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (rows // 128) * (128 * nb_pad)
    )
    exp = sf.view(torch.uint8).reshape(-1)[index.reshape(-1)].view(m, -1).int()
    ref_exp = ref_sf.view(torch.uint8).reshape(-1)[index.reshape(-1)].view(m, -1).int()
    # Tolerance: exact to one power of two; each UE8M0 scale is the power of two at or above the block's amax / 448,
    # and the block's largest activation may differ by one bf16 ulp between kernel and reference, which can cross one
    # power-of-two edge.
    assert bool(((exp - ref_exp).abs() <= 1).all()), "UE8M0 scales of the valid rows"
    unit = torch.exp2(ref_exp.float() - 127.0).repeat_interleave(32, dim=-1)
    got = q.view(torch.float8_e4m3fn).reshape(-1, inter)[:m].float()
    got = got * torch.exp2(exp.float() - 127.0).repeat_interleave(32, dim=-1) / unit
    want = ref_q.view(torch.float8_e4m3fn).reshape(-1, inter)[:m].float()
    # Tolerance (in units of the reference's block scale): atol=2**-8, rtol=2**-3 + 2**-7: the activation may differ
    # by one bf16 ulp (2**-7 of the value: fp32 gate math rounded once to bf16, with a fast exp in the kernel), then
    # each side rounds once to E4M3 (at most half a code, 2**-4 of the value, each); a block scale twice the
    # reference's doubles the subnormal step, 2**-9 -> 2**-8. A wrong layout or a dropped gate is many codes.
    assert_close_to_reference(got, want, atol=2**-8, rtol=2**-3 + 2**-7, what="mxfp8 values")
