# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_verify_head entry (the fused Eagle3 verify's target logits shard of the MiniMax-M3 sm_107
tp2 target: the die-placed split GEMM at its certified rows, the head's own GEMM otherwise): every cell against the
entry's reference, on a TP2-shaped head shard and the placed copy the tp2 target builds at load."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_verify_head import VerifyHeadPlan
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_verify_head import (
    m3_verify_head as op,
)
from tensorrt_llm._torch.modules.linear import Linear

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_verify_head requires a CUDA device", allow_module_level=True)

# The tp2 target's certified placed rows (its UGPU_HEAD_ROWS).
PLACED_ROWS = frozenset({4, 8, 12, 16})


@pytest.fixture(scope="module")
def head():
    """A TP2-shaped head shard (the in-tree head's plain GEMM path) and its placed copy, or None on a device with one
    locality domain."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm import (  # noqa: E501
        m3_ugpu_head,
    )

    spec = op.CELLS[0].spec
    lm = Linear(spec["k"], spec["n"], bias=False, dtype=torch.bfloat16).to("cuda")
    g = torch.Generator(device="cuda").manual_seed(20261201)
    with torch.no_grad():
        lm.weight.copy_(
            (0.02 * torch.randn(spec["n"], spec["k"], generator=g, device="cuda")).to(
                torch.bfloat16
            )
        )
    return lm, m3_ugpu_head.prepare_head(lm), m3_ugpu_head.m3_ugpu_head


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(head, cell) -> None:
    """Band: both paths multiply BF16 operands with fp32 accumulation and round once (cuBLAS's split order), the
    reference in fp32 rounded once: at most 2 BF16 units of the row, RMS under 0.25 (the m3_bf16_linear entry's)."""
    lm, placed, placed_op = head
    spec = cell.spec
    if spec["placed"] and placed is None:
        pytest.skip("no two locality domains on this device: no placed copy")
    plan = VerifyHeadPlan(
        placed=placed if spec["placed"] else None,
        placed_op=placed_op if spec["placed"] else None,
        rows=PLACED_ROWS if spec["placed"] else frozenset(),
    )
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(spec["m"], spec["k"], generator=g, device="cuda").to(torch.bfloat16)
    with validating(op):
        out = op(x, lm, plan)
    assert out.shape == (spec["m"], spec["n"]) and out.dtype is torch.bfloat16
    assert_within_ulp(out, op.reference(x, lm, plan), element_ulp=2.0, rms_ulp=0.25)
