# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the CuTe DSL shared expert on its cells: the gate/up GEMM with SiTU and the down GEMM, each against
FP32 products rounded to BF16."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_shared_expert import (  # noqa: E501, E402
    HIDDEN,
    INTER,
    k3_moe_shared_down,
    k3_moe_shared_gate_up,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import GATE_CAP, LINEAR_CAP, generator, sm107  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402

pytestmark = sm107()


@pytest.mark.parametrize(
    "cell", k3_moe_shared_gate_up.CELLS, ids=[c.why[:40] for c in k3_moe_shared_gate_up.CELLS]
)
def test_shared_gate_up_cells(cell) -> None:
    rows, ctas = cell.spec["rows"], cell.spec["ctas"]
    gen = generator(zlib.crc32(cell.why.encode()))
    x = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn(2 * INTER, HIDDEN, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    h = torch.empty(rows, INTER, dtype=torch.bfloat16, device="cuda")
    with validating(k3_moe_shared_gate_up):
        k3_moe_shared_gate_up(x, w, h, ctas, GATE_CAP, LINEAR_CAP)
    ref = k3_moe_shared_gate_up.reference(x, w, h, ctas, GATE_CAP, LINEAR_CAP)
    # g and u can each differ from the FP32 product by one BF16 step (K order), and SiTU then rounds once.
    assert_within_ulp(h, ref, element_ulp=4.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", k3_moe_shared_down.CELLS, ids=[c.why[:40] for c in k3_moe_shared_down.CELLS]
)
def test_shared_down_cells(cell) -> None:
    rows, ctas = cell.spec["rows"], cell.spec["ctas"]
    gen = generator(zlib.crc32(cell.why.encode()))
    h = torch.randn(rows, INTER, generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn(HIDDEN, INTER, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    y = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    with validating(k3_moe_shared_down):
        k3_moe_shared_down(h, w, y, ctas)
    ref = k3_moe_shared_down.reference(h, w, y, ctas)
    # One BF16 rounding of a K = 6144 sum taken in another order.
    assert_within_ulp(y, ref, element_ulp=2.0, rms_ulp=0.5)
