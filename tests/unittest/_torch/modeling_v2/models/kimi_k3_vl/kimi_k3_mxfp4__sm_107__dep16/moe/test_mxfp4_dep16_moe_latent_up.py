# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the latent up projection with the shared-expert add on its cells, against the FP32 product rounded
to BF16 plus the addend."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_latent_up import (  # noqa: E501, E402
    HIDDEN,
    LATENT,
    k3_moe_latent_up,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import generator, sm107  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402

pytestmark = sm107()


@pytest.mark.parametrize(
    "cell", k3_moe_latent_up.CELLS, ids=[c.why[:40] for c in k3_moe_latent_up.CELLS]
)
def test_latent_up_cells(cell) -> None:
    rows, fused_tail = cell.spec["rows"], cell.spec["fused_tail"]
    gen = generator(zlib.crc32(cell.why.encode()))
    x = torch.randn(rows, LATENT, generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn(HIDDEN, LATENT, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    addend = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    with validating(k3_moe_latent_up):
        got = k3_moe_latent_up(x, w, out, addend, fused_tail)
    assert got.data_ptr() == out.data_ptr()
    ref = k3_moe_latent_up.reference(x, w, out, addend, fused_tail)
    # The GEMM sums K = 3584 in another order than the FP32 reference before its BF16 rounding, and the add rounds
    # again: up to two BF16 steps of the row scale per element, well under one in aggregate.
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=0.5)
