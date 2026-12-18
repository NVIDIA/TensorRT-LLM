# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the fused MoE router on its cells: the top-16 experts and their weights against the FP32 noaux_tc
reference. The logits are a TF32 GEMM, so a row whose 16th and 17th keys lie within the TF32 error can pick
another expert; such rows are left out of the id comparison."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_router import (  # noqa: E501, E402
    HIDDEN,
    NUM_EXPERTS,
    TOP_K,
    k3_moe_router,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import generator, sm107  # noqa: E402
from _validating import validating  # noqa: E402

pytestmark = sm107()

#: Key gap below which the TF32 logits can reorder the 16th and 17th expert: the weight's TF32 rounding (2^-11
#: relative) over a K = 7168 dot product of these magnitudes, through the sigmoid's slope (at most 1/4).
_TIE_GAP = 2e-3


@pytest.mark.parametrize("cell", k3_moe_router.CELLS, ids=[c.why[:40] for c in k3_moe_router.CELLS])
def test_router_cells(cell) -> None:
    rows = cell.spec["rows"]
    gen = generator(zlib.crc32(cell.why.encode()))
    weight = torch.randn(NUM_EXPERTS, HIDDEN, generator=gen, device="cuda") * 0.005
    bias = torch.randn(NUM_EXPERTS, generator=gen, device="cuda") * 0.01
    # Random gate rows put the 16th and 17th keys of 896 experts closer than the TF32 error. Each row gets its own
    # 16 experts, with logits raised by 3 to 4.5 over a base of std 0.42: the 17th key stays far below the 16th, and
    # the 16 scores stay different.
    chosen = torch.rand(rows, NUM_EXPERTS, generator=gen, device="cuda").argsort(-1)[:, :TOP_K]
    boost = torch.zeros(rows, NUM_EXPERTS, device="cuda")
    boost.scatter_(1, chosen, 3.0 + 1.5 * torch.rand(rows, TOP_K, generator=gen, device="cuda"))
    dual = weight / weight.pow(2).sum(-1, keepdim=True)
    x = (torch.randn(rows, HIDDEN, generator=gen, device="cuda") + boost @ dual).to(torch.bfloat16)
    ids = torch.empty(rows, TOP_K, dtype=torch.int32, device="cuda")
    weights = torch.empty(rows, TOP_K, dtype=torch.bfloat16, device="cuda")
    scale = 2.5 if rows == 1 else 1.0
    with validating(k3_moe_router):
        k3_moe_router(x, weight, bias, ids, weights, scale)
    ref_ids, ref_weights = k3_moe_router.reference(x, weight, bias, ids, weights, scale)

    logits = x.double() @ weight.double().t()
    keys = torch.sigmoid(logits) + bias.double()
    top17 = keys.topk(TOP_K + 1, dim=-1).values
    clear = (top17[:, TOP_K - 1] - top17[:, TOP_K]) > _TIE_GAP
    assert clear.float().mean().item() > 0.5, "the cell draws mostly near-tied rows"
    got_sorted, got_order = ids.sort(-1)
    ref_sorted, ref_order = ref_ids.sort(-1)
    assert torch.equal(got_sorted[clear], ref_sorted[clear]), (
        "top-16 experts differ on rows without a near tie"
    )
    got_w = torch.gather(weights, 1, got_order).float()[clear]
    ref_w = torch.gather(ref_weights, 1, ref_order).float()[clear]
    # The weights are rounded once to BF16 from scores that differ only by the TF32 logits: one BF16 step.
    torch.testing.assert_close(got_w, ref_w, rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize("rows", [129, 2048], ids=["above_decode", "prefill_chunk"])
def test_noaux_tc_at_the_k3_shape(rows) -> None:
    """The prefill router, noaux_tc at 896 experts, one group and top-16 on SM107, against its reference. Its own
    cells cover only the 256-expert grouped shape on SM100 and SM103."""
    gen = generator(rows)
    logits = torch.randn(rows, NUM_EXPERTS, generator=gen, device="cuda")
    bias = torch.randn(NUM_EXPERTS, generator=gen, device="cuda") * 0.01
    weights, ids = noaux_tc_op(logits, bias, 1, 1, TOP_K, 2.5)
    ref_weights, ref_ids = noaux_tc_op.reference(logits, bias, 1, 1, TOP_K, 2.5)
    keys = (torch.sigmoid(logits.double()) + bias.double()).topk(TOP_K + 1, dim=-1).values
    clear = (keys[:, TOP_K - 1] - keys[:, TOP_K]) > 1e-6
    assert clear.float().mean().item() > 0.9
    got_sorted, got_order = ids.to(torch.int32).sort(-1)
    ref_sorted, ref_order = ref_ids.sort(-1)
    assert torch.equal(got_sorted[clear], ref_sorted[clear])
    assert torch.equal(
        torch.gather(weights, 1, got_order)[clear], torch.gather(ref_weights, 1, ref_order)[clear]
    )
