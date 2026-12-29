# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the dsv4_gate_route entry: the engine's gate kernel against the float64 routing reference.

Random fp32 logits and biases do not tie, so every row picks the same expert set. The weights are fp32 quotients of
fp32 softplus / sqrt values (`log1pf`, `expf`, `sqrtf`: a few fp32 ulp each) summed over six picks: 1e-5 relative is
~80 fp32 ulp, well above that error and far below any wrong pick or normalisation (a missing scale is 50%).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.dsv4_gate_route import (  # noqa: E501
    dsv4_gate_route,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's entry",
)


def _inputs(s, gen):
    logits = torch.randn(s["n"], s["experts"], generator=gen, device=DEV) * 3
    bias = torch.randn(s["experts"], generator=gen, device=DEV) * 0.5
    return logits, bias, s["top_k"], s["scale"]


@pytest.mark.parametrize(
    "cell", dsv4_gate_route.CELLS, ids=[c.why[:44] for c in dsv4_gate_route.CELLS]
)
def test_gate_route_cells(cell, certifying):  # noqa: F811
    certifying(dsv4_gate_route)
    args = _inputs(cell.spec, gen_for(cell))
    ids, w = dsv4_gate_route(*args)
    rids, rw = dsv4_gate_route.reference(*args)
    assert ids.dtype == torch.int32 and w.dtype == torch.float32
    assert ids.shape == w.shape == (cell.spec["n"], cell.spec["top_k"])
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    assert torch.equal(ids.long().gather(1, order), rids.long().gather(1, rorder)), (
        "different experts picked"
    )
    torch.testing.assert_close(w.gather(1, order), rw.gather(1, rorder), rtol=1e-5, atol=0)


def test_guard_refuses_a_strided_logits_view():
    """The kernel reads dense rows of E: a column slice of a wider buffer would route on the wrong scores."""
    gen = torch.Generator(device=DEV).manual_seed(1)
    wide = torch.randn(4, 2 * 384, generator=gen, device=DEV)
    bias = torch.zeros(384, device=DEV)
    with validating(dsv4_gate_route), pytest.raises(AssertionError, match="dense"):
        dsv4_gate_route(wide[:, :384], bias, 6, 1.5)
