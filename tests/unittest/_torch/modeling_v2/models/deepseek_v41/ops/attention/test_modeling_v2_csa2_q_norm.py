# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's query-latent RMSNorm (`ops/attention/csa2_q_norm`, used by the tep8 and sm_120 targets) against its
reference on every cell.

The input is what the sm_120 target passes: the first 1280 columns of the fused Q-A | KV output (a column slice with row
stride 1792), rows of RMS spread over two decades. fp32 sum of squares and one bf16 rounding on both sides: at most one
bf16 step of an element, under half a unit in relative RMS.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_q_norm import (  # noqa: E501
    csa2_q_norm,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (12, 0)),
    reason="certified on sm_103 (GB300) and sm_120 (RTX PRO 6000)",
)

_EPS = 1e-20  # the checkpoint's rms_norm_eps


@pytest.mark.parametrize("cell", csa2_q_norm.CELLS, ids=[c.why[:56] for c in csa2_q_norm.CELLS])
def test_cells(cell, certifying):  # noqa: F811
    certifying(csa2_q_norm)
    s, gen = cell.spec, gen_for(cell)
    n, k = s["n"], s["k"]
    fused = (
        torch.randn(n, k + 512, generator=gen, device=DEV)
        * torch.logspace(-1, 1, n, device=DEV)[:, None]
    ).bfloat16()
    x = fused[:, :k]
    w = (1 + 0.1 * torch.randn(k, generator=gen, device=DEV)).bfloat16()
    with validating(csa2_q_norm):
        got = csa2_q_norm(x, w, _EPS)
    ref = csa2_q_norm.reference(x, w, _EPS)
    assert_within_ulp(got.float(), ref.float(), element_ulp=2.0, rms_ulp=0.5, ulp=2**-8)
