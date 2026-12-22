# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare TP4 paged context attention with its reference."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_context_read import (
    ContextRequest,
    paged_context_read,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


@pytest.fixture(scope="module")
def context_plan():
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The paged context tactic requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_context_read import (
        ContextReadPlan,
    )

    return ContextReadPlan.prepare(torch.device("cuda", torch.cuda.current_device()))


@pytest.mark.parametrize("cell", paged_context_read.CELLS, ids=lambda c: c.why)
def test_paged_context_device_matches_reference(cell, context_plan, certifying):  # noqa: F811
    certifying(paged_context_read)
    device = torch.device("cuda", torch.cuda.current_device())
    req = ContextRequest.prepare(**cell.spec, device=device)
    rng = torch.Generator().manual_seed(57)
    n = math.ceil(req.length / 32)
    idx = torch.randperm(2 * n, generator=rng).int().view(2, n).to(device)
    pages = torch.randn(2 * n, 2, 32, 128, generator=rng).to(
        device=device, dtype=torch.float8_e4m3fn
    )
    q = torch.randn(req.rows, 20, 128, generator=rng).to(device=device, dtype=torch.bfloat16)[
        :, :16
    ]
    out = torch.full(q.shape, torch.nan, device=device, dtype=q.dtype)
    args = context_plan, req, q, out, pages, idx
    expected = paged_context_read.reference(*args)
    actual = paged_context_read(*args)
    error = (actual.float() - expected.float()).abs()
    assert (
        actual is out
        and error.max() <= 0.015
        and error.mean() <= 0.002
        and not context_plan.counters.any()
    )
