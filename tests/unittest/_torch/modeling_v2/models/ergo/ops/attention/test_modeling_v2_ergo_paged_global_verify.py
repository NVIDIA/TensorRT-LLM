# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-token and verify attention on independent physical K/V pages."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention import paged_global_verify as verify

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


@pytest.fixture(scope="module")
def decode_plan():
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("TP8 paged attention requires SM103")
    return verify.VerifyPlan.prepare(torch.device("cuda", torch.cuda.current_device()), 3)


@pytest.mark.parametrize("cell", verify.paged_global_verify.CELLS, ids=lambda c: c.why)
def test_paged_decode_device_matches_reference(cell, decode_plan, certifying):  # noqa: F811
    op = verify.paged_global_verify
    certifying(op)
    width = cell.spec.get("width", 9)
    lens = torch.tensor(cell.spec["lengths"], dtype=torch.int32, device="cuda")
    batch = lens.numel()
    cols = (max(cell.spec["lengths"]) + 31) // 32
    rng = torch.Generator().manual_seed(473)
    table = torch.full((batch, 2, cols + 2), -1, dtype=torch.int32, device="cuda")[:, :, :cols]
    table.copy_(torch.randperm(table.numel(), generator=rng).reshape_as(table))
    table[lens == 0] = -1
    qkv = torch.randn(batch * width, 1288, generator=rng).to(device="cuda", dtype=torch.bfloat16)[
        :, :1280
    ]
    pages = torch.randn(table.numel(), 1, 32, 128, generator=rng).to(
        device="cuda", dtype=torch.float8_e4m3fn
    )
    backing = torch.full((batch * width, 1032), torch.nan, dtype=torch.bfloat16, device="cuda")
    out = backing[:, :1024]
    args = (decode_plan, qkv, out, pages, table, lens)
    expected = op.reference(*args, width=width)
    expected_pages = verify.verify_kv_append.reference(qkv, pages, table, lens, width=width)
    assert op(*args, width=width) is out
    assert torch.equal(pages.view(torch.uint8), expected_pages.view(torch.uint8))
    assert backing[:, 1024:].isnan().all() and not decode_plan.counters.any()
    error = (out.float() - expected.float()).abs()
    assert error.max() <= 0.015 and error.mean() <= 0.002
