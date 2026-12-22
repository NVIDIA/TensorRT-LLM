# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check TP16 verification projections, rotary embedding and paged E4M3 writes."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qkv import (
    QkvProjectionPlan,
    ergo_qkv,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="The TP16 projection uses SM103 cluster geometry",
)


@pytest.fixture(scope="module")
def plan() -> QkvProjectionPlan:
    return QkvProjectionPlan(torch.device("cuda"), eps=1e-12, theta=1_000_000.0, enable_pdl=True)


@pytest.mark.parametrize("cell", ergo_qkv.CELLS, ids=[c.why for c in ergo_qkv.CELLS])
def test_certified_cells(cell, plan, certifying) -> None:  # noqa: F811
    certifying(ergo_qkv)
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    # Small integers keep all partial sums exact. A wrong split or mailbox address changes the output.
    x = torch.randint(-5, 6, (9, 8192), device="cuda", generator=rng, dtype=torch.bfloat16)
    weight = torch.randint(
        -5, 6, (768, 8192), device="cuda", generator=rng, dtype=torch.bfloat16
    ).t()
    scale = 1.0 + 0.2 * torch.randn((2, 128), device="cuda", generator=rng)
    args = x, weight, scale, plan
    if cell.spec.get("local"):
        positions = torch.arange(9, device="cuda", dtype=torch.int32)
        expected = ergo_qkv.reference(*args, positions=positions)
        actual = ergo_qkv(*args, positions=positions)
    else:
        # Separate physical pages for K and V. Leave a gap between the two table planes.
        length = cell.spec["length"]
        table = torch.tensor([[[3, 1, -1], [0, 2, -1]]], device="cuda", dtype=torch.int32)[:, :, :2]
        if not length:
            table.fill_(-1)
        lengths = torch.tensor([length], device="cuda", dtype=torch.int32)
        pages = torch.ones((5, 1, 32, 128), device="cuda").to(torch.float8_e4m3fn)
        reference_pages = pages.clone()
        kwargs = dict(table=table, lengths=lengths, width=9)
        expected = ergo_qkv.reference(*args, pool=reference_pages, **kwargs)
        actual = ergo_qkv(*args, pool=pages, **kwargs)
        assert torch.equal(pages.view(torch.uint8), reference_pages.view(torch.uint8))
    # Only Q and K round after normalization or rotation. V keeps the BF16 projection.
    assert torch.equal(actual[:, -128:], expected[:, -128:])
    assert_within_ulp(
        actual[:, :-128].reshape(-1, 128),
        expected[:, :-128].reshape(-1, 128),
        element_ulp=2.0,
        rms_ulp=0.5,
    )
