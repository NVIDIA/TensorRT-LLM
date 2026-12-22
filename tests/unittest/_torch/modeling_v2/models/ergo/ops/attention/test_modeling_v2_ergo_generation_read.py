# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only TP4 generation: independent K/V maps, two GQA groups, padding and causal suffixes."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention import paged_generation_read as gen

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


def _inputs(cell, device):
    width = cell.spec["width"]
    lens = torch.tensor(cell.spec["lengths"], dtype=torch.int32, device=device)
    batch = lens.numel()
    cols = math.ceil(max(cell.spec["lengths"]) / 32)
    # The table is a suffix of a strided, capacity-sized table, as in a context+generation step.
    tab = torch.full((batch + 2, 2, cols + 3), -1, dtype=torch.int32, device=device)[
        1 : batch + 1, :, :cols
    ]
    perm = iter(
        torch.randperm(2 * batch * cols, generator=torch.Generator().manual_seed(17)).tolist()
    )
    for r, n in enumerate(cell.spec["lengths"]):
        for kv in range(2):
            for j in range(math.ceil(n / 32)):
                tab[r, kv, j] = next(perm)
    rng = torch.Generator().manual_seed(31)
    q = torch.randn(batch * width, 20, 128, generator=rng).to(device=device, dtype=torch.bfloat16)[
        :, :16
    ]
    pool = torch.randn(2 * batch * cols, 2, 32, 128, generator=rng).to(
        device=device, dtype=torch.float8_e4m3fn
    )
    return (
        width,
        q,
        torch.full(q.shape, torch.nan, dtype=torch.bfloat16, device=device),
        pool,
        tab,
        lens,
    )


@pytest.fixture(scope="module")
def generation_plan():
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The paged generation tactic requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify_launch import (
        MAX_UNITS,
        PARTIAL_WORDS,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_context_read import (
        ContextReadPlan,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    ctas = torch.cuda.get_device_properties(device).multi_processor_count
    workspace = torch.empty(
        ctas + MAX_UNITS - 1, 16 * 8, PARTIAL_WORDS, dtype=torch.float32, device=device
    )
    context = ContextReadPlan(
        (), workspace, torch.zeros(2 * MAX_UNITS, device=device, dtype=torch.int32)
    )
    return gen.GenerationReadPlan.prepare(context)


@pytest.mark.parametrize("cell", gen.paged_generation_read.CELLS, ids=lambda c: c.why)
def test_generation_device_preserves_pages_and_matches_reference(cell, generation_plan, certifying):  # noqa: F811
    certifying(gen.paged_generation_read)
    width, q, out, pages, table, lengths = _inputs(cell, "cuda")
    before = pages.view(torch.uint8).clone()
    args = (generation_plan, width, q, out, pages, table, lengths)
    expected = gen.paged_generation_read.reference(*args)
    actual = gen.paged_generation_read(*args)
    error = (actual.float() - expected.float()).abs()
    assert actual is out and error.max() <= 0.015 and error.mean() <= 0.002
    assert torch.equal(pages.view(torch.uint8), before) and not generation_plan.counters.any()
