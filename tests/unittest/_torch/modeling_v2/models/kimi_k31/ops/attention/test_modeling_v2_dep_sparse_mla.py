# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certified Kimi DEP sparse generation attention cells."""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_sparse_mla import (
    k31_dep_sparse_mla as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_sparse_mla import (
    prepare_dep_sparse_mla,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401


@on_sm(103, cutedsl=True)
@pytest.mark.parametrize("cell", op.CELLS, ids=[cell.why for cell in op.CELLS])
def test_generation_sparse_cells(cell, certifying):  # noqa: F811
    if torch.cuda.get_device_properties(0).multi_processor_count != 152:
        pytest.skip("This schedule is qualified on a 152-SM GB300")
    entry = type(op).__call__
    certifying(op)
    batch = cell.spec["batch"]
    rows = 6 * batch
    generator = torch.Generator(device="cuda").manual_seed(724 + batch)
    query = torch.randn(rows, 128, 576, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    pool = torch.randn(8192, 576, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    # A noncompact row stride is legal for GVR. Negative physical page IDs inside the prefix
    # fetch zero K/V. The six verification queries' causal prefixes additionally mask their own suffixes.
    indices = torch.randint(
        8192, (rows, 2112), device="cuda", generator=generator, dtype=torch.int32
    )[:, :2048]
    indices[:, 13::17] = -1
    lengths = torch.full((batch,), 10_000, dtype=torch.int32, device="cuda")
    lengths[0] = 0
    lengths[1:4] = torch.tensor([6, 128, 2050], device="cuda", dtype=torch.int32)
    scores = torch.tensor([0.0625, 0.0625 * math.log2(math.e)], dtype=torch.float32, device="cuda")
    scale = torch.tensor([0.75], device="cuda")
    output = torch.full((rows, 128 * 512), 17.0, device="cuda", dtype=torch.bfloat16)
    args = dict(
        query=query,
        pool=pool,
        indices=indices,
        lengths=lengths,
        softmax_scale=scores,
        output_scale=scale,
    )
    assert prepare_dep_sparse_mla(query.device) is not None
    op(**args, out=output)
    with true_fp32_matmul():
        reference = op.reference(**args, out=torch.full_like(output, 17.0))
    torch.testing.assert_close(output[:6], reference[:6], rtol=0, atol=0)
    assert_within_ulp(output[6:], reference[6:], 25, 5)

    # Capture the production call without fixture validation, which reads GPU operands on host.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        entry(op, **args, out=output)
    lengths[1] = 1119
    indices[18:24, :128] = 1234
    scores.mul_(0.5)
    scale.fill_(1.25)
    expected = torch.full_like(output, 17.0)
    entry(op, **args, out=expected)
    output[6:].fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
