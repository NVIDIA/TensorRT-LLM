# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the fused MoE join against the two production operator calls."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.moe_add_rmsnorm import (
    HIDDEN,
    can_fuse_moe_add_rmsnorm,
    moe_add_rmsnorm,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires SM100 CUDA",
)


def _operands(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    args = dict(device="cuda", dtype=torch.bfloat16, generator=g)
    return (
        torch.randn(rows, HIDDEN, **args),
        torch.randn(rows, HIDDEN, **args),
        torch.randn(rows, HIDDEN, **args),
        torch.randn(HIDDEN, **args),
    )


def _original(routed, shared, residual, weight):
    return flashinfer_fused_add_rmsnorm(routed + shared, residual.clone(), weight, 1e-5)


def _assert_bits(actual, expected):
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


def _check(routed, shared, residual, weight):
    assert can_fuse_moe_add_rmsnorm(routed, shared, residual, weight, 1e-5)
    inputs = [t.clone() for t in (routed, shared, weight)]
    expected, residual_expected = _original(routed, shared, residual, weight)
    actual, residual_out = moe_add_rmsnorm(routed, shared, residual, weight, 1e-5)
    assert residual_out.data_ptr() == residual.data_ptr()
    assert actual.data_ptr() not in {t.data_ptr() for t in (routed, shared, weight, residual)}
    _assert_bits(actual, expected)
    _assert_bits(residual_out, residual_expected)
    for current, initial in zip((routed, shared, weight), inputs, strict=True):
        _assert_bits(current, initial)


@pytest.mark.parametrize("cell", moe_add_rmsnorm.CELLS, ids=lambda c: f"rows-{c.spec['rows']}")
def test_native_numeric(cell):
    _check(*_operands(cell.spec["rows"], cell.spec["rows"] + 12))


def test_bf16_intermediate_rounding():
    routed, shared, residual, weight = _operands(3, 12)
    routed[0].fill_(1.0)
    shared[0].fill_(2**-8)
    residual[0].fill_(-1.0)
    routed[1].mul_(2**-11)
    shared[1].mul_(2**-11)
    residual[1].zero_()
    result = _original(routed, shared, residual, weight)
    assert torch.count_nonzero(result[1][0]).item() == 0
    _check(routed, shared, residual, weight)


def test_graph_replay_reads_live_inputs():
    args = _operands(37, 10)
    changes = _operands(37, 17)
    # Compile outside capture; the same callable is used during capture.
    moe_add_rmsnorm(*args, 1e-5)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, residual_out = moe_add_rmsnorm(*args, 1e-5)
    for seed in (37, 49):
        for destination, src in zip(args, changes, strict=True):
            destination.copy_(src)
        expected = _original(*args)
        graph.replay()
        _assert_bits(y, expected[0])
        _assert_bits(residual_out, expected[1])
        changes = _operands(37, seed)


def test_metadata_guard():
    routed, shared, residual, weight = _operands(4, 3)
    assert not can_fuse_moe_add_rmsnorm(routed, shared, routed, weight, 1e-5)
    assert not can_fuse_moe_add_rmsnorm(routed[:0], shared[:0], residual[:0], weight, 1e-5)
    backing = routed.new_empty((4, HIDDEN * 2))
    assert not can_fuse_moe_add_rmsnorm(backing[:, ::2], shared, residual, weight, 1e-5)
    assert not can_fuse_moe_add_rmsnorm(routed, shared, residual, weight, 0)
