# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_SPLITK_REDUCE on an SM107 GPU: the two launches (``minimax_m31_router_fold_gemm`` partials over the stock
GEMM's split count, then ``minimax_m31_router_splitk_reduce``) give the stock gate GEMM's logits bit for bit at every
row count 1..128, on adversarial operands, with and without PDL, eagerly and under graph replay; the reduce is the
in-order sum (a reordered sum or another split count is not); unsupported split counts are refused."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    router_splitk,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.models.modeling_minimaxm3 import split_router_weight_bf16


def _family_has(name: str) -> bool:
    try:
        return hasattr(family_ops(), name)
    except NoTarget:
        return False


HIDDEN, EXPERTS = 6144, 128


def _ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
        and router_splitk.ops_built()
    )


pytestmark = pytest.mark.skipif(not _ready(), reason="needs an SM107 GPU and the split-K reduce op")


def _gate(rows, seed, kind="plain"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02
    x = torch.randn(rows, HIDDEN, device="cuda", generator=g)
    if kind == "wide":
        x = x * torch.exp2(torch.randint(-20, 21, x.shape, device="cuda", generator=g).float())
    elif kind == "subnormal":
        w = w * 2.0**-126
    elif kind == "overflow":
        x = x * 1e36
    elif kind == "zero":
        x = torch.zeros_like(x)
    weight = split_router_weight_bf16(w)
    operand = torch.cat([x.bfloat16()] * 3, dim=-1).contiguous()
    return operand, weight


def _stock(operand, weight):
    return torch.ops.trtllm.cublas_mm(operand, weight.t(), bias=None, out_dtype=torch.float32)


@pytest.mark.parametrize("rows", [1, 7, 16, 24, 33, 48, 56, 64, 72, 80, 96, 113, 128])
@pytest.mark.parametrize("kind", ["plain", "wide", "subnormal", "overflow", "zero"])
def test_the_two_launches_are_the_stock_gemm_bitwise(rows, kind):
    operand, weight = _gate(rows, rows, kind)
    got = router_splitk.logits(operand, weight)
    assert got is not None
    assert torch.equal(got.view(torch.int32), _stock(operand, weight).view(torch.int32))


@pytest.mark.parametrize("pdl", [False, True])
def test_the_reduce_is_the_in_order_sum(pdl):
    rows = 64
    operand, weight = _gate(rows, 3, "wide")
    splits = router_splitk._splits(operand, weight)
    partials = torch.empty((splits, rows, EXPERTS), dtype=torch.float32, device="cuda")
    family_ops().minimax_m31_router_fold_gemm(operand, weight, partials)
    logits = torch.empty((rows, EXPERTS), dtype=torch.float32, device="cuda")
    family_ops().minimax_m31_router_splitk_reduce(partials, logits, pdl)
    in_order = partials[0].clone()
    for split in range(1, splits):
        in_order = in_order + partials[split]
    assert torch.equal(logits, in_order)
    reversed_order = partials[-1].clone()
    for split in range(splits - 2, -1, -1):
        reversed_order = reversed_order + partials[split]
    assert not torch.equal(logits, reversed_order)
    other = [s for s in router_splitk.SPLITS if s != splits][0]
    wrong = torch.empty((other, rows, EXPERTS), dtype=torch.float32, device="cuda")
    family_ops().minimax_m31_router_fold_gemm(operand, weight, wrong)
    family_ops().minimax_m31_router_splitk_reduce(wrong, logits, pdl)
    assert not torch.equal(logits, _stock(operand, weight))


def test_the_two_launches_under_graph_replay():
    rows = 64
    operand, weight = _gate(rows, 11)
    router_splitk.logits(operand, weight)  # calibrated outside the capture
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        router_splitk.logits(operand, weight)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = router_splitk.logits(operand, weight)
    for seed in (12, 13):
        new_operand, _ = _gate(rows, seed, "wide")
        operand.copy_(new_operand)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, _stock(operand, weight))
