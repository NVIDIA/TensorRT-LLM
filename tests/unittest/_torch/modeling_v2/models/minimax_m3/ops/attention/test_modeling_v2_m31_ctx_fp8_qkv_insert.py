# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_ctx_fp8_qkv_insert entry of the MiniMax-M3.1-Flash sm_107 dep2ctx and tp2ctx
targets: the horizontal producer on an FP8 main cache at each cell's heads (dep2ctx's attention-DP heads, tp2ctx's
TP2 heads). Q, index-Q and every written K / V / index-K cache row are held within one E4M3 step of the fp32
reference."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_ctx_fp8_qkv_insert import (  # noqa: E501
    m31_ctx_fp8_qkv_insert as op,
)

__extra_import_path__ = ["../../../..", "."]
from _m31_ctx_producer_checks import EPS, PAGE, ROTARY, D, inputs, within_fp8  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 dep2ctx and tp2ctx targets run on SM107 only", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    m = cell.spec["m"]
    pages = (m + PAGE - 1) // PAGE + 2
    heads_q, heads_kv, heads_index = heads = cell.spec["heads"]
    packed, slots, weights, rotary, positions = inputs(
        m, pages, zlib.crc32(cell.why.encode()), heads
    )
    kv = torch.zeros(pages, 2, heads_kv, PAGE, D, dtype=torch.float8_e4m3fn, device="cuda")
    index_k = torch.zeros(pages, 1, PAGE, D, dtype=torch.float8_e4m3fn, device="cuda")
    args = (packed, kv, None, index_k, slots, None, heads_q, heads_kv, heads_index, D, ROTARY, EPS, *weights,
            rotary, positions)  # fmt: skip
    certifying(op)
    ref = op.reference(*args)
    q, index_q = op(*args)
    torch.cuda.synchronize()
    within_fp8(q.view(ref["q"].shape), ref["q"], "q")
    within_fp8(index_q.view(ref["index_q"].shape), ref["index_q"], "index_q")
    page, within = slots.long() // PAGE, slots.long() % PAGE
    rows = torch.arange(m, device="cuda")
    within_fp8(kv[page, 0].permute(0, 2, 1, 3)[rows, within], ref["k"], "k")
    within_fp8(kv[page, 1].permute(0, 2, 1, 3)[rows, within], ref["v"], "v")
    within_fp8(index_k[page, 0, within], ref["index_k"], "index_k")
