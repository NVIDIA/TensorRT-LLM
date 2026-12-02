# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_ctx_nvfp4_producer entry of the MiniMax-M3.1-Flash sm_107 dep2ctx and tp2ctx
targets: the NVFP4 horizontal producer at each cell's heads (dep2ctx's attention-DP heads, tp2ctx's TP2 heads), the
per-token kernel below 1024 rows and the rows kernel from 1024.

Each cell is held to the fp32 reference: the FP8 outputs and index-K within one E4M3 step, the decoded NVFP4 K / V of
each KV head within one E2M1 step of their block scale (the bounds are derived in ``_m31_ctx_producer_checks``).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_ctx_nvfp4_producer import (  # noqa: E501
        m31_ctx_nvfp4_producer as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../..", "."]
from _m31_ctx_producer_checks import (  # noqa: E402
    EPS,
    PAGE,
    ROTARY,
    D,
    check_nvfp4_rows,
    decode_nvfp4,
    inputs,
    nvfp4_rows,
    within_fp8,
)
from _validating import certifying  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the sm_107 dep2ctx and tp2ctx targets run on SM107 only",
)

KV_QUANT = (1.0, 0.37, 0.61)


def _caches(pages: int, heads_kv: int):
    return (
        torch.zeros(pages, 2, heads_kv, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(pages, 2, heads_kv, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(pages, 1, PAGE, D, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _args(packed, caches, slots, quant, weights, rotary, positions, heads):
    kv_data, kv_scale, index_k = caches
    return (packed, kv_data, kv_scale, index_k, slots, quant, *heads, D, ROTARY, EPS,
            *weights, rotary, positions)  # fmt: skip


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    m = cell.spec["m"]
    pages = (m + PAGE - 1) // PAGE + 2
    heads = cell.spec["heads"]
    packed, slots, weights, rotary, positions = inputs(
        m, pages, zlib.crc32(cell.why.encode()), heads
    )
    quant = torch.tensor(KV_QUANT, device="cuda")
    caches = _caches(pages, heads[1])
    args = _args(packed, caches, slots, quant, weights, rotary, positions, heads)
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    torch.cuda.synchronize()
    # Tolerance: one E4M3 step of the value (rtol 2**-3) or its smallest subnormal step (2**-9) for the FP8 outputs and
    # index-K (each rounds the fp32 value once); the NVFP4 K / V within half the widest E2M1 step of their E4M3-rounded
    # block scale plus the clip at 6 units (check_nvfp4_rows derives it).
    within_fp8(out[0].view(ref["q"].shape), ref["q"], "q")
    within_fp8(out[1].view(ref["index_q"].shape), ref["index_q"], "index_q")
    kv_data, kv_scale, index_k = caches
    page, within = slots.long() // PAGE, slots.long() % PAGE
    within_fp8(index_k[page, 0, within], ref["index_k"], "index_k")
    for plane, name in ((0, "k"), (1, "v")):
        data, scales = nvfp4_rows(kv_data, kv_scale, slots, plane)
        check_nvfp4_rows(
            decode_nvfp4(data, scales, KV_QUANT[1 + plane]), ref[name], KV_QUANT[1 + plane], name
        )
