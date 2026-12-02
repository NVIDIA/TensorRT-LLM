# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mx_gemv ``m3_mx_gemv_producer`` kernel's decline: it serves only the sparse QKV + index
projection at <= 8 tokens and launches nothing otherwise (the caller then runs the GEMV and the producer). Its results
are held to the reference by the op that calls it, attention/m3_qkv_producer_fold (its test drives the op's CELLS)."""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.mx_gemv import (  # noqa: E501
    op as gemv,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

N, K = 12 * 128, 6144
HEADS_Q = 8
PAGE = 128
PAGES = 512
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)


def _case(tokens, seed, scale=1.0, bad_slots=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, generator=g, device="cuda") * (scale / K**0.5)).to(torch.bfloat16)
    x = torch.randn(tokens, K, generator=g, device="cuda").to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    norms = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=g)[:tokens].int()
    if bad_slots and tokens >= 3:
        slots[1] = -1
        slots[2] = PAGES * PAGE + 5
    positions = torch.randint(
        0, MAX_POSITIONS, (tokens,), device="cuda", dtype=torch.int32, generator=g
    )
    quant = torch.tensor(KV_QUANT, device="cuda")
    return xq.view(tokens, K), xsf, wq.view(N, K), wsf, slots, quant, norms, rotary, positions


def _caches() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(PAGES, 2, 1, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 2, 1, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 1, PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def test_declines_outside_its_shape() -> None:
    """More than 8 tokens, or a projection other than the 12-head packed one, launches nothing."""
    case = _case(8, 41)
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    wide = torch.cat([xq, xq], dim=0)
    q = torch.zeros(16, HEADS_Q, 128, dtype=torch.float8_e4m3fn, device="cuda")
    iq = torch.zeros(16, 1, 128, dtype=torch.float8_e4m3fn, device="cuda")
    xsf16 = torch.ops.trtllm.mxfp8_quantize(
        torch.zeros(16, K, dtype=torch.bfloat16, device="cuda"), True
    )[1]
    caches = _caches()
    call_q_weight, call_k_weight, call_index_q_weight, call_index_k_weight = norms
    assert not gemv.m3_mx_gemv_producer(
        wide, xsf16, wq, wsf, q, iq, *caches, slots, quant, EPS, call_q_weight, call_k_weight,
        call_index_q_weight, call_index_k_weight, rotary, positions,
    )  # fmt: skip
