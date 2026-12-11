# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP target's decode norm and routing kernels write the stock bytes: the fused add + RMSNorm
kernels against FlashInfer's add + RMSNorm followed by the MXFP8 / NVFP4 quantize (and the shared + routed add and the
router's torch.cat), and the route staging against noaux_tc_op with the MegaMoE padded tail. One SM100-family GPU."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("needs an SM100-family GPU", allow_module_level=True)

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        megamoe,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.kernels import (  # noqa: E501
        add3_rmsnorm_mxfp8,
        add_rmsnorm_mxfp8,
        add_rmsnorm_nvfp4,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

H = 6144
EPS = 1e-6


def _inputs(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, H, generator=g, device="cuda").to(torch.bfloat16)
    r = torch.randn(rows, H, generator=g, device="cuda").to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(H, generator=g, device="cuda")).to(torch.bfloat16)
    return x, r, w


def _stock_norm(x, r, w):
    from flashinfer.norm import fused_add_rmsnorm

    x, r = x.clone(), r.clone()
    fused_add_rmsnorm(x, r, w, EPS)
    return x, r


@pytest.mark.parametrize("rows", [8, 176])
def test_mxfp8_norm_matches_norm_then_quantize(rows):
    if not add_rmsnorm_mxfp8.available():
        pytest.skip(f"kernel unavailable: {add_rmsnorm_mxfp8.import_error()!r}")
    x, r, w = _inputs(rows)
    ref_x, ref_r = _stock_norm(x, r, w)
    ref_q, ref_s = torch.ops.trtllm.mxfp8_quantize(ref_x, True)
    q, s = add_rmsnorm_mxfp8.add_rmsnorm_mxfp8(x, r, w, EPS)
    torch.testing.assert_close(x, ref_x, rtol=0, atol=0)
    torch.testing.assert_close(r, ref_r, rtol=0, atol=0)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), ref_s.view(torch.uint8).reshape(-1)[: s.numel()])


def test_sum_norm_matches_add_then_norm():
    if not add3_rmsnorm_mxfp8.available():
        pytest.skip("kernel unavailable")
    x, r, w = _inputs(64)
    a = _inputs(64, seed=1)[0]
    ref_x, ref_r = _stock_norm(x.clone().add_(a), r, w)
    ref_q, _ = torch.ops.trtllm.mxfp8_quantize(ref_x, True)
    q, _ = add3_rmsnorm_mxfp8.add3_rmsnorm_mxfp8(x, a, r, w, EPS)
    torch.testing.assert_close(x, ref_x, rtol=0, atol=0)
    torch.testing.assert_close(r, ref_r, rtol=0, atol=0)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize("rows", [16, 160], ids=["row_launch", "row_block_launch"])
def test_nvfp4_norm_matches_norm_then_quantize_and_cat(rows):
    if not add_rmsnorm_nvfp4.available():
        pytest.skip("kernel unavailable")
    x, r, w = _inputs(rows)
    scale = torch.tensor([448.0 * 6.0 / 8.0], device="cuda")
    ref_x, ref_r = _stock_norm(x, r, w)
    ref_q, ref_s = torch.ops.trtllm.fp4_quantize(ref_x, scale, 16, False, False)
    q, s, cat = add_rmsnorm_nvfp4.add_rmsnorm_nvfp4(x, r, w, EPS, scale, rep3=True)
    torch.testing.assert_close(x, ref_x, rtol=0, atol=0)
    torch.testing.assert_close(r, ref_r, rtol=0, atol=0)
    assert torch.equal(q, ref_q.view(torch.uint8))
    assert torch.equal(s.reshape(-1), ref_s.view(torch.uint8).reshape(-1))
    assert torch.equal(cat, torch.cat([ref_x] * 3, dim=-1))


@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_route_stage_matches_noaux_tc_with_padded_tail(ids_dtype):
    op = megamoe.route_stage_op()
    if op is None:
        pytest.skip("this build does not carry the routing op")
    tokens, rows, experts, top_k, scaling = 40, 48, 128, 8, 2.5
    g = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn(tokens, experts, generator=g, device="cuda")
    bias = 0.1 * torch.randn(experts, generator=g, device="cuda")
    ref_w, ref_ids = torch.ops.trtllm.noaux_tc_op(logits, bias, 1, 1, top_k, scaling)
    ids = torch.full((rows, top_k), 7, dtype=ids_dtype, device="cuda")
    weights = torch.full((rows, top_k), 7.0, device="cuda")
    routed = torch.empty((tokens, top_k), dtype=torch.int32, device="cuda")
    op(logits, bias, ids, weights, routed, None, tokens, top_k, scaling, False)
    assert torch.equal(routed, ref_ids.to(torch.int32))
    assert torch.equal(ids[:tokens], ref_ids.to(ids_dtype))
    assert torch.equal(weights[:tokens], ref_w.float())
    assert bool((ids[tokens:] == -1).all()) and bool((weights[tokens:] == 0).all())
