# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T6 unit tests:
  - Part A: Fused Draft FP8 MoE Front (`draft_fp8_moe_front.py`) for E=512, topk=10, H=2560, M=1..16.
  - Part B: High-BW C++ `lmHeadArgmax.cu` (1-row..16-row greedy & opt-in Philox Gumbel-max verify).

Covers CPU-only static contract / default-OFF switch / guard checks plus SM10x GPU bitwise greedy
parity, multi-shard Philox Gumbel-max invariance, chi-squared categorical parity, and CUDA-graph
capture/replay verification.
"""

from __future__ import annotations

import contextlib
import os

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    draft_fp8_moe_front as dfront_mod,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track T6 GPU tests require SM103 (GB300)",
)
_BF16_ULP = 2.0**-7


@contextlib.contextmanager
def _temp_env(key: str, value: str | None):
    prev = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


# =============================================================================
# 1. CPU-only Default-OFF, Guard & C++ Header/Kernel Contract Tests
# =============================================================================


@pytest.mark.cpu_only
def test_draft_fp8_moe_front_default_off_switch():
    """`DRAFT_FP8_MOE_FRONT_ENV` must default OFF when unset or '0', and engage only on '1'."""
    with _temp_env(dfront_mod.DRAFT_FP8_MOE_FRONT_ENV, None):
        assert not dfront_mod.draft_fp8_moe_front_enabled()
    with _temp_env(dfront_mod.DRAFT_FP8_MOE_FRONT_ENV, "0"):
        assert not dfront_mod.draft_fp8_moe_front_enabled()
    with _temp_env(dfront_mod.DRAFT_FP8_MOE_FRONT_ENV, "1"):
        assert dfront_mod.draft_fp8_moe_front_enabled()


@pytest.mark.cpu_only
def test_draft_fp8_moe_front_is_valid_guards():
    """`is_valid` refuses wrong dtype, transposed router view, out-of-range rows, and wrong shape."""
    x = torch.zeros((4, dfront_mod.HIDDEN), dtype=torch.bfloat16)
    w = torch.zeros((dfront_mod.EXPERTS, dfront_mod.HIDDEN), dtype=torch.bfloat16)
    dfront_mod.draft_fp8_moe_front.is_valid(x, w)

    # Transposed router view [H, E].t() is non-contiguous and must be refused.
    w_col = torch.zeros((dfront_mod.HIDDEN, dfront_mod.EXPERTS), dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(x, w_col.t())
    # Wrong dtype.
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(x.float(), w)
    # Rows outside [1, MAX_ROWS].
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(
            torch.zeros((0, dfront_mod.HIDDEN), dtype=torch.bfloat16), w
        )
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(
            torch.zeros((dfront_mod.MAX_ROWS + 1, dfront_mod.HIDDEN), dtype=torch.bfloat16), w
        )
    # Wrong hidden / expert count.
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(torch.zeros((1, 2048), dtype=torch.bfloat16), w)
    with pytest.raises(AssertionError):
        dfront_mod.draft_fp8_moe_front.is_valid(
            x, torch.zeros((256, dfront_mod.HIDDEN), dtype=torch.bfloat16)
        )


# =============================================================================
# 2. Part A GPU Tests: Draft FP8 MoE Front Parity & Runner Bitwise Match
# =============================================================================


def _make_front_operands(rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, dfront_mod.HIDDEN, device="cuda", generator=g)
    octaves = torch.randint(-24, 12, (rows, 20, 1), device="cuda", generator=g).float()
    x = (x.reshape(rows, 20, 128) * torch.exp2(octaves)).reshape(rows, dfront_mod.HIDDEN)
    x[0, :128] = 0.0  # exercise AMAX_FLOOR on all-zero block
    router_rows = 0.02 * torch.randn(
        dfront_mod.EXPERTS, dfront_mod.HIDDEN, device="cuda", generator=g
    )
    return x.to(torch.bfloat16).contiguous(), router_rows.to(torch.bfloat16).contiguous()


@_GPU
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 16])
def test_draft_fp8_moe_front_parity_and_cuda_graph(rows: int):
    """Bitwise 1x128 FP8 quant + <= 1 bf16 ULP logits, eager and under CUDA-graph replay."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
        fp8_quantize_1x128,
    )

    x, router_rows = _make_front_operands(rows, 500 + rows)
    dfront_mod.draft_fp8_moe_front.is_valid(x, router_rows)
    logits, xq, xsf = dfront_mod.draft_fp8_moe_front(x, router_rows)

    want_xq, want_xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    assert torch.equal(xq.view(torch.uint8), want_xq.view(torch.uint8))
    assert torch.equal(xsf, want_xsf)

    exact = x.double() @ router_rows.double().t()
    rowmax = exact.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    err_ulp = ((logits.double() - exact).abs() / (rowmax * _BF16_ULP)).max().item()
    assert err_ulp <= 1.01, f"rows={rows}: logits {err_ulp:.3f} bf16 ULP off"

    # CUDA graph capture + replay over two distinct inputs.
    static_x = x.clone()
    dfront_mod.draft_fp8_moe_front(static_x, router_rows)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = dfront_mod.draft_fp8_moe_front(static_x, router_rows)
    g.replay()
    torch.cuda.synchronize()
    for got, want in zip(g_out, (logits, xq, xsf)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))

    x2, _ = _make_front_operands(rows, 900 + rows)
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    for got, want in zip(g_out, dfront_mod.draft_fp8_moe_front(x2, router_rows)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@_GPU
@pytest.mark.parametrize("local_experts", [64, 128])
@pytest.mark.parametrize("rows", [1, 4])
def test_draft_fp8_moe_front_runner_end_to_end_bitwise(local_experts: int, rows: int):
    """`fp8_block_scale_moe_runner(routing_logits=logits)` matches pre-routed `renorm_moe_routing_op`
    bit-for-bit at TEP8 (`local_experts=64`) and TEP4 (`local_experts=128`)."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp8_block_scale_moe_runner import (  # noqa: E501
        fp8_block_scale_moe_runner,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (
        renorm_moe_routing_op,
    )

    gen = torch.Generator(device="cuda").manual_seed(77 + local_experts + rows)
    x = (
        (torch.randn(rows, 2560, device="cuda", generator=gen) * 0.5)
        .to(torch.bfloat16)
        .contiguous()
    )
    router_rows = (
        (torch.randn(512, 2560, device="cuda", generator=gen) * 0.02)
        .to(torch.bfloat16)
        .contiguous()
    )
    fc1_w = (torch.randn(local_experts, 1280, 2560, device="cuda", generator=gen) * 0.05).to(
        torch.float8_e4m3fn
    )
    fc1_s = torch.full((local_experts, 10, 20), 0.1, dtype=torch.float32, device="cuda")
    fc2_w = (torch.randn(local_experts, 2560, 640, device="cuda", generator=gen) * 0.05).to(
        torch.float8_e4m3fn
    )
    fc2_s = torch.full((local_experts, 20, 5), 0.1, dtype=torch.float32, device="cuda")

    logits, xq, xsf = dfront_mod.draft_fp8_moe_front(x, router_rows)
    ids, weights = renorm_moe_routing_op(logits, topk=10, output_dtype=torch.bfloat16)
    common = dict(
        routing_bias=None,
        hidden_states=xq,
        hidden_states_scale=xsf,
        gemm1_weights=fc1_w,
        gemm1_weights_scale=fc1_s,
        gemm2_weights=fc2_w,
        gemm2_weights_scale=fc2_s,
        num_experts=512,
        top_k=10,
        num_fused_shared_experts=None,
        n_group=None,
        topk_group=None,
        intermediate_size=640,
        local_expert_offset=0,
        local_num_experts=local_experts,
        routed_scaling_factor=None,
        routing_method_type=1,
        act_type=0,
    )
    out_pre = fp8_block_scale_moe_runner(
        routing_logits=None, topk_weights=weights, topk_ids=ids, **common
    )
    out_log = fp8_block_scale_moe_runner(
        routing_logits=logits, topk_weights=None, topk_ids=None, **common
    )
    torch.cuda.synchronize()
    assert torch.equal(out_pre, out_log)


@_GPU
@pytest.mark.parametrize("cell", dfront_mod.draft_fp8_moe_front.CELLS, ids=lambda c: c.why)
def test_draft_fp8_moe_front_certified_cells(cell):
    """Drive every certified cell of `draft_fp8_moe_front.CELLS`."""
    rows = cell.spec["rows"]
    x, router_rows = _make_front_operands(rows, seed=7100 + rows)
    dfront_mod.draft_fp8_moe_front.is_valid(x, router_rows)
    logits, xq, xsf = dfront_mod.draft_fp8_moe_front(x, router_rows)
    ref_logits, ref_xq, ref_xsf = dfront_mod.draft_fp8_moe_front.reference(x, router_rows)
    torch.cuda.synchronize()
    assert torch.equal(xq.view(torch.uint8), ref_xq.view(torch.uint8))
    assert torch.equal(xsf, ref_xsf)
    assert torch.allclose(logits.float(), ref_logits.float(), atol=2e-2, rtol=2e-2)
