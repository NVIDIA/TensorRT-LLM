# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM103 2-CTA CuTe-DSL FusedRouterV4 (accuracy, CUDA Graph PDL replay, fallback)."""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import shared_activation_buffers
from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="Requires SM103 (GB300) and CuTe DSL",
)

NUM_EXPERTS = frq.FUSED_ROUTER_NUM_EXPERTS
HIDDEN_SIZE = frq.FUSED_ROUTER_HIDDEN_SIZE
TOP_K = 6
ROUTED_SCALING_FACTOR = 2.5


def _make_inputs(num_tokens: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(num_tokens, HIDDEN_SIZE, device="cuda", generator=gen) * 0.5).bfloat16()
    weight = (torch.randn(NUM_EXPERTS, HIDDEN_SIZE, device="cuda", generator=gen) * 0.1).bfloat16()
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.25
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], dtype=torch.float32, device="cuda")
    return x, weight, bias, global_scale


def _stock_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.trtllm.dsv3_router_gemm_op(x, weight.t(), bias=None, out_dtype=torch.float32)


def _assert_routing_close(
    got_ids: torch.Tensor,
    got_weights: torch.Tensor,
    want_ids: torch.Tensor,
    want_weights: torch.Tensor,
    weights_dtype: torch.dtype,
) -> None:
    # tcgen05 MMA accumulates BF16->FP32 in a different K order than cuBLASLt (~1e-5 logit delta),
    # which can only swap picks on near-tied experts; verify overwhelming ID parity and close weights.
    exact_rows = (got_ids == want_ids).all(dim=1)
    assert exact_rows.float().mean().item() >= 0.995
    atol = 2e-2 if weights_dtype == torch.bfloat16 else 2e-5
    rtol = 1e-2 if weights_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(
        got_weights[exact_rows], want_weights[exact_rows], atol=atol, rtol=rtol
    )


@pytest.mark.parametrize(
    "num_tokens,bucket_rows,weights_dtype,with_staged_mxfp8_count",
    [
        # Exact threshold & 256-row multiple (32 clusters), unstaged FP32 weights.
        (8192, 8192, torch.float32, False),
        # Non-256 multiple (partial last CTA + empty peer CTA + host tail clear), staged int64,
        # slot remap, warmup route counters, and MXFP8 shared-expert quantization.
        (8300, 8704, torch.float32, True),
        # Multi-wave persistent grid (>74 clusters = 18,944 rows), BF16 weights.
        (20480, 20480, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_fused_router_quant_parity_with_stock(
    num_tokens, bucket_rows, weights_dtype, with_staged_mxfp8_count, monkeypatch
):
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=num_tokens)
    stock_logits = _stock_logits(x, weight)

    calls = []
    orig_fused = frq.fused_router_gemm_quant_route

    def _spy(*args, **kwargs):
        ran = orig_fused(*args, **kwargs)
        calls.append(ran)
        return ran

    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", _spy)

    if with_staged_mxfp8_count:
        perm = torch.randperm(NUM_EXPERTS, dtype=torch.int32, device="cuda")

        def _alloc_bundle():
            staged = (
                torch.full((bucket_rows, TOP_K), 77, dtype=torch.int64, device="cuda"),
                torch.full((bucket_rows, TOP_K), 9.0, dtype=weights_dtype, device="cuda"),
                torch.empty((bucket_rows, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
                torch.empty((bucket_rows, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
            )
            x_fp8 = torch.empty(
                (bucket_rows, HIDDEN_SIZE), dtype=torch.float8_e4m3fn, device="cuda"
            )
            x_sf8 = torch.zeros(
                ((bucket_rows + 127) // 128 * 128 * HIDDEN_SIZE // 32,),
                dtype=torch.uint8,
                device="cuda",
            )
            hist = torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device="cuda")
            flag = torch.ones((1,), dtype=torch.int32, device="cuda")
            bound = torch.tensor([num_tokens - 10], dtype=torch.int32, device="cuda")
            mask = torch.ones((num_tokens,), dtype=torch.int8, device="cuda")
            mask[::17] = 0
            return staged, (x_fp8, x_sf8), (hist, flag, bound, mask, 0)

        got_staged, got_mxfp8, got_counters = _alloc_bundle()
        ref_staged, ref_mxfp8, ref_counters = _alloc_bundle()

        got_ids, got_w, got_fp4, got_sf, got_tables = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x, weight),
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
            staged=got_staged,
            slot_of_expert=perm,
            counters=got_counters,
            mxfp8=got_mxfp8,
        )
        assert calls == [True]
        assert got_tables is None

        ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
            stock_logits,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
            staged=ref_staged,
            slot_of_expert=perm,
            counters=ref_counters,
            mxfp8=ref_mxfp8,
        )

        # Quantization outputs are 100% bitwise identical.
        torch.testing.assert_close(got_fp4, ref_fp4, atol=0, rtol=0)
        torch.testing.assert_close(got_sf, ref_sf, atol=0, rtol=0)
        torch.testing.assert_close(
            got_mxfp8[0][:num_tokens].view(torch.uint8),
            ref_mxfp8[0][:num_tokens].view(torch.uint8),
            atol=0,
            rtol=0,
        )
        valid_sf8_bytes = ((num_tokens + 127) // 128) * 128 * (HIDDEN_SIZE // 32)
        torch.testing.assert_close(
            got_mxfp8[1][:valid_sf8_bytes], ref_mxfp8[1][:valid_sf8_bytes], atol=0, rtol=0
        )

        # Routing parity, remapped staged IDs, tail clearing, and route counters.
        _assert_routing_close(got_ids, got_w, ref_ids, ref_w, weights_dtype)
        expected_slots = torch.index_select(perm, 0, got_ids.reshape(-1)).view(num_tokens, TOP_K)
        torch.testing.assert_close(got_staged[0][:num_tokens], expected_slots.to(torch.int64))
        assert (got_staged[0][num_tokens:] == -1).all()
        assert (got_staged[1][num_tokens:] == 0.0).all()
        # Verify counter histogram matches counted rows of got_ids exactly.
        counted_mask = got_counters[3].bool()
        counted_mask[num_tokens - 10 :] = False
        expected_hist = torch.bincount(
            got_ids[counted_mask].reshape(-1).long(), minlength=NUM_EXPERTS
        ).to(torch.int32)
        torch.testing.assert_close(got_counters[0], expected_hist, atol=0, rtol=0)
    else:
        got_ids, got_w, got_fp4, got_sf, got_tables = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x, weight),
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
        )
        assert calls == [True]
        assert got_tables is None

        ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
            stock_logits,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
        )
        torch.testing.assert_close(got_fp4, ref_fp4, atol=0, rtol=0)
        torch.testing.assert_close(got_sf, ref_sf, atol=0, rtol=0)
        _assert_routing_close(got_ids, got_w, ref_ids, ref_w, weights_dtype)


@torch.inference_mode()
def test_fused_router_quant_cuda_graph_replay_pdl_no_deadlock():
    """Back-to-back CUDA Graph replay at >74 clusters with producer/consumer kernels under PDL.

    Guards against 2-CTA TMEM/PDL resource deadlocks and pre-wait stale reads when captured with
    adjacent producer and consumer kernels on the same stream.
    """
    num_tokens = 20480  # 80 clusters > 74 SM103 single-wave cap (persistent loop).
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=42)
    x_next, _, bias_next, _ = _make_inputs(num_tokens, seed=99)
    x_src = x.clone()
    bias_src = bias.clone()

    staged = (
        torch.full((num_tokens, TOP_K), -1, dtype=torch.int64, device="cuda"),
        torch.zeros((num_tokens, TOP_K), dtype=torch.float32, device="cuda"),
        torch.empty((num_tokens, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((num_tokens, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
    )
    x_fp8, x_sf8 = shared_activation_buffers(num_tokens, HIDDEN_SIZE, x.device)
    deferred = frq.DeferredRouterGemm(x, weight)

    # Warm-compile outside capture.
    dsv4_route_nvfp4_quant(
        deferred,
        bias,
        x,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=staged,
        mxfp8=(x_fp8, x_sf8),
    )
    torch.cuda.synchronize()

    # Capture producer -> FusedRouterV4 -> dependent consumer in one CUDA Graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.copy_(x_src)
        bias.copy_(bias_src)
        g_ids, g_w, g_fp4, g_sf, _ = dsv4_route_nvfp4_quant(
            deferred,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
            staged=staged,
            mxfp8=(x_fp8, x_sf8),
        )
        # Dependent consumer reads all outputs immediately after PDL launch_dependents.
        checksum = g_w.sum() + g_ids.float().sum() + g_fp4.float().sum() + g_sf.float().sum()

    # Back-to-back replays without host sync between iterations.
    for step in range(40):
        if step == 39:
            x_src.copy_(x_next)
            bias_src.copy_(bias_next)
        graph.replay()
    torch.cuda.synchronize()

    # Replayed outputs on the mutated last step must match eager reference.
    ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
        _stock_logits(x_next, weight),
        bias_next,
        x_next,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    torch.testing.assert_close(g_fp4, ref_fp4, atol=0, rtol=0)
    torch.testing.assert_close(g_sf, ref_sf, atol=0, rtol=0)
    _assert_routing_close(g_ids, g_w, ref_ids, ref_w, torch.float32)
    expected_checksum = g_w.sum() + g_ids.float().sum() + g_fp4.float().sum() + g_sf.float().sum()
    torch.testing.assert_close(checksum, expected_checksum, atol=0, rtol=0)


@torch.inference_mode()
def test_fused_router_quant_fail_closed_fallback(monkeypatch):
    """Fail-closed fallback to dsv3_router_gemm_op + DSv4RouteNvfp4QuantKernel."""
    # 1. Small M (< FUSED_ROUTER_MIN_ROWS) falls back cleanly.
    x_sm, weight, bias, global_scale = _make_inputs(128, seed=7)
    got = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_sm, weight),
        bias,
        x_sm,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    want = dsv4_route_nvfp4_quant(
        _stock_logits(x_sm, weight),
        bias,
        x_sm,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g, w in zip(got[:4], want[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)

    # 2. Routing tables + one_cluster falls back without crashing on DeferredRouterGemm.
    x_tbl = x_sm[:8].contiguous()
    got_tbl = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_tbl, weight),
        bias,
        x_tbl,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.bfloat16,
        with_routing_tables=True,
        one_cluster=True,
    )
    want_tbl = dsv4_route_nvfp4_quant(
        _stock_logits(x_tbl, weight),
        bias,
        x_tbl,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.bfloat16,
        with_routing_tables=True,
        one_cluster=True,
    )
    for g, w in zip(got_tbl[:4], want_tbl[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)
    assert (
        got_tbl[4] is not None and want_tbl[4] is not None and got_tbl[4].shape == want_tbl[4].shape
    )

    # 3. Non-SM103 GPU falls back Fail-Closed even at M >= FUSED_ROUTER_MIN_ROWS.
    x_lg, weight_lg, bias_lg, gs_lg = _make_inputs(frq.FUSED_ROUTER_MIN_ROWS, seed=11)
    monkeypatch.setattr(frq, "get_sm_version", lambda: 100)
    assert not frq.supports_fused_router_quant(x_lg, weight_lg)
    got_fb = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    want_fb = dsv4_route_nvfp4_quant(
        _stock_logits(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g, w in zip(got_fb[:4], want_fb[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)

    # 4. Uncompiled V4 specialization during CUDA Graph capture fails closed to fallback.
    monkeypatch.undo()
    monkeypatch.setattr(frq, "_V4_COMPILED_CACHE", {})
    # Pre-warm fallback kernel for this shape outside capture.
    dsv4_route_nvfp4_quant(
        _stock_logits(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    torch.cuda.synchronize()
    cap_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cap_graph):
        got_cap = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x_lg, weight_lg),
            bias_lg,
            x_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
        )
    cap_graph.replay()
    torch.cuda.synchronize()
    assert len(frq._V4_COMPILED_CACHE) == 0
    for g, w in zip(got_cap[:4], want_fb[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)
