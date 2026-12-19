# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check when DeepseekV4Gate defers the router GEMM on SM103."""

import pytest
import torch
from _torch.moe.models.deepseek_v41.routing.dsv4_router_test_utils import (
    HIDDEN_SIZE,
    NUM_EXPERTS,
    ROUTED_SCALING_FACTOR,
    TOP_K,
    _make_inputs,
)

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="Requires SM103 (GB300) and CuTe DSL",
)


@torch.inference_mode()
def test_deepseek_v4_gate_defers_to_fused_router_quant(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepseekV4Gate.forward emits DeferredRouterGemm for eligible SM103 batches and runs V4."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4Gate
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    num_tokens = frq.FUSED_ROUTER_MIN_ROWS
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=53)
    gate = DeepseekV4Gate(
        hidden_size=HIDDEN_SIZE,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        is_hashed=False,
        dtype=torch.bfloat16,
    ).to("cuda")
    gate.weight.copy_(weight)
    assert gate.e_score_correction_bias is not None
    gate.e_score_correction_bias.copy_(bias)

    # Eligible SM103 prefill with partials=True defers GEMM; partials=False, defer=False,
    # small M, and autotuner tuning mode must not defer (preventing multi-rank collective skew).
    deferred = gate(x, partials=True)
    assert isinstance(deferred, frq.DeferredRouterGemm)
    assert isinstance(gate(x, partials=False), torch.Tensor)
    assert isinstance(gate(x, partials=True, defer=False), torch.Tensor)
    assert isinstance(gate(x[:4096].contiguous(), partials=True), torch.Tensor)
    with monkeypatch.context() as mp:
        mp.setattr(AutoTuner.get(), "is_tuning_mode", True)
        assert isinstance(gate(x, partials=True), torch.Tensor)

    # Slicing as FusedCommMoEScheduler does preserves the view and executes FusedRouterV4.
    calls: list[bool] = []
    orig_fused = frq.fused_router_gemm_quant_route

    def _spy(*args, **kwargs):
        ran = orig_fused(*args, **kwargs)
        calls.append(ran)
        return ran

    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", _spy)
    dsv4_route_nvfp4_quant(
        deferred[:num_tokens],
        gate.e_score_correction_bias,
        x[:num_tokens],
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    assert calls == [True]
