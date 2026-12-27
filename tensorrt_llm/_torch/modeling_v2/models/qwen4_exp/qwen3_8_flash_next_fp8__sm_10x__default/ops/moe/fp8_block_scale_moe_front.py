# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The logits-routed FP8 block-scale MoE decode call through this ModelCore's one-launch decode
routing (`native_ops.fp8_block_scale_moe_front`), at the tactic the family runner
`models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner__cached_dispatch.py` would choose."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp8_block_scale_moe_runner__cached_dispatch import (  # noqa: E501
    _dispatch,
)

from ... import native_ops


def fp8_block_scale_moe_front(
    routing_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routing_method_type: int,
    tune_max_num_tokens: int = 8192,
    use_dp: bool = False,
) -> Optional[Callable[[Optional[torch.Tensor]], torch.Tensor]]:
    """The logits-routed runner call through this target's one-launch decode routing
    (`native_ops.fp8_block_scale_moe_front`, Renormalize bitwise the runner's) at the tactic the
    custom op would choose. Returns a callable taking the bf16 hidden states (then also quantized
    into `hidden_states` / `hidden_states_scale`, bitwise `fp8_quantize_1x128`) or None; returns
    None while the AutoTuner tunes or captures (the caller makes the plain call)."""
    inputs = [
        routing_logits,
        None,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        None,
        None,
    ]
    geometry = (
        num_experts,
        top_k,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routing_method_type,
        0,
        None,
        tune_max_num_tokens,
        use_dp,
    )
    chosen = _dispatch(geometry, inputs)
    if chosen is None:
        return None
    runner, tactic = chosen
    tactic = [int(v) for v in tactic]
    if len(tactic) != 2 or tactic[0] <= 0 or tactic[1] < 0:
        return None

    def call(hidden_states_bf16: Optional[torch.Tensor]) -> torch.Tensor:
        return native_ops.fp8_block_scale_moe_front(
            routing_logits,
            hidden_states_bf16,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            num_experts,
            top_k,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routing_method_type,
            tactic[0],
            tactic[1],
        )

    return call
