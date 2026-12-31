# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE router of a decode step as one launch that also stages the step's routes for MegaMoE.

`router_chain_stage` returns the FP32 router logits of `x` from the staged router chain (`kernels/m31_router_chain`,
reached through the MegaMoE backend's `m31_router_chain_stage` hook). The chain also writes the forward's expert ids
and weights, with padding rows as -1 / 0, into the launch bucket's staging buffers, so the scheduler's route stage
launches nothing. It returns None, launching nothing, when the gate GEMM and the stock route stage must run: the chain
takes only a forward whose fused-communication scheduler runs one chunk over exactly `x`'s rows.

`stage_plan` decides at load whether a layer may take the chain: the backend offers the hook, the scheduler is the
fused-communication one, the routing is single-group MiniMax-M3 with FP32 output, and there is no load balancer. Per
call, a row-count mismatch or a route rewriter (route capture, expert statistics, a route-rewriting layer-wise
calibrator) keeps the stock routing.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import torch

from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.moe.fused_moe.moe_scheduler import FusedCommMoEScheduler
from tensorrt_llm._torch.moe.fused_moe.routing import MiniMaxM3MoeRoutingMethod
from tensorrt_llm._torch.route_capture import get_active_route_capture
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator

from .kernels import m31_router_chain

stage_ready = m31_router_chain.stage_ready
stage_early_release = m31_router_chain.stage_early_release


class StagePlan(NamedTuple):
    """A layer's staged router chain: the MegaMoE backend's hook (staging with its own live-row word and expert
    placement) and the routing method."""

    stage: Any
    routing_method: MiniMaxM3MoeRoutingMethod


def _routes_rewritten() -> bool:
    """Whether an engine feature rewrites or records this forward's routes, so they must come from the stock routing."""
    if get_active_route_capture() is not None or ExpertStatistic.expert_statistic_obj is not None:
        return True
    return getattr(getattr(get_calibrator(), "mode", None), "name", "NONE") in ("COLLECT", "REPLAY")


def stage_plan(experts: Any) -> Optional[StagePlan]:
    """The layer's `StagePlan`, or None where the layer keeps the gate GEMM and the scheduler's route stage."""
    backend = getattr(experts, "backend", None)
    stage = getattr(backend, "m31_router_chain_stage", None)
    if stage is None or getattr(backend, "m31_route_stage", None) is None:
        return None
    if not isinstance(getattr(experts, "scheduler", None), FusedCommMoEScheduler):
        return None
    if getattr(experts, "layer_load_balancer", None):
        return None
    rm = experts.routing_method
    impl = getattr(rm, "routing_impl", None)
    if (
        not isinstance(rm, MiniMaxM3MoeRoutingMethod)
        or rm.output_dtype != torch.float32
        or impl is None
        or not getattr(impl, "is_fused", True)
        or impl.n_group != 1
        or impl.topk_group != 1
    ):
        return None
    return StagePlan(stage, rm)


def router_chain_stage(
    experts: Any,
    plan: StagePlan,
    x: torch.Tensor,
    gate: Any,
    all_rank_num_tokens,
) -> Optional[torch.Tensor]:
    """The FP32 router logits of `x` from the staged router chain, or None (module docstring)."""
    split_weight = gate.split_weight
    if split_weight is None or x.dim() != 2 or x.dtype != torch.bfloat16 or _routes_rewritten():
        return None
    rows = int(x.shape[0])
    if all_rank_num_tokens:
        num_tokens = int(all_rank_num_tokens[experts.mapping.moe_ep_rank])
        chunk_max = max(int(v) for v in all_rank_num_tokens)
    else:
        num_tokens = chunk_max = rows
    if num_tokens <= 0 or num_tokens != rows or chunk_max > experts.moe_max_num_tokens:
        return None
    rm = plan.routing_method
    bias = rm.e_score_correction_bias
    if not isinstance(bias, torch.Tensor):
        return None
    return plan.stage(
        x,
        split_weight,
        bias,
        int(rm.top_k),
        float(rm.routing_impl.routed_scaling_factor),
        chunk_max if all_rank_num_tokens else None,
        x.dtype,
    )
