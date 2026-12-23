# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time contract for static expert replicas on two or four GB300 trays."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


def replica_assignments(ranks: int) -> list[int]:
    """Return the expert ids in global slot order for the fixed two-copy ring."""
    local = 256 // ranks
    return [
        expert
        for rank in range(ranks)
        for owner in (rank, (rank - 1) % ranks)
        for expert in range(owner * local, (owner + 1) * local)
    ]


def placement_refusal(
    config: ModelConfig, args: TorchLlmArgs, layout: tuple[int, int, bool, int, int]
) -> str | None:
    """Return the unmet placement requirement, or None when the placement is executable."""
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    # The initial preference lookup has the serving arguments but the loader
    # only attaches the resolved placement to ModelConfig for the second pass.
    lb = config.moe_load_balancer
    if lb is None:
        lb = args.moe_config.load_balancer
    if lb is None:
        return None
    if not isinstance(lb, MoeLoadBalancerConfig):
        return "moe_config.load_balancer (unset or a fixed static expert placement)"
    if lb.mode != "standard" or lb.layer_updates_per_iter or lb.warmup_placement is not None:
        return "Ergo supports only fixed static expert slots, without placement updates or warmup swaps"
    if layout not in ((8, 2, False, 1, 8), (16, 4, False, 1, 16)):
        return "static expert replicas require attention TP8 or TP16 with matching EP on four-GPU trays"
    cfg = config.pretrained_config.to_dict()
    if (
        cfg.get("num_experts"),
        cfg.get("num_experts_per_tok"),
        cfg.get("moe_intermediate_size"),
    ) != (256, 8, 4096):
        return (
            "static expert replicas require 256 experts, top-8 routing and intermediate size 4096"
        )
    if lb.num_slots != 512:
        return f"static expert replicas require 512 slots, got {lb.num_slots}"
    if cfg.get("num_dense_blocks") != 1 or cfg.get("num_hidden_layers") != 64:
        return "static expert replicas require one dense layer followed by 63 routed layers"
    assignments = lb.initial_global_assignments
    if assignments is None:
        return None
    layers = range(1, 64)
    expected = replica_assignments(layout[0])
    if set(assignments) != set(layers) or any(assignments[i] != expected for i in layers):
        return "each routed layer must place this rank's own experts before its left neighbor's experts"
    return None
