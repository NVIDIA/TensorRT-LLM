# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time contract for expert replicas on two or four GB300 trays."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


def replica_assignments(ranks: int, replicas: int) -> list[int]:
    """Return the expert ids in global slot order when each rank holds its own expert window
    and then the last `replicas` experts of its left neighbor's window."""
    local = 256 // ranks
    slots = []
    for rank in range(ranks):
        end = ((rank - 1) % ranks + 1) * local
        slots += [*range(rank * local, (rank + 1) * local), *range(end - replicas, end)]
    return slots


def placement_refusal(
    config: ModelConfig,
    args: TorchLlmArgs,
    layout: tuple[int, int, bool, int, int],
    online_worker: bool,
) -> str | None:
    """Return the unmet placement requirement, or None when the placement is executable;
    `online_worker` says whether the deployment can move online replicas."""
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    # The initial preference lookup has the serving arguments but the loader
    # only attaches the resolved placement to ModelConfig for the second pass.
    lb = config.moe_load_balancer
    if lb is None:
        lb = args.moe_config.load_balancer
    if lb is None:
        return None
    if not isinstance(lb, MoeLoadBalancerConfig):
        return "moe_config.load_balancer (unset, or standard EPLB with static or online replicas)"
    if lb.mode != "standard" or lb.warmup_placement is not None:
        return "Ergo supports standard expert replicas without warmup placement swaps"
    cfg = config.pretrained_config.to_dict()
    if (
        cfg.get("num_experts"),
        cfg.get("num_experts_per_tok"),
        cfg.get("moe_intermediate_size"),
    ) != (256, 8, 4096):
        return "expert replicas require 256 experts, top-8 routing and intermediate size 4096"
    if cfg.get("num_dense_blocks") != 1 or cfg.get("num_hidden_layers") != 64:
        return "expert replicas require one dense layer followed by 63 routed layers"
    ranks = layout[4]
    local = 256 // ranks
    if lb.layer_updates_per_iter:
        if not online_worker:
            return (
                "online expert replicas (layer_updates_per_iter > 0) require the overlap scheduler "
                "and MPI outside deterministic mode, on TP16 or on the paged TP8 generation worker "
                "with CUDA graphs and programmatic dependent launch"
            )
        slots = lb.num_slots or 0
        replicas = slots // ranks - local
        # The expert kernel takes an even slot count, and a full ring leaves no replica to move.
        if slots % ranks or not (0 < replicas < local and replicas % 2 == 0):
            return (
                f"online expert replicas require num_slots of 256 plus {ranks} times an even "
                f"replica count per rank below {local}, got {lb.num_slots}"
            )
    else:
        if layout not in ((8, 2, False, 1, 8), (16, 4, False, 1, 16)):
            return "static expert replicas require attention TP8 or TP16 with matching EP on four-GPU trays"
        if lb.num_slots != 512:
            return f"static expert replicas require 512 slots, got {lb.num_slots}"
        replicas = local
    assignments = lb.initial_global_assignments
    if assignments is None:
        return None
    layers = range(1, 64)
    expected = replica_assignments(ranks, replicas)
    if set(assignments) != set(layers) or any(assignments[i] != expected for i in layers):
        return (
            "each routed layer must place this rank's own experts before the last replicated "
            "experts of its left neighbor's window"
        )
    return None
