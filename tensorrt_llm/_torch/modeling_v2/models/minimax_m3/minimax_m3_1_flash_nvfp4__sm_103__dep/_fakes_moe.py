# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the MoE ops in this target's csrc/ (routeStageOp.cpp)."""

import torch


def _route_stage_fake(
    scores,
    bias,
    staged_ids,
    staged_weights,
    routed_ids,
    live_row_word,
    num_tokens,
    topk,
    routed_scaling_factor,
    enable_pdl,
):
    """minimax_m31_dep_route_stage writes its staging and routed-id tensors in place and returns nothing."""
    return None


def register(ns: str) -> None:
    """Register the fakes of this module's ops in the torch namespace ``ns``."""
    torch.library.register_fake(f"{ns}::minimax_m31_dep_route_stage")(_route_stage_fake)
