# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode step of the decoder layers (`decoder`) and the pinned tactics of its MXFP8 GEMMs
(`kernels/solopt_mxfp8_pins`).

The ModelCore calls `prepare` before the base model is built, `install` after it is built, `transform_weights` once
the weights are loaded and `finalize` once they are real.
"""

from __future__ import annotations

from typing import Dict

from .. import handoff
from ..deployment import HIDDEN_SIZE, DepPlan
from . import decoder
from .kernels import m31_router_chain
from .kernels import solopt_mxfp8_pins as _pins


def prepare(plan: DepPlan) -> None:
    """Nothing is installed process-wide before the base model is built."""


def process_state():
    """The process-wide values `install` sets: the router chain's launch form and the hand-offs' GEMM."""
    return (
        (m31_router_chain, "_CLUSTER_OK"),
        (m31_router_chain, "_LANE_WEIGHTS"),
        (handoff, "_GEMM_OVERRIDE"),
    )


def install(model, plan: DepPlan) -> Dict[str, int]:
    """Install the decode-step classes, load the router chain's launch form for this world size (outside any CUDA
    graph capture) and set the GEMM the MXFP8 hand-offs run."""
    counts = decoder.install(model.model.layers)
    m31_router_chain.load(plan.world_size)
    handoff.set_gemm_override(_pins.handoff_gemm)
    return counts


def transform_weights(model, plan: DepPlan) -> Dict[str, int]:
    """Interleave the shared experts' gate_up weights, once, before `finalize`."""
    return {"gate_up_interleaved": decoder.transform_weights(model.model.layers)}


def _mxfp8_linears(layer):
    attn = layer.self_attn
    yield attn.qkv_proj
    yield attn.o_proj
    moe = layer.block_sparse_moe
    mlp = moe.shared_experts if moe is not None else layer.mlp
    if mlp is not None:
        yield getattr(mlp, "gate_up_proj", None)
        yield mlp.down_proj


def finalize(model, plan: DepPlan) -> Dict[str, int]:
    """Fix the per-layer decode sites, then pin the decode-graph GEMM on every MXFP8 projection that runs the stock or
    the hand-off MXFP8 method."""
    counts = decoder.finalize(model, HIDDEN_SIZE)
    counts["pinned_gemm"] = sum(
        1
        for layer in model.model.layers
        for linear in _mxfp8_linears(layer)
        if _pins.install(linear)
    )
    return counts
