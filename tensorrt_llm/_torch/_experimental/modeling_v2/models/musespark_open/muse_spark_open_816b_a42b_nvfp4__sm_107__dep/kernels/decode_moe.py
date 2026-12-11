# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_decode_moe`` and its refinements: re-class every layer's MoE with ``moe.DepDecodeMoE``.

Construction-time; agreed over the TP group (``dispatch.agreed_install``): every rank checks
its layers, the outcome is agreed, and only then are the modules re-classed.
``dep_cute_experts`` (``install_cute_experts``) installs after the weights load, the same way.
"""

from __future__ import annotations

import torch

from tensorrt_llm.logger import logger

from .. import dispatch as _dispatch
from .. import moe as _moe

#: What ``dep_cute_experts``'s build may raise on one rank only, agreed over the attention-DP
#: ranks: its refusals (``ValueError``) and a failing compile (``RuntimeError``), both before any
#: layer holds an op.
_CUTE_INSTALL_REFUSALS = (ValueError, RuntimeError)


def install(text_model, mapping, plan: "_dispatch.Plan") -> "_moe.DepMoeConfig":
    """Re-class every layer's MoE; returns the ``DepMoeConfig`` every layer's MoE holds.

    Raises:
        ValueError: on every rank alike when some rank refuses.
    """
    _dispatch.agreed_install(mapping, lambda: _moe.check(text_model), (ValueError,))
    router_stream = None
    if plan.enabled("dep_router_overlap"):
        # One side stream for every layer: the layers' MoE calls run one after another.
        router_stream = torch.cuda.Stream(device=torch.cuda.current_device())
    router_feed = plan.enabled("dep_router_feed")
    if router_feed:
        from .. import router_feed as _router_feed

        _dispatch.agreed_install(mapping, lambda: _router_feed.check(text_model), (ValueError,))
    config = _moe.DepMoeConfig(
        expert_quant=plan.enabled("dep_expert_quant"),
        finalize_into_combine=plan.enabled("dep_finalize_into_combine"),
        router_stream=router_stream,
        finalize_skip_pad=plan.enabled("dep_finalize_skip_pad"),
        router_feed=router_feed,
    )
    layers = _moe.install(text_model, config)
    plan.installed("dep_decode_moe", True)
    if router_stream is not None:
        plan.installed("dep_router_overlap", True)
    if config.finalize_skip_pad:
        plan.installed("dep_finalize_skip_pad", True)
    if router_feed:
        _router_feed.install(text_model)
        plan.installed("dep_router_feed", True)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_decode_moe: the decode MoE calls of {len(layers)} layers run "
            "the target sequence over the one-sided all-to-all (NVFP4 layers; the BF16 layers "
            f"run the built-in call); fused pre-expert NVFP4 quantization {config.expert_quant}, "
            f"finalize into the combine payload {config.finalize_into_combine}, router on a side "
            f"stream beside the pool {router_stream is not None}, padding rows skipped in the "
            f"finalize {config.finalize_skip_pad}, router fed FP32 by the residual join "
            f"{config.router_feed}"
        )
    return config


def install_cute_experts(
    text_model, mapping, plan: "_dispatch.Plan", config: "_moe.DepMoeConfig", compute_capability
):
    """``dep_cute_experts`` after the weights load: build and compile an op per NVFP4 layer on
    every rank, agree on the outcome over the attention-DP ranks, then hand each layer its op
    and turn the config's switch on; returns the layers. A refusal raises on every rank alike
    (the knob set the lever on).

    Raises:
        ValueError: on every rank alike when some rank refuses or cannot compile.
    """
    from .. import cute_experts as _cute

    pdl = plan.enabled("dep_cute_pdl")
    handoff = plan.enabled("dep_cute_handoff")
    ops, skipped = _dispatch.agreed_install(
        mapping,
        lambda: _cute.build(text_model, compute_capability, pdl=pdl, handoff=handoff),
        _CUTE_INSTALL_REFUSALS,
    )
    layers = _cute.install(ops)
    config.cute_experts = True
    plan.installed("dep_cute_experts", True)
    if pdl:
        plan.installed("dep_cute_pdl", True)
    if handoff:
        plan.installed("dep_cute_handoff", True)
    if plan.rank0:
        fc1, fc2 = _cute.TACTICS[0][1:]
        logger.info(
            f"{_dispatch.TAG} dep_cute_experts: the decode expert calls of {len(layers)} NVFP4 "
            f"layers run on the CuTe DSL grouped GEMMs at tile {_cute.TILE} (FC1 {fc1}, FC2 {fc2}; "
            "bitwise the built-in expert op); built-in expert call kept for layers "
            f"{sorted(skipped)}: {sorted(set(skipped.values()))}; dep_cute_pdl "
            f"{'on' if pdl else 'off'}, dep_cute_handoff {'on' if handoff else 'off'}"
        )
    return layers
