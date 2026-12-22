# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax generation with fixed expert routes and production MegaMoE communication."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes.faked import _paired_moe as paired
from moduleperf.recipes.production import minimax_m3_1_flash_dep16_gen_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "minimax_m3_1_flash_dep16_gen_moe_faked"
QUANT = production.QUANT
ALLOW_ATTENTION_DP = True
_TARGET_NAME = "minimax_m3_1_flash_nvfp4__sm_107__dep"
RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="minimax_m3",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=f"{_TARGET_NAME}/weights.py (ExpertWeights.load_weights)",
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def _chain_provenance() -> dict[str, Any]:
    return {
        **production.chain_provenance(),
        "name": RECIPE_NAME,
        "routing_injection": "overwrite fused route_quant outputs or replace noaux_tc_op",
    }


def specialize(case: CaseSpec) -> CaseSpec:
    return paired.specialize_physical(case, production, RECIPE_NAME, _chain_provenance())


def validate(case: CaseSpec) -> None:
    production.validate(case)
    paired.validate_physical_routing(case, allow_hotspot=True)


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    return paired.build_physical(
        run, ctx, production, _chain_provenance(), modeling_path=f"{production._PKG}.moe"
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    return paired.physical_inputs(run, handle, ctx, production, "megamoe_cutedsl_nvfp4")


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    moe = handle.module
    layer = handle.state["layer"]
    ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]
    rows, top_k = ids.shape

    def route_quant(data, logits, bias, scale, factor, buffers, *args):
        # Keep the fused quantizer and its padding. Replace only the live route slots.
        moe.route_quant(data, logits, bias, scale, factor, buffers, *args)
        buffers.topk_idx_local[:rows].copy_(ids)
        buffers.topk_weights[:rows, :top_k].copy_(weights)

    launch = paired.rebind(
        moe.DepMoE._launch,
        route_quant=route_quant,
        noaux_tc_op=lambda *_: (weights, ids),
    )
    return production.chain(
        handle, inputs, launch=partial(launch, layer, allow_fused=True, gate_ready=None)
    )


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    return (ChainStage("generation", chain(handle, inputs)),)
