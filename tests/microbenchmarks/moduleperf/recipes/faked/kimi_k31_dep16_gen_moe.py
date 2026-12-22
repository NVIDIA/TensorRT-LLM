# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inject fixed routes into the Kimi generation bucket without patching production."""

from __future__ import annotations

from typing import Any, Callable

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes.faked import _paired_moe as paired
from moduleperf.recipes.production import kimi_k31_dep16_gen_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "kimi_k31_dep16_gen_moe_faked"
QUANT = production.QUANT
ALLOW_ATTENTION_DP = True
_TARGET_NAME = "kimi_k31_pro_nvfp4__sm_107__dep16"
RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=f"{_TARGET_NAME}/weights.py (moe_* rows and fill_table)",
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def _chain_provenance() -> dict[str, Any]:
    return {
        **production.chain_provenance(),
        "name": RECIPE_NAME,
        "routing_injection": "copy prestaged slots into the live rows of the production bucket",
        "excluded": ["rubin_route_topk_out"],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    return paired.specialize_physical(case, production, RECIPE_NAME, _chain_provenance())


def validate(case: CaseSpec) -> None:
    production.validate(case)
    paired.validate_physical_routing(case, allow_hotspot=True)


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    return paired.build_physical(
        run, ctx, production, _chain_provenance(), modeling_path=production._MODELING
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    return paired.physical_inputs(run, handle, ctx, production, "rubin_megamoe_in_bucket")


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    m = handle.module
    ids, weights = inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]

    def force(_logits, _bias, _scale, out_ids, out_weights, *, slot_map):
        if slot_map is not None or out_ids.shape != ids.shape or out_weights.shape != weights.shape:
            raise paired.composition_mismatch(RECIPE_NAME, "expected unmapped single-bucket routes")
        out_ids.copy_(ids)
        out_weights.copy_(weights)

    route = paired.rebind(m._moe_bucket_route, rubin_route_topk_out=force)
    streams = paired.rebind(m._moe_dep_gen_streams, _moe_bucket_route=route)
    forward = paired.rebind(m.latent_moe, _moe_dep_gen_streams=streams)
    return production.chain(handle, inputs, forward=forward)


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    return (ChainStage("generation", chain(handle, inputs)),)
