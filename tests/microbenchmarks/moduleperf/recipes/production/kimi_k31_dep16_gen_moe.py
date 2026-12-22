# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Pro generation: the graph path with one SiTU MegaMoE bucket."""

from __future__ import annotations

import inspect
from typing import Any

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes.production import (
    ProductionCompositionMismatch,
    ProductionGeometryMismatch,
    check_composition,
    check_sm107,
    validate_dep16_generation,
)
from moduleperf.recipes.production import kimi_k31_dep16_moe as dep
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "kimi_k31_dep16_gen_moe_module"
QUANT = dep.QUANT
ALLOW_ATTENTION_DP = True
_TARGET_NAME = "kimi_k31_pro_nvfp4__sm_107__dep16"
_MODELING = dep._MODELING
RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=("generation",),
        weight_layout_source=f"{_TARGET_NAME}/weights.py (moe_* rows and fill_table)",
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)
chain = dep.chain
make_inputs = dep.make_inputs
_CALLS = (
    "megamoe_bucket",
    "_moe_latent_gemm",
    "_moe_bucket_quantize",
    "rubin_linear",
    "_moe_bucket_route",
    "_moe_bucket_launch",
    "_moe_latent_gemm",
    "flashinfer_rmsnorm",
    "_moe_shared",
)


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_MODELING}.latent_moe -> _moe_dep_gen_streams",
        "runtime": "rubin_megamoe_workspace",
        "calls": list(_CALLS),
        "kernel": "rubin_megamoe_in_bucket",
        "excluded": [],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    return dep.kimi.specialize_context(
        case, RECIPE_NAME, dep._TARGET_PATH, chain_provenance(), role="generation"
    )


def validate(case: CaseSpec) -> None:
    validate_dep16_generation(case, (512, 768))


def _check_target(modeling: Any) -> dict[str, Any]:
    geometry = dep.kimi._check_geometry(modeling, 16, 16)
    if not modeling._ATTENTION_DP or modeling._HELIX_CP != 1:
        raise ProductionGeometryMismatch("expected DEP16 without CP")
    if modeling._CONSTANTS["generation"]["moe_backend"] != "megamoe_cutedsl" or not all(
        modeling._moe_bucket_rows(rows) for rows in (512, 768)
    ):
        raise ProductionCompositionMismatch(
            "expected generation MegaMoE with direct bucket routing"
        )
    for fn, calls in (
        (modeling.latent_moe, ("_moe_dep_gen_streams",)),
        (modeling._build_runtime, ("rubin_megamoe_workspace",)),
        (modeling._moe_dep_gen_streams, _CALLS),
        (modeling._moe_bucket_quantize, ("rubin_megamoe_quantize",)),
        (modeling._moe_bucket_route, ("rubin_route_topk_out",)),
        (modeling._moe_bucket_launch, ("rubin_megamoe_in_bucket",)),
    ):
        check_composition(RECIPE_NAME, fn.__name__, inspect.getsource(fn), calls)
    return geometry


def _workspace(
    rt: Any, ctx: RunContext, geometry: dict[str, Any], d: Any, max_rows: int
) -> dict[str, Any]:
    ws = rt.megamoe
    if ws is None or rt.a2a is not None:
        raise ProductionCompositionMismatch("DEP16 generation requires MegaMoE, not context A2A")
    expected = {
        "ep_rank": ctx.rank,
        "ep_size": 16,
        "num_local_experts": d.local_experts,
        "hidden": d.latent,
        "intermediate": d.moe_inter,
        "top_k": geometry["num_experts_per_token"],
        "situ": (4.0, 25.0),
        "adaptive_route_experts": 0,
    }
    if ws.chunk_tokens < max_rows or any(getattr(ws, k) != v for k, v in expected.items()):
        raise ProductionGeometryMismatch("unexpected MegaMoE workspace or SiTU activation")
    return {"megamoe": {**expected, "chunk_tokens": ws.chunk_tokens}}


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    check_sm107(ctx.device)
    return dep.build_dep16(run, ctx, RECIPE, chain_provenance(), _check_target, _workspace)


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    return (ChainStage("generation", chain(handle, inputs)),)
