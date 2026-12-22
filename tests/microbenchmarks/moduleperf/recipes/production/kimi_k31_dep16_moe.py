# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DEP16 context MoE, with the production one-sided dispatch and combine."""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import _parallel_mapping, _tokens_for_rank
from moduleperf.recipes.production import (
    ProductionCompositionMismatch,
    ProductionGeometryMismatch,
    check_composition,
)
from moduleperf.recipes.production import kimi_k31_moe as kimi
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "kimi_k31_dep16_moe_module"
QUANT = kimi.QUANT
ALLOW_ATTENTION_DP = True
WORLD_SIZE = 16
_TARGET_NAME = "kimi_k31_pro_nvfp4__sm_107__dep16"
_TARGET = f"{kimi._PKG}.{_TARGET_NAME}"
_MODELING = f"{_TARGET}.modeling"
_WEIGHTS = f"{_TARGET}.weights"
_TARGET_PATH = _TARGET.replace(".", "/")
_CONTEXT_CALLS = (
    "_moe_router",
    "_moe_latent_gemm",
    "_moe_route",
    "_moe_quantize",
    "rubin_moe_a2a_dispatch",
    "_moe_cutedsl",
    "rubin_moe_a2a_combine",
    "flashinfer_rmsnorm",
    "_moe_latent_gemm",
    "_moe_shared_ctx",
)

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=("context",),  # Keep dispatch and combine in the same timed slice.
        weight_layout_source=f"{_TARGET_PATH}/weights.py (moe_* rows and fill_table)",
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_MODELING}.latent_moe (context -> _moe_dep_ctx)",
        "runtime": f"{_MODELING}._build_runtime (rubin_moe_a2a_workspace)",
        "calls": list(_CONTEXT_CALLS),
        "excluded": [],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    return kimi.specialize_context(case, RECIPE_NAME, _TARGET_PATH, chain_provenance())


def validate(case: CaseSpec) -> None:
    cfg = case.config
    if (case.world_size, cfg["moe_ep_size"], cfg["moe_tp_size"]) != (WORLD_SIZE, WORLD_SIZE, 1):
        raise ValueError(f"{RECIPE_NAME} requires world_size=16, moe_ep_size=16, moe_tp_size=1")
    if cfg["simulated_parallel"] or not cfg["enable_attention_dp"]:
        raise ValueError(f"{RECIPE_NAME} requires real ranks and enable_attention_dp=true")
    if cfg["cuda_graph"]:
        raise ValueError(f"{RECIPE_NAME} runs context steps eagerly; cuda_graph=false")
    if min(_tokens_for_rank(case, rank) for rank in range(WORLD_SIZE)) <= 0:
        raise ValueError(f"{RECIPE_NAME} requires positive context rows on every rank")


def _check_target(modeling: Any) -> dict[str, Any]:
    geometry = kimi._check_geometry(modeling, WORLD_SIZE, WORLD_SIZE)
    if not modeling._ATTENTION_DP or modeling._HELIX_CP != 1:
        raise ProductionGeometryMismatch("the DEP16 production target no longer uses attention DP")
    if modeling._CONSTANTS[kimi.ROLE]["moe_backend"] != "cutedsl":
        raise ProductionCompositionMismatch("the DEP16 context backend is not CutEDSL")
    try:
        for fn, calls in (
            (modeling.latent_moe, ("_moe_dep_ctx",)),
            (modeling._moe_dep_ctx, _CONTEXT_CALLS),
            (modeling._build_runtime, ("rubin_moe_a2a_workspace",)),
        ):
            check_composition(RECIPE_NAME, fn.__name__, inspect.getsource(fn), calls)
    except (OSError, SyntaxError) as exc:
        raise ProductionCompositionMismatch(
            f"cannot inspect the DEP16 context path: {exc}"
        ) from exc
    return geometry


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    return build_dep16(run, ctx, RECIPE, chain_provenance(), _check_target, _context_workspace)


def build_dep16(
    run: RunSpec,
    ctx: RunContext,
    recipe: SubgraphRecipe,
    provenance: dict[str, Any],
    check_target: Callable,
    check_workspace: Callable,
) -> ModuleHandle:
    modeling = importlib.import_module(_MODELING)
    geometry = check_target(modeling)
    role = run.case.config["server_role"]
    counts = tuple(_tokens_for_rank(run.case, rank) for rank in range(WORLD_SIZE))
    local_rows = counts[ctx.rank]
    # Validate the wheel's step interface before allocating the collective workspace.
    try:
        step = kimi._step(
            modeling, local_rows, generation=role == "generation", all_rank_num_tokens=counts
        )
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(
            f"version_incompatible:CompositionMismatch: {recipe.name}: "
            f"production _Step interface changed: {exc}"
        ) from exc
    weights = importlib.import_module(_WEIGHTS)
    mapping = kimi._mapping(ctx, WORLD_SIZE, attention_dp=True)
    max_rows = max(counts)
    core, layer, seed = kimi.load_context_layer(
        run,
        ctx,
        modeling,
        weights,
        geometry,
        mapping,
        recipe.name,
        role=role,
        runtime_config={
            "max_num_tokens": max_rows,
            "moe_max_num_tokens": max_rows * WORLD_SIZE,
            "use_low_precision_moe_combine": False,
        },
        runtime_levers=modeling._levers(role),
    )
    d = core.dims
    if (d.dense_inter, d.latent) != (
        geometry["intermediate_size"],
        geometry["routed_expert_hidden_size"],
    ):
        raise ProductionGeometryMismatch("unexpected DEP16 production dense or latent width")
    rt = modeling._build_runtime(core)
    workspace = check_workspace(rt, ctx, geometry, d, max_rows)
    return ModuleHandle(
        module=modeling,
        state={"layer": layer, "rt": rt, "step": step, "weight_seed": seed},
        introspection={
            "actual_backend": recipe.name,
            "op_name": recipe.name,
            "num_chunks": 1,
            "chain": provenance,
            "weight_provenance": kimi.weight_provenance(
                recipe, _WEIGHTS, f"{_TARGET_NAME}/weights.py"
            ),
            "parallel_mapping": _parallel_mapping(
                config=run.case.config, world_size=ctx.world_size, ep_rank=ctx.rank, tp_rank=0
            ),
            "weight_shapes": {k: tuple(v.shape) for k, v in core.w.items() if k != "embed"},
            "actual_config": {
                "backend": recipe.name,
                "server_role": role,
                "moe_layer": kimi.MOE_LAYER,
                "local_expert_offset": d.expert_offset,
                "local_num_experts": d.local_experts,
                "local_intermediate_size": d.moe_inter,
                "shared_intermediate": d.shared_inter,
                "weight_seed": seed,
                **workspace,
            },
        },
    )


def _context_workspace(
    rt: Any, ctx: RunContext, geometry: dict[str, Any], d: Any, max_rows: int
) -> dict[str, Any]:
    ws = rt.a2a
    if rt.megamoe is not None or ws is None:
        raise ProductionCompositionMismatch("DEP16 runtime did not create a context all-to-all")
    a2a = {
        field: getattr(ws, field)
        for field in (
            "ep_rank",
            "ep_size",
            "num_experts",
            "top_k",
            "hidden_size",
            "max_num_tokens_per_rank",
            "use_low_precision_combine",
        )
    }
    expected = (
        ctx.rank,
        WORLD_SIZE,
        geometry["num_experts"],
        geometry["num_experts_per_token"],
        d.latent,
        max_rows,
        False,
    )
    if tuple(a2a.values()) != expected:
        raise ProductionGeometryMismatch(f"DEP16 production all-to-all geometry changed: {a2a}")
    return {"a2a": a2a}


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    return kimi.context_inputs(run, ctx, _TARGET_PATH, attention_dp=True)


def chain(
    handle: ModuleHandle, inputs: InputPack, *, forward: Callable | None = None
) -> Callable[[], Any]:
    modeling, state = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    latent_moe = modeling.latent_moe if forward is None else forward
    layer, step, rt = state["layer"], state["step"], state["rt"]
    return lambda: latent_moe(layer, kimi.MOE_LAYER, x, step, rt)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    return (ChainStage("context", chain(handle, inputs)),)
