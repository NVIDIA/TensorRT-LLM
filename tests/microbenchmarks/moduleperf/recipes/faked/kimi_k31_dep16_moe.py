# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DEP16 context MoE with forced IDs before the production EP exchange."""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import replace
from types import ModuleType
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.production import kimi_k31_dep16_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "kimi_k31_dep16_moe_faked"
QUANT = production.QUANT
ALLOW_ATTENTION_DP = production.ALLOW_ATTENTION_DP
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
    native = production.chain_provenance()
    return {
        **native,
        "name": RECIPE_NAME,
        "routing_injection": "replace _moe_route result before rubin_moe_a2a_dispatch",
        "excluded": ["native router top-k selection"],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    if case.config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_faked backend must be empty or {RECIPE_NAME!r}")
    paired = _paired_moe.production_case(case, production)
    return replace(
        case,
        workload=paired.workload,
        config={
            **paired.config,
            **{key: case.config[key] for key in _paired_moe.ROUTING_FIELDS},
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
        },
        provenance={**paired.provenance, "chain": _chain_provenance()},
    )


def validate(case: CaseSpec) -> None:
    production.validate(case)
    _paired_moe.validate_physical_routing(case)


def materialize_routing(case: CaseSpec) -> tuple[list[list[list[int]]], dict[str, Any]]:
    return _paired_moe.physical_routing(case, "production_rubin_one_sided_ep_a2a")


def check_injection_boundary(modeling: ModuleType) -> None:
    """Verify output order and that the real context exchange consumes the injected IDs."""
    try:
        inspect.signature(modeling._moe_route).bind(None, None)
        boundaries = (
            (
                modeling.latent_moe,
                ("if rt.megamoe is None:\n    return _moe_dep_ctx(L, x, st, rt)",),
            ),
            (modeling._moe_route, ("return ids, weights",)),
            (
                modeling._moe_dep_ctx,
                (
                    "ids, weights = _moe_route(L, logits)",
                    "x4, sf, ids, weights, at, out = rubin_moe_a2a_dispatch("
                    "x4, sf, ids, weights, rt.a2a, runtime_max, _MOE_A2A_INVALID_ID, "
                    "torch.bfloat16, latent_in.shape[1])",
                    "out = _moe_cutedsl(L, x4, sf, ids, weights, out, st, rt)",
                    "routed = rubin_moe_a2a_combine(out, latent_in.shape[0], rt.a2a, runtime_max, at)",
                ),
            ),
        )
        for fn, statements in boundaries:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            nodes = {ast.dump(node) for node in ast.walk(tree)}
            for statement in statements:
                if ast.dump(ast.parse(statement).body[0]) not in nodes:
                    raise ValueError(f"{fn.__qualname__} no longer contains {statement}")
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"production injection boundary changed: {exc}"
        ) from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING, RECIPE_NAME)
    check_injection_boundary(modeling)
    paired = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(production, RECIPE_NAME, paired, ctx)
    info = handle.introspection
    return replace(
        handle,
        introspection={
            **info,
            "actual_backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "chain": _chain_provenance(),
            "actual_config": {
                **info["actual_config"],
                "backend": RECIPE_NAME,
                "routing_mode": "forced",
                "production_candidate_id": paired.candidate_id,
            },
        },
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    paired = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(paired, handle, ctx)
    rows_by_src, routing = materialize_routing(run.case)
    return _paired_moe.stage_routing(
        inputs, handle, ctx, ids=rows_by_src[ctx.rank], routing=routing, paired=paired
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    modeling = handle.module
    ids, weights = (inputs.tensors[k] for k in ("expert_ids", "expert_weights"))

    def route(_layer: Any, _logits: Any) -> tuple[Any, Any]:
        return ids, weights

    context = _paired_moe.rebind(modeling._moe_dep_ctx, _moe_route=route)
    forward = _paired_moe.rebind(modeling.latent_moe, _moe_dep_ctx=context)
    return production.chain(handle, inputs, forward=forward)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    return (ChainStage("context", chain(handle, inputs)),)
