# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Small TEP4 expert-load controls, with unchanged dense all-reduce."""

from __future__ import annotations

import ast
import inspect
from collections import Counter
from dataclasses import replace
from textwrap import dedent
from types import MethodType, ModuleType
from typing import Any, Callable, Sequence

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.moe_routing import (
    RoutingPattern,
    materialize_topk_ids_list,
    materialize_topk_weights_list,
)
from ...inputs.synthetic import stable_seed
from ...specs import CaseSpec, RunContext, RunSpec
from ..production import ProductionCompositionMismatch
from ..production import inkling2_moe as production
from ..subgraph import ChainStage, SubgraphRecipe, register
from . import _paired_moe

QUANT = production.QUANT
RECIPE = register(
    SubgraphRecipe(
        name="inkling2_moe_faked",
        module="moe",
        model_core="inkling2",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def chain_provenance() -> dict[str, Any]:
    return {
        **production.chain_provenance(),
        "routing_injection": "replace router output with staged global IDs/weights after native router",
        "transport": "dense all-reduce with replicated rows; no token all-to-all",
    }


def specialize(case: CaseSpec) -> CaseSpec:
    config = case.config
    if config["backend"] not in {"", RECIPE.name}:
        raise ValueError(f"v2_faked backend must be empty or {RECIPE.name!r}")
    paired = _paired_moe.production_case(case, production)
    return replace(
        case,
        workload=paired.workload,
        config={
            **paired.config,
            **{key: config[key] for key in _paired_moe.ROUTING_FIELDS},
            "backend": RECIPE.name,
            "op_name": RECIPE.name,
        },
        provenance={**paired.provenance, "chain": chain_provenance()},
    )


def validate(case: CaseSpec) -> None:
    production.validate(case)
    if case.world_size != 4 or case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError(f"{RECIPE.name} requires replicated rows and real TEP4")
    if case.config["routing_mode"] != "forced" or case.config["comm_pattern"]:
        raise ValueError(f"{RECIPE.name} requires forced routing and a blank comm_pattern")
    if case.config["expert_pattern"] not in {"balanced", "hotspot"}:
        raise ValueError(f"{RECIPE.name} requires expert_pattern=balanced or hotspot")


def materialize_routing(case: CaseSpec) -> tuple[list[list[int]], dict[str, Any]]:
    """Keep two slots per rank on every replicated row in both expert-load plans."""
    config, workload = case.config, case.workload
    size = config["local_num_experts"]
    width = workload["top_k"] // case.world_size
    pattern = config["expert_pattern"]
    local_pattern = (
        RoutingPattern("hotspot", {"active_experts": width}) if pattern == "hotspot" else pattern
    )
    selections = []
    for rank in range(case.world_size):
        offset = stable_seed(config["routing_seed"], rank) % size
        local_rows = materialize_topk_ids_list(
            num_tokens=workload["num_tokens"], num_experts=size, top_k=width, pattern=local_pattern
        )
        selections.append(
            [[rank * size + (item + offset) % size for item in row] for row in local_rows]
        )
    ids = [[item for group in token for item in group] for token in zip(*selections)]
    counts = Counter(item for row in ids for item in row)
    return ids, {
        "mode": "forced",
        "expert_pattern": pattern,
        "routing_seed": config["routing_seed"],
        "id_layout": "global int32 [tokens, top_k]; replicated on all TEP ranks",
        "transport": "replicated_rows_dense_allreduce",
        "expert_slots_per_row_per_rank": width,
        "weight_per_expert_slot": config["route_scale"] / workload["top_k"],
        "expert_histogram": [counts[expert] for expert in range(workload["num_experts"])],
    }


def _check_boundary(modeling: ModuleType) -> None:
    try:
        source = inspect.getsource(modeling.Inkling2SmallCore._moe)
        production.check_composition(source)
        tree = ast.parse(dedent(source))
        nodes = list(ast.walk(tree))
        route = next(
            node
            for node in nodes
            if isinstance(node, ast.Assign)
            and ast.unparse(node)
            == "ids, weights = inkling2_router(x, w.router, w.router_bias, d.top_k, d.route_scale)"
        )
        experts = next(
            node
            for node in nodes
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "inkling2_nvfp4_experts"
        )
        if not callable(modeling.inkling2_router) or [
            ast.unparse(arg) for arg in experts.args[:3]
        ] != ["x", "ids", "weights"]:
            raise ValueError("NVFP4 experts do not consume the router output")
        route_nodes = set(ast.walk(route))
        if any(
            isinstance(node, ast.Name)
            and node.id in {"ids", "weights"}
            and node.lineno < experts.lineno
            and node not in route_nodes
            for node in nodes
        ):
            raise ValueError("router output is used or rebound before the experts")
    except (
        AttributeError,
        OSError,
        ProductionCompositionMismatch,
        SyntaxError,
        TypeError,
        ValueError,
        StopIteration,
    ) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE.name, f"production routing boundary changed: {exc}"
        ) from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING, RECIPE.name)
    _check_boundary(modeling)
    paired = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(production, RECIPE.name, paired, ctx)
    config = handle.introspection["actual_config"]
    size = run.case.config["local_num_experts"]
    if config["local_num_experts"] != size or config["local_expert_offset"] != ctx.rank * size:
        raise _paired_moe.composition_mismatch(RECIPE.name, "production expert window changed")
    handle.introspection.update(
        actual_backend=RECIPE.name, op_name=RECIPE.name, chain=chain_provenance()
    )
    config.update(
        backend=RECIPE.name, routing_mode="forced", production_candidate_id=paired.candidate_id
    )
    return handle


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    paired = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(paired, handle, ctx)
    ids, routing = materialize_routing(run.case)
    scale = paired.case.config["route_scale"]
    weights = [[weight * scale for weight in row] for row in materialize_topk_weights_list(ids)]
    handle.introspection["actual_config"]["routing"] = routing
    inputs = replace(
        inputs,
        tensors={
            **inputs.tensors,
            "expert_ids": torch.tensor(ids, dtype=torch.int32, device=ctx.device),
            "expert_weights": torch.tensor(weights, dtype=torch.float32, device=ctx.device),
        },
        metadata={
            **inputs.metadata,
            "routing": routing,
            "production_candidate_id": paired.candidate_id,
        },
    )
    _install_router(handle.module, _router_output(inputs))
    return inputs


def _router_output(inputs: InputPack) -> tuple[Any, Any]:
    return inputs.tensors["expert_ids"], inputs.tensors["expert_weights"]


def _install_router(core: Any, staged: tuple[Any, Any]) -> None:
    try:
        moe = type(core)._moe
        native_router: Callable[..., Any] = moe.__globals__["inkling2_router"]

        def forced_router(*args: Any) -> tuple[Any, Any]:
            native_router(*args)
            return staged

        # Only this benchmark holder gets the binding; stages still time the original router.
        core._moe = MethodType(_paired_moe.rebind(moe, inkling2_router=forced_router), core)
    except (AttributeError, KeyError, TypeError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE.name, f"cannot bind router output: {exc}"
        ) from exc


chain = production.chain


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    return production.stages(handle, inputs, router_output=_router_output(inputs))
