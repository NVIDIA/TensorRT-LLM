# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Production fixture identity and version handling for forced V2 MoE recipes."""

from __future__ import annotations

import importlib
from dataclasses import replace
from types import FunctionType, ModuleType
from typing import Any

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import _candidate_id, _tokens_for_rank
from moduleperf.inputs.moe_routing import (
    RoutingPattern,
    materialize_topk_ids_list,
    materialize_topk_weights_list,
    parse_comm_pattern,
    parse_expert_pattern,
)
from moduleperf.inputs.synthetic import stable_seed
from moduleperf.recipes.production import ProductionGeometryMismatch
from moduleperf.recipes.subgraph import CompositionMismatch
from moduleperf.specs import RunContext, requested_config_for_case

ROUTING_FIELDS = ("routing_mode", "comm_pattern", "expert_pattern", "routing_seed")


def production_case(case: CaseSpec, recipe: ModuleType) -> CaseSpec:
    config = {
        **case.config,
        "backend": recipe.RECIPE.name,
        "routing_mode": "native",
        "comm_pattern": "",
        "expert_pattern": "",
        "routing_seed": 0,
    }
    return recipe.specialize(
        replace(case, impl=recipe.RECIPE.impl, recipe=recipe.RECIPE.name, config=config)
    )


def production_run(run: RunSpec, recipe: ModuleType) -> RunSpec:
    """Use the native anchor's candidate identity in its fixture seed functions."""
    case = production_case(run.case, recipe)
    requested = requested_config_for_case(case)
    return replace(
        run,
        case=case,
        candidate_id=_candidate_id(case, requested, case.recipe),
        requested_config=requested,
    )


def specialize_physical(
    case: CaseSpec, production: ModuleType, name: str, chain: dict[str, Any]
) -> CaseSpec:
    if case.config["backend"] not in {"", name}:
        raise ValueError(f"v2_faked backend must be empty or {name!r}")
    paired = production_case(case, production)
    return replace(
        case,
        workload=paired.workload,
        config={
            **paired.config,
            **{k: case.config[k] for k in ROUTING_FIELDS},
            "backend": name,
            "op_name": name,
        },
        provenance={**paired.provenance, "chain": chain},
    )


def build_physical(
    run: RunSpec,
    ctx: RunContext,
    production: ModuleType,
    chain: dict[str, Any],
    *,
    modeling_path: str | None = None,
) -> ModuleHandle:
    name = run.case.recipe
    paired = production_run(run, production)
    handle = build_production(production, name, paired, ctx, modeling_path=modeling_path)
    info = handle.introspection
    return replace(
        handle,
        introspection={
            **info,
            "actual_backend": name,
            "op_name": name,
            "chain": chain,
            "actual_config": {
                **info["actual_config"],
                "backend": name,
                "routing_mode": "forced",
                "production_candidate_id": paired.candidate_id,
            },
        },
    )


def physical_inputs(
    run: RunSpec, handle: ModuleHandle, ctx: RunContext, production: ModuleType, transport: str
) -> InputPack:
    paired = production_run(run, production)
    inputs = production.make_inputs(paired, handle, ctx)
    rows_by_src, routing = physical_routing(run.case, transport)
    return stage_routing(
        inputs, handle, ctx, ids=rows_by_src[ctx.rank], routing=routing, paired=paired
    )


def validate_physical_routing(case: CaseSpec, *, allow_hotspot: bool = False) -> None:
    name, config = case.recipe, case.config
    if config["routing_mode"] != "forced":
        raise ValueError(f"{name} requires routing_mode=forced")
    comm = parse_comm_pattern(config["comm_pattern"]).name
    if comm not in {"balanced_alltoall", "local_only"}:
        raise ValueError(f"{name} supports comm_pattern=balanced_alltoall or local_only")
    expert = config["expert_pattern"]
    if expert == "hotspot" and allow_hotspot:
        if comm != "balanced_alltoall":
            raise ValueError(f"{name} hotspot requires comm_pattern=balanced_alltoall")
    elif parse_expert_pattern(expert).name != "balanced":
        raise ValueError(f"{name} requires expert_pattern=balanced to isolate communication")
    counts = [_tokens_for_rank(case, rank) for rank in range(case.world_size)]
    if len(set(counts)) != 1 or counts[0] <= 0 or counts[0] % case.world_size:
        divisor = "even" if case.world_size == 2 else f"divisible by EP{case.world_size}"
        raise ValueError(f"{name} requires equal, positive, {divisor} token counts per EP rank")


def physical_routing(
    case: CaseSpec, transport: str
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    """Assign each token to one EP rank, preserving every destination's top-k bundles."""
    cfg, ep, rows = case.config, case.world_size, _tokens_for_rank(case, 0)
    k, local, seed = case.workload["top_k"], cfg["local_num_experts"], cfg["routing_seed"]
    comm = parse_comm_pattern(cfg["comm_pattern"]).name
    expert = cfg["expert_pattern"]
    pattern = RoutingPattern("hotspot", {"active_experts": k}) if expert == "hotspot" else expert
    bundles = materialize_topk_ids_list(
        num_tokens=rows, num_experts=local, top_k=k, pattern=pattern, seed=seed
    )
    shifts = [stable_seed(seed, dst) % local for dst in range(ep)]
    rotation = stable_seed(seed, case.recipe, "peer-rows") % ep
    row_dispatch = [[0] * ep for _ in range(ep)]
    histogram = [[0] * local for _ in range(ep)]
    sources = []
    for src in range(ep):
        ids = []
        for token, bundle in enumerate(bundles):
            # At each token ordinal, the source -> destination map is a permutation.
            # Cycling that permutation balances the live sends without changing receive totals
            # or expert bundles (including co-occurrence) in either condition.
            dst = (src + token + rotation) % ep if comm == "balanced_alltoall" else src
            row = [(eid + shifts[dst]) % local for eid in bundle]
            ids.append([dst * local + eid for eid in row])
            row_dispatch[src][dst] += 1
            for eid in row:
                histogram[dst][eid] += 1
        sources.append(ids)
    return sources, {
        "mode": "forced",
        "comm_pattern": comm,
        "expert_pattern": expert,
        "routing_seed": seed,
        "transport": transport,
        "id_layout": "global int32 [local_tokens, top_k]; attention DP, disjoint source rows",
        "dispatch_scope": "live payload rows from prestaged IDs, not measured link bytes",
        "token_dispatch_matrix": row_dispatch,
        "inter_rank_payload_rows": sum(sum(row) - row[src] for src, row in enumerate(row_dispatch)),
        "expert_histogram": histogram,
        "weight_per_expert_slot": cfg["routed_scaling_factor"] / k,
    }


def stage_routing(
    inputs: InputPack,
    handle: ModuleHandle,
    ctx: RunContext,
    *,
    ids: list[list[int]],
    routing: dict[str, Any],
    paired: RunSpec,
) -> InputPack:
    import torch

    scale = paired.case.config["routed_scaling_factor"]
    weights = [[scale * w for w in row] for row in materialize_topk_weights_list(ids)]
    handle.introspection = {
        **handle.introspection,
        "actual_config": {**handle.introspection["actual_config"], "routing": routing},
    }
    return replace(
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


def composition_mismatch(recipe_name: str, detail: str) -> RuntimeError:
    """Tell Recipes repair why a present target failed (only absent targets skip)."""
    return RuntimeError(f"version_incompatible:CompositionMismatch: {recipe_name}: {detail}")


def build_production(
    recipe: ModuleType,
    name: str,
    run: RunSpec,
    ctx: RunContext,
    *,
    modeling_path: str | None = None,
) -> ModuleHandle:
    """Build the anchor, identifying an absent target if it is first imported in this build."""
    try:
        return recipe.build(run, ctx)
    except (
        CompositionMismatch,
        ProductionGeometryMismatch,
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
    ) as exc:
        if modeling_path and _is_missing_target(exc, modeling_path):
            raise  # The adapter records a version_incompatible skip only for an absent target.
        raise composition_mismatch(name, f"production fixture interface changed: {exc}") from exc


def rebind(fn: FunctionType, **bindings: Any) -> FunctionType:
    """Bind the injection only for this forward; do not patch the module's globals."""
    return FunctionType(
        fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__
    )


def _is_missing_target(exc: Exception, path: str) -> bool:
    return (
        isinstance(exc, ModuleNotFoundError)
        and exc.name is not None
        and (exc.name == path or path.startswith(exc.name + "."))
    )


def import_modeling(path: str, recipe_name: str) -> ModuleType:
    try:
        return importlib.import_module(path)
    except ImportError as exc:
        if _is_missing_target(exc, path):
            raise  # An absent target is the adapter's version_incompatible skip.
        raise composition_mismatch(recipe_name, f"production import failed: {exc}") from exc
