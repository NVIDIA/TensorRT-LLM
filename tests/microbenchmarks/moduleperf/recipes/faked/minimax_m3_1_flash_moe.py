# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 Flash TP4 expert-load controls inside the native fused MoE engine."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

from moduleperf.adapters.base import InputPack, ModuleHandle
from moduleperf.inputs.moe_routing import RoutingPattern, materialize_topk_ids_list
from moduleperf.recipes.production import minimax_m3_1_flash_moe as production
from moduleperf.recipes.subgraph import SubgraphRecipe, register
from moduleperf.specs import CaseSpec, RunContext, RunSpec

from . import _paired_moe

if TYPE_CHECKING:
    from torch import Tensor

QUANT = production.QUANT
STAGE_PROBES = production.STAGE_PROBES
RECIPE = register(
    SubgraphRecipe(
        name="minimax_m3_1_flash_moe_faked",
        module="moe",
        model_core="minimax_m3",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def chain_provenance() -> dict:
    return {
        **production.chain_provenance(),
        "name": RECIPE.name,
        "routing_control": "fit synthetic router weights to the production activations and "
        "verify expert IDs from the native fused engine outside timing",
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
    config = case.config
    if (
        config["routing_mode"] != "forced"
        or config["comm_pattern"]
        or config["expert_pattern"] not in {"balanced", "hotspot"}
    ):
        raise ValueError(
            f"{RECIPE.name} requires forced routing, balanced/hotspot experts and blank comm_pattern"
        )
    if case.workload["num_tokens"] < 2:
        raise ValueError(f"{RECIPE.name} requires at least two rows to compare expert overlap")


def _expert_ids(case: CaseSpec) -> list[list[int]]:
    workload = case.workload
    config = case.config
    top_k = workload["top_k"]
    pattern: str | RoutingPattern = config["expert_pattern"]
    if pattern == "hotspot":
        pattern = RoutingPattern("hotspot", {"active_experts": top_k})
    size = workload["num_experts"]
    seed = config["routing_seed"]
    ids = materialize_topk_ids_list(
        num_tokens=workload["num_tokens"], num_experts=size, top_k=top_k, pattern=pattern, seed=seed
    )
    return [[(expert + seed) % size for expert in row] for row in ids]


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    paired = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(
        production, RECIPE.name, paired, ctx, modeling_path=production._MODELING
    )
    handle.introspection.update(
        actual_backend=RECIPE.name, op_name=RECIPE.name, chain=chain_provenance()
    )
    handle.introspection["weight_provenance"] = {
        **handle.introspection["weight_provenance"],
        "recipe": RECIPE.name,
        "router_weight": "FP32 fit to controlled logits on the production activation rows",
    }
    handle.introspection["actual_config"].update(
        backend=RECIPE.name, routing_mode="forced", production_candidate_id=paired.candidate_id
    )
    return handle


def _fit_router_weight(x: Tensor, ids: list[list[int]], num_experts: int) -> Tensor:
    import torch

    # Equal saturated sigmoid scores keep the selected experts' uncorrected weights equal.
    # The native correction bias still participates in selection.
    rows = x.to(device="cpu", dtype=torch.float64)
    logits = torch.full((rows.shape[0], num_experts), -12.0, dtype=rows.dtype, device="cpu")
    logits.scatter_(1, torch.tensor(ids, device="cpu"), 12.0)
    # X W^T = logits, with independent synthetic rows and many more columns than rows.
    return (torch.linalg.solve(rows @ rows.T, logits).T @ rows).contiguous()


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    paired = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(paired, handle, ctx)
    x = inputs.tensors["x"]
    ids = _expert_ids(run.case)
    rows, top_k = len(ids), len(ids[0])
    size = run.case.workload["num_experts"]
    module = handle.module
    try:
        engine = module.core.engine(module.layer, rows, shared=True)
        weight, debug = engine.router_weight, engine.state.route_dbg
        if tuple(weight.shape) != (size, x.shape[1]) or tuple(debug.shape) != (rows, 2 * top_k):
            raise ValueError("unexpected router weight or route_dbg layout")
    except (AttributeError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE.name, f"fused router interface: {exc}"
        ) from exc

    weight.copy_(_fit_router_weight(x, ids, size))
    debug[:, :top_k].fill_(-1)
    production.chain(handle, inputs)()
    observed = debug[:, :top_k].tolist()
    if [sorted(row) for row in observed] != [sorted(row) for row in ids]:
        raise _paired_moe.composition_mismatch(
            RECIPE.name, f"fused engine selected {observed}, expected {ids}"
        )
    counts = Counter(expert for row in observed for expert in row)
    routing = {
        "mode": "forced",
        "expert_pattern": run.case.config["expert_pattern"],
        "routing_seed": run.case.config["routing_seed"],
        "expert_histogram": [counts[expert] for expert in range(size)],
        "transport": "tp4_replicated_experts_rank_partial_before_reduce",
    }
    handle.introspection["actual_config"]["routing"] = routing
    return replace(
        inputs,
        metadata={
            **inputs.metadata,
            "routing": routing,
            "production_candidate_id": paired.candidate_id,
        },
    )


chain = production.chain
