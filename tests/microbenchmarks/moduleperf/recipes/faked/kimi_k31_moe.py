# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 TEP8 context MoE with forced top-k in the production forward.

Every TP rank holds the full batch. Global expert IDs select work in each rank's
local expert window. The routing matrix describes logical row groups, not network
traffic: this target has no token all-to-all, and its dense all-reduces are unchanged.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import replace
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.inputs.moe_routing import (
    RoutingPattern,
    materialize_topk_ids_list,
    materialize_topk_weights_list,
    parse_comm_pattern,
    parse_expert_pattern,
)
from moduleperf.inputs.synthetic import stable_seed
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.production import kimi_k31_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "kimi_k31_moe_faked"
QUANT = production.QUANT
RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def _chain_provenance() -> dict[str, Any]:
    return {
        **production.chain_provenance(),
        "name": RECIPE_NAME,
        "experts": "production latent-down + quantization + CuteDSL (pre-staged top-k)",
        "excluded": ["noaux_tc_op"],
        "routing_injection": "noaux_tc_op return (weights, ids); router GEMM retained",
    }


def specialize(case: CaseSpec) -> CaseSpec:
    config = case.config
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_faked backend must be empty or {RECIPE_NAME!r}")
    paired = _paired_moe.production_case(case, production)
    return replace(
        case,
        workload=paired.workload,
        config={
            **paired.config,
            **{key: config[key] for key in _paired_moe.ROUTING_FIELDS},
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
        },
        provenance={**paired.provenance, "chain": _chain_provenance()},
    )


def _expert_pattern(value: str, top_k: int) -> RoutingPattern:
    if value == "hotspot":
        # A whole local-only row needs at least top_k unique expert IDs.
        return RoutingPattern("hotspot", {"active_experts": top_k})
    pattern = parse_expert_pattern(value)
    active = pattern.params.get("active_experts")
    if active is not None and active < top_k:
        raise ValueError(f"hotspot active_experts must be >= top_k ({top_k})")
    return pattern


def validate(case: CaseSpec) -> None:
    production.validate(case)
    config = case.config
    if config["routing_mode"] != "forced":
        raise ValueError("Kimi K3.1 v2_faked requires routing_mode=forced")
    comm = parse_comm_pattern(config["comm_pattern"])
    if comm.name not in {"balanced_alltoall", "local_only"}:
        raise ValueError("Kimi K3.1 v2_faked supports comm_pattern=balanced_alltoall or local_only")
    _expert_pattern(config["expert_pattern"], case.workload["top_k"])
    if case.workload["num_tokens"] % case.world_size:
        raise ValueError("Kimi K3.1 v2_faked requires num_tokens divisible by EP8")


def materialize_routing(case: CaseSpec) -> tuple[list[list[int]], dict[str, Any]]:
    """Build one global [tokens, top_k] ID matrix, replicated on all physical ranks.

    First generate the exact same local expert selections for each destination
    regardless of comm_pattern. Then lay out those slots across logical source
    groups. The balanced layout gives each token two slots at each destination;
    local_only gives each token all sixteen slots in its group's expert window.
    """
    config = case.config
    ep = case.world_size
    top_k = case.workload["top_k"]
    rows_per_source = case.workload["num_tokens"] // ep
    slots_per_dest = top_k // ep
    local_experts = config["local_num_experts"]
    seed = config["routing_seed"]
    comm = parse_comm_pattern(config["comm_pattern"]).name
    expert = _expert_pattern(config["expert_pattern"], top_k)
    destinations = []
    for dst in range(ep):
        dst_seed = stable_seed(seed, dst)
        offset = dst_seed % local_experts
        local_rows = materialize_topk_ids_list(
            num_tokens=rows_per_source,
            num_experts=local_experts,
            top_k=top_k,
            pattern=expert,
            seed=dst_seed,
        )
        destinations.append(
            [
                [dst * local_experts + (eid + offset) % local_experts for eid in row]
                for row in local_rows
            ]
        )

    ids = []
    dispatch = [[0] * ep for _ in range(ep)]
    token_dispatch = [[0] * ep for _ in range(ep)]
    histogram = [[0] * local_experts for _ in range(ep)]
    for src in range(ep):
        start = src * slots_per_dest
        for row in range(rows_per_source):
            if comm == "local_only":
                selected = destinations[src][row]
            else:
                selected = [
                    eid for dst in destinations for eid in dst[row][start : start + slots_per_dest]
                ]
            ids.append(selected)
            visited = set()
            for eid in selected:
                dst, expert_id = divmod(eid, local_experts)
                histogram[dst][expert_id] += 1
                dispatch[src][dst] += 1
                visited.add(dst)
            for dst in visited:
                token_dispatch[src][dst] += 1

    return ids, {
        "mode": "forced",
        "comm_pattern": comm,
        "expert_pattern": expert.name,
        "expert_pattern_params": dict(expert.params),
        "routing_seed": seed,
        "id_layout": "global int32 [tokens, top_k], replicated on each TP rank",
        "transport": "replicated_rows_dense_allreduce",
        "dispatch_scope": "logical source groups only; no token all-to-all",
        "logical_tokens_per_source": [rows_per_source] * ep,
        "logical_slot_dispatch_matrix": dispatch,
        "logical_token_dispatch_matrix": token_dispatch,
        "expert_histogram": histogram,
    }


def check_injection_boundary(modeling: ModuleType) -> None:
    """Fail loudly when a present wheel no longer has the expected injection contract."""
    boundaries = {
        "latent_moe": "if st.num_contexts:\n    return _moe_tep_ctx(L, x, st, rt)",
        "_moe_tep_ctx": """
            weights, ids = noaux_tc_op(logits, L.router_bias, _MOE_GROUPS, _MOE_GROUPS,
                                      _MOE_TOP_K, _MOE_SCALE)
            routed = _moe_cutedsl(L, x4, sf, ids, weights, out, st, rt)
        """,
        "_moe_cutedsl": "t2e, t2l, e2p, p2e, _, n = _moe_sort(L, ids, weights)",
        "_moe_sort": """
            return tuple(rubin_moe_sort(ids, weights, _MOE_NUM_EXPERTS, _MOE_TOP_K,
                                        L.expert_offset, L.fc1_w.shape[0], _MOE_TILE))
        """,
    }
    for name, statements in boundaries.items():
        try:
            forward = getattr(modeling, name)
            fn = ast.parse(textwrap.dedent(inspect.getsource(forward))).body[0]
            if not isinstance(forward, FunctionType) or not isinstance(fn, ast.FunctionDef):
                raise TypeError("expected a Python function")
            body = {ast.dump(statement) for statement in fn.body}
            expected = ast.parse(textwrap.dedent(statements)).body
            if not all(ast.dump(statement) in body for statement in expected):
                raise ValueError("dispatch or routing statement changed")
        except (AttributeError, OSError, TypeError, SyntaxError, ValueError) as exc:
            raise _paired_moe.composition_mismatch(
                RECIPE_NAME, f"production {name} injection boundary changed: {exc}"
            ) from exc

    expected_constants = {
        "_MOE_ALLTOALL": False,
        "_MOE_NUM_EXPERTS": production.GEOMETRY["num_experts"],
        "_MOE_TOP_K": production.GEOMETRY["top_k"],
        "_MOE_GROUPS": production.GEOMETRY["num_expert_group"],
        "_MOE_SCALE": production.GEOMETRY["routed_scaling_factor"],
    }
    for name, expected_value in expected_constants.items():
        actual = getattr(modeling, name, None)
        if actual != expected_value:
            raise _paired_moe.composition_mismatch(
                RECIPE_NAME,
                f"production {name} changed: expected {expected_value!r}, got {actual!r}",
            )


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING, RECIPE_NAME)
    check_injection_boundary(modeling)
    paired = _paired_moe.production_run(run, production)
    try:
        handle = production.build(paired, ctx)
    except (ImportError, AttributeError, TypeError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"production fixture interface changed: {exc}"
        ) from exc

    local_experts = run.case.config["local_num_experts"]
    if (
        handle.state["local_num_experts"] != local_experts
        or handle.state["local_expert_offset"] != ctx.rank * local_experts
    ):
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, "production EP rank expert window changed"
        )
    introspection = handle.introspection
    return replace(
        handle,
        introspection={
            **introspection,
            "actual_backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "chain": _chain_provenance(),
            "actual_config": {
                **introspection["actual_config"],
                "backend": RECIPE_NAME,
                "routing_mode": "forced",
                "production_candidate_id": paired.candidate_id,
            },
        },
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    paired = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(paired, handle, ctx)
    ids, routing = materialize_routing(run.case)
    # noaux_tc_op returns contiguous int32 IDs and fp32 weights (the router logits dtype).
    scales = materialize_topk_weights_list(ids)
    handle.introspection = {
        **handle.introspection,
        "actual_config": {**handle.introspection["actual_config"], "routing": routing},
    }
    return replace(
        inputs,
        tensors={
            **inputs.tensors,
            "expert_ids": torch.tensor(ids, dtype=torch.int32, device=ctx.device),
            "expert_weights": torch.tensor(scales, dtype=torch.float32, device=ctx.device),
        },
        metadata={
            **inputs.metadata,
            "routing": routing,
            "production_candidate_id": paired.candidate_id,
        },
    )


def _rebind(fn: FunctionType, **bindings: Any) -> FunctionType:
    return FunctionType(
        fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__
    )


def _forced_handle(handle: ModuleHandle, inputs: InputPack) -> ModuleHandle:
    modeling = handle.module
    ids = inputs.tensors["expert_ids"]
    weights = inputs.tensors["expert_weights"]

    def forced_topk(*_args: Any) -> tuple[Any, Any]:
        return weights, ids

    # Private globals for this callable only. The original module (and native runs)
    # keep their router. The injection itself does no copies, allocations or patching during timing.
    tep_ctx = _rebind(modeling._moe_tep_ctx, noaux_tc_op=forced_topk)
    latent_moe = _rebind(modeling.latent_moe, _moe_tep_ctx=tep_ctx)
    return replace(
        handle,
        module=SimpleNamespace(
            **{**vars(modeling), "latent_moe": latent_moe, "noaux_tc_op": forced_topk}
        ),
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    return production.chain(_forced_handle(handle, inputs), inputs)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    return production.stages(_forced_handle(handle, inputs), inputs)
