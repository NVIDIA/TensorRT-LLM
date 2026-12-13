# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash TP4 decode MoE with balanced or concentrated expert reuse.

The fused kernel consumes logits, not explicit IDs. Keep the router GEMM and
encode the controlled expert set in its output while retaining the original
bias, fused shared/routed experts, and TP weight shards. There is no EP dispatch.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections import Counter
from copy import copy
from dataclasses import replace
from types import ModuleType
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.inputs.moe_routing import RoutingPattern, materialize_topk_ids_list
from moduleperf.inputs.synthetic import stable_seed
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.production import glm5_next_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE = register(
    SubgraphRecipe(
        name="glm5_next_moe_faked",
        module="moe",
        model_core="glm5_next",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)
QUANT = production.QUANT
_LOGIT = 32.0


def _chain_provenance() -> dict[str, Any]:
    return {
        **production.chain_provenance("decode_moe"),
        "name": RECIPE.name,
        "routing_injection": (
            "prestaged FP32 router logits consumed by fused decode_moe; "
            "native router GEMM, bias, shared expert and TP4 partial retained"
        ),
    }


def specialize(case: CaseSpec) -> CaseSpec:
    if case.config["backend"] not in {"", RECIPE.name}:
        raise ValueError(f"v2_faked backend must be empty or {RECIPE.name!r}")
    anchor = _paired_moe.production_case(case, production)
    return replace(
        case,
        workload=anchor.workload,
        config={
            **anchor.config,
            **{key: case.config[key] for key in _paired_moe.ROUTING_FIELDS},
            "backend": RECIPE.name,
            "op_name": RECIPE.name,
        },
        provenance={**anchor.provenance, "chain": _chain_provenance()},
    )


def validate(case: CaseSpec) -> None:
    production.validate(case)
    config = case.config
    if (
        case.world_size != 4
        or config["simulated_parallel"]
        or not config["cuda_graph"]
        or case.workload["num_tokens"] != 4
        or case.workload["per_rank_num_tokens"] not in (None, [4, 4, 4, 4], (4, 4, 4, 4))
    ):
        raise ValueError(
            f"{RECIPE.name} requires four rows on each of four real TP ranks with CUDA graph"
        )
    if config["routing_mode"] != "forced" or config["comm_pattern"] != "local_only":
        raise ValueError(
            f"{RECIPE.name} requires forced local_only routing; there is no EP dispatch"
        )
    if config["expert_pattern"] not in {"balanced", "hotspot"}:
        raise ValueError(f"{RECIPE.name} requires expert_pattern=balanced or hotspot")


def materialize_routing(case: CaseSpec) -> tuple[list[list[int]], dict[str, Any]]:
    """Keep top-k and total assignments fixed while varying the distinct experts per TP rank."""
    rows, experts, top_k = (case.workload[k] for k in ("num_tokens", "num_experts", "top_k"))
    name, seed = (case.config[k] for k in ("expert_pattern", "routing_seed"))
    pattern = RoutingPattern(name, {"active_experts": top_k} if name == "hotspot" else {})
    offset = stable_seed("glm5-next-expert-offset", seed) % experts
    ids = [
        [(eid + offset) % experts for eid in row]
        for row in materialize_topk_ids_list(
            num_tokens=rows, num_experts=experts, top_k=top_k, pattern=pattern, seed=seed
        )
    ]
    histogram = Counter(eid for row in ids for eid in row)
    return ids, {
        "mode": "forced",
        "expert_pattern": name,
        "routing_seed": seed,
        "comm_pattern": "local_only",
        "transport": "none: TP rank partial; no EP dispatch or timed TP reduction",
        "expert_histogram": [histogram[eid] for eid in range(experts)],
        "distinct_experts_per_rank": len(histogram),
        "weight_per_expert_slot": case.config["routed_scaling_factor"] / top_k,
    }


def check_injection_boundary(ffn: ModuleType) -> None:
    """Check that the native fused route consumes the router output, bias and expert shards."""
    try:
        actual = ast.parse(textwrap.dedent(inspect.getsource(ffn.MoeLayer.partial))).body[0]
        expected = ast.parse(
            textwrap.dedent("""
            w = self.w
            flat = x.reshape(-1, self.hidden)
            logits = self.router_logits(flat)
            if flat.shape[0] <= DECODE_MOE_ROWS:
                out = decode_moe(flat.contiguous(), logits, w.bias, self.scaling, self.limit,
                                 w.w31, w.s31, w.w2, w.s2, *w.shared_decode)
                return out.view_as(x)
        """)
        ).body
        if not isinstance(actual, ast.FunctionDef):
            raise TypeError("expected a Python MoeLayer.partial")
        body = actual.body[1:] if ast.get_docstring(actual) is not None else actual.body
        if (
            [ast.dump(node) for node in body[: len(expected)]]
            != [ast.dump(node) for node in expected]
            or ffn.DECODE_MOE_ROWS != production.DECODE_MOE_ROWS
            or not callable(ffn.decode_moe)
        ):
            raise ValueError(
                "MoeLayer.partial no longer passes router logits into the fused TP4 decode"
            )
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(RECIPE.name, str(exc)) from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    ffn = _paired_moe.import_modeling(production._FFN_MODULE, RECIPE.name)
    check_injection_boundary(ffn)
    anchor = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(production, RECIPE.name, anchor, ctx)
    info = handle.introspection
    return replace(
        handle,
        introspection={
            **info,
            "actual_backend": RECIPE.name,
            "op_name": RECIPE.name,
            "chain": _chain_provenance(),
            "actual_config": {
                **info["actual_config"],
                "backend": RECIPE.name,
                "routing_mode": "forced",
                "production_candidate_id": anchor.candidate_id,
            },
        },
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    anchor = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(anchor, handle, ctx)
    ids, routing = materialize_routing(run.case)
    bias = handle.module["layer"].w.bias
    num_experts = run.case.workload["num_experts"]
    # The native selection key is sigmoid(logit) + bias. A unit sigmoid gap
    # dominates this fixture's bias spread; the selected sigmoid values are equal.
    if (
        bias.shape != (num_experts,)
        or bias.dtype != torch.float32
        or not bool(torch.isfinite(bias).all() & ((bias.max() - bias.min()) < 0.5))
    ):
        raise _paired_moe.composition_mismatch(
            RECIPE.name, "unexpected fused router bias layout or range"
        )
    device = inputs.tensors["x"].device
    logits = torch.full((len(ids), num_experts), -_LOGIT, dtype=torch.float32, device=device)
    logits.scatter_(1, torch.tensor(ids, dtype=torch.int64, device=device), _LOGIT)
    handle.introspection["actual_config"]["routing"] = routing
    return replace(
        inputs,
        tensors={**inputs.tensors, "forced_logits": logits},
        metadata={
            **inputs.metadata,
            "routing": routing,
            "production_candidate_id": anchor.candidate_id,
        },
    )


def _forced_handle(handle: ModuleHandle, inputs: InputPack) -> ModuleHandle:
    native_layer = handle.module["layer"]
    layer = copy(native_layer)
    native_router = native_layer.router_logits
    fixed_logits = inputs.tensors["forced_logits"]

    def router_logits(x: Any) -> Any:
        native_logits = native_router(x)
        if (
            native_logits.shape != fixed_logits.shape
            or native_logits.dtype != fixed_logits.dtype
            or native_logits.device != fixed_logits.device
            or not native_logits.is_contiguous()
        ):
            raise _paired_moe.composition_mismatch(
                RECIPE.name, "fused decode router logits layout changed"
            )
        return fixed_logits

    layer.router_logits = router_logits
    return replace(handle, module={**handle.module, "layer": layer})


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    return production.chain(_forced_handle(handle, inputs), inputs)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    return production.stages(_forced_handle(handle, inputs), inputs)
