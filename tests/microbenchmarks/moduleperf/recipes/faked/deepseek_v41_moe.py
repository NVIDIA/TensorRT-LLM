# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash dep2 (deepseek_v4_1_flash_nvfp4__sm_103__dep2) with forced routing.

Each DP rank owns different token rows. Route each row to exactly one EP
rank: hold expert bundles fixed when varying live NVLink dispatch, or hold
dispatch fixed when concentrating expert load. Keep production router/quantization:
the small-row kernel fuses them, so discard only its IDs and weights.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import weakref
from dataclasses import replace
from types import ModuleType
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes.faked import _paired_moe
from moduleperf.recipes.production import deepseek_v41_moe as production
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "deepseek_v41_moe_faked"
QUANT = production.QUANT
RECIPE = register(
    SubgraphRecipe(
        name="deepseek_v41_moe_faked",
        module="moe",
        model_core="deepseek_v41",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def _chain_provenance(path: str) -> dict[str, Any]:
    provenance = production.chain_provenance(path)
    return {
        **provenance,
        "name": RECIPE_NAME,
        "routing_injection": (
            "instance-local _Moe._route_quant return (ids, weights, x_fp4, x_sf); "
            "replace ids/weights, retain native router and quantization"
        ),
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
        provenance={**paired.provenance, "chain": _chain_provenance(paired.config["experts_path"])},
    )


def validate(case: CaseSpec) -> None:
    production.validate(case)
    _paired_moe.validate_physical_routing(case, allow_hotspot=True)
    if case.config["cuda_graph"]:
        raise ValueError(f"{RECIPE_NAME} requires the native dep2 eager timing boundary")


def materialize_routing(case: CaseSpec) -> tuple[list[list[list[int]]], dict[str, Any]]:
    return _paired_moe.physical_routing(case, "production_nvlink_one_sided_ep_a2a")


def check_injection_boundary(modeling: ModuleType) -> None:
    """Detect a present model that no longer dispatches this seam's global IDs."""
    try:
        route_sig = inspect.signature(modeling._Moe._route_quant)
        if tuple(route_sig.parameters) != ("self", "x", "pre", "image"):
            raise ValueError("_Moe._route_quant(self, x, pre, image) signature changed")
        route_sig.bind(None, None, None, None)
        boundaries = (
            (
                modeling._Layer._ffn,
                (
                    "self.moe(x, all_rank_num_tokens, shared=self.shared, unrouted=unrouted, image=image)",
                ),
            ),
            (
                modeling._Moe.forward,
                (
                    "self._forward_a2a(x, all_rank_num_tokens, addend, shared, pre, unrouted, image)",
                ),
            ),
            (
                modeling._Moe._forward_a2a,
                (
                    "ids, w, xq, xsf = self._route_quant(x, pre, image)",
                    "payloads = [t.contiguous() for t in (xq.view(torch.uint8), xsf.view(torch.uint8), ids, w)]",
                    "moe_a2a_dispatch(payloads[2], payloads, 2, a.workspace, a.metainfo, rows, "
                    "a.ep_rank, a.ep_size, self.cfg.n_routed_experts, a.sentinel_max_rows)",
                    "self._run_experts(rids, rw, rq, rsf, region)",
                ),
            ),
        )
        for fn, statements in boundaries:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            nodes = {ast.dump(node) for node in ast.walk(tree)}
            for statement in statements:
                parsed = ast.parse(statement).body[0]
                if ast.dump(parsed.value if isinstance(parsed, ast.Expr) else parsed) not in nodes:
                    raise ValueError(f"{fn.__qualname__} no longer contains {statement}")
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"production injection boundary changed: {exc}"
        ) from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING_MODULE, RECIPE_NAME)
    check_injection_boundary(modeling)

    import torch

    paired = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(production, RECIPE_NAME, paired, ctx)
    try:
        a2a, moe = handle.state["a2a"], handle.state["moe"]
        if (
            a2a.ep_size != ctx.world_size
            or a2a.ep_rank != ctx.rank
            or a2a.top_k != run.case.workload["top_k"]
            or max(handle.state["all_rank_num_tokens"]) > a2a.max_rows
            or moe.weights_dtype != torch.float32
        ):
            raise _paired_moe.composition_mismatch(
                RECIPE_NAME, "production EP workspace or routing layout changed"
            )
    except (AttributeError, KeyError, TypeError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"production fixture interface changed: {exc}"
        ) from exc

    info = handle.introspection
    return replace(
        handle,
        introspection={
            **info,
            "actual_backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "chain": _chain_provenance(run.case.config["experts_path"]),
            "parallel_mapping": {
                **info["parallel_mapping"],
                "enable_attention_dp": info["parallel_mapping"]["production_mapping"][
                    "enable_attention_dp"
                ],
            },
            "actual_config": {
                **info["actual_config"],
                "backend": RECIPE_NAME,
                "routing_mode": "forced",
                "production_candidate_id": paired.candidate_id,
                "a2a": info["a2a"],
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


def _install_forced_route(handle: ModuleHandle, inputs: InputPack) -> None:
    moe = handle.state["moe"]
    original = type(moe)._route_quant
    owner = weakref.ref(moe)  # Don't keep the weight-owning MoE alive via its override.
    x, ids, weights = (inputs.tensors[k] for k in ("x", "expert_ids", "expert_weights"))

    def route(rows: Any, pre: Any = None, image: Any = None) -> tuple[Any, Any, Any, Any]:
        if rows is not x or image is not None:
            raise _paired_moe.composition_mismatch(
                RECIPE_NAME, "production routed different rows than the staged EP inputs"
            )
        _, _, xq, xsf = original(owner(), rows, pre, image)
        return ids, weights, xq, xsf

    # This module instance is owned by this run. Never change its class or the
    # production torch ops. The injection itself does not patch or allocate GPU buffers during timing.
    moe._route_quant = route


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    _install_forced_route(handle, inputs)
    return production.chain(handle, inputs)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    _install_forced_route(handle, inputs)
    return production.stages(handle, inputs)
