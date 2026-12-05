# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 MoE subgraph adapter: a dispatcher over the per-family recipe registry.

Each recipe module (``moduleperf.recipes.v2_*_moe``) exports ``RECIPE`` and
``specialize``/``validate``/``build``/``make_inputs``/``chain``/``stages``.
Recipe modules import CUDA/tensorrt_llm only inside function bodies, so row
validation runs on a CPU-only control node.
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from moduleperf.adapters.base import (
    CaseSpec,
    InputPack,
    ModuleHandle,
    RunSpec,
    version_incompatible_errors_as_skip,
)
from moduleperf.adapters.moe_op import _expand_single, _reset_module_handle, _validate_common_row
from moduleperf.recipes.subgraph import ChainStage, load_impl

# CSV ``recipe`` value -> recipe module; importing a module registers its RECIPE.
RECIPE_MODULES: Mapping[str, str] = {
    "inkling2_router_experts_nvfp4": "moduleperf.recipes.v2_inkling2_moe",
    "beam_router_experts_nvfp4": "moduleperf.recipes.v2_beam_moe",
    "glm5_next_router_experts_fp8": "moduleperf.recipes.v2_glm5_next_moe",
}


def _impl(name: str) -> Any:
    import_path = RECIPE_MODULES.get(name)
    if import_path is None:
        known = ", ".join(sorted(RECIPE_MODULES))
        raise ValueError(f"unsupported moe v2_subgraph recipe {name!r}; registered: {known}")
    importlib.import_module(import_path)
    return load_impl("moe", name)


def _common_row(row: Mapping[str, str], quant: str) -> dict[str, Any]:
    """Validate the closed MoE row against the recipe's own quantization.

    The shared MoE validator certifies NVFP4 rows; a recipe with another
    ``QUANT`` is validated with that field substituted, then restored.
    """
    row_quant = (row.get("quant") or "").strip() or quant
    if row_quant != quant:
        raise ValueError(f"recipe {row.get('recipe')!r} measures quant={quant}; got {row_quant!r}")
    common = _validate_common_row({**row, "quant": "NVFP4"}, impl="v2_subgraph")
    common["config"]["quant"] = quant
    return common


class MoeV2SubgraphAdapter:
    """Adapter for per-family V2 MoE subgraph recipes."""

    name = "moe_v2_subgraph"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        impl = _impl((row.get("recipe") or "").strip())
        common = _common_row(row, impl.QUANT)
        case = CaseSpec(
            case_id=common["case_id"],
            module="moe",
            impl="v2_subgraph",
            model=common["model"],
            recipe=common["recipe"],
            world_size=common["world_size"],
            phase="moe",
            workload=common["workload"],
            config=common["config"],
            timing=common["timing"],
            provenance=common["provenance"],
        )
        case = impl.specialize(case)
        impl.validate(case)
        provenance = dict(case.provenance)
        provenance["recipe"] = {
            "name": impl.RECIPE.name,
            "model_core": impl.RECIPE.model_core,
            "stages": list(impl.RECIPE.stages),
            "weight_layout_source": impl.RECIPE.weight_layout_source,
            "weight_semantics": impl.RECIPE.weight_semantics,
        }
        return replace(case, provenance=provenance)

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        yield from _expand_single(case, display_name=case.recipe)

    def build(self, run: RunSpec, ctx: Any) -> ModuleHandle:
        case = run.case
        if ctx.world_size != case.world_size:
            raise ValueError(
                f"case world_size {case.world_size} does not match runner "
                f"world_size {ctx.world_size}"
            )
        return version_incompatible_errors_as_skip(_impl(case.recipe).build)(run, ctx)

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
        impl = _impl(run.case.recipe)
        return version_incompatible_errors_as_skip(impl.make_inputs)(run, handle, ctx)

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        return _impl(handle.introspection["op_name"]).chain(handle, inputs)

    def stage_callables(self, handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
        """Per-stage callables in ``RECIPE.stages`` order for slice timing."""
        return _impl(handle.introspection["op_name"]).stages(handle, inputs)

    def reset(self, handle: ModuleHandle) -> None:
        _reset_module_handle(handle)


MoeSubgraphAdapter = MoeV2SubgraphAdapter

__all__ = ["RECIPE_MODULES", "MoeSubgraphAdapter", "MoeV2SubgraphAdapter"]
