# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""V2 attention subgraph adapter: a dispatcher over per-family recipes.

Each ``recipe`` CSV value names one module in ``_RECIPE_MODULES``; importing
it registers its ``RECIPE`` with :mod:`moduleperf.recipes.subgraph`.  Recipe
modules keep torch/CUDA imports inside function bodies, so row validation and
dry runs stay CPU-only.  ``run()`` returns the whole measured chain and
``stage_callables()`` the per-stage slices in ``RECIPE.stages`` order.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Mapping, Sequence

from ..recipes.subgraph import ChainStage, get_recipe, load_impl
from ..specs import CaseSpec, RunContext, RunSpec
from .base import (
    InputPack,
    ModuleAdapterBase,
    ModuleHandle,
    version_incompatible_errors_as_skip,
)

#: CSV ``recipe`` -> module exporting a registered ``RECIPE``.
_RECIPE_MODULES: Mapping[str, str] = {
    "inkling2_prologue_paged_attention": "moduleperf.recipes.v2_inkling2_attention",
    "glm5_next_sparse_mla_decode": "moduleperf.recipes.v2_glm5_next_attention",
}


def recipe_names() -> tuple[str, ...]:
    return tuple(sorted(_RECIPE_MODULES))


def _impl_for(name: str) -> Any:
    path = _RECIPE_MODULES.get(name)
    if path is None:
        raise ValueError(
            f"unsupported attention v2_subgraph recipe {name!r}; known: {', '.join(recipe_names())}"
        )
    importlib.import_module(path)  # registers RECIPE
    return load_impl("attention", name)


class AttentionSubgraphAdapter(ModuleAdapterBase):
    """Dispatch ``impl=v2_subgraph`` attention rows to their family recipe."""

    name = "attention_subgraph"
    module = "attention"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        case = super().validate_row(row)
        if case.impl != "v2_subgraph":
            raise ValueError(f"attention_subgraph requires impl=v2_subgraph, got {case.impl!r}")
        impl = _impl_for(case.recipe)
        impl.validate(case)
        recipe = get_recipe("attention", case.recipe)
        provenance = dict(case.provenance)
        provenance.update(
            {
                "model_core": recipe.model_core,
                "stages": list(recipe.stages),
                "weight_layout_source": recipe.weight_layout_source,
                "weight_semantics": recipe.weight_semantics,
            }
        )
        return CaseSpec(
            case_id=case.case_id,
            module=case.module,
            impl=case.impl,
            model=case.model,
            recipe=case.recipe,
            world_size=case.world_size,
            phase=case.phase,
            workload=case.workload,
            config=case.config,
            timing=case.timing,
            provenance=provenance,
        )

    @version_incompatible_errors_as_skip
    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        return _impl_for(run.case.recipe).build(run, ctx)

    @version_incompatible_errors_as_skip
    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        return _impl_for(run.case.recipe).make_inputs(run, handle, ctx)

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        return _impl_for(handle.state["recipe"]).chain(handle, inputs)

    def stage_callables(self, handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
        impl = _impl_for(handle.state["recipe"])
        stages = tuple(impl.stages(handle, inputs))
        expected = impl.RECIPE.stages
        if tuple(stage.name for stage in stages) != expected:
            raise ValueError(f"{impl.RECIPE.name} stages must be {expected}")
        return stages

    def reset(self, handle: ModuleHandle) -> None:
        state = handle.state
        if isinstance(state, dict):
            recipe = state.get("recipe")
            state.clear()
            if recipe is not None:
                state["recipe"] = recipe
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["AttentionSubgraphAdapter", "recipe_names"]
