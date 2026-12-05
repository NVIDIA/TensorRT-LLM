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

Importing a module of ``_RECIPE_MODULES`` registers its ``RECIPE`` with
:mod:`moduleperf.recipes.subgraph`; a CSV ``recipe`` value is then resolved
through that registry.  Recipe modules keep torch/CUDA imports inside function
bodies, so row validation and dry runs stay CPU-only.  ``run()`` returns the
whole measured chain and ``stage_callables()`` the per-stage slices in
``RECIPE.stages`` order.

Synthetic seeds: weights use ``stable_seed("moduleperf-weight", candidate_id,
random_seed, recipe)`` (see :func:`weight_seed`), inputs use
``input_seed(candidate_id, random_seed, rank=ctx.rank)``.  ``build`` completes
the handle's ``actual_config`` / ``weight_provenance`` / ``parallel_mapping``
blocks from ``RECIPE`` and the recipe's ``geometry`` / ``step`` introspection.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import Any, Callable, Mapping, Sequence

from ..inputs.synthetic import input_seed, stable_seed
from ..recipes.subgraph import ChainStage, SubgraphRecipe, get_recipe, load_impl
from ..specs import CaseSpec, RunContext, RunSpec
from .base import InputPack, ModuleAdapterBase, ModuleHandle, version_incompatible_errors_as_skip

#: Modules exporting a registered attention ``RECIPE``.
_RECIPE_MODULES: tuple[str, ...] = (
    "moduleperf.recipes.v2_glm5_next_attention",
    "moduleperf.recipes.v2_inkling2_attention",
    "moduleperf.recipes.v2_minimax_m3_attention",
)

#: Activation dtype every recipe measures (the targets' BF16 activations).
_DTYPES = (None, "bfloat16")

SEED_POLICY = (
    "weights: stable_seed(moduleperf-weight, candidate_id, random_seed, recipe); "
    "inputs: input_seed(candidate_id, random_seed, rank)"
)


def _recipe_modules() -> tuple[Any, ...]:
    return tuple(importlib.import_module(path) for path in _RECIPE_MODULES)


def recipe_names() -> tuple[str, ...]:
    return tuple(sorted(module.RECIPE.name for module in _recipe_modules()))


def _impl_for(name: str) -> Any:
    _recipe_modules()  # registers every RECIPE
    return load_impl("attention", name)


def weight_seed(run: RunSpec, ctx: RunContext, recipe: SubgraphRecipe) -> int:
    """Seed of a recipe's synthetic weights (rank-independent: each rank holds one TP4 rank's shard)."""
    return stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), recipe.name)


def inputs_seed(run: RunSpec, ctx: RunContext) -> int:
    """Seed of a recipe's synthetic activations and KV pool."""
    return input_seed(run.candidate_id, int(ctx.random_seed), rank=int(ctx.rank))


def _scalars(section: Any) -> dict[str, Any]:
    if not isinstance(section, Mapping):
        return {}
    return {k: v for k, v in section.items() if v is None or isinstance(v, (bool, int, float, str))}


def complete_introspection(
    introspection: Mapping[str, Any], run: RunSpec, ctx: RunContext, recipe: SubgraphRecipe
) -> dict[str, Any]:
    """Add the runner's provenance blocks to a recipe's ``geometry`` / ``step`` introspection."""
    merged = dict(introspection)
    actual = {
        "recipe": recipe.name,
        "model_core": recipe.model_core,
        "model": run.case.model,
        "phase": run.case.phase,
        "stages": ",".join(recipe.stages),
        "synthetic_seed_policy": SEED_POLICY,
    }
    actual.update(_scalars(merged.get("geometry")))
    actual.update(_scalars(merged.get("step")))
    if "weight_seed" in merged:
        actual["weight_seed"] = merged["weight_seed"]
    merged["actual_config"] = actual
    merged["weight_provenance"] = {
        "recipe": recipe.name,
        "weight_source": recipe.weight_semantics,
        "weight_layout": recipe.weight_layout_source,
        "layout_version": f"{recipe.name}/v1",
        "checkpoint": None,
    }
    merged["parallel_mapping"] = {
        "world_size": int(getattr(ctx, "world_size", run.case.world_size)),
        "parallel_mode": "none",
        "simulated_parallel": False,
        "moe_ep_size": None,
        "moe_tp_size": None,
        "enable_attention_dp": None,
    }
    return merged


class AttentionSubgraphAdapter(ModuleAdapterBase):
    """Dispatch ``impl=v2_subgraph`` attention rows to their family recipe."""

    name = "attention_subgraph"
    module = "attention"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        case = super().validate_row(row)
        if case.impl != "v2_subgraph":
            raise ValueError(f"attention_subgraph requires impl=v2_subgraph, got {case.impl!r}")
        impl = _impl_for(case.recipe)
        dtype = case.config.get("dtype")
        if dtype not in _DTYPES:
            raise ValueError(f"{case.recipe} measures bfloat16 activations, got dtype={dtype!r}")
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
        return dataclasses.replace(case, provenance=provenance)

    @version_incompatible_errors_as_skip
    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        impl = _impl_for(run.case.recipe)
        handle = impl.build(run, ctx)
        return dataclasses.replace(
            handle,
            introspection=complete_introspection(handle.introspection, run, ctx, impl.RECIPE),
        )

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


__all__ = ["AttentionSubgraphAdapter", "complete_introspection", "recipe_names"]
