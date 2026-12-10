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

"""Per-family V2 subgraph recipe registry.

A V2 ModelCore has no common module shape, so ``v2_subgraph`` adapters never
reflect over model code.  Each family supplies a recipe module implementing
:class:`SubgraphRecipeImpl`; the adapters dispatch on ``case.recipe``.

``RECIPE_MODULES`` names the module of every recipe; a module is imported
(registering its ``RECIPE``) on first lookup.  ``impl=v2_module`` rows name a
module of the ``production`` subpackage instead, which builds the production
ModelCore module itself; every module there is imported on lookup.  Recipe
modules keep torch/CUDA imports inside function bodies, so lookups stay CPU-only.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..adapters.base import InputPack, ModuleHandle
from ..specs import CaseSpec, RunContext, RunSpec


@dataclass(frozen=True)
class SubgraphRecipe:
    """Static description of one registered subgraph recipe."""

    name: str  # CSV ``recipe`` value
    module: str  # "moe" | "attention"
    model_core: str  # modeling_v2/models/<model_core>
    import_path: str  # module implementing SubgraphRecipeImpl
    stages: tuple[str, ...]  # ordered measured boundary, e.g. ("router", "experts")
    weight_layout_source: str  # op/test file the synthetic layout is derived from
    weight_semantics: str = "synthetic_random"
    impl: str = "v2_subgraph"  # CSV ``impl`` the recipe measures: "v2_subgraph" | "v2_module"


@dataclass(frozen=True)
class ChainStage:
    """One timed slice of a chain; ``call`` reads only prestaged buffers."""

    name: str
    call: Callable[[], Any]


class SubgraphRecipeImpl(Protocol):
    """Contract each recipe module implements at module level."""

    RECIPE: SubgraphRecipe

    def validate(self, case: CaseSpec) -> None:
        """Raise ValueError for a row the recipe cannot measure."""

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle: ...

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack: ...

    def chain(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        """Whole measured boundary as one zero-argument callable."""

    def stages(self, handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
        """Per-stage callables in ``RECIPE.stages`` order.

        Intermediates are materialized once before return, so each stage can be
        timed on its own without re-running its predecessors.
        """


# CSV ``recipe`` value -> module of this package whose import registers it.
RECIPE_MODULES: Mapping[str, str] = {
    "inkling2_router_experts_nvfp4": "v2_inkling2_moe",
    "beam_router_experts_nvfp4": "v2_beam_moe",
    "glm5_next_router_experts_fp8": "v2_glm5_next_moe",
    "mistral_large4_router_experts_nvfp4": "v2_mistral_large4_moe",
    "minimax_m3_1_flash_router_experts_nvfp4": "v2_minimax_m3_1_flash_moe",
    "kimi_k31_router_experts_nvfp4": "v2_kimi_k31_moe",
    "deepseek_v41_router_experts_nvfp4": "v2_deepseek_v41_moe",
    "inkling2_prologue_paged_attention": "v2_inkling2_attention",
    "glm5_next_sparse_mla_decode": "v2_glm5_next_attention",
    "minimax_m3_sparse_decode": "v2_minimax_m3_attention",
    "beam_thop_attention": "v2_beam_attention",
    "mistral_large4_sparse_mla_decode": "v2_mistral_large4_attention",
    "kimi_k31_sparse_decode": "v2_kimi_k31_attention",
    "deepseek_v41_sparse_decode": "v2_deepseek_v41_attention",
}

_RECIPES: dict[str, SubgraphRecipe] = {}
_PRODUCTION_PACKAGE = "production"
_production_imported = False


def _import_production() -> None:
    global _production_imported
    if _production_imported:
        return
    package = importlib.import_module(f"{__package__}.{_PRODUCTION_PACKAGE}")
    for info in pkgutil.iter_modules(package.__path__):
        if not info.name.startswith("_"):
            importlib.import_module(f"{package.__name__}.{info.name}")
    _production_imported = True


def _import_recipe(name: str) -> None:
    module = RECIPE_MODULES.get(name)
    if module is not None and name not in _RECIPES:
        importlib.import_module(f"{__package__}.{module}")


def register(recipe: SubgraphRecipe) -> SubgraphRecipe:
    existing = _RECIPES.get(recipe.name)
    if existing is not None and existing != recipe:
        raise ValueError(f"subgraph recipe {recipe.name!r} registered twice")
    _RECIPES[recipe.name] = recipe
    return recipe


def recipes(module: str | None = None) -> Mapping[str, SubgraphRecipe]:
    for name in RECIPE_MODULES:
        _import_recipe(name)
    _import_production()
    return {k: v for k, v in sorted(_RECIPES.items()) if module is None or v.module == module}


def get_recipe(module: str, name: str) -> SubgraphRecipe:
    _import_recipe(name)
    if name not in _RECIPES:
        _import_production()
    recipe = _RECIPES.get(name)
    if recipe is None or recipe.module != module:
        known = ", ".join(recipes(module)) or "<none>"
        raise ValueError(f"unsupported {module} recipe {name!r}; registered: {known}")
    return recipe


def case_value(case: CaseSpec, key: str) -> Any:
    """Value of ``key`` from the case's workload, config or timing section; None when absent."""
    for section in (case.workload, case.config, case.timing):
        if key in section:
            return section[key]
    return None


def load_impl(module: str, name: str) -> Any:
    """Import and return the recipe module implementing SubgraphRecipeImpl."""
    recipe = get_recipe(module, name)
    impl = importlib.import_module(recipe.import_path)
    if getattr(impl, "RECIPE", None) != recipe:
        raise ImportError(f"{recipe.import_path} does not export RECIPE for {name!r}")
    return impl


__all__ = [
    "RECIPE_MODULES",
    "ChainStage",
    "SubgraphRecipe",
    "SubgraphRecipeImpl",
    "case_value",
    "get_recipe",
    "load_impl",
    "recipes",
    "register",
]
