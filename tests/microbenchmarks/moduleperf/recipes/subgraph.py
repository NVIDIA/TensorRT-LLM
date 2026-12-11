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

"""Per-family V2 production-module recipe registry.

A V2 ModelCore has no common module shape, so the ``v2_module`` adapters never
reflect over model code.  Each family supplies a recipe module in the
``production`` subpackage implementing :class:`SubgraphRecipeImpl`, which builds
the production ModelCore module itself and calls its production forward; the
adapters dispatch on ``case.recipe``.

Every module of the ``production`` subpackage is imported (registering its
``RECIPE``) on the first lookup.  Recipe modules keep torch/CUDA imports inside
function bodies, so lookups stay CPU-only.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..adapters.base import InputPack, ModuleHandle
from ..specs import CaseSpec, RunContext, RunSpec

#: The CSV ``impl`` every registered recipe measures.
RECIPE_IMPL = "v2_module"


@dataclass(frozen=True)
class SubgraphRecipe:
    """Static description of one registered production-module recipe."""

    name: str  # CSV ``recipe`` value
    module: str  # "moe" | "attention"
    model_core: str  # modeling_v2/models/<model_core>
    import_path: str  # module implementing SubgraphRecipeImpl
    stages: tuple[str, ...]  # ordered measured boundary, e.g. ("router", "experts")
    weight_layout_source: str  # production/test file the synthetic layout is derived from
    weight_semantics: str = "synthetic_random"
    impl: str = RECIPE_IMPL  # CSV ``impl`` the recipe measures; only ``v2_module``

    def __post_init__(self) -> None:
        if self.impl != RECIPE_IMPL:
            raise ValueError(
                f"recipe {self.name!r} declares impl={self.impl!r}; recipes measure "
                f"impl={RECIPE_IMPL} only"
            )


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


def register(recipe: SubgraphRecipe) -> SubgraphRecipe:
    existing = _RECIPES.get(recipe.name)
    if existing is not None and existing != recipe:
        raise ValueError(f"recipe {recipe.name!r} registered twice")
    _RECIPES[recipe.name] = recipe
    return recipe


def recipes(module: str | None = None) -> Mapping[str, SubgraphRecipe]:
    _import_production()
    return {k: v for k, v in sorted(_RECIPES.items()) if module is None or v.module == module}


def get_recipe(module: str, name: str) -> SubgraphRecipe:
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
    "RECIPE_IMPL",
    "ChainStage",
    "SubgraphRecipe",
    "SubgraphRecipeImpl",
    "case_value",
    "get_recipe",
    "load_impl",
    "recipes",
    "register",
]
