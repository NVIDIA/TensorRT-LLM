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

"""Per-family V2 module recipe registry.

The ``production`` package builds and calls production ModelCore modules. The
``faked`` package reuses those modules with controlled loads. Both implement
:class:`SubgraphRecipeImpl` and are dispatched by ``case.recipe``.

Discovery imports the recipe modules to register their ``RECIPE`` descriptors.
Keep torch/CUDA imports inside function bodies so lookups stay CPU-only.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..adapters.base import InputPack, ModuleHandle
from ..specs import CaseSpec, RunContext, RunSpec

#: The default CSV ``impl`` for a registered recipe.
RECIPE_IMPL = "v2_module"
RECIPE_IMPLS = frozenset({RECIPE_IMPL, "v2_faked"})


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
    impl: str = RECIPE_IMPL  # CSV ``impl`` the recipe measures

    def __post_init__(self) -> None:
        if self.impl not in RECIPE_IMPLS:
            raise ValueError(
                f"recipe {self.name!r} declares impl={self.impl!r}; expected one of "
                f"{sorted(RECIPE_IMPLS)}"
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
_RECIPE_PACKAGES = ("production", "faked")
_recipes_imported = False


def _import_recipes() -> None:
    global _recipes_imported
    if _recipes_imported:
        return
    for name in _RECIPE_PACKAGES:
        package = importlib.import_module(f"{__package__}.{name}")
        for info in pkgutil.iter_modules(package.__path__):
            if not info.name.startswith("_"):
                importlib.import_module(f"{package.__name__}.{info.name}")
    _recipes_imported = True


def register(recipe: SubgraphRecipe) -> SubgraphRecipe:
    existing = _RECIPES.get(recipe.name)
    if existing is not None and existing != recipe:
        raise ValueError(f"recipe {recipe.name!r} registered twice")
    _RECIPES[recipe.name] = recipe
    return recipe


def recipes(module: str | None = None) -> Mapping[str, SubgraphRecipe]:
    _import_recipes()
    return {k: v for k, v in sorted(_RECIPES.items()) if module is None or v.module == module}


def get_recipe(module: str, name: str) -> SubgraphRecipe:
    if name not in _RECIPES:
        _import_recipes()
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
    "RECIPE_IMPLS",
    "ChainStage",
    "SubgraphRecipe",
    "SubgraphRecipeImpl",
    "case_value",
    "get_recipe",
    "load_impl",
    "recipes",
    "register",
]
