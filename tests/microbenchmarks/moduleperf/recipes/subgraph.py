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

Recipe modules are imported lazily so the registry stays importable on a
CPU-only control node.
"""

from __future__ import annotations

import importlib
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


def register(recipe: SubgraphRecipe) -> SubgraphRecipe:
    existing = _RECIPES.get(recipe.name)
    if existing is not None and existing != recipe:
        raise ValueError(f"subgraph recipe {recipe.name!r} registered twice")
    _RECIPES[recipe.name] = recipe
    return recipe


def recipes(module: str | None = None) -> Mapping[str, SubgraphRecipe]:
    return {k: v for k, v in sorted(_RECIPES.items()) if module is None or v.module == module}


def get_recipe(module: str, name: str) -> SubgraphRecipe:
    recipe = _RECIPES.get(name)
    if recipe is None or recipe.module != module:
        known = ", ".join(recipes(module)) or "<none>"
        raise ValueError(f"unsupported {module} v2_subgraph recipe {name!r}; registered: {known}")
    return recipe


def load_impl(module: str, name: str) -> Any:
    """Import and return the recipe module implementing SubgraphRecipeImpl."""
    recipe = get_recipe(module, name)
    impl = importlib.import_module(recipe.import_path)
    if getattr(impl, "RECIPE", None) != recipe:
        raise ImportError(f"{recipe.import_path} does not export RECIPE for {name!r}")
    return impl


__all__ = [
    "ChainStage",
    "SubgraphRecipe",
    "SubgraphRecipeImpl",
    "get_recipe",
    "load_impl",
    "recipes",
    "register",
]
