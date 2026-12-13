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
"""Production-module recipes for ``impl=v2_module`` rows.

Each module here registers one :class:`~moduleperf.recipes.subgraph.SubgraphRecipe`
with ``impl="v2_module"`` and implements ``SubgraphRecipeImpl`` by constructing
the family's production ModelCore module (or the smallest production holder of
it) and calling its production forward, instead of re-chaining its ops.
Modules are discovered by :func:`moduleperf.recipes.subgraph.recipes`; adding a
family adds only its own file.
"""

from __future__ import annotations

import ast
import textwrap
from typing import Iterable, Sequence


class ProductionGeometryMismatch(ValueError):
    """A present production target no longer matches the recipe geometry."""


class ProductionCompositionMismatch(RuntimeError):
    """A present production target no longer composes the recipe's expected operations."""


def production_calls(source: str, names: Iterable[str]) -> tuple[str, ...]:
    """The calls of ``source`` to ``names`` (``f(...)`` or ``obj.f(...)``), in source order (CPU-only)."""
    wanted = set(names)
    calls = []
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name in wanted:
                calls.append((node.lineno, node.col_offset, name))
    return tuple(name for _line, _col, name in sorted(calls))


def check_composition(
    recipe_name: str, qualname: str, source: str, expected: Sequence[str]
) -> None:
    """Raise when production ``qualname`` no longer makes, in order, the calls ``stages()`` re-composes."""
    found = production_calls(source, expected)
    if found != tuple(expected):
        raise ProductionCompositionMismatch(
            f"{recipe_name}: production {qualname} calls {found}, "
            f"stages() re-compose {tuple(expected)}"
        )
