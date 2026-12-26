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

from moduleperf.adapters.base import CaseSpec


def validate_dep16_generation(case: CaseSpec, points: tuple[int, ...]) -> None:
    """Require a single uniform SM107 generation bucket on real attention-DP ranks."""
    from moduleperf.adapters.moe_module import _tokens_for_rank

    cfg = case.config
    if (
        (case.world_size, cfg["moe_ep_size"], cfg["moe_tp_size"]) != (16, 16, 1)
        or cfg["simulated_parallel"]
        or not cfg["enable_attention_dp"]
    ):
        raise ValueError(f"{case.recipe} requires real DEP16")
    counts = {_tokens_for_rank(case, rank) for rank in range(16)}
    if not cfg["cuda_graph"] or len(counts) != 1 or not counts.issubset(points):
        raise ValueError(f"{case.recipe} requires cuda_graph=true and uniform rows from {points}")


def check_sm107(device: str) -> None:
    import torch

    if torch.cuda.get_device_capability(device) != (10, 7):
        raise ProductionGeometryMismatch("DEP16 generation requires SM107")


class ProductionGeometryMismatch(ValueError):
    """A present production target no longer matches the recipe geometry."""
