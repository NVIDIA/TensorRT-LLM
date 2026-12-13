# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recover the production fixture identity for paired attention controls."""

from dataclasses import replace

from ...specs import RunSpec, make_run_spec
from ..subgraph import SubgraphRecipe


def production_run(run: RunSpec, recipe: SubgraphRecipe) -> RunSpec:
    """Use the production candidate's seed identity while retaining its workload and timing."""
    workload = dict(run.case.workload)
    for selector in ("index_pattern", "kv_page_pattern"):
        workload.pop(selector, None)
    return make_run_spec(replace(run.case, impl=recipe.impl, recipe=recipe.name, workload=workload))
