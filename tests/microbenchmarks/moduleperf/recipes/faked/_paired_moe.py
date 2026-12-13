# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Production fixture identity and version handling for forced V2 MoE recipes."""

from __future__ import annotations

import importlib
from dataclasses import replace
from types import ModuleType

from moduleperf.adapters.base import CaseSpec, RunSpec
from moduleperf.adapters.moe_module import _candidate_id
from moduleperf.specs import requested_config_for_case

ROUTING_FIELDS = ("routing_mode", "comm_pattern", "expert_pattern", "routing_seed")


def production_case(case: CaseSpec, recipe: ModuleType) -> CaseSpec:
    config = {
        **case.config,
        "backend": recipe.RECIPE.name,
        "routing_mode": "native",
        "comm_pattern": "",
        "expert_pattern": "",
        "routing_seed": 0,
    }
    return recipe.specialize(
        replace(case, impl=recipe.RECIPE.impl, recipe=recipe.RECIPE.name, config=config)
    )


def production_run(run: RunSpec, recipe: ModuleType) -> RunSpec:
    """Use the native anchor's candidate identity in its fixture seed functions."""
    case = production_case(run.case, recipe)
    requested = requested_config_for_case(case)
    return replace(
        run,
        case=case,
        candidate_id=_candidate_id(case, requested, case.recipe),
        requested_config=requested,
    )


def composition_mismatch(recipe_name: str, detail: str) -> RuntimeError:
    """Tell Recipes repair why a present target failed (only absent targets skip)."""
    return RuntimeError(f"version_incompatible:CompositionMismatch: {recipe_name}: {detail}")


def import_modeling(path: str, recipe_name: str) -> ModuleType:
    try:
        return importlib.import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == path or path.startswith(exc.name + ".")):
            raise  # An absent target is the adapter's version_incompatible skip.
        raise composition_mismatch(recipe_name, f"production import failed: {exc}") from exc
    except ImportError as exc:
        raise composition_mismatch(recipe_name, f"production import failed: {exc}") from exc
