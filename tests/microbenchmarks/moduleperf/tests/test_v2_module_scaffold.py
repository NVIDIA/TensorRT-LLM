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
"""CPU-only tests for the ``impl=v2_module`` route to production-module recipes."""

from __future__ import annotations

import csv
import pkgutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from moduleperf.adapters.attention_module import AttentionModuleAdapter
from moduleperf.adapters.moe_module import MoeV2ModuleAdapter
from moduleperf.adapters.registry import adapter_name_for_impl
from moduleperf.recipes import production, subgraph
from moduleperf.runner.report import registered_stages

pytestmark = pytest.mark.cpu_only

_CASES = Path(__file__).resolve().parents[1] / "cases"


def _row(csv_name: str, base_recipe: str, **overrides: str) -> dict[str, str]:
    with (_CASES / csv_name).open(newline="") as handle:
        row = dict(next(r for r in csv.DictReader(handle) if r["recipe"] == base_recipe))
    row.update(overrides)
    return row


@pytest.fixture
def fake_production_moe(monkeypatch):
    """Register a production MoE recipe without touching the real production package."""
    recipe = subgraph.SubgraphRecipe(
        name="fake_moe_module",
        module="moe",
        model_core="fake",
        import_path="moduleperf_test_fake_moe_module",
        stages=("router", "experts"),
        weight_layout_source="fake/weights.py",
        weight_semantics="production_loader",
        impl="v2_module",
    )
    module = types.ModuleType(recipe.import_path)
    module.RECIPE = recipe
    module.QUANT = "NVFP4"
    module.specialize = lambda case: case
    module.validate = lambda case: None
    monkeypatch.setitem(sys.modules, recipe.import_path, module)
    monkeypatch.setitem(subgraph._RECIPES, recipe.name, recipe)
    return recipe


def test_registry_routes_v2_module():
    assert adapter_name_for_impl("moe", "v2_module") == "moe_module"
    assert adapter_name_for_impl("attention", "v2_module") == "attention_module"


def test_v2_module_row_validates_and_reports_stages(fake_production_moe):
    row = _row("smoke_moe_module.csv", "deepseek_v41_moe_module", recipe=fake_production_moe.name)
    case = MoeV2ModuleAdapter().validate_row(row)
    assert case.impl == "v2_module"
    assert case.provenance["recipe"]["weight_semantics"] == "production_loader"
    assert registered_stages(case) == ["router", "experts"]


def test_recipes_measure_only_supported_v2_impls():
    with pytest.raises(ValueError, match="expected one of"):
        subgraph.SubgraphRecipe(
            name="fake_v1_recipe",
            module="moe",
            model_core="fake",
            import_path="moduleperf_test_fake_v1_recipe",
            stages=("experts",),
            weight_layout_source="fake/weights.py",
            impl="v1_configurable",
        )
    assert {recipe.impl for recipe in subgraph.recipes().values()} == {"v2_module", "v2_faked"}


def test_v2_module_adapters_reject_other_impls():
    moe_row = _row("smoke_moe_module.csv", "deepseek_v41_moe_module", impl="v1_configurable")
    with pytest.raises(ValueError, match="impl must be 'v2_module'"):
        MoeV2ModuleAdapter().validate_row(moe_row)
    attention_row = _row("smoke_attention_module.csv", "glm5_next_attention_module", impl="v1_mla")
    with pytest.raises(ValueError, match="requires impl=v2_module"):
        AttentionModuleAdapter().validate_row(attention_row)


def test_both_recipe_packages_are_discovered_without_gpu_stacks():
    code = (
        "import sys\n"
        "from moduleperf.recipes.subgraph import load_impl, recipes\n"
        "assert {recipe.impl for recipe in recipes().values()} == {'v2_module', 'v2_faked'}\n"
        "assert load_impl('moe', 'kimi_k31_moe_faked').RECIPE.impl == 'v2_faked'\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=_CASES.parents[1], check=True)


@pytest.mark.parametrize(
    "name",
    sorted(info.name for info in pkgutil.iter_modules(production.__path__)),
)
def test_each_production_module_imports_alone_without_gpu_stacks(name):
    """Every recipes() call imports all production modules, so each must import CPU-only."""
    code = (
        "import sys\n"
        f"import moduleperf.recipes.production.{name}\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=_CASES.parents[1], check=True)
