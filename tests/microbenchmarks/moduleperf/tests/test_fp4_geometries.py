# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for bench_moe-derived FP4 MoE geometries (no torch required)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from moduleperf.recipes import moe_v1_models, v2_moe_fp4

pytestmark = pytest.mark.cpu_only

_SOURCE_RE = re.compile(r'^tests/microbenchmarks/bench_moe/specs\.py:BUILT_IN_MODELS\["([^"]+)"\]$')
_SHAPE_FIELDS = ("hidden_size", "intermediate_size", "num_experts", "top_k")


def _bench_moe_entries() -> dict[str, str]:
    out = {}
    for key, geometry in v2_moe_fp4.FP4_MODEL_GEOMETRIES.items():
        match = _SOURCE_RE.match(geometry.geometry_source)
        if match:
            out[key] = match.group(1)
    return out


def test_bench_moe_entries_are_name_based():
    entries = _bench_moe_entries()
    assert {"deepseek_v4_1_flash", "kimi_k3_1_pro", "glm_5_3_flash"} <= set(entries)
    for geometry in v2_moe_fp4.FP4_MODEL_GEOMETRIES.values():
        if "bench_moe/specs.py" in geometry.geometry_source:
            assert _SOURCE_RE.match(geometry.geometry_source), geometry.geometry_source


@pytest.mark.parametrize("key", sorted(_bench_moe_entries()))
def test_bench_moe_geometry_matches_built_in_models(key):
    preset = _bench_moe_entries()[key]
    literal = moe_v1_models._builtin_model_literals()[preset]
    geometry = v2_moe_fp4.get_geometry(key)
    assert geometry.key == key
    assert {field: getattr(geometry, field) for field in _SHAPE_FIELDS} == {
        field: literal[field] for field in _SHAPE_FIELDS
    }
    v2_moe_fp4.validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)


def test_bench_moe_geometry_preset_may_differ_from_key():
    geometry = v2_moe_fp4.bench_moe_geometry("alias_model", "glm_5_3_flash")
    reference = v2_moe_fp4.get_geometry("glm_5_3_flash")
    assert geometry.key == "alias_model"
    assert geometry.geometry_source == (
        'tests/microbenchmarks/bench_moe/specs.py:BUILT_IN_MODELS["glm_5_3_flash"]'
    )
    for field in _SHAPE_FIELDS:
        assert getattr(geometry, field) == getattr(reference, field)


def test_bench_moe_geometry_missing_preset_fails_loudly():
    with pytest.raises(ValueError, match=r"'new_model'.*'renamed_preset'.*BUILT_IN_MODELS"):
        v2_moe_fp4.bench_moe_geometry("new_model", "renamed_preset")


def test_fp4_model_geometries_stays_a_string_keyed_dict_literal():
    path = Path(v2_moe_fp4.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "FP4_MODEL_GEOMETRIES"
            for target in node.targets
        )
    ]
    assert len(nodes) == 1 and isinstance(nodes[0], ast.Dict)
    keys = [key.value for key in nodes[0].keys if isinstance(key, ast.Constant)]
    assert all(isinstance(key, str) for key in keys)
    assert keys == list(v2_moe_fp4.FP4_MODEL_GEOMETRIES)
    for key, geometry in v2_moe_fp4.FP4_MODEL_GEOMETRIES.items():
        assert geometry.key == key
