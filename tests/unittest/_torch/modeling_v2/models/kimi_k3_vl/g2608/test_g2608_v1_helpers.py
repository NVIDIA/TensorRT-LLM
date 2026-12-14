# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Modeling V1 helpers the Kimi K3 Helix16 target carries are this tree's V1 functions token for
token, as their module docstrings state (only the imports differ)."""

import ast
import importlib
import inspect

import pytest

COMMON = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.common"


def _function_ast(module_name: str, name: str) -> str:
    tree = ast.parse(inspect.getsource(importlib.import_module(module_name)))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, (module_name, name)
    return ast.dump(nodes[0], include_attributes=False)


@pytest.mark.parametrize(
    "carried, source, name",
    [
        (f"{COMMON}.helix_kv_mask", "tensorrt_llm._torch.modules.attention", "_helix_zero_kv_mask"),
        (
            f"{COMMON}.spec_positions",
            "tensorrt_llm._torch.models.modeling_speculative",
            "_slice_spec_position_ids",
        ),
    ],
)
def test_carried_helper_is_this_trees_v1_function(carried, source, name):
    assert _function_ast(carried, name) == _function_ast(source, name)
