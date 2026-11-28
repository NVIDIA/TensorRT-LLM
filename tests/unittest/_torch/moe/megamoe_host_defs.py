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
"""The MegaMoE op module's host definitions, loaded for CPU tests without TRT-LLM or CUDA."""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, NamedTuple

import pytest

_OP = (
    Path(__file__).resolve().parents[4]
    / "tensorrt_llm/_torch/moe/custom_ops/cute_dsl_megamoe_custom_op.py"
)
_SELECTED = (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)
# Their torch.library decorators need the real torch.
_UNDECORATED = ("_", "cute_dsl_megamoe_nvfp4_blackwell")

# Measured SM107 cluster occupancy by cluster size (212 SMs; GPC packing gives 46 four-CTA
# clusters, so the [2, 1, 1] fallback of the [4, 1, 1] defaults holds more CTAs).
SM107_CLUSTER_OCCUPANCY = {1: 212, 2: 106, 4: 46, 8: 22}


def _host_definition_nodes() -> list:
    """Every module-level and ``IS_MEGAMOE_OP_AVAILABLE`` definition but the torch op registration."""
    nodes = [ast.parse("from __future__ import annotations").body[0]]
    for node in ast.parse(_OP.read_text()).body:
        if isinstance(node, _SELECTED):
            nodes.append(node)
        elif (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "IS_MEGAMOE_OP_AVAILABLE"
        ):
            for child in node.body:
                if isinstance(child, ast.Assign) and ast.unparse(child.value).startswith(
                    "torch.library."
                ):
                    continue
                if isinstance(child, _SELECTED):
                    if isinstance(child, ast.FunctionDef) and child.name in _UNDECORATED:
                        child.decorator_list = []
                    nodes.append(child)
    return nodes


def load_megamoe_host_definitions(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    generic_kernel: type,
    genphase_kernel: type,
    max_active_clusters: Callable[..., int],
) -> types.ModuleType:
    """The op module's host definitions as module ``name``, run against stubs: ``generic_kernel``
    and ``genphase_kernel`` stand for the Rubin kernel classes (also behind the kernel packages'
    imports), and ``max_active_clusters(cluster_size, ...)`` for the GPU occupancy query."""
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.__dict__.update(
        NamedTuple=NamedTuple,
        dataclasses=dataclasses,
        functools=functools,
        inspect=inspect,
        weakref=weakref,
        torch=SimpleNamespace(bfloat16="torch.bfloat16"),
        cutlass=SimpleNamespace(BFloat16="torch.bfloat16", Int32="int32", Int64="int64"),
        TunableRunner=object,
        logger=SimpleNamespace(debug=lambda *args: None, warning_once=lambda *args, **kw: None),
        get_sm_version=lambda: 107,
        ceil_div=lambda a, b: (a + b - 1) // b,
        pad_up=lambda a, b: (a + b - 1) // b * b,
    )
    nodes = _host_definition_nodes()
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_OP), "exec"), module.__dict__)
    module.IS_MEGAMOE_OP_AVAILABLE = True
    module.RubinInferenceGenphaseMegaMoE = genphase_kernel
    module.RubinInferenceMegaMoE = generic_kernel
    monkeypatch.setattr(module, "_max_active_clusters", max_active_clusters)
    package = "tensorrt_llm._torch.moe.kernels.cutedsl_megamoe"
    imports = {
        "cutlass.cute.nvgpu": {"OperandMajorMode": SimpleNamespace(K="K")},
        "tensorrt_llm._torch.moe.kernels.megamoe_kernels": {
            "BlackwellInferenceMegaMoE": generic_kernel,
            "RubinInferenceMegaMoE": generic_kernel,
            "RubinInferenceGenphaseMegaMoE": genphase_kernel,
        },
        package + ".api": {"ImplDesc": dict, "ProblemDesc": dict},
        package + ".quant_def": {
            "CombineFormat": SimpleNamespace(parse=lambda value: value),
            "QuantKind": SimpleNamespace(nvfp4=SimpleNamespace(instruction_k=lambda mode: 128)),
        },
    }
    for stub_name, values in imports.items():
        stub = types.ModuleType(stub_name)
        stub.__dict__.update(values)
        monkeypatch.setitem(sys.modules, stub_name, stub)
    return module
