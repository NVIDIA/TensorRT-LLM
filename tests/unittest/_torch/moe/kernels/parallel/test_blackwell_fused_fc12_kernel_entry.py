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

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[6]
_KERNEL_SOURCE = (
    _ROOT
    / "tensorrt_llm/_torch/moe/kernels/blackwell/"
    "blackwell_contiguous_grouped_blockscaled_gemm_fused_fc12_mxfp8.py"
)
_KERNEL_CLASS = "Sm100BlockScaledContiguousGroupedGemmFusedFc12Kernel"


class _PrefetchObserved(Exception):
    pass


def _extract_kernel_class() -> type:
    tree = ast.parse(_KERNEL_SOURCE.read_text())
    original = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == _KERNEL_CLASS
    )
    kernel = next(
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name == "kernel"
    )
    kernel.decorator_list = []
    selected = ast.ClassDef(
        name=original.name,
        bases=[],
        keywords=[],
        body=[kernel],
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            selected,
        ],
        type_ignores=[],
    )
    namespace: dict[str, object] = {}
    exec(compile(ast.fix_missing_locations(module), str(_KERNEL_SOURCE), "exec"), namespace)
    return cast(type, namespace[_KERNEL_CLASS])


def test_tma_b_warp_prefetches_fc1_b_descriptor_first() -> None:
    kernel_class = _extract_kernel_class()
    kernel = kernel_class.kernel
    instance = kernel_class.__new__(kernel_class)
    instance.tma_b_warp_id = 9
    instance.gather_a_warp_id = (4, 5, 6, 7)

    fc1_b_descriptor = object()
    calls: list[object] = []

    def prefetch_descriptor(descriptor: object) -> None:
        calls.append(descriptor)
        raise _PrefetchObserved

    kernel.__globals__.update(
        cute=SimpleNamespace(
            arch=SimpleNamespace(warp_idx=lambda: 9, make_warp_uniform=lambda warp: warp)
        ),
        cpasync=SimpleNamespace(prefetch_descriptor=prefetch_descriptor),
    )
    arguments = {
        name: object()
        for name in inspect.signature(kernel).parameters
        if name != "self"
    }
    arguments["tma_atom_fc1_b"] = fc1_b_descriptor

    with pytest.raises(_PrefetchObserved):
        kernel(instance, **arguments)

    assert calls == [fc1_b_descriptor]
