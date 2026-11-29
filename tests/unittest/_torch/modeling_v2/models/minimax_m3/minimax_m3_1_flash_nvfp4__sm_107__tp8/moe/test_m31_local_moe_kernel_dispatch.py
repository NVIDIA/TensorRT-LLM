# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import copy
import inspect
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_KERNEL = (
    Path(__file__).resolve().parents[1]
    / "local_moe"
    / "m31_local_moe_kernel.py"
)


def _dispatch_prefix(local: bool):
    tree = ast.parse(_KERNEL.read_text())
    function = copy.deepcopy(
        next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "m3_moe_kernel"
        )
    )
    function.decorator_list = []
    function.returns = None
    for argument in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]:
        argument.annotation = None

    lane_assignment = next(
        index
        for index, statement in enumerate(function.body)
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "lane" for target in statement.targets)
    )
    function.body = function.body[: lane_assignment + 1]
    function.body.append(
        ast.Return(
            value=ast.Tuple(
                elts=[ast.Name(id=name, ctx=ast.Load()) for name in ("tidx", "bx", "warp", "lane")],
                ctx=ast.Load(),
            )
        )
    )

    arch = types.SimpleNamespace(
        thread_idx=lambda: (37, 0, 0),
        block_idx=lambda: (17, 0, 0),
        warp_idx=lambda: 1,
        make_warp_uniform=lambda value: value + 2,
    )
    namespace = {
        "LOCAL": local,
        "_smid": lambda: 73,
        "cute": types.SimpleNamespace(arch=arch),
        "cutlass": types.SimpleNamespace(const_expr=bool),
    }
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(_KERNEL), "exec"), namespace)
    return namespace["m3_moe_kernel"]


@pytest.mark.parametrize("local, expected_block, expected_loads", [(False, 17, []), (True, 91, [73])])
def test_local_kernel_maps_the_physical_sm_to_its_logical_cta(
    local: bool, expected_block: int, expected_loads: list[int]
) -> None:
    loads = []

    class StaticMap:
        def load(self, *, idx: int) -> int:
            loads.append(idx)
            return 91

    kernel = _dispatch_prefix(local)
    arguments = [object()] * len(inspect.signature(kernel).parameters)
    arguments[-1] = StaticMap()

    assert kernel(*arguments) == (37, expected_block, 3, 5)
    assert loads == expected_loads
