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
    Path(__file__).resolve().parents[8]
    / "tensorrt_llm"
    / "_torch"
    / "cute_dsl_kernels"
    / "minimax_m3"
    / "moe"
    / "m3_moe16_kernel.py"
)


def _dispatch_prefix(ticket: bool, timing: bool, events: list[tuple]):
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

    shared_allocation = next(
        index
        for index, statement in enumerate(function.body)
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "s_big" for target in statement.targets)
    )
    function.body = function.body[:shared_allocation]
    function.body.append(
        ast.Return(
            value=ast.Tuple(
                elts=[ast.Name(id=name, ctx=ast.Load()) for name in ("tidx", "bx", "warp", "lane")],
                ctx=ast.Load(),
            )
        )
    )

    class SharedTicket:
        value = None

        def store(self, value: int, *, idx: int) -> None:
            events.append(("ticket_store", idx, value))
            self.value = value

        def load(self, *, idx: int) -> int:
            events.append(("ticket_load", idx))
            return self.value

    arch = types.SimpleNamespace(
        thread_idx=lambda: (0, 0, 0),
        block_idx=lambda: (17, 0, 0),
        warp_idx=lambda: 0,
        make_warp_uniform=lambda value: value,
    )
    cutlass = types.SimpleNamespace(
        AddressSpace=types.SimpleNamespace(smem="smem"),
        Array=lambda *args, **kwargs: SharedTicket(),
        Int32=int,
        Int64=int,
        const_expr=bool,
    )
    namespace = {
        "NG_CAP": 12,
        "NCTA": 128,
        "NSH": 24,
        "TD_STRIDE": 64,
        "TICKET": ticket,
        "TIMING": timing,
        "_atom_add_u64": lambda pointer, value: events.append(("atomic", pointer, value)) or 157,
        "_smid": lambda: 73,
        "_stamp": lambda tdbg, block, slot: events.append(("stamp", block, slot)),
        "cute": types.SimpleNamespace(arch=arch),
        "cutlass": cutlass,
        "prims": types.SimpleNamespace(
            barrier_cta_sync=lambda barrier: events.append(("barrier", barrier))
        ),
    }
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(_KERNEL), "exec"), namespace)
    return namespace["m3_moe_kernel"]


class _Pointer:
    def toint(self) -> int:
        return 4096


class _CounterView:
    def __init__(self, events: list[tuple]) -> None:
        self.events = events

    def subview(self, offset: int):
        self.events.append(("counter_subview", offset))
        return self

    def data_ptr(self) -> _Pointer:
        return _Pointer()


class _TimingBuffer:
    def __init__(self, events: list[tuple]) -> None:
        self.events = events

    def store(self, value: int, *, idx: int) -> None:
        self.events.append(("timing_store", idx, value))


@pytest.mark.parametrize(
    "ticket,timing,expected_block,expected_events",
    [
        (False, False, 17, [("stamp", 17, 0)]),
        (
            True,
            True,
            5,
            [
                ("counter_subview", 104),
                ("atomic", 4096, 1),
                ("ticket_store", 0, 5),
                ("barrier", 0),
                ("ticket_load", 0),
                ("stamp", 5, 0),
                ("timing_store", 383, 73),
            ],
        ),
    ],
)
def test_m3_moe16_kernel_assigns_ticketed_cta_and_records_timing(
    ticket: bool, timing: bool, expected_block: int, expected_events: list[tuple]
) -> None:
    events = []
    kernel = _dispatch_prefix(ticket, timing, events)
    arguments = [object()] * len(inspect.signature(kernel).parameters)
    arguments[11] = _CounterView(events)
    arguments[19] = _TimingBuffer(events)

    assert kernel(*arguments) == (0, expected_block, 0, 0)
    assert events == expected_events
