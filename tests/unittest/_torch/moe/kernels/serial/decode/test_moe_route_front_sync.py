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
"""Source-level checks for cluster-scope mbarrier waits in MoE decode front kernels.

Peer CTAs push data into local shared memory with ``cp.async.bulk.shared::cluster``
(``_bulk_push``), which releases the destination mbarrier at cluster scope.
The destination CTA must synchronize at cluster scope before it loads the received buffer.
A CTA-scope ``cute.arch.mbarrier_wait`` does not synchronize with peer CTAs under the PTX
memory model.
Both kernels wait through ``_mbar_wait_cluster_acquire``, which spins on a relaxed
cluster-scope try-wait and then issues ``prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)``.
"""

import ast
import functools
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_KERNELS = Path(__file__).resolve().parents[7] / "tensorrt_llm" / "_torch" / "kernels" / "blackwell"
_ROUTE_FRONT = "moe_route_front.py"
_ROUTER_GEMM = "moe_router_gemm.py"

_HELPER = "_mbar_wait_cluster_acquire"
_WAIT = "prims.mbarrier_try_wait_parity"
_FENCE = "prims.fence_sync_restrict"
_CTA_WAITS = ("cute.arch.mbarrier_wait", "cute.arch.mbarrier_try_wait")

# (filename, class_name, method_name, receive_barrier, receive_load_callee, local_cta_barriers)
_CASES = [
    pytest.param(
        _ROUTE_FRONT,
        "MoeRouteFrontKernel",
        "_route_cta_lean",
        "mbar_ptr",
        "_ld_shared",
        frozenset(),
        id="moe_route_front-lean",
    ),
    pytest.param(
        _ROUTER_GEMM,
        "MoeRouterGemmKernel",
        "kernel",
        "recv_mbar",
        "_ld_shared_v4_f32",
        frozenset({"full_mbar + kt", "acc_mbar"}),
        id="moe_router_gemm-recv",
    ),
]


@functools.lru_cache(maxsize=None)
def _module(filename: str) -> ast.Module:
    path = _KERNELS / filename
    return ast.parse(path.read_text(), filename=str(path))


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _method(module: ast.Module, cls: str, name: str) -> ast.FunctionDef:
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found")


def _calls(node: ast.AST) -> list[ast.Call]:
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    return sorted(calls, key=lambda c: (c.lineno, c.col_offset))


def _callee(call: ast.Call) -> str:
    return ast.unparse(call.func)


def _arg(call: ast.Call, index: int) -> str:
    return ast.unparse(call.args[index]) if len(call.args) > index else ""


def _keywords(call: ast.Call) -> dict[str, str]:
    return {k.arg: ast.unparse(k.value) for k in call.keywords}


def _only(items: list, what: str):
    assert len(items) == 1, f"expected exactly one {what}, found {len(items)}"
    return items[0]


def test_cluster_wait_helper_uses_relaxed_wait_and_acquire_fence() -> None:
    """Verify ``_mbar_wait_cluster_acquire`` uses a relaxed cluster wait and acquire fence."""
    helper = _function(_module(_ROUTE_FRONT), _HELPER)
    stmts = [
        stmt
        for stmt in helper.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    assert len(stmts) == 2, f"expected spin loop and fence in {_HELPER}, found {len(stmts)} stmts"

    spin, fence_stmt = stmts
    assert (
        isinstance(spin, ast.While) and len(spin.body) == 1 and isinstance(spin.body[0], ast.Pass)
    ), f"expected `while not ...: pass` in {_HELPER}"
    assert isinstance(spin.test, ast.UnaryOp) and isinstance(spin.test.op, ast.Not)
    wait_call = spin.test.operand
    assert isinstance(wait_call, ast.Call) and _callee(wait_call) == _WAIT
    assert _arg(wait_call, 0) == "mbar_ptr"
    assert _arg(wait_call, 1) == "phase"
    keywords = _keywords(wait_call)
    assert keywords.get("scope") == "prims.MBarrierScope.CLUSTER", keywords
    assert keywords.get("order") == "prims.MemOrder.RELAXED", keywords

    assert isinstance(fence_stmt, ast.Expr) and isinstance(fence_stmt.value, ast.Call)
    assert _callee(fence_stmt.value) == _FENCE
    assert _arg(fence_stmt.value, 0) == "prims.MemOrder.ACQUIRE"


@pytest.mark.parametrize(
    ("filename", "cls", "method_name", "barrier", "load_callee", "local_barriers"),
    _CASES,
)
def test_no_cta_scope_wait_on_bulk_push_receive_barriers(
    filename: str,
    cls: str,
    method_name: str,
    barrier: str,
    load_callee: str,
    local_barriers: frozenset[str],
) -> None:
    """Reject CTA-scope waits on barriers completed by peer ``_bulk_push`` transfers."""
    del load_callee
    method = _method(_module(filename), cls, method_name)
    cta_waits = [c for c in _calls(method) if _callee(c) in _CTA_WAITS]
    bad = [c for c in cta_waits if _arg(c, 0) == barrier or _arg(c, 0) not in local_barriers]
    assert not bad, (
        f"{filename}:{cls}.{method_name} uses a CTA-scope wait on a peer-completed barrier:\n"
        + "\n".join(f"  line {c.lineno}: {ast.unparse(c)}" for c in bad)
    )


@pytest.mark.parametrize(
    ("filename", "cls", "method_name", "barrier", "load_callee", "local_barriers"),
    _CASES,
)
def test_bulk_push_receive_wait_orders_peer_loads(
    filename: str,
    cls: str,
    method_name: str,
    barrier: str,
    load_callee: str,
    local_barriers: frozenset[str],
) -> None:
    """Verify each receive barrier waits at cluster scope between push and shared-memory loads."""
    del local_barriers
    method = _method(_module(filename), cls, method_name)
    calls = _calls(method)

    push = _only([c for c in calls if _callee(c) == "_bulk_push"], "_bulk_push")
    commit = _only([c for c in calls if _callee(c) == "_bulk_commit"], "_bulk_commit")
    wait = _only(
        [c for c in calls if _callee(c) == _HELPER and _arg(c, 0) == barrier],
        f"{_HELPER} on {barrier}",
    )
    assert _arg(wait, 1) == "0", ast.unparse(wait)
    arrive = _only(
        [c for c in calls if _callee(c) == "_cluster_arrive_relaxed"],
        "_cluster_arrive_relaxed",
    )
    receive_base = "srbuf" if filename == _ROUTE_FRONT else "base"
    recv_loads = [
        c
        for c in calls
        if _callee(c) == load_callee
        and any(isinstance(n, ast.Name) and n.id == receive_base for n in ast.walk(c.args[0]))
    ]
    assert recv_loads, f"expected {load_callee} loads after {barrier} wait in {filename}"
    assert push.lineno < commit.lineno < wait.lineno < arrive.lineno < recv_loads[0].lineno
