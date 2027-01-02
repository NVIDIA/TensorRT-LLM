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
"""Check cross-CTA mbarrier synchronization in ``fp8_block_scale_low_m_gemm.py``.

In both the low-M and mid-M split-K kernels, peer CTAs arrive on handoff barriers
and write partials into the owner's shared-memory mailbox at cluster scope
(``cp.async.bulk``, ``st.async``, and remote ``mbarrier.arrive``). A CTA-scope
``cute.arch.mbarrier_wait`` does not establish cluster acquire visibility for those
releases. These CPU-only checks inspect the kernel AST directly.
"""

import ast
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_SPEC = importlib.util.find_spec("tensorrt_llm")
assert _SPEC is not None and _SPEC.origin is not None
_KERNEL = (
    Path(_SPEC.origin).parent / "_torch" / "kernels" / "blackwell" / "fp8_block_scale_low_m_gemm.py"
)

_HELPER = "_mbarrier_wait_cluster"
_WAIT = "prims.mbarrier_try_wait_parity"
_FENCE = "prims.fence_sync_restrict"
_CTA_WAITS = (
    "cute.arch.mbarrier_test_wait",
    "cute.arch.mbarrier_try_wait",
    "cute.arch.mbarrier_wait",
)

# (class_name, method_name, barrier_expr, after_callee, before_callee)
_CLUSTER_WAITS = [
    ("Fp8BlockScaleLowMGemmKernel", "epilogue", "peers_quantized", None, "_bulk_copy_to_peer"),
    (
        "Fp8BlockScaleLowMGemmKernel",
        "epilogue",
        "mbox_full",
        "_bulk_copy_to_peer",
        "_lds_v4_f32",
    ),
    (
        "Fp8BlockScaleMidMGemmKernel",
        "epilogue",
        "storage.peers_done",
        "_mbarrier_arrive_remote",
        "_st_async_v4_f32",
    ),
    (
        "Fp8BlockScaleMidMGemmKernel",
        "epilogue",
        "storage.mbox_full",
        "_st_async_v4_f32",
        "_lds_v4_f32",
    ),
]


@pytest.fixture(scope="module")
def module() -> ast.Module:
    """Parse ``fp8_block_scale_low_m_gemm.py`` once per test module."""
    return ast.parse(_KERNEL.read_text(), filename=str(_KERNEL))


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    """Return the module-level function ``name``."""
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {_KERNEL.name}")


def _method(module: ast.Module, cls: str, name: str) -> ast.FunctionDef:
    """Return method ``name`` of class ``cls``."""
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found in {_KERNEL.name}")


def _calls(node: ast.AST) -> list[ast.Call]:
    """Return every call under ``node`` in source order."""
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    return sorted(calls, key=lambda c: (c.lineno, c.col_offset))


def _callee(call: ast.Call) -> str:
    """Return the callee expression as source text."""
    return ast.unparse(call.func)


def _arg(call: ast.Call, index: int) -> str:
    """Return positional argument ``index`` as source text, or an empty string."""
    return ast.unparse(call.args[index]) if len(call.args) > index else ""


def _only(calls: list[ast.Call], what: str) -> ast.Call:
    """Return the single call in ``calls`` or fail with ``what``."""
    assert len(calls) == 1, f"expected exactly one {what}, found {len(calls)}"
    return calls[0]


def test_cluster_wait_helper_acquires_at_cluster_scope(module: ast.Module) -> None:
    """Check that ``_mbarrier_wait_cluster`` uses relaxed cluster poll plus acquire fence."""
    helper = _function(module, _HELPER)
    decorators = [ast.unparse(d) for d in helper.decorator_list]
    assert "cute.jit" in decorators, f"{_HELPER} must be decorated with @cute.jit: {decorators}"

    loops = [n for n in ast.walk(helper) if isinstance(n, ast.While)]
    assert len(loops) == 1, f"{_HELPER} must spin in one while loop"
    loop = loops[0]
    assert isinstance(loop.test, ast.UnaryOp) and isinstance(loop.test.op, ast.Not)
    wait = loop.test.operand
    assert isinstance(wait, ast.Call) and _callee(wait) == _WAIT, ast.unparse(loop.test)
    assert (_arg(wait, 0), _arg(wait, 1)) == ("mbar_ptr", "phase")

    keywords = {k.arg: ast.unparse(k.value) for k in wait.keywords}
    assert keywords.get("scope") == "prims.MBarrierScope.CLUSTER", keywords
    assert keywords.get("order") == "prims.MemOrder.RELAXED", keywords

    calls = _calls(helper)
    fence = _only(
        [c for c in calls if _callee(c) == _FENCE and _arg(c, 0) == "prims.MemOrder.ACQUIRE"],
        f"{_FENCE}(prims.MemOrder.ACQUIRE)",
    )
    assert fence.lineno > loop.lineno
    last = helper.body[-1]
    assert isinstance(last, ast.Expr) and last.value is fence

    stray = [c for c in calls if _callee(c) in _CTA_WAITS or _callee(c).endswith("inline_asm")]
    assert not stray, "\n".join(f"  line {c.lineno}: {ast.unparse(c)}" for c in stray)


def test_remote_arrive_releases_at_cluster_scope(module: ast.Module) -> None:
    """Check that ``_mbarrier_arrive_remote`` uses cluster-scope release semantics."""
    fn = _function(module, "_mbarrier_arrive_remote")
    asm_strings = [
        n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    joined = "\n".join(asm_strings)
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" in joined
    assert "mbarrier.arrive.relaxed.cluster.shared::cluster.b64" not in joined


@pytest.mark.parametrize(
    ("cls", "method", "barrier", "after_callee", "before_callee"),
    _CLUSTER_WAITS,
)
def test_cross_cta_waits_use_cluster_acquire(
    module: ast.Module,
    cls: str,
    method: str,
    barrier: str,
    after_callee: str | None,
    before_callee: str,
) -> None:
    """Check that every cross-CTA handoff wait uses ``_mbarrier_wait_cluster``."""
    fn = _method(module, cls, method)
    calls = _calls(fn)

    cta_scope_waits = [c for c in calls if _callee(c) in _CTA_WAITS and _arg(c, 0) == barrier]
    assert not cta_scope_waits, f"{barrier} must not wait at CTA scope:\n" + "\n".join(
        f"  line {c.lineno}: {ast.unparse(c)}" for c in cta_scope_waits
    )

    wait = _only(
        [c for c in calls if _callee(c) == _HELPER and _arg(c, 0) == barrier],
        f"{_HELPER} on {barrier} in {cls}.{method}",
    )
    assert isinstance(wait.args[1], ast.Constant) and wait.args[1].value == 0

    if after_callee is not None:
        after_calls = [c for c in calls if _callee(c) == after_callee]
        assert after_calls, f"{after_callee} not found in {cls}.{method}"
        assert max(c.lineno for c in after_calls) < wait.lineno

    before_calls = [c for c in calls if _callee(c) == before_callee]
    assert before_calls, f"{before_callee} not found in {cls}.{method}"
    assert wait.lineno < min(c.lineno for c in before_calls)
