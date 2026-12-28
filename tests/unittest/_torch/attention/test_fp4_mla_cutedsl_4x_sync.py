# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-level checks of cluster-scope mbarrier waits in the 4x FP4 MLA decode kernel.

Peer CTAs write ``sBlockMax``, ``sDenom``, and the landed ``P`` / ``[PSF|META]`` buffers through
``shared::cluster`` ``st.async`` or ``cp.async.bulk`` with ``mbarrier::complete_tx::bytes``, and
release credit barriers remotely across CTA pairs. Those releases occur at cluster scope, so the
receiving CTA must acquire at cluster scope. CTA-scope waits such as ``cute.arch.mbarrier_test_wait``
or default-scope ``prims.mbarrier_try_wait_parity`` do not synchronize with another CTA under the PTX
memory model. This test parses the kernel source without requiring a GPU or cutlass installation.
"""

import ast
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_KERNEL = (
    Path(importlib.util.find_spec("tensorrt_llm").origin).parent
    / "_torch"
    / "attention"
    / "backends"
    / "fp4_mla"
    / "fp4_mla_cutedsl_4x.py"
)
_TRY_WAIT = "prims.mbarrier_try_wait_parity"
_FENCE = "prims.fence_sync_restrict"
_CTA_DSL_WAITS = (
    "cute.arch.mbarrier_test_wait",
    "cute.arch.mbarrier_try_wait",
    "cute.arch.mbarrier_wait",
)


@pytest.fixture(scope="module")
def module() -> ast.Module:
    """Parse the 4x FP4 MLA kernel AST once per test module."""
    return ast.parse(_KERNEL.read_text(), filename=str(_KERNEL))


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    """Return the module-level function ``name``."""
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {_KERNEL.name}")


def _calls(node: ast.AST) -> list[ast.Call]:
    """Return every call under ``node`` in source order."""
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    return sorted(calls, key=lambda c: (c.lineno, c.col_offset))


def _callee(call: ast.Call) -> str:
    """Return the called expression as source text."""
    return ast.unparse(call.func)


def _arg(call: ast.Call, index: int) -> str:
    """Return positional argument ``index`` as source text, or an empty string."""
    return ast.unparse(call.args[index]) if len(call.args) > index else ""


def _keywords(call: ast.Call) -> dict[str, str]:
    """Return keyword arguments of ``call`` as source text."""
    return {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg is not None}


def test_no_cta_scope_cute_mbarrier_wait_in_4x_kernel(module: ast.Module) -> None:
    """Verify the 4x kernel does not call CTA-scope cute.arch mbarrier waits."""
    bad = [c for c in _calls(module) if _callee(c) in _CTA_DSL_WAITS]
    assert not bad, "4x kernel must not use CTA-scope cute.arch mbarrier waits:\n" + "\n".join(
        f"  line {c.lineno}: {ast.unparse(c)}" for c in bad
    )


def test_cluster_wait_and_early_probe_helpers_acquire_at_cluster_scope(module: ast.Module) -> None:
    """Verify _ds_wait_cluster, _ds_seen, and _ds_wait_unless use relaxed cluster waits plus acquire fence."""
    wait_cluster = _function(module, "_ds_wait_cluster")
    wc_waits = [c for c in _calls(wait_cluster) if _callee(c) == _TRY_WAIT]
    assert len(wc_waits) == 1
    wc_kw = _keywords(wc_waits[0])
    assert wc_kw.get("scope") == "prims.MBarrierScope.CLUSTER", wc_kw
    assert wc_kw.get("order") == "prims.MemOrder.RELAXED", wc_kw
    wc_fences = [
        c
        for c in _calls(wait_cluster)
        if _callee(c) == _FENCE and _arg(c, 0) == "prims.MemOrder.ACQUIRE"
    ]
    assert len(wc_fences) == 1
    assert wc_fences[0].lineno > wc_waits[0].lineno

    seen = _function(module, "_ds_seen")
    seen_waits = [c for c in _calls(seen) if _callee(c) == _TRY_WAIT]
    assert len(seen_waits) == 1
    seen_kw = _keywords(seen_waits[0])
    assert seen_kw.get("time_limit") == "0", seen_kw
    assert seen_kw.get("scope") == "prims.MBarrierScope.CLUSTER", seen_kw
    assert seen_kw.get("order") == "prims.MemOrder.RELAXED", seen_kw

    wait_unless = _function(module, "_ds_wait_unless")
    wu_waits = [c for c in _calls(wait_unless) if _callee(c) == _TRY_WAIT]
    assert len(wu_waits) == 1
    wu_kw = _keywords(wu_waits[0])
    assert wu_kw.get("scope") == "prims.MBarrierScope.CLUSTER", wu_kw
    assert wu_kw.get("order") == "prims.MemOrder.RELAXED", wu_kw
    # The acquire fence must run as a top-level statement after the conditional wait so early hits acquire too.
    top_level_fences = [
        stmt.value
        for stmt in wait_unless.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and _callee(stmt.value) == _FENCE
        and _arg(stmt.value, 0) == "prims.MemOrder.ACQUIRE"
    ]
    assert len(top_level_fences) == 1
    assert top_level_fences[0].lineno > wu_waits[0].lineno


@pytest.mark.parametrize(
    ("fn_name", "barrier_expr", "expected_count"),
    [
        ("_r93_replay_peer", "full", 1),
        ("_r93_prep_pv", "bars.subview(DS_BAR_META_LANDED)", 1),
        ("_r93_issue_pv", "bars.subview(8)", 1),
        ("_r93_issue_pv", "bars.subview(DS_BAR_META_LANDED)", 1),
        ("_r93_pack", "bars.subview(ctm.Int32(23) + max_bank)", 1),
        ("ordered_v30_six_yield_kernel", "bars.subview(DS_BAR_META_FREE)", 2),
        ("ordered_v30_six_yield_kernel", "bars.subview(7)", 1),
        ("ordered_v30_six_yield_kernel", "bars.subview(6)", 1),
        ("ordered_v30_six_yield_kernel", "bars.subview(25)", 1),
    ],
)
def test_shared_cluster_mailbox_and_peer_credit_waits_use_cluster_scope(
    module: ast.Module,
    fn_name: str,
    barrier_expr: str,
    expected_count: int,
) -> None:
    """Verify every shared::cluster mailbox and peer-pair credit wait uses _ds_wait_cluster."""
    fn = _function(module, fn_name)
    calls = _calls(fn)
    cta_waits = [c for c in calls if _callee(c) == "_ds_wait" and _arg(c, 0) == barrier_expr]
    assert not cta_waits, (
        f"{fn_name} must not use CTA-scope _ds_wait on {barrier_expr}:\n"
        + "\n".join(f"  line {c.lineno}: {ast.unparse(c)}" for c in cta_waits)
    )
    cluster_waits = [
        c for c in calls if _callee(c) == "_ds_wait_cluster" and _arg(c, 0) == barrier_expr
    ]
    assert len(cluster_waits) == expected_count, (
        f"expected {expected_count} _ds_wait_cluster call(s) on {barrier_expr} in {fn_name}, "
        f"found {len(cluster_waits)}"
    )
