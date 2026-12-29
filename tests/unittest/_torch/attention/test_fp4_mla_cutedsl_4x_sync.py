# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check both ends of cross-CTA handoffs in the 4x FP4 MLA decode kernel.

These CPU checks inspect the source. They do not measure GPU correctness or latency.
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


def _statement_call(stmt: ast.stmt) -> ast.Call:
    assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call), ast.unparse(stmt)
    return stmt.value


def _check_fence(stmt: ast.stmt, order: str) -> None:
    call = _statement_call(stmt)
    assert _callee(call) == _FENCE and _arg(call, 0) == f"prims.MemOrder.{order}"


def _check_tmem_fence(stmt: ast.stmt, position: str) -> None:
    call = _statement_call(stmt)
    assert _callee(call) == "prims.tcgen05_fence"
    assert _arg(call, 0) == f"prims.Tcgen05Fence.{position}_THREAD_SYNC"


def test_cluster_wait_and_early_probe(module: ast.Module) -> None:
    """A probe cannot suspend. Both first-try success and retries must acquire."""
    spin = _function(module, "_ds_spin_cluster")
    (loop,) = spin.body
    assert isinstance(loop, ast.While)
    assert isinstance(loop.test, ast.UnaryOp) and isinstance(loop.test.op, ast.Not)
    retry = loop.test.operand
    assert isinstance(retry, ast.Call) and _callee(retry) == _TRY_WAIT
    (result,) = _function(module, "_ds_seen").body
    assert isinstance(result, ast.Return)
    probe = result.value
    assert isinstance(probe, ast.Call) and _callee(probe) == "prims.mbarrier_wait_parity"
    assert _arg(probe, 2) == "prims.MBarrierWait.TEST"
    for call in (probe, retry):
        assert (_arg(call, 0), _arg(call, 1)) == ("mbar", "phase")
        assert _keywords(call)["scope"] == "prims.MBarrierScope.CLUSTER"
        assert _keywords(call)["order"] == "prims.MemOrder.RELAXED"
    spin_stmt, fence = _function(module, "_ds_wait_cluster").body
    assert _callee(_statement_call(spin_stmt)) == "_ds_spin_cluster"
    _check_fence(fence, "ACQUIRE")


def test_reuse_acquires_both_credits_even_on_probe_hits(module: ast.Module) -> None:
    pack = _function(module, "_r93_pack")
    probes = {
        ast.unparse(stmt.targets[0]): stmt.value
        for stmt in pack.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and _callee(stmt.value) == "_ds_seen"
    }
    assert {_arg(c, 0) for c in probes.values()} == {"pv_done", "source_done"}
    kernel = _function(module, "ordered_v30_six_yield_kernel")
    pack_calls = [c for c in _calls(kernel) if _callee(c) == "_r93_pack"]
    assert pack_calls and all(_barrier_base(c.args[3]) == "6" for c in pack_calls)
    (reuse,) = [
        stmt
        for stmt in pack.body
        if isinstance(stmt, ast.If) and any(_callee(c) == "_ds_spin_cluster" for c in _calls(stmt))
    ]
    first, second, fence = reuse.body
    allowed_spins = {_statement_call(_function(module, "_ds_wait_cluster").body[0])}
    for guard in (first, second):
        assert isinstance(guard, ast.If)
        assert isinstance(guard.test, ast.UnaryOp) and isinstance(guard.test.op, ast.Not)
        probe = probes.pop(ast.unparse(guard.test.operand))
        (stmt,) = guard.body
        spin = _statement_call(stmt)
        assert _callee(spin) == "_ds_spin_cluster"
        assert list(map(ast.unparse, spin.args)) == list(map(ast.unparse, probe.args))
        allowed_spins.add(spin)
    _check_fence(fence, "ACQUIRE")

    # The final metadata wait acquires both preceding drain credits.
    (drain,) = [
        stmt
        for stmt in ast.walk(kernel)
        if isinstance(stmt, ast.If)
        and any(
            isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "drain_phase"
            for s in stmt.body
        )
    ]
    pv, source, meta = map(_statement_call, drain.body[-3:])
    assert _arg(pv, 0) == "bars.subview(ctm.Int32(11) + pair_id)"
    assert _arg(source, 0) == "bars.subview(6)"
    assert _arg(meta, 0) == "bars.subview(DS_BAR_META_FREE)"
    assert all(_arg(c, 1) == "drain_phase" for c in (pv, source, meta))
    assert _callee(meta) == "_ds_wait_cluster"
    allowed_spins.update((pv, source))
    assert {c for c in _calls(module) if _callee(c) == "_ds_spin_cluster"} == allowed_spins


def _barrier_base(expr: ast.expr) -> str:
    """Identify a barrier family by its base index, independent of the bank variable."""
    if not isinstance(expr, ast.Call) or _callee(expr) != "bars.subview":
        return ""
    index = expr.args[0]
    if isinstance(index, ast.BinOp) and isinstance(index.op, ast.Add):
        index = index.left
    if isinstance(index, ast.Call) and _callee(index) == "ctm.Int32":
        index = index.args[0]
    return ast.unparse(index)


def _resolve_operand(fn: ast.FunctionDef, operand: ast.expr) -> ast.expr:
    """Follow simple local assignments before the operand's use."""
    assignments = sorted(
        (s for s in ast.walk(fn) if isinstance(s, ast.Assign)), key=lambda s: s.lineno, reverse=True
    )
    for stmt in assignments:
        if not isinstance(operand, ast.Name):
            break
        if stmt.lineno < operand.lineno and ast.unparse(stmt.targets[0]) == operand.id:
            operand = stmt.value
    return operand


def test_remote_releases(module: ast.Module) -> None:
    """Check mapped arrivals and the relayed PTX for pair, P-source and landing credits."""
    relay = _function(module, "_ur_arrive_remote")
    release, instruction = relay.body
    _check_fence(release, "RELEASE")
    ptx = _statement_call(instruction)
    assert _callee(ptx) == "cute_inline_ptx" and _keywords(ptx)["read_only_args"] == "[remote]"
    asm = ast.literal_eval(ptx.args[0])
    assert "cvt.u64.u32 ur_addr, {$r0};" in asm
    assert "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [ur_addr], 1;" in asm
    score_rank = "cute.arch.block_idx_in_cluster() & ctm.Int32(2)"
    for name, target, rank in [
        ("_r93_replay_peer", "bars.subview(ctm.Int32(23) + bank)", "rank ^ ctm.Int32(2)"),
        ("_ds_load_reg_score_half_and_release", "score_empty", score_rank),
        ("_ds_load_reg_tail_score_half_and_release", "score_empty", score_rank),
        ("_dealloc_tmem_cluster", "tmem_dealloc_mbar", "cta_rank ^ 1"),
    ]:
        fn = _function(module, name)
        (arrive,) = [c for c in _calls(fn) if _callee(c) == "prims.mbarrier_arrive"]
        assert _keywords(arrive)["scope"] == "prims.MemScope.CLUSTER"
        assert _keywords(arrive)["relaxed"] == "True"
        if target == "tmem_dealloc_mbar":
            (dealloc_warp,) = fn.body
            assert isinstance(dealloc_warp, ast.If)
            before, release, signal, wait_stmt, after, dealloc = dealloc_warp.body[-6:]
            _check_tmem_fence(before, "BEFORE")
            _check_fence(release, "RELEASE")
            assert _statement_call(signal) is arrive
            wait = _statement_call(wait_stmt)
            assert _callee(wait) == "_ds_wait_cluster" and _arg(wait, 0) == target
            assert _arg(wait, 1) == "ctm.Int32(0)"
            _check_tmem_fence(after, "AFTER")
            assert _callee(_statement_call(dealloc)) == "prims.tcgen05_dealloc"
        else:
            (election,) = [
                stmt
                for stmt in ast.walk(fn)
                if isinstance(stmt, ast.If)
                and ast.unparse(stmt.test) == "prims.elect_sync()"
                and arrive in _calls(stmt)
            ]
            assert _statement_call(election.body[-1]) is arrive
            if target == "score_empty":
                assert len(election.body) == 1
                index = fn.body.index(election)
                assert index >= 2
                load = _statement_call(fn.body[index - 2])
                assert _callee(load) == "cute.arch.fence_view_async_tmem_load"
                _check_tmem_fence(fn.body[index - 1], "BEFORE")
            else:
                _check_fence(election.body[-2], "RELEASE")
        mapped = _resolve_operand(fn, arrive.args[0])
        assert isinstance(mapped, ast.Call) and _callee(mapped) == "_mapa_shared_cluster"
        assert _arg(mapped, 0) == target
        assert ast.unparse(_resolve_operand(fn, mapped.args[1])) == rank
    init = _function(module, "_ur_relay_init")
    slots = {
        ast.unparse(s.targets[0].slice): (
            _barrier_base(s.value.args[0]),
            ast.unparse(_resolve_operand(init, s.value.args[1])),
        )
        for s in init.body
        if isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Subscript)
        and isinstance(s.value, ast.Call)
        and _callee(s.value) == "_ur_mapa_u32"
    }
    assert slots["UR_RELAY_P_CREDIT_BAR"] == ("6", "rank ^ ctm.Int32(2)")
    assert slots["UR_RELAY_LANDED_BAR"] == ("7", "rank ^ ctm.Int32(2)")
    assert slots["UR_RELAY_PAIR_BAR"] == ("1", "rank ^ ctm.Int32(1)")
    for name, slot in [
        ("_r93_issue_pv", "UR_RELAY_P_CREDIT_BAR"),
        ("ordered_v30_six_yield_kernel", "UR_RELAY_LANDED_BAR"),
        ("_ds_pair_sync", "UR_RELAY_PAIR_BAR"),
    ]:
        fn = _function(module, name)
        arrivals = [c for c in _calls(fn) if _callee(c) == "_ur_arrive_remote"]
        operands = [_resolve_operand(fn, c.args[0]) for c in arrivals]
        assert any(isinstance(x, ast.Subscript) and ast.unparse(x.slice) == slot for x in operands)


def test_score_wait_before_mma_reuse(module: ast.Module) -> None:
    kernel = _function(module, "ordered_v30_six_yield_kernel")
    (issuer,) = [
        stmt
        for stmt in ast.walk(kernel)
        if isinstance(stmt, ast.If)
        and ast.unparse(stmt.test) == "pair_rank == ctm.Int32(0)"
        and any(_callee(c) == "_eq_mma_elected" for c in _calls(stmt))
    ]
    reuse = issuer.body[0]
    assert isinstance(reuse, ast.If) and ast.unparse(reuse.test) == "own_index > ctm.Int32(0)"
    wait_stmt, fence = reuse.body
    wait = _statement_call(wait_stmt)
    assert _callee(wait) == "_ds_wait_cluster" and _barrier_base(wait.args[0]) == "3"
    assert _arg(wait, 1) == "own_index - ctm.Int32(1) & ctm.Int32(1)"
    _check_tmem_fence(fence, "AFTER")


def test_peer_waits_cover_remote_producers(module: ast.Module) -> None:
    """Only local Q/K TMA loads and intra-CTA payload/prep signals can use a local wait."""
    local = {"0", "13"} | {"5", "9"}  # Local Q/K loads and local payload/prep signals.
    remote = set()
    waited = set()
    for fn in module.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        aliases = {
            ast.unparse(s.targets[0]): _barrier_base(s.value)
            for s in ast.walk(fn)
            if isinstance(s, ast.Assign) and _barrier_base(s.value)
        }
        calls = _calls(fn)
        for call in calls:
            if not call.args:
                continue
            name = _callee(call)
            base = _barrier_base(call.args[0]) or aliases.get(_arg(call, 0))
            if name in {"_ur_mapa_u32", "_mapa_shared_cluster", "prims.tcgen05_commit"} and base:
                remote.add(base)
            if name == "_ds_wait_local":
                assert base in local, ast.unparse(call)
            elif name in {"_ds_wait_cluster", "_ds_spin_cluster"} and base:
                waited.add(base)
            elif name == _TRY_WAIT:
                assert fn.name in {"_ds_wait_local", "_ds_spin_cluster"}
            elif name == "prims.mbarrier_wait_parity":
                assert fn.name == "_ds_seen"
        if fn.name in {"_ds_pair_sync", "_dealloc_tmem_cluster"}:
            assert any(_callee(c) == "_ds_wait_cluster" for c in calls)
    assert {
        "1",
        "6",
        "7",
        "8",
        "11",
        "21",
        "23",
        "25",
        "DS_BAR_META_LANDED",
        "DS_BAR_META_FREE",
    } <= remote
    assert not remote & local
    assert remote | {"3", "DS_BAR_V_LANDED"} <= waited
