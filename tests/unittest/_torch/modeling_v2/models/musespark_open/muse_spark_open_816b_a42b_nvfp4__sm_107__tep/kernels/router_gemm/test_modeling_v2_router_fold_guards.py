# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guards of the 257..512-row router fold and the row-split router (``kernels/router_gemm/router.py``).

* ``MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER`` accepts 0 only; 1 / 2 (documented unsafe in the served graph) raise.
* The row-split router serves a call only with the routing memo on: it writes only this rank's share of the logits
  rows, so the routing method must not recompute from them.

The module-level knob statements and ``_rrs_memo_on`` are executed from the source with stand-ins (no torch).
"""

import ast
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROUTER = (
    Path(__file__).resolve().parents[9]
    / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep/kernels/router_gemm/router.py"
)


def _tree():
    if not _ROUTER.is_file():
        pytest.skip(f"{_ROUTER} not in this tree")
    return ast.parse(_ROUTER.read_text())


def _knob_block(env):
    """Run the module's statements from ``_FOLD = ...`` through the fold validation against ``env``."""
    body = _tree().body
    start = next(
        i
        for i, n in enumerate(body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_FOLD"
    )
    end = next(
        i
        for i, n in enumerate(body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_router_fold"
    )
    namespace = {"os": types.SimpleNamespace(environ=env)}
    exec(
        compile(ast.Module(body=body[start:end], type_ignores=[]), str(_ROUTER), "exec"), namespace
    )
    return namespace


@pytest.mark.parametrize("fold", ["0", "1"])
def test_trigger_zero_accepted(fold):
    ns = _knob_block(
        {"MUSESPARK_OPEN_TEP8_ROUTER_FOLD": fold, "MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER": "0"}
    )
    assert ns["_FOLD_TRIGGER"] == 0
    assert _knob_block({"MUSESPARK_OPEN_TEP8_ROUTER_FOLD": fold})["_FOLD_TRIGGER"] == 0


@pytest.mark.parametrize("fold", ["0", "1"])
@pytest.mark.parametrize("trigger", ["1", "2", "3"])
def test_unsafe_triggers_refused(fold, trigger):
    with pytest.raises(ValueError, match="only 0 is accepted"):
        _knob_block(
            {
                "MUSESPARK_OPEN_TEP8_ROUTER_FOLD": fold,
                "MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER": trigger,
            }
        )


def _memo_on():
    fn = next(
        n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name == "_rrs_memo_on"
    )
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(_ROUTER), "exec"), namespace)
    return namespace["_rrs_memo_on"]


def test_row_split_router_needs_the_memo():
    memo_on = _memo_on()
    assert memo_on(types.SimpleNamespace(_memo_enabled=True, _routing_memo=None))
    assert not memo_on(types.SimpleNamespace(_memo_enabled=False, _routing_memo=None))
    assert not memo_on(types.SimpleNamespace(_memo_enabled=True))
    assert not memo_on(None)


def test_row_split_router_call_is_gated_on_the_memo():
    fn = next(
        n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name == "_router_fold_call"
    )
    gates = [
        ast.unparse(n.test)
        for n in ast.walk(fn)
        if isinstance(n, ast.If) and "_RRS_MODE" in ast.unparse(n.test)
    ]
    assert gates and all("_rrs_memo_on(routing)" in g for g in gates)
