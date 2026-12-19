# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from typing import List

import pytest

pytestmark = pytest.mark.cpu_only


def _pp_loop_calls() -> List[str]:
    src_path = (
        Path(__file__).resolve().parents[4]
        / "tensorrt_llm"
        / "_torch"
        / "pyexecutor"
        / "py_executor.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_executor_loop_pp":
            calls: List[str] = []
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "self"
                ):
                    calls.append(sub.func.attr)
            return calls
    raise AssertionError("_executor_loop_pp not found")


def test_executor_loop_pp_handles_v1_paused_requests() -> None:
    calls = _pp_loop_calls()
    assert "_terminate_requests" in calls
    assert "_pause_requests" in calls
