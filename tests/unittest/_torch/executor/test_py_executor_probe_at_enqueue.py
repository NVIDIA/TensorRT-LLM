# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe at enqueue (TRTLLM_MOONCAKE_STORE_PROBE_AT_ENQUEUE): ``PyExecutor._fetch_and_activate_new_requests``
enqueues the store probes of the requests entering the active set once per pass.

``enqueue_store_probes`` does not deduplicate, so a second enqueue would probe every request twice and double the
per-pass key budget. Source-level check (no torch, no executor).
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_PY_EXECUTOR = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/pyexecutor/py_executor.py"


def _method(tree, cls_name, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{cls_name}.{name} not found")


def test_store_probes_enqueued_once_per_pass():
    method = _method(
        ast.parse(_PY_EXECUTOR.read_text()), "PyExecutor", "_fetch_and_activate_new_requests"
    )
    lookups = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "enqueue_store_probes"
    ]
    assert len(lookups) == 1
