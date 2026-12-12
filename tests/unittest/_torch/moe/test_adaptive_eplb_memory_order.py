# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts: adaptive EPLB holds its device memory before the KV cache is sized.

The KV-cache estimate counts what the device holds when it measures. Adaptive EPLB's replica
slots, route tables and statistics must therefore exist by then, and what runs later (the
calibration and runtime start in the CUDA graph warmup, the decisions while serving) must not keep
device memory of its own: a calibration's transient tensors go back to the device before the
capture. These tests read the sources, so they need neither torch nor a GPU.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4]
_CREATOR = _ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor_creator.py"
_ADAPTIVE = _ROOT / "tensorrt_llm/_torch/moe/fused_moe/adaptive_eplb"
# torch calls that allocate a tensor.
_ALLOCATIONS = {
    "empty",
    "zeros",
    "ones",
    "full",
    "tensor",
    "arange",
    "rand",
    "randn",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "empty_strided",
}


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _function(tree: ast.AST, name: str, cls: str | None = None) -> ast.FunctionDef:
    scope = tree
    if cls is not None:
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node: ast.AST) -> list[tuple[int, str]]:
    """``(line, dotted callee)`` of every call under ``node``, in source order."""
    found = []
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            found.append((call.lineno, ast.unparse(call.func)))
    return sorted(found)


def _first(calls: list[tuple[int, str]], suffix: str) -> int:
    lines = [line for line, name in calls if name.endswith(suffix)]
    assert lines, f"no call to {suffix}"
    return lines[0]


def test_the_load_balancer_prepares_its_runtime_before_the_kv_cache_is_sized():
    calls = _calls(_function(_tree(_CREATOR), "_create_py_executor"))
    prepared = _first(calls, "moe_load_balancer.prepare_runtime")
    # The KV cache is sized from free memory (no estimation) in build_managers, or from the
    # memory the estimation executor (built and warmed up in create_py_executor_instance) leaves.
    for later in (
        "KvCacheCreator",
        "kv_cache_creator.try_prepare_estimation",
        "kv_cache_creator.build_managers",
        "create_py_executor_instance",
        "kv_cache_creator.configure_kv_cache_capacity",
    ):
        assert prepared < _first(calls, later), later


def test_the_device_state_of_every_layer_exists_after_prepare_runtime():
    balancer = _tree(_ADAPTIVE / "balancer.py")
    calls = _calls(_function(balancer, "prepare_runtime", "AdaptiveMoeLoadBalancer"))
    # The layers' statistics and route tables are bound before the slot planes move.
    assert _first(calls, "prepare_layers") < _first(calls, "migrate_model_weights")
    bound = {name for _, name in _calls(_function(balancer, "prepare_device_state"))}
    assert {"manager.recording_flag", "manager.statistics", "manager.route_tables"} <= bound
    binds = {
        name for _, name in _calls(_function(_tree(_ADAPTIVE / "transport.py"), "prepare_layers"))
    }
    assert "layer.prepare_device_state" in binds
    # Each getter builds its buffer once; later callers (start_runtime) get the same tensor.
    for getter, field in (
        ("statistics", "_statistics"),
        ("route_tables", "_route_tables"),
        ("recording_flag", "_recording_flag"),
    ):
        body = _function(balancer, getter, "AdaptiveMoeLoadBalancer").body
        guard = next(node for node in body if isinstance(node, ast.If))
        assert ast.unparse(guard.test) == f"self.{field} is None", getter


@pytest.mark.parametrize("method", ["before_capture", "_calibrate", "start_runtime"])
def test_the_warmup_steps_allocate_no_tensor_of_their_own(method):
    """The calibration and the runtime start run in the CUDA graph warmup, which follows the KV
    cache's sizing when the estimation is skipped; the kernels they launch use the backend's
    buffers."""
    body = _function(_tree(_ADAPTIVE / "balancer.py"), method, "AdaptiveMoeLoadBalancer")
    allocations = [
        name
        for _, name in _calls(body)
        if name.startswith("torch.") and name.split(".")[-1] in _ALLOCATIONS
    ]
    assert not allocations, (method, allocations)


def test_a_calibration_returns_its_transient_memory_before_the_capture():
    """A calibration that is not read from the cache allocates transient tensors (the snapshots'
    scratch, the timer's inputs and routes); ``before_capture`` empties the allocator's cache right
    after it, as the capture's private pool cannot reuse those cached blocks."""
    balancer = _tree(_ADAPTIVE / "balancer.py")
    calls = _calls(_function(balancer, "before_capture", "AdaptiveMoeLoadBalancer"))
    calibrated = _first(calls, "self._calibrate")
    emptied = [line for line, name in calls if name == "torch.cuda.empty_cache"]
    assert emptied and min(emptied) > calibrated, (calibrated, emptied)
    assert min(emptied) < _first(calls, "self.start_runtime")


def test_the_runtime_keeps_its_buffers_on_the_host():
    """The runtime's copies of the device statistics and route tables are host (pinned) tensors,
    and none of its allocations names another device."""
    tree = _tree(_ADAPTIVE / "runtime.py")
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func).startswith("torch.")):
            continue
        if ast.unparse(call.func).split(".")[-1] not in _ALLOCATIONS:
            continue
        device = next((k.value for k in call.keywords if k.arg == "device"), None)
        where = f"runtime.py:{call.lineno}"
        if device is not None:
            assert isinstance(device, ast.Constant) and device.value == "cpu", where
        source = ast.unparse(call.args[0]) if call.args else ""
        if ast.unparse(call.func).endswith("_like") and ("storage" in source or "tables" in source):
            assert device is not None, where
