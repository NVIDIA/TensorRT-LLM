# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-free executor fixtures."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def ray_executor_cls(monkeypatch: pytest.MonkeyPatch) -> type:
    """Load the real executor and bind its error decorator to the same Ray double."""
    from tensorrt_llm.executor.ray import utils
    from tensorrt_llm.llmapi.engine_client import rpc_proxy_mixin

    ray = ModuleType("ray")
    ray.exceptions = SimpleNamespace(
        RayError=type("RayError", (Exception,), {}),
        RayTaskError=type("RayTaskError", (Exception,), {}),
        RayActorError=type("RayActorError", (Exception,), {}),
        GetTimeoutError=type("GetTimeoutError", (Exception,), {}),
    )
    ray.get = Mock()
    ray.put = Mock()
    ray.kill = Mock()
    ray.is_initialized = Mock(return_value=False)
    ray.shutdown = Mock()
    ray.util = ModuleType("ray.util")
    ray.util.remove_placement_group = Mock()
    placement = ModuleType("ray.util.placement_group")
    placement.get_current_placement_group = Mock()
    placement.placement_group = Mock()
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.PlacementGroupSchedulingStrategy = Mock()
    gpu_worker = ModuleType("tensorrt_llm.executor.ray.gpu_worker")
    gpu_worker.RayGPUWorker = Mock()
    gpu_worker.RayWorkerWrapper = Mock()
    for module in (ray, ray.util, placement, strategies, gpu_worker):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(utils, "ray", ray)

    # Keep the cluster imports out of the normal executor module cache.
    source = Path(rpc_proxy_mixin.__file__).with_name("ray_executor.py")
    spec = importlib.util.spec_from_file_location(
        "tensorrt_llm.llmapi.engine_client._submit_test", source
    )
    assert spec is not None and spec.loader is not None
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)
    return executor.RayExecutor
