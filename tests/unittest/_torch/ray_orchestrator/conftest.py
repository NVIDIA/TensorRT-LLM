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

import logging
import os
import sys
import time
from collections.abc import Callable, Generator
from typing import Any

import pytest

from tensorrt_llm._utils import mpi_disabled

_logger = logging.getLogger(__name__)


def pytest_configure(config):
    if config.getoption("--run-ray"):
        os.environ["TLLM_DISABLE_MPI"] = "1"
        os.environ["TLLM_RAY_FORCE_LOCAL_CLUSTER"] = "1"
        os.environ["RAY_raylet_start_wait_time_s"] = "120"


os.environ.setdefault("RAY_enable_open_telemetry", "0")
run_ray_flag = "--run-ray" in sys.argv
if run_ray_flag:
    os.environ["TLLM_DISABLE_MPI"] = "1"
    os.environ["TLLM_RAY_FORCE_LOCAL_CLUSTER"] = "1"
    os.environ["RAY_raylet_start_wait_time_s"] = "120"


def pytest_collection_modifyitems(config, items):
    """Skip ray_orchestrator tests when MPI is not disabled.

    Uses hook instead of module-level pytest.skip() which is incompatible
    with conftest loading in pytest 8+.
    """
    if not mpi_disabled():
        skip_ray = pytest.mark.skip(
            reason=
            "Ray tests are only tested in Ray CI stage or with --run-ray flag")
        for item in items:
            if "ray_orchestrator" in item.nodeid:
                item.add_marker(skip_ray)


def wait_for_ray_gpus(min_gpus: int,
                      timeout: float = 30.0,
                      *,
                      raise_on_timeout: bool = True) -> bool:
    """Wait until the active Ray cluster reports at least ``min_gpus`` free GPUs."""
    import ray

    if not ray.is_initialized():
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ray.available_resources().get("GPU", 0.0) >= min_gpus:
            return True
        time.sleep(0.1)
    available = ray.available_resources().get("GPU", 0.0)
    message = (f"Timed out after {timeout}s waiting for {min_gpus} GPUs; "
               f"available={available}")
    if raise_on_timeout:
        raise TimeoutError(message)
    _logger.warning(message)
    return False


@pytest.fixture(scope="module")
def wait_for_gpus() -> Callable[..., bool]:
    return wait_for_ray_gpus


@pytest.fixture(scope="module")
def ray_cluster() -> Generator[int, None, None]:
    """Start a local Ray cluster once per test module and shut it down on teardown."""
    os.environ.setdefault("RAY_enable_open_telemetry", "0")
    import ray

    os.environ.setdefault("RAY_raylet_start_wait_time_s", "120")
    ray_init_args: dict[str, Any] = {
        "include_dashboard": False,
        "namespace": "test",
        "ignore_reinit_error": True,
        "runtime_env": {
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            },
        },
    }
    max_retries = 3
    for attempt in range(max_retries):
        try:
            ray.init(address="local", **ray_init_args)
            break
        except (ray.exceptions.RayError, ConnectionError, RuntimeError,
                TimeoutError):
            if ray.is_initialized():
                ray.shutdown()
            if attempt == max_retries - 1:
                raise
            time.sleep(5)
    try:
        gcs_addr = ray.get_runtime_context().gcs_address
        port = int(gcs_addr.split(":")[1])
        yield port
    finally:
        if ray.is_initialized():
            ray.shutdown()
