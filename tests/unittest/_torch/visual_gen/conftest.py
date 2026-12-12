# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pytest configuration for the VisualGen unit tests."""

import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch

_VISUAL_GEN_DIR = str(Path(__file__).resolve().parent)
if _VISUAL_GEN_DIR not in sys.path:
    sys.path.insert(0, _VISUAL_GEN_DIR)

from multi_gpu._worker_pool import set_test_deadline, shutdown_all  # noqa: E402
from multi_gpu.conftest import end_of_module  # noqa: E402

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig


@pytest.fixture(scope="module")
def disable_cosmos3_guardrails() -> Iterator[None]:
    """Disable Cosmos3 guardrails for the requesting module, leak-free.

    Patches both the environment variable (re-read by
    ``load_standard_components`` on every call) and the pipeline module's
    derived global (assigned by that same function), so teardown restores
    both. Opt in per module via ``pytest.mark.usefixtures``.
    """
    import tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 as pipe_mod

    patcher = pytest.MonkeyPatch()
    patcher.setenv("TRTLLM_DISABLE_COSMOS3_GUARDRAILS", "1")
    patcher.setattr(pipe_mod, "TRTLLM_DISABLE_COSMOS3_GUARDRAILS", True)
    yield
    patcher.undo()


@pytest.fixture(scope="session")
def _visual_gen_cudnn_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-stable private XDG cache dir so VisualGen tests never touch the user's
    cache while keeping ``os.environ["XDG_CACHE_HOME"]`` invariant for worker-pool reuse."""
    return tmp_path_factory.mktemp("visual_gen_xdg_cache")


@pytest.fixture(autouse=True)
def isolated_cudnn_plans(
    monkeypatch: pytest.MonkeyPatch, _visual_gen_cudnn_cache_dir: Path
) -> Iterator[None]:
    """An empty, private cuDNN plan cache for every test, so each process runs the plan
    search itself (no stale plan restored from the user's cache without the finite-output
    check) and the user's on-disk cache is left alone."""
    cache_file = _visual_gen_cudnn_cache_dir / "tensorrt_llm" / "vae_cudnn_plans_v2.json"

    def reset() -> None:
        cache_file.unlink(missing_ok=True)
        cudnn_conv = sys.modules.get("tensorrt_llm._torch.visual_gen.models.wan.cudnn_conv")
        if cudnn_conv is not None:
            cudnn_conv._plan_choices = None
            cudnn_conv._convs.clear()

    monkeypatch.setenv("XDG_CACHE_HOME", str(_visual_gen_cudnn_cache_dir))
    reset()
    yield
    reset()


@pytest.fixture
def deco_recipe() -> Callable[..., "DeCoQuantAttentionConfig"]:
    """Return a function that builds the DeCo-Attention recipe: compensated NVFP4 Q/K with V
    in ``v_dtype`` (``fp8`` by default) and the other fields of ``DeCoQuantAttentionConfig`` as
    keywords."""
    from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

    def recipe(v_dtype: str = "fp8", **fields) -> DeCoQuantAttentionConfig:
        return DeCoQuantAttentionConfig(v_dtype=v_dtype, **fields)

    return recipe


@pytest.fixture
def require_deco_kernels() -> Callable[..., torch.device]:
    """Return a function that skips the test unless the GPU has a DeCo-Attention kernel for a
    V format (``fp8`` by default; NVFP4 PV: SM120 only), and returns the device otherwise. A
    kernel package that does not import, or a GPU that has kernels but offers fewer V formats
    than it should, fails the test."""
    # the V formats the kernel package offers per GPU capability
    expected_formats = {
        (10, 0): ("fp8",),
        (10, 3): ("fp8",),
        (10, 7): ("fp8",),
        (12, 0): ("fp8", "nvfp4"),
    }

    def require(v_dtype: str = "fp8") -> torch.device:
        from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco

        if not torch.cuda.is_available():
            pytest.skip("CUDA is required for the DeCo-Attention kernels.")
        if deco._deco_import_error is not None:
            pytest.fail(f"The DeCo-Attention kernels do not import: {deco._deco_import_error}")
        expected = expected_formats.get(torch.cuda.get_device_capability())
        if expected is None:
            pytest.skip("DeCo-Attention kernels need an SM100, SM103, SM107 or SM120 GPU.")
        formats = deco.supported_v_dtypes()
        missing = [f for f in expected if f not in formats]
        if missing:
            pytest.fail(f"DeCo-Attention offers {formats} on this GPU; missing: {missing}")
        if v_dtype not in formats:
            pytest.skip(f"DeCo-Attention with {v_dtype} PV has no kernel on this GPU.")
        return torch.device("cuda:0")

    return require


def pytest_sessionstart(session):
    if os.environ.get("PYTEST_XDIST_WORKER"):
        print("[visualgen-pool] pytest-xdist worker: pool lifetime forced to test", flush=True)


_FAILED_ITEMS: set[str] = set()


def _effective_pytest_timeout(item) -> float | None:
    marker = item.get_closest_marker("timeout")
    if marker is not None:
        value = marker.kwargs.get("timeout", marker.args[0] if marker.args else None)
        if value is not None:
            return float(value)
    value = item.config.getoption("timeout", default=None)
    if value is None:
        value = os.environ.get("PYTEST_TIMEOUT") or None
    if value is None:
        try:
            value = item.config.getini("timeout") or None
        except ValueError:  # pytest-timeout not installed: no such ini key
            value = None
    return float(value) if value is not None else None


def pytest_runtest_setup(item):
    set_test_deadline(_effective_pytest_timeout(item))


@pytest.fixture(autouse=True, scope="module")
def _pool_module_lifetime():
    yield
    end_of_module()


def pytest_runtest_logreport(report):
    if report.failed:
        _FAILED_ITEMS.add(report.nodeid)


def pytest_runtest_logfinish(nodeid, location):
    if nodeid in _FAILED_ITEMS:
        _FAILED_ITEMS.discard(nodeid)
        shutdown_all()


def pytest_sessionfinish(session, exitstatus):
    shutdown_all()
