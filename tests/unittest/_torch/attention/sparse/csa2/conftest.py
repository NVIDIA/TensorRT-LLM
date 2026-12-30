# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 test fixtures shared across modules."""

import os

import pytest


@pytest.fixture(autouse=True)
def _prims_ts_supported_in_cpu_only_tests(request: pytest.FixtureRequest, monkeypatch):
    """CPU-only tests model SM100-family GPUs they do not run on, so the PrimTS support probe,
    which checks the current CUDA device, reports PrimTS as supported in them."""
    if request.node.get_closest_marker("cpu_only") is not None:
        from tensorrt_llm._torch.attention.backends.sparse.csa2 import params

        monkeypatch.setattr(params, "csa2_prims_ts_unsupported_reason", lambda: None)


@pytest.fixture(autouse=True)
def _enable_prims_ts_parallel_warmup(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """Enable PrimTS worker-pool precompilation for multi-band plans in GPU tests."""
    if (
        request.node.get_closest_marker("cpu_only") is not None
        or request.node.originalname == "test_prims_ts_precompiles_once_per_arena"
    ):
        yield
        return
    from ._utils import _prims_ts_precompile_worker_budget

    budget = _prims_ts_precompile_worker_budget()
    if budget < 2:
        yield
        return
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_precompile

    if os.environ.get("TLLM_PRIMTS_WARM_WORKERS") is None:
        monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", str(budget))
    with prims_ts_precompile.warmup_workers():
        yield


@pytest.fixture
def swa_fp8_storage_exponent(monkeypatch: pytest.MonkeyPatch):
    """Return a setter of this process's swa_fp8 storage-scale exponent ``e`` for one test.

    swa_fp8 rows then hold E4M3(x / 2**e). The resolved exponent is cached per process, so
    the cache is cleared when it is set and again before the environment is restored.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        SWA_FP8_AMAX_ENV,
        swa_fp8_scale_exponent,
    )

    def set_exponent(exponent: int) -> None:
        monkeypatch.setenv(SWA_FP8_AMAX_ENV, repr(448.0 * 2.0**exponent))
        swa_fp8_scale_exponent.cache_clear()
        assert swa_fp8_scale_exponent() == exponent

    yield set_exponent
    swa_fp8_scale_exponent.cache_clear()


@pytest.fixture
def q_fp8_exponent(monkeypatch: pytest.MonkeyPatch):
    """Return a setter of this process's PrimTS Q scale exponent ``e`` for one test.

    PrimTS then reads E4M3(q / 2**e). As for ``swa_fp8_storage_exponent``, the cached
    exponent is cleared when it is set and again before the environment is restored.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import Q_FP8_AMAX_ENV
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        q_fp8_scale_exponent as resolve,
    )

    def set_exponent(exponent: int) -> None:
        monkeypatch.setenv(Q_FP8_AMAX_ENV, repr(448.0 * 2.0**exponent))
        resolve.cache_clear()
        assert resolve() == exponent

    yield set_exponent
    resolve.cache_clear()
