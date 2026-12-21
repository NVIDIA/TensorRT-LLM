# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for multicast test eligibility and CUDA query failures."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from test_common.multicast import check_multicast

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def driver(monkeypatch):
    cuda = ModuleType("cuda")
    bindings = ModuleType("cuda.bindings")
    cuda.bindings = bindings
    driver = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0, CUDA_ERROR_NO_DEVICE=100),
        CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED=132),
        cuInit=Mock(return_value=(0,)),
        cuDeviceGetCount=Mock(return_value=(0, 2)),
        cuDeviceGet=Mock(side_effect=lambda device: (0, device)),
        cuDeviceGetAttribute=Mock(return_value=(0, 1)),
    )
    bindings.driver = driver
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    return driver


def test_query_error_after_unsupported_device(driver):
    driver.cuDeviceGetAttribute.side_effect = [(0, 0), (999,)]

    try:
        with pytest.raises(RuntimeError, match="CUDA Driver API error: 999"):
            check_multicast(2)
    except pytest.skip.Exception:
        pytest.fail("An unsupported device masked a later CUDA query error")

    assert driver.cuDeviceGetAttribute.call_count == 2


def test_first_unsupported_device_is_reported(driver):
    driver.cuDeviceGetAttribute.return_value = (0, 0)

    with pytest.raises(pytest.skip.Exception, match="CUDA device 0 does not support"):
        check_multicast(2)

    assert driver.cuDeviceGetAttribute.call_count == 2


@pytest.mark.parametrize("no_device_on_init", [False, True])
def test_no_device_skips_after_mpi_agreement(driver, no_device_on_init):
    driver.cuInit.return_value = (100 if no_device_on_init else 0,)
    driver.cuDeviceGetCount.return_value = (0, 0)
    comm = Mock()
    comm.allgather.side_effect = lambda result: [result]

    with pytest.raises(pytest.skip.Exception, match="MPI rank 0: Requires a local CUDA GPU"):
        check_multicast(2, comm)

    comm.allgather.assert_called_once()
    driver.cuDeviceGet.assert_not_called()
    assert driver.cuDeviceGetCount.call_count == (0 if no_device_on_init else 1)


def test_other_init_errors_fail_after_mpi_agreement(driver):
    driver.cuInit.return_value = (999,)
    comm = Mock()
    comm.allgather.side_effect = lambda result: [result]

    with pytest.raises(RuntimeError, match="on MPI rank 0: CUDA Driver API error: 999"):
        check_multicast(2, comm)

    comm.allgather.assert_called_once()
    driver.cuDeviceGetCount.assert_not_called()


def test_remote_error_overrides_local_skip(driver):
    driver.cuInit.return_value = (100,)
    comm = Mock()
    comm.allgather.side_effect = lambda result: [result, ("remote query error", None)]

    with pytest.raises(RuntimeError, match="on MPI rank 1: remote query error"):
        check_multicast(2, comm)


@pytest.mark.parametrize("num_gpus, expected_queries", [(1, 1), (4, 2), (None, 2)])
def test_only_selected_visible_devices_are_probed(driver, num_gpus, expected_queries):
    check_multicast(num_gpus)

    assert driver.cuDeviceGet.call_count == expected_queries
    assert driver.cuDeviceGetAttribute.call_count == expected_queries
