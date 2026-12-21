# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for multicast test eligibility and CUDA query failures."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
from test_common.multicast import check_multicast

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    cuda = ModuleType("cuda")
    bindings = ModuleType("cuda.bindings")
    cuda.bindings = bindings
    driver = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0, CUDA_ERROR_NO_DEVICE=100),
        CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED=132),
        cuInit=Mock(return_value=(0,)),
        cuDriverGetVersion=Mock(return_value=(0, 12010)),
        cuDeviceGetCount=Mock(return_value=(0, 2)),
        cuDeviceGet=Mock(side_effect=lambda device: (0, 1000 + device)),
        cuDeviceGetAttribute=Mock(return_value=(0, 1)),
    )
    bindings.driver = driver
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    return driver


def test_query_error_after_unsupported_device(driver: SimpleNamespace) -> None:
    driver.cuDeviceGetAttribute.side_effect = [(0, 0), (999, 0)]

    try:
        with pytest.raises(RuntimeError, match="CUDA Driver API error: 999"):
            check_multicast(2)
    except pytest.skip.Exception:
        pytest.fail("An unsupported device masked a later CUDA query error")

    assert driver.cuDeviceGetAttribute.call_count == 2


def test_first_unsupported_device_is_reported(driver: SimpleNamespace) -> None:
    driver.cuDeviceGetAttribute.return_value = (0, 0)

    with pytest.raises(pytest.skip.Exception, match="CUDA device 0 does not support"):
        check_multicast(2)

    assert driver.cuDeviceGetAttribute.call_count == 2


@pytest.mark.parametrize("no_device_on_init", [False, True])
def test_no_device_skips(driver: SimpleNamespace, no_device_on_init: bool) -> None:
    driver.cuInit.return_value = (100 if no_device_on_init else 0,)
    driver.cuDeviceGetCount.return_value = (0, 0)

    with pytest.raises(pytest.skip.Exception, match="Requires a local CUDA GPU"):
        check_multicast(2)

    driver.cuDeviceGet.assert_not_called()
    driver.cuDriverGetVersion.assert_not_called()
    assert driver.cuDeviceGetCount.call_count == (0 if no_device_on_init else 1)


def test_other_init_errors_fail(driver: SimpleNamespace) -> None:
    driver.cuInit.return_value = (999,)

    try:
        with pytest.raises(RuntimeError, match="CUDA Driver API error: 999"):
            check_multicast(2)
    except pytest.skip.Exception:
        pytest.fail("A CUDA initialization error became a skip")

    driver.cuDeviceGetCount.assert_not_called()


@pytest.mark.parametrize("num_gpus, expected_queries", [(1, 1), (4, 2), (None, 2)])
def test_only_selected_visible_devices_are_probed(
    driver: SimpleNamespace, num_gpus: int | None, expected_queries: int
) -> None:
    try:
        check_multicast(num_gpus)
    except pytest.skip.Exception:
        pytest.fail("Supported selected devices unexpectedly skipped")

    assert driver.cuDeviceGet.call_count == expected_queries
    assert driver.cuDeviceGet.call_args_list == [call(device) for device in range(expected_queries)]
    assert driver.cuDeviceGetAttribute.call_count == expected_queries
    assert driver.cuDeviceGetAttribute.call_args_list == [
        call(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, 1000 + device)
        for device in range(expected_queries)
    ]


def test_old_driver_skips(driver: SimpleNamespace) -> None:
    driver.cuDriverGetVersion.return_value = (0, 12000)

    with pytest.raises(pytest.skip.Exception, match="CUDA driver 12.1 or newer"):
        check_multicast(2)

    driver.cuDeviceGet.assert_not_called()


def test_driver_version_query_errors_fail(driver: SimpleNamespace) -> None:
    driver.cuDriverGetVersion.return_value = (999, 0)

    try:
        with pytest.raises(RuntimeError, match="CUDA Driver API error: 999"):
            check_multicast(2)
    except pytest.skip.Exception:
        pytest.fail("A CUDA driver version query error became a skip")
