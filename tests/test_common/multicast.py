# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA multicast capability check for GPU tests."""

import pytest


def check_multicast(num_gpus: int | None) -> None:
    """Check selected GPUs on this host; skip unsupported hardware, fail query errors."""
    from cuda.bindings import driver

    def check_status(status: driver.CUresult) -> None:
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver API error: {status!r}")

    (init_status,) = driver.cuInit(0)
    if init_status == driver.CUresult.CUDA_ERROR_NO_DEVICE:
        pytest.skip("Requires a local CUDA GPU for NVLink multicast")
    check_status(init_status)
    status, device_count = driver.cuDeviceGetCount()
    check_status(status)
    if not device_count:
        pytest.skip("Requires a local CUDA GPU for NVLink multicast")
    status, driver_version = driver.cuDriverGetVersion()
    check_status(status)
    if driver_version < 12010:
        pytest.skip("NVLink multicast requires CUDA driver 12.1 or newer")
    reason = None
    num_gpus = min(num_gpus, device_count) if num_gpus is not None else device_count
    for device in range(num_gpus):
        status, handle = driver.cuDeviceGet(device)
        check_status(status)
        status, supported = driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, handle
        )
        check_status(status)
        if not supported and reason is None:
            reason = f"CUDA device {device} does not support NVLink multicast"
    # Probe every selected device before skipping so later CUDA errors still fail.
    if reason is not None:
        pytest.skip(reason)
