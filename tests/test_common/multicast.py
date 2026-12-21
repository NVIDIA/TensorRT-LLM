# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA multicast capability check for GPU tests."""

import pytest


def check_multicast(num_gpus: int | None, comm=None) -> None:
    """Check the selected local GPUs and agree on the outcome across MPI ranks."""
    from cuda.bindings import driver

    def check_result(result):
        status, *values = result
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver API error: {status!r}")
        return values

    reason = None
    error = None
    try:
        (init_status,) = driver.cuInit(0)
        if init_status == driver.CUresult.CUDA_ERROR_NO_DEVICE:
            device_count = 0
        else:
            check_result((init_status,))
            (device_count,) = check_result(driver.cuDeviceGetCount())
        num_gpus = min(num_gpus, device_count) if num_gpus is not None else device_count
        if not device_count:
            reason = "Requires a local CUDA GPU for NVLink multicast"
        for device in range(num_gpus):
            (handle,) = check_result(driver.cuDeviceGet(device))
            (supported,) = check_result(
                driver.cuDeviceGetAttribute(
                    driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, handle
                )
            )
            if not supported and reason is None:
                reason = (
                    f"CUDA device {device} does not support NVLink multicast. "
                    "These kernels require an NVSwitch system and cannot run on switchless NVL4."
                )
    except (AttributeError, RuntimeError) as exc:
        error = exc

    # Report query errors before skips, including errors from another node.
    local_result = (str(error) if error is not None else None, reason)
    results = comm.allgather(local_result) if comm is not None else [local_result]
    for rank, (query_error, _) in enumerate(results):
        if query_error is not None:
            location = f" on MPI rank {rank}" if comm is not None else ""
            raise RuntimeError(
                f"CUDA multicast capability query failed{location}: {query_error}"
            ) from error
    for rank, (_, skip_reason) in enumerate(results):
        if skip_reason is not None:
            location = f"MPI rank {rank}: " if comm is not None else ""
            pytest.skip(location + skip_reason)
