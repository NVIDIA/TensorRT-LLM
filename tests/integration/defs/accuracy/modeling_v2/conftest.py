# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware requirements for modeling_v2 accuracy tests."""

import pytest


@pytest.fixture
def require_multicast(request):
    """Check the GPUs used by this test before starting model workers."""
    from tensorrt_llm._utils import CUASSERT, cudart, mpi_comm, mpi_disabled, mpi_world_size

    # The parent conftest already checks device and world size. Limit the probe
    # to the requested GPUs, which may span several nodes under MPI.
    size = request.node.get_closest_marker("skip_less_device") or request.node.get_closest_marker(
        "skip_less_mpi_world_size"
    )
    comm = mpi_comm() if not mpi_disabled() and mpi_world_size() > 1 else None
    reason = None
    error = None
    try:
        (device_count,) = CUASSERT(cudart.cudaGetDeviceCount())
        num_gpus = min(size.args[0], device_count) if size else device_count
        if not device_count:
            reason = "Requires a local CUDA GPU for NVLink multicast"
        for device in range(num_gpus):
            (supported,) = CUASSERT(
                cudart.cudaDeviceGetAttribute(
                    cudart.cudaDeviceAttr.cudaDevAttrMulticastSupported, device
                )
            )
            if not supported:
                reason = (
                    f"CUDA device {device} does not support NVLink multicast. "
                    "These kernels require an NVSwitch system and cannot run on switchless NVL4."
                )
                break
    except RuntimeError as exc:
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
