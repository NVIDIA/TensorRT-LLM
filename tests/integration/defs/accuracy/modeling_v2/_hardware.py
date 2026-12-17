# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware requirements for modeling_v2 accuracy tests."""

import pytest

from tensorrt_llm._utils import CUASSERT, cudart, mpi_comm, mpi_disabled, mpi_world_size


def require_multicast(num_gpus: int) -> None:
    """Check local devices before model startup. MPI ranks agree on failures and skips."""
    comm = mpi_comm() if not mpi_disabled() and mpi_world_size() > 1 else None
    reason = None
    error = None
    try:
        (device_count,) = CUASSERT(cudart.cudaGetDeviceCount())
        available = comm.Get_size() if comm is not None else device_count
        if available < num_gpus:
            resource = "MPI ranks" if comm is not None else "CUDA GPUs"
            reason = f"Requires {num_gpus} {resource}; only {available} are visible"
        elif device_count == 0:
            reason = "Requires a local CUDA GPU for NVLink multicast"
        else:
            # MPI tests can span nodes. Each rank checks the visible devices on its node.
            for device in range(min(num_gpus, device_count)):
                (supported,) = CUASSERT(
                    cudart.cudaDeviceGetAttribute(
                        cudart.cudaDeviceAttr.cudaDevAttrMulticastSupported, device
                    )
                )
                if not supported:
                    reason = (
                        "Requires NVLink multicast for the modeling_v2 communication kernels; "
                        f"CUDA device {device} reports multicast support = 0. "
                        "Switchless NVL4 systems do not support this capability; use an NVSwitch system."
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
