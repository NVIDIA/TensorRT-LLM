# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware requirements for modeling_v2 accuracy tests."""

import pytest
from test_common.multicast import check_multicast


@pytest.fixture
def require_multicast(request):
    """Check the GPUs used by this test before starting model workers."""
    from tensorrt_llm._utils import mpi_comm, mpi_disabled, mpi_world_size

    # The parent conftest already checks device and world size. Limit the probe
    # to the requested GPUs, which may span several nodes under MPI.
    size = request.node.get_closest_marker("skip_less_device") or request.node.get_closest_marker(
        "skip_less_mpi_world_size"
    )
    comm = mpi_comm() if not mpi_disabled() and mpi_world_size() > 1 else None
    check_multicast(size.args[0] if size else None, comm)
