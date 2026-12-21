# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware requirements for modeling_v2 accuracy tests."""

import pytest
from test_common.multicast import check_multicast


@pytest.fixture
def require_multicast(request: pytest.FixtureRequest) -> None:
    """Check this host's selected GPUs before starting model workers."""
    # Parent fixtures check resource counts. In a multi-node single-NVLink-domain
    # allocation, this host's GPUs stand for the other nodes; remote GPUs are not probed.
    size = request.node.get_closest_marker("skip_less_device") or request.node.get_closest_marker(
        "skip_less_mpi_world_size"
    )
    check_multicast(size.args[0] if size else None)
