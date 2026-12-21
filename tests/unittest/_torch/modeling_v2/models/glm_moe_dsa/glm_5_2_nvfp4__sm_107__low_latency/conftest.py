# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in hardware requirements for the target's four-rank matrix launchers."""

import pytest
from test_common.multicast import check_multicast

__extra_import_path__ = ["comm"]
import _rank_job  # noqa: E402


@pytest.fixture
def require_multicast() -> None:
    """Probe the four selected local GPUs before launching matrix workers."""
    check_multicast(_rank_job.WORLD_SIZE)
