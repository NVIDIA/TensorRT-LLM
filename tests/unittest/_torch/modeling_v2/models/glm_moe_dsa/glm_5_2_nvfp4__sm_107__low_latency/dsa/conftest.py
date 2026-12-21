# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from test_common.multicast import check_multicast


@pytest.fixture
def require_multicast():
    """Probe only the GPUs selected by the hist-topk launcher, before spawning ranks."""
    import _glm_rank_job

    check_multicast(_glm_rank_job.WORLD_SIZE)
