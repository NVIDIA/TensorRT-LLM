# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the glm_draft_ehproj_table entry's multi-rank certification.

The cells, a draft loop of the target's shape (eager and as CUDA-graph replays) and the guards run inside
`_draft_step_op_matrix.py` beside this file, one process per rank over a 4-rank group; see that file for the
16-rank run over four nodes.
"""

import _draft_step_rank_job
import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency.ops.spec.draft_ehproj_table import (  # noqa: E501
        glm_draft_ehproj_table as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 107 or torch.cuda.device_count() < _draft_step_rank_job.WORLD_SIZE,
    reason="requires SM107 and at least four visible GPUs",
)


# Each run spawns its own 4 rank processes over the visible devices: under xdist several workers would fight
# for the same GPUs.
@pytest.mark.no_xdist
@pytest.mark.usefixtures("require_multicast")
def test_draft_ehproj_table_op_matrix() -> None:
    assert op.CELLS, "the entry declares no cells"
    _draft_step_rank_job.run("draft_ehproj_table", expected_cells=len(op.CELLS))
