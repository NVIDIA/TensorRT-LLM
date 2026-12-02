# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP2CTX_NORMQ ring boundary geometry (ctx_boundary_plan.py), CPU only, no torch.

``num_quads`` sizes the swizzled MXFP8 scale buffer the target allocates for DEP2CTX_NORMQ_STAGE (``num_quads(rows) *
4`` rows of scales): its quads, four rows each, must cover the padded 128-row scale tiles exactly once, or the ring
kernel writes past the buffer. The module is loaded from its file so the test also runs where torch is not installed.
"""

import importlib.util
import pathlib

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[7]
_PLAN = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/"
    "minimax_m3_1_flash_nvfp4__sm_107__dep2ctx/ctx_boundary_plan.py"
)
_spec = importlib.util.spec_from_file_location("ctx_boundary_plan", _PLAN)
plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("rows", [1, 127, 128, 129, 4097, 16384])
def test_quads_cover_the_padded_rows_once(rows):
    padded = (rows + 127) // 128 * 128
    seen = [plan.quad_row(q, j) for q in range(plan.num_quads(rows)) for j in range(plan.QUAD_ROWS)]
    assert sorted(seen) == list(range(padded))
