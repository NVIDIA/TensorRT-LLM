# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode step plan of the MiniMax-M3.1-Flash sm_103 tp8 ModelCore (which kernels a pure generation step of a given
row count runs). Host-side checks; importing the ModelCore loads its native library, so the test runs where that
library is built."""

import importlib

import pytest

from tensorrt_llm._torch.modeling_v2._native import NoTarget

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8"


@pytest.fixture(scope="module")
def modeling():
    try:
        return importlib.import_module(f"{_PKG}.modeling")
    except NoTarget as no_target:
        pytest.skip(str(no_target))


@pytest.mark.parametrize("rows", [1, 8])
def test_one_request_with_its_drafts_runs_the_decode_kernels(modeling, rows):
    """One request with up to 7 drafts: the decode-kernel layer and the fused MoE engine."""
    assert modeling.is_one_request_decode_step(rows)
    assert modeling.plan_for(rows).name == "tiny"
    assert modeling.moe_path(rows) == modeling.MOE_ENGINE.path


def test_wider_steps_and_the_generic_moe_past_them(modeling):
    """9..48 rows: the unfinalized MoE with its finalize all-reduce; past that, the generic MoE. Every decode row
    count has a plan."""
    wide = modeling.WIDE_FUSED_DECODE_MAX_TOKENS
    for rows in (9, wide):
        assert not modeling.is_one_request_decode_step(rows)
        assert modeling.moe_path(rows) == modeling.MC_FINALIZE.path
    assert modeling.moe_path(wide + 1) is None
    for rows in range(1, modeling.DECODE_MAX_TOKENS + 1):
        assert modeling.plan_for(rows).max_tokens >= rows
