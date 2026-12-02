# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The collective entry ops/comm/m31_tp2ctx_boundary_norm of the MiniMax-M3.1-Flash sm_107 tp2ctx target, certified
over its ``CELLS`` at world size 2 by ``_m31_tp2ctx_boundary_norm_op_matrix.py`` (two rank processes on two devices of
this node). Skipped where fewer than two sm_107 devices are visible."""

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107 or torch.cuda.device_count() < 2,
    reason="the tp2ctx boundary op is certified on two sm_107 ranks",
)


def _rank_job():
    # By path: other test directories ship a module of the same name.
    path = Path(__file__).resolve().with_name("_rank_job.py")
    spec = importlib.util.spec_from_file_location("_m31_tp2ctx_comm_rank_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Spawns two rank processes over the visible devices; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behaviour that is no single rank's: m31_tp2ctx_boundary_norm's cells against its
# reference over both ranks' inputs (2 ranks)
@pytest.mark.no_xdist
def test_op_matrix() -> None:
    _rank_job().run("m31_tp2ctx_boundary_norm", 2)
