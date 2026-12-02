# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the boundary collective's certification matrix (`ops/comm/m3_boundary_allreduce_norm`),
its sm_107 entries (the M3 sm_107 TP2 / TP8 and M3.1 TP2 / TP4 / TP8 ModelCores' subclasses of the family base), each at
the world size its one-tray cells name: both sides of the multicast / built-in boundary (and the MNNVL tier, the MXFP8
copy, pushed rows and a declined call where the entry has those cells) against the entry's reference. The matrix is
``_m3_boundary_allreduce_norm_op_matrix.py`` beside this file (the sm_103 entry's test is
``test_modeling_v2_m3_boundary_allreduce_norm.py``); the TP8 entries' world-8 cells span two trays and run as one srun
task per rank (``--srun``). No CI stage runs this file (``_NO_CI_STAGE``: 2 or 4 ranks on sm_107; CI has only the
single-GPU GR100 stage); it runs on a VR200 tray."""

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"

# (id, "<module>:<instance>", SM, world): the sm_107 entries of the family boundary op and the one-tray world their
# cells are certified at.
_ENTRIES = (
    (
        "m3_sm107_tp2",
        f"{_PKG}.minimax_m3_nvfp4__sm_107__tp2.ops.comm.m3_boundary_allreduce_norm:m3_boundary_allreduce_norm",
        107,
        2,
    ),
    (
        "m3_sm107_tp8",
        f"{_PKG}.minimax_m3_nvfp4__sm_107__tp8.ops.comm.m3_boundary_allreduce_norm:m3_boundary_allreduce_norm",
        107,
        4,
    ),
    (
        "m31_tp2",
        f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.comm.m31_boundary_allreduce_norm"
        ":m31_boundary_allreduce_norm",
        107,
        2,
    ),
    (
        "m31_tp4",
        f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.comm.m31_tp4_boundary_allreduce_norm"
        ":m31_tp4_boundary_allreduce_norm",
        107,
        4,
    ),
    (
        "m31_tp8",
        f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.comm.m3_boundary_allreduce_norm"
        ":m3_boundary_allreduce_norm",
        107,
        4,
    ),
)


def _rank_job():
    # By path: other test directories ship a module of the same name.
    path = Path(__file__).resolve().with_name("_rank_job.py")
    spec = importlib.util.spec_from_file_location("_minimax_m3_comm_rank_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Spawns one rank process per device of the entry's world; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single rank's op call; the boundary collective's cells
# of every entry, both kernels, against the group reference
@pytest.mark.no_xdist
@pytest.mark.parametrize("entry,sm,world", [e[1:] for e in _ENTRIES], ids=[e[0] for e in _ENTRIES])
def test_m3_boundary_allreduce_norm_sm107_op_matrix(entry, sm, world, monkeypatch) -> None:
    if not torch.cuda.is_available() or get_sm_version() != sm:
        pytest.skip(f"this entry is certified on sm_{sm}")
    if torch.cuda.device_count() < world:
        pytest.skip(f"this entry's one-tray cells need {world} GPUs")
    monkeypatch.setenv("M3_BOUNDARY_ENTRY", entry)
    _rank_job().run("m3_boundary_allreduce_norm", world)
