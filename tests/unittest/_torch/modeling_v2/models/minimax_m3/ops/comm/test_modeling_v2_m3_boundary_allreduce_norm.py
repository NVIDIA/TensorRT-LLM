# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the boundary collective's certification matrix (`ops/comm/m3_boundary_allreduce_norm`),
its sm_103 entry at world 4 (post-merge on four GB300 GPUs, ``l0_gb300_multi_gpus``): both sides of the multicast /
built-in boundary against the entry's reference. The matrix is ``_m3_boundary_allreduce_norm_op_matrix.py`` beside this
file, its own rank launcher; the entry's world-8 cells span two trays and run as one srun task per rank (``--srun``,
see its docstring), outside CI. The sm_107 entries (M3 TP2 / TP8, M3.1 TP2 / TP4 / TP8) run the same matrix from
``test_modeling_v2_m3_boundary_allreduce_norm_sm107.py`` beside this file, which no CI stage can run."""

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"

# (id, "<module>:<instance>", SM, world): the entry and the one-tray world its CI cells are certified at.
_ENTRIES = (
    (
        "sm103",
        f"{_PKG}.ops.comm.m3_boundary_allreduce_norm:m3_boundary_allreduce_norm_sm103",
        103,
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
def test_m3_boundary_allreduce_norm_op_matrix(entry, sm, world, monkeypatch) -> None:
    if not torch.cuda.is_available() or get_sm_version() != sm:
        pytest.skip(f"this entry is certified on sm_{sm}")
    if torch.cuda.device_count() < world:
        pytest.skip(f"this entry's one-tray cells need {world} GPUs")
    monkeypatch.setenv("M3_BOUNDARY_ENTRY", entry)
    _rank_job().run("m3_boundary_allreduce_norm", world)
