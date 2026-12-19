# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 ModelCore's one-launch post-verify bookkeeping against the engine's forced
acceptance followed by the draft-forward KV rewind, on one GPU (the checks are in `_m31_sm103_forced_acceptance`)."""

import pytest
import torch

__extra_import_path__ = [".."]
from _m31_sm103_forced_acceptance import (  # noqa: E402
    check_a_captured_launch_reads_the_mask_at_replay,
    check_forced_acceptance_follows_draft_availability,
    check_without_forced_acceptance_the_counts_are_natural,
    load_mods,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the launch needs a GPU")


@pytest.fixture(scope="module")
def mods():
    return load_mods("minimax_m3_1_flash_nvfp4__sm_103__tp4")


@pytest.mark.parametrize("force", [1.6, 2.0, 7.5])
@pytest.mark.parametrize("masked", [False, True])
def test_forced_acceptance_follows_draft_availability(mods, force, masked):
    check_forced_acceptance_follows_draft_availability(mods, force, masked)


def test_without_forced_acceptance_the_counts_are_natural(mods):
    check_without_forced_acceptance_the_counts_are_natural(mods)


def test_a_captured_launch_reads_the_mask_at_replay(mods):
    check_a_captured_launch_reads_the_mask_at_replay(mods)
