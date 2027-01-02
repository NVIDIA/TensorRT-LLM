# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Uploads consumed by the MiniMax speculative fold at the end of the forward pass."""

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_copy import copy_msa_metadata
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction
from tensorrt_llm._utils import prefer_pinned


class FoldCopySite(CopySiteEnum):
    SLOTS = ("msa.fold_slots", Direction.H2D)
    CONTROL = ("msa.fold_control", Direction.H2D)


def stage_fold_inputs(
    armed: Sequence[int] | None, slots: torch.Tensor, control: torch.Tensor
) -> None:
    """Arm the live slots, or disable the fold by publishing a zero count."""
    if armed is not None:
        values = torch.tensor(armed, dtype=torch.long, pin_memory=prefer_pinned())
        copy_msa_metadata(FoldCopySite.SLOTS, slots, values, snapshot=False)
    count = torch.tensor(
        [len(armed) if armed is not None else 0], dtype=torch.int32, pin_memory=prefer_pinned()
    )
    copy_msa_metadata(FoldCopySite.CONTROL, control, count, snapshot=False)
