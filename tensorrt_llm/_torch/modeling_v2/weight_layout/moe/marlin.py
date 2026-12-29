# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Marlin W4A16 NVFP4 MoE weight layout (``fused_moe/marlin/``)."""

from __future__ import annotations

from ..common import marlin_nvfp4_scale_transform, marlin_nvfp4_weight_transform
from .spec import MoEAlignments, MoEWeightLayout, _LayoutParams


def _marlin_nvfp4(params: _LayoutParams) -> MoEWeightLayout:
    # Marlin repacks the logical slices using N64/K16 tiles. The CUTLASS staging
    # padding is cropped before repack, so it must not shift the FC1 half split.
    alignments = MoEAlignments(32 if params.is_gated else 64, 16, 64, 16)
    weight = marlin_nvfp4_weight_transform()
    scale = marlin_nvfp4_scale_transform()
    return MoEWeightLayout(params.up_gate, alignments, weight, weight, scale, scale)
