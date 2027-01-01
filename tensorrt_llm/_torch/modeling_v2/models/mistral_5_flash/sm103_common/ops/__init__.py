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
"""SM103-shared ops package for Mistral 5 Flash GB300 targets."""

from .moe import Sm103W4a8ClampedRelu2Moe, sm103_w4a8_clamped_relu2_moe
from .mxfp8_layout import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SF_COL_TILE,
    MXFP8_SF_ROW_TILE,
    dequantize_mxfp8,
    pad_up,
    quantize_mxfp8_reference,
    swizzle_sf_128x4,
    swizzled_sf_numel,
    unswizzle_sf_128x4,
)

__all__ = [
    "MXFP8_BLOCK_SIZE",
    "MXFP8_SF_COL_TILE",
    "MXFP8_SF_ROW_TILE",
    "Sm103W4a8ClampedRelu2Moe",
    "dequantize_mxfp8",
    "pad_up",
    "quantize_mxfp8_reference",
    "sm103_w4a8_clamped_relu2_moe",
    "swizzle_sf_128x4",
    "swizzled_sf_numel",
    "unswizzle_sf_128x4",
]
