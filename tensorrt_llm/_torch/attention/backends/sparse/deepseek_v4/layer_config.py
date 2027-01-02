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
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...layer_config import AttentionLayerConfigExtension

if TYPE_CHECKING:
    import torch


@dataclass(kw_only=True, eq=False)
class DeepSeekV4LayerConfig(AttentionLayerConfigExtension):
    """Compression settings for one DeepSeek-V4 layer."""

    compress_ratio: int
    _uses_nvfp4_compress: bool = False
    _nvfp4_global_scale: float = 1.0
    _nvfp4_compress_scale_quant_orig: torch.Tensor | None = None
