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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ....attention.backends.layer_config import AttentionLayerConfigExtension
from .interface import AttentionTensorLayout

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.visual_gen.args import BaseQuantAttentionConfig


@dataclass(kw_only=True, eq=False)
class VisualGenLayerConfig(AttentionLayerConfigExtension):
    """Layout, quantization and VC-Attention shapes for one diffusion layer."""

    dtype: torch.dtype | None = None
    preferred_layout: AttentionTensorLayout = AttentionTensorLayout.NHD
    quant_attention_config: BaseQuantAttentionConfig | None = None
    is_dense_layer: bool = False
    dense_fp8_prequantized: bool = False
    dense_fp8_fp8_output: bool = False
    vc_graph_shapes: set[tuple[int, int, int]] = field(default_factory=set)
    vc_shape: tuple[int, int, int] | None = None
