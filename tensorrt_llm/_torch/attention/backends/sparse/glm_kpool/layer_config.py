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

from ...layer_config import AttentionLayerConfigExtension


@dataclass(kw_only=True, eq=False)
class GlmKpoolLayerConfig(AttentionLayerConfigExtension):
    """GLM K-pool scoring and kernel settings for the selected device."""

    softmax_scale: float
    _kernel_topk_align: int
    _kernel_output_width: int
    _split_topk: bool
    _indexer_fp8: bool
    # Cache the native FP8 kernel scale on the host before CUDA graph capture.
    _native_bmm1_scale: float | None = None
