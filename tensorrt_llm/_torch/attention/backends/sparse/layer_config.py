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

from ..layer_config import AttentionLayerConfigExtension

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

    from .deepseek_v4.params import DeepSeekV4Params


@dataclass(kw_only=True, eq=False)
class SparseLayerConfig(AttentionLayerConfigExtension):
    """Keep the sparse configuration when a backend needs it alongside sparse_params."""

    sparse_attention_config: SparseAttentionConfig | DeepSeekV4Params | None
