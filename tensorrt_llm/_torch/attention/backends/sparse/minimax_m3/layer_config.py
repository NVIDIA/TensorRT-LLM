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
    from .common import MiniMaxM3SparseConfig


@dataclass(kw_only=True, eq=False)
class MiniMaxM3MsaLayerConfig(AttentionLayerConfigExtension):
    """Per-rank MSA geometry and decode limits for MiniMax-M3."""

    m3_config: MiniMaxM3SparseConfig
    dense_decode_max_seq_len_by_batch: dict[int, int] | None = None
