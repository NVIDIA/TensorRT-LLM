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
"""Draft metadata for Eagle3 over the target's KV cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..base import _Registry
from ..core import TrtllmCoreMetadata
from ..sparse import SparseMetadata
from ..spec_decoding import SpecDecodingMetadata
from .base import DraftMetadata
from .linear import build_linear_draft_metadata

if TYPE_CHECKING:
    from ..batch_inputs import MetadataConfig


class SharedKVCacheDenseLinearDraftMetadata(DraftMetadata):
    """Metadata for a linear Eagle3 draft chain over the target's KV cache."""

    requires = (TrtllmCoreMetadata,)
    draft_requires = (TrtllmCoreMetadata, SpecDecodingMetadata, SparseMetadata)
    builds_metadata = True

    def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
        super().__init__(registry, config)
        self.draft_metadata = build_linear_draft_metadata(self, dense=True, shared_kv_cache=True)

    def init_cuda_graph_metadata(
        self, graph_metadata: SharedKVCacheDenseLinearDraftMetadata
    ) -> None:
        self.draft_metadata.init_cuda_graph_metadata_all(graph_metadata.draft_metadata)
