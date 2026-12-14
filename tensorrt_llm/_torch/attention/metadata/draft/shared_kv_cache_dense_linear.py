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
"""Draft set of Eagle3 over the target's KV cache."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ..base import _Registry, build_metadata
from ..chunked_prefill import ChunkedPrefillMetadata
from ..core import TrtllmCoreMetadata
from ..mla_context import MlaContextMetadata
from ..sparse import SparseMetadata
from ..spec_decoding import SpecDecodingMetadata
from .base import DraftMetadata

if TYPE_CHECKING:
    from ..batch_inputs import BatchInputs


class SharedKVCacheDenseLinearDraftMetadata(DraftMetadata):
    """The metadata of a linear draft chain of a dense draft model over the target's KV cache (Eagle3).

    The draft layers are dense attention layers, whatever the target
    attaches, and extra layers of the target's KV cache. They run the
    attention backend on a second set of metadata, draft_set: the dense types,
    built over that same cache with lengths of their own, so the draft steps
    leave the target's metadata untouched. The engine prepares it with each
    target step that drafts; the other draft metadata update it in place for
    each draft step.
    """

    requires = (TrtllmCoreMetadata,)

    def __init__(self, registry: _Registry, config: "BatchInputs") -> None:
        super().__init__(registry, config)
        draft_manager = config.draft_kv_cache_manager
        if draft_manager is not None and draft_manager is not config.kv_cache_manager:
            raise ValueError(
                "SharedKVCacheDenseLinearDraftMetadata requires a shared draft KV cache"
            )
        draft_types = [TrtllmCoreMetadata, SpecDecodingMetadata, SparseMetadata]
        features = config.runtime_features
        enable_context_mla_with_cached_kv = False
        if config.draft_is_mla:
            draft_types.append(MlaContextMetadata)
            if features is not None and features.chunked_prefill:
                draft_types.append(ChunkedPrefillMetadata)
            enable_context_mla_with_cached_kv = bool(
                features is not None and (features.cache_reuse or features.chunked_prefill)
            )
        # The core of the metadata the draft layers receive as attn_metadata.
        self.draft_set = build_metadata(
            draft_types,
            dataclasses.replace(
                config,
                draft_kv_cache_manager=None,
                sparse_metadata_params=None,
                enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
                buffer_name_prefix="draft_",
            ),
        )
        # The target and the draft layers never run at the same time, so the
        # draft set runs its attention kernels in the target's workspace.
        core = self.get_metadata(TrtllmCoreMetadata)
        self.draft_set.workspace = core.workspace
        self.draft_set.cuda_graph_workspace = core.cuda_graph_workspace

    def init_cuda_graph_metadata(
        self, graph_metadata: "SharedKVCacheDenseLinearDraftMetadata"
    ) -> None:
        graph_metadata.draft_set.workspace = self.draft_set.workspace
        graph_metadata.draft_set.cuda_graph_workspace = self.draft_set.cuda_graph_workspace
