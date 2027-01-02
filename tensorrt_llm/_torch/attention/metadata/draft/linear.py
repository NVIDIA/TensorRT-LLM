# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Draft metadata for MTP-Eagle over a separate draft KV cache."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ....memory.monitor.claims import claim_attention_metadata
from ..base import Metadata, _Registry, build_metadata
from ..chunked_prefill import ChunkedPrefillMetadata
from ..core import TrtllmCoreMetadata
from ..mla_context import MlaContextMetadata
from .base import DraftMetadata
from .read_only_lengths import ReadOnlyDraftLengthsMetadata

if TYPE_CHECKING:
    from ..batch_inputs import MetadataConfig


def build_linear_draft_metadata(
    mode: DraftMetadata, *, dense: bool, shared_kv_cache: bool
) -> TrtllmCoreMetadata:
    """Build one draft core for the linear draft hooks and forward pass.

    MTP-Eagle uses the target's attention features. Eagle3 has a dense
    drafter with its own MLA configuration. Both include every feature
    requested by the attached draft hooks.
    """
    config = mode.config
    manager = config.draft_kv_cache_manager
    shares_cache = manager is None or manager is config.kv_cache_manager
    if shares_cache != shared_kv_cache:
        expected = "shared" if shared_kv_cache else "separate"
        raise ValueError(f"{type(mode).__name__} requires a {expected} draft KV cache")

    # The mode is constructed last, before it is added to the target registry.
    draft_types: list[type[Metadata]] = list(mode.draft_requires)
    for cls in mode.attached_types():
        if issubclass(cls, DraftMetadata):
            draft_types.extend(cls.draft_requires)
        elif not dense:
            draft_types.append(cls)

    core = mode.get_metadata(TrtllmCoreMetadata)
    assert core is not None
    read_only = mode.get_metadata(ReadOnlyDraftLengthsMetadata) is not None
    draft_config = dataclasses.replace(
        config,
        kv_cache_manager=config.kv_cache_manager if shared_kv_cache else manager,
        draft_kv_cache_manager=None,
        buffer_name_prefix="draft_",
        read_only_block_offsets=core.kv_cache_block_offsets
        if read_only and shared_kv_cache
        else None,
    )
    if dense:
        features = config.runtime_features
        if config.draft_is_mla:
            draft_types.append(MlaContextMetadata)
            if features is not None and features.chunked_prefill:
                draft_types.append(ChunkedPrefillMetadata)
        draft_config = dataclasses.replace(
            draft_config,
            sparse_metadata_params=None,
            enable_context_mla_with_cached_kv=(
                config.draft_is_mla
                and features is not None
                and (features.cache_reuse or features.chunked_prefill)
            ),
        )
    if not draft_types:
        raise ValueError(f"{type(mode).__name__} has no draft metadata requirements")
    draft = build_metadata(list(dict.fromkeys(draft_types)), draft_config).get_metadata(
        TrtllmCoreMetadata
    )
    if draft is None:
        raise ValueError(f"{type(mode).__name__} requires TrtllmCoreMetadata on the draft")
    # The target and draft kernels run sequentially in the same workspace.
    draft.workspace = core.workspace
    draft.cuda_graph_workspace = core.cuda_graph_workspace
    if shared_kv_cache and not dense:
        draft.fmha_plan_caches = core.fmha_plan_caches
    else:
        claim_attention_metadata(draft)
    return draft


class LinearDraftMetadata(DraftMetadata):
    """Metadata for a linear MTP-Eagle draft chain over a separate draft KV cache."""

    requires = (TrtllmCoreMetadata,)
    draft_requires = (TrtllmCoreMetadata,)
    builds_metadata = True

    def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
        super().__init__(registry, config)
        self.draft_metadata = build_linear_draft_metadata(self, dense=False, shared_kv_cache=False)

    def init_cuda_graph_metadata(self, graph_metadata: LinearDraftMetadata) -> None:
        self.draft_metadata.init_cuda_graph_metadata_all(graph_metadata.draft_metadata)
