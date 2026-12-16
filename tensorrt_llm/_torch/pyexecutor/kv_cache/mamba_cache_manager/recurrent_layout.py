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
"""Resolve the base state that one rank stores for each recurrent layer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size
from tensorrt_llm._torch.recurrent_state_spec import PlaneShard, RecurrentStateSpec

from .common import _num_reserved_dummy_slots, resolve_mamba_layer_masks

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole


@dataclass(frozen=True, kw_only=True)
class LocalStatePlane:
    """One slot of a role on this rank.

    Both shapes use local dimensions. The shard sections count physical elements
    along the split axis. A replicated plane has no split axis.
    """

    local_layer_id: int
    shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    dtype: torch.dtype
    shard: PlaneShard
    encoding: str | None

    @property
    def bytes_per_slot(self) -> int:
        """Return the physical storage size, including any packed metadata."""
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True, kw_only=True)
class RecurrentStateLayout:
    """Base state by global layer ID and role.

    Local IDs index all cache layers in ``pp_layers``, including attention layers.
    Only recurrent layers appear in ``planes[global_layer_id][role]``.
    The index capacity includes padding dummies and the explicit reservation floor.
    """

    pp_layers: tuple[int, ...]
    planes: MappingProxyType[int, MappingProxyType[DataRole, LocalStatePlane]]
    num_reserved_index_slots: int
    state_index_capacity: int

    def layer_bytes_per_slot(self, global_layer_id: int) -> int:
        """Return the base state bytes for one local recurrent layer."""
        return sum(plane.bytes_per_slot for plane in self.planes[global_layer_id].values())

    @property
    def bytes_per_slot(self) -> int:
        """Return the base state bytes across all local layers."""
        return sum(self.layer_bytes_per_slot(layer_id) for layer_id in self.planes)


def resolve_recurrent_layout(
    spec: RecurrentStateSpec,
    mapping: Mapping,
    *,
    max_batch_size: int,
    spec_config: DecodingBaseConfig | None = None,
    num_draft_layers: int | None = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
    num_reserved_index_slots: int = 0,
    is_disagg: bool = False,
) -> RecurrentStateLayout:
    """Resolve local storage before pool allocation.

    Args:
        spec: Global target layers and their base state planes.
        mapping: Pipeline partition and ranks that share each request.
        max_batch_size: Maximum number of requests in one batch.
        spec_config: Speculative decoding settings for draft layers and padding.
        num_draft_layers: Override the number of appended attention layers.
        is_draft: Select the draft cache.
        use_separate_draft_kv_cache: Exclude draft layers from the target cache.
        num_reserved_index_slots: Minimum reservation, independent of batch padding.
        is_disagg: Require each transferred section to split evenly.
    """
    if num_draft_layers is not None and num_draft_layers < 0:
        raise ValueError("num_draft_layers must be non-negative")
    recurrent, attention = resolve_mamba_layer_masks(
        spec,
        spec_config=spec_config,
        num_draft_layers=num_draft_layers,
        is_draft=is_draft,
        use_separate_draft_kv_cache=use_separate_draft_kv_cache,
    )

    # An explicit target partition leaves appended draft layers on the last rank.
    # Keep empty partitions empty. The KV cache fallback layer 0 can carry real state.
    partition_size = len(recurrent)
    if mapping.pp_partition is not None:
        partition_size = min(partition_size, sum(mapping.pp_partition))
    local_ids = mapping.pp_layers(partition_size)
    if mapping.is_last_pp_rank():
        local_ids.extend(range(partition_size, len(recurrent)))
    pp_layers = tuple(i for i in local_ids if recurrent[i] or attention[i])

    num_shards = mamba_effective_tp_size(mapping)
    layers = {}
    for local_id, global_id in enumerate(pp_layers):
        if not recurrent[global_id]:
            continue
        planes = {}
        for plane in spec.layers[global_id].planes:
            if is_disagg and any(width % num_shards for width in plane.shard.sections):
                raise ValueError(
                    f"Disaggregated transfer requires each section of layer {global_id} "
                    f"role {plane.role!r} to be divisible by {num_shards}"
                )
            planes[plane.role] = LocalStatePlane(
                local_layer_id=local_id,
                shape=plane.local_shape(num_shards),
                logical_shape=plane.local_logical_shape(num_shards),
                dtype=plane.dtype,
                shard=PlaneShard(axis=plane.shard.axis, sections=plane.local_sections(num_shards)),
                encoding=plane.encoding,
            )
        layers[global_id] = MappingProxyType(planes)

    reserved = _num_reserved_dummy_slots(
        spec_config, max_batch_size, mapping, num_reserved_index_slots
    )
    return RecurrentStateLayout(
        pp_layers=pp_layers,
        planes=MappingProxyType(layers),
        num_reserved_index_slots=num_reserved_index_slots,
        state_index_capacity=max_batch_size + reserved,
    )
