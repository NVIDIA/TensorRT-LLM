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
"""`MambaHybridCacheManagerV2` addresses state slots through `_state_anchor_role`.

The role defaults to the SSM state. A subclass whose recurrent layers keep other
buffers names one of them, and the manager then reads the slots' layer group, page
index scale and page count from that buffer.

The recurrent layers here keep two same-size buffers and neither SSM nor convolution
state. Same-size buffers share each slot in role order, so the anchor, the second one,
has a page index scale of 2 and sits at page offset 1 of its slot.
"""

import math
from collections.abc import Iterator

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.recurrent_layout import (
    resolve_recurrent_layout,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm._torch.recurrent_state_spec import (
    LayerKind,
    LayerStateSpec,
    PlaneShard,
    RecurrentStateSpec,
    StatePlaneSpec,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, LayerId

#: Sorts before the window, so the window is the second buffer of its slot.
_AUX_ROLE = DataRole("test_aux")
_WINDOW_ROLE = DataRole("test_window")
_WINDOW_SHAPE = [3, 64]
_SCRATCH_BYTES_PER_SLOT = 128
#: Layer 0 is recurrent, layer 1 is attention (when the manager has one).
_RECURRENT_LAYER, _ATTENTION_LAYER = 0, 1


class _WindowStateManager(MambaHybridCacheManagerV2):
    """Recurrent layers that keep an auxiliary buffer and a window, anchored on the window."""

    _state_anchor_role = _WINDOW_ROLE

    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        size = math.prod(_WINDOW_SHAPE) * 2
        return [BufferConfig(role=_AUX_ROLE, size=size), BufferConfig(role=_WINDOW_ROLE, size=size)]

    def _extra_scratch_bytes_per_slot(self) -> int:
        return _SCRATCH_BYTES_PER_SLOT

    def _setup_states(self) -> None:
        self.all_ssm_states = []
        self.all_conv_states = []
        self.windows = self._views(_WINDOW_ROLE)
        self.aux = self._views(_AUX_ROLE)

    def _views(self, role: DataRole) -> list[torch.Tensor]:
        return [
            self._get_state_buffer(self.layer_offsets[layer], role, torch.bfloat16, _WINDOW_SHAPE)
            for layer in self.mamba_pp_layers
        ]


class _UndeclaredAnchorManager(_WindowStateManager):
    """Names an anchor that no recurrent layer declares."""

    _state_anchor_role = DataRole("test_undeclared")


@pytest.mark.cpu_only
def test_heterogeneous_window_layout() -> None:
    window = StatePlaneSpec(_WINDOW_ROLE, tuple(_WINDOW_SHAPE), torch.bfloat16)
    aux = StatePlaneSpec(_AUX_ROLE, tuple(_WINDOW_SHAPE), torch.bfloat16)
    split = StatePlaneSpec(_WINDOW_ROLE, (2, 8), torch.float32, PlaneShard(axis=1))
    spec = RecurrentStateSpec(
        (
            LayerStateSpec(LayerKind.RECURRENT, (window, aux)),
            LayerStateSpec(LayerKind.NONE),
            LayerStateSpec(LayerKind.RECURRENT, (split,)),
        )
    )
    local = resolve_recurrent_layout(spec, Mapping(world_size=2, tp_size=2), max_batch_size=1)
    assert local.pp_layers == (0, 2)
    manager = object.__new__(_WindowStateManager)
    configs = manager._get_recurrent_buffer_configs(0)
    assert {role: plane.bytes_per_slot for role, plane in local.planes[0].items()} == {
        config.role: config.size for config in configs
    }
    assert set(local.planes[2]) == {_WINDOW_ROLE}
    plane = local.planes[2][_WINDOW_ROLE]
    assert plane.local_layer_id == 1
    assert plane.shape == plane.logical_shape == (2, 4)
    assert plane.shard == PlaneShard(axis=1)
    assert local.bytes_per_slot == sum(config.size for config in configs) + 2 * 4 * 4


@pytest.mark.cpu_only
def test_replicated_aux_cost_only_on_owning_pipeline_stage() -> None:
    window = StatePlaneSpec(_WINDOW_ROLE, tuple(_WINDOW_SHAPE), torch.bfloat16)
    aux = StatePlaneSpec(_AUX_ROLE, (8,), torch.int64)
    empty = LayerStateSpec(LayerKind.NONE)
    base = RecurrentStateSpec((LayerStateSpec(LayerKind.RECURRENT, (window,)), empty))
    extra = RecurrentStateSpec((LayerStateSpec(LayerKind.RECURRENT, (window, aux)), empty))
    for rank in range(4):
        mapping = Mapping(world_size=4, rank=rank, pp_size=2, tp_size=2)
        before = resolve_recurrent_layout(base, mapping, max_batch_size=1)
        after = resolve_recurrent_layout(extra, mapping, max_batch_size=1)
        if mapping.pp_rank == 0:
            assert after.planes[0][_AUX_ROLE].shape == (8,)
            assert after.bytes_per_slot - before.bytes_per_slot == 64
        else:
            assert not after.pp_layers
            assert after.bytes_per_slot == before.bytes_per_slot == 0


def _build(
    manager_cls: type[_WindowStateManager], *, attention: bool = True
) -> _WindowStateManager:
    mamba_layer_mask = [True, False] if attention else [True]
    return manager_cls(
        mamba_params=MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=4,
            n_groups=1,
            head_dim=8,
            mamba_layer_mask=mamba_layer_mask,
            target_full_attention_layer_mask=[not recurrent for recurrent in mamba_layer_mask],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.float16,
            mamba_ssm_cache_dtype=torch.float16,
        ),
        kv_cache_config=KvCacheConfig(max_tokens=512),
        kv_cache_type=CacheTypeCpp.SELF,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
    )


@pytest.fixture
def manager() -> Iterator[_WindowStateManager]:
    manager = _build(_WindowStateManager)
    yield manager
    manager.shutdown()


def test_the_state_slots_are_addressed_through_the_anchor_role(
    manager: _WindowStateManager,
) -> None:
    layer = LayerId(manager.layer_offsets[_RECURRENT_LAYER])
    group = int(manager.impl.get_buffer_group_id(layer, _WINDOW_ROLE))
    scale = manager.impl.get_page_index_scale(layer, _WINDOW_ROLE)
    pages = manager.impl.get_page_index_upper_bound(layer, _WINDOW_ROLE)
    slots = manager.windows[0].shape[0]

    # The layout under test: the window is the second of two buffers in each slot.
    assert scale == 2
    assert pages == scale * slots - 1
    assert manager.aux[0].shape[0] == slots
    assert manager.ssm_layer_group_id == group
    assert manager._ssm_page_index_scale == scale
    assert manager._get_pool_roles(group) == (_WINDOW_ROLE, None)
    attention_layer = manager.layer_offsets[_ATTENTION_LAYER]
    assert manager._get_layer_execution_group(int(layer)) == group
    assert manager._get_layer_execution_group(attention_layer) != group
    assert manager._get_external_cache_bytes(manager.impl) == slots * _SCRATCH_BYTES_PER_SLOT


def test_a_request_gets_a_slot_of_the_anchor_group(manager: _WindowStateManager) -> None:
    manager.add_dummy_requests([7], token_nums=[8], is_gen=False)
    kv_cache = manager.kv_cache_map[7]
    slot = kv_cache.get_ssm_block_base_index(manager.ssm_layer_group_id)
    assert manager.get_state_indices([7], [False]) == [slot]
    assert 0 <= slot < manager.windows[0].shape[0]


def test_a_recurrent_only_manager_counts_free_blocks_in_anchor_slots() -> None:
    """Without attention layers, the free blocks are the slots of the anchor buffer."""
    manager = _build(_WindowStateManager, attention=False)
    try:
        assert manager.windows[0].shape[0] > 0
        assert manager.get_num_free_blocks() == manager.windows[0].shape[0]
    finally:
        manager.shutdown()


def test_an_anchor_no_recurrent_layer_declares_is_refused() -> None:
    with pytest.raises(ValueError, match="_state_anchor_role"):
        _build(_UndeclaredAnchorManager)
