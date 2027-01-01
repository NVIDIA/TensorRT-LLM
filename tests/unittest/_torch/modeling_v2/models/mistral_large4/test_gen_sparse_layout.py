# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ML4 sparse owner, budget and handoff boundaries without a live cache."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache import cache_manager
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    MAX_INPUT_TOKENS,
    VERIFY_TOKENS,
    expected_dspark_manager_max_seq_len,
    plan_sparse_layout,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import (
    sparse_cache_config as real_sparse_cache_config,
)
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    KVCacheManagerConfig,
    LayerId,
    SparseCacheConfig,
)

pytestmark = pytest.mark.cpu_only

_SOURCES = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
_INDEXERS = [i <= 16 or i % 4 in (0, 3) for i in range(72)]


class _HandoffManager(MistralLarge4CacheManager):
    _sparse_handoff_depth = 3


def test_owner_and_indexer_boundaries() -> None:
    layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=3)
    assert layout.offloaded == (68, 69, 70)
    assert layout.groups == ((68, 69, 70),)
    assert layout.selection_owners() == {68: 68, 69: 68, 70: 68}
    assert 71 not in layout.resident and 35 in layout.resident
    assert layout.protected == (35,)
    layout_39 = plan_sparse_layout(_SOURCES, _INDEXERS, depth=39)
    assert (
        len(layout_39.offloaded) == 39
        and layout_39.offloaded[0] == 23
        and layout_39.offloaded[-1] == 70
    )
    assert len(layout_39.resident) == 24 and 35 in layout_39.resident
    assert layout_39.protected == (35,)
    assert tuple(g[0] for g in layout_39.groups if len(g) == 1) == (23, 27, 31)
    assert len(layout_39.groups) == 15
    layout_45 = plan_sparse_layout(_SOURCES, _INDEXERS, depth=45)
    assert (
        len(layout_45.offloaded) == 45
        and layout_45.offloaded[0] == 17
        and layout_45.offloaded[-1] == 70
    )
    assert len(layout_45.resident) == 18 and 35 in layout_45.resident
    assert layout_45.protected == (35,)
    assert tuple(g[0] for g in layout_45.groups if len(g) == 1) == (19, 23, 27, 31)
    assert len(layout_45.groups) == 18
    assert plan_sparse_layout(_SOURCES, _INDEXERS, depth=62).resident == (35,)
    assert plan_sparse_layout(_SOURCES, _INDEXERS, depth=0).groups == ()
    for ids in ([35], [71], [68, 68], [-1]):
        with pytest.raises(ValueError, match="distinct owners"):
            plan_sparse_layout(_SOURCES, _INDEXERS, layer_ids=ids)
    with pytest.raises(ValueError, match="depth"):
        plan_sparse_layout(_SOURCES, _INDEXERS, depth=63)


def test_split_selection_follows_the_first_sparse_owner() -> None:
    split = plan_sparse_layout(_SOURCES, _INDEXERS, depth=2)
    assert split.selection_owners() == {69: 69, 70: 69}
    singleton = plan_sparse_layout(_SOURCES, _INDEXERS, depth=1)
    assert singleton.selection_owners() == {70: None}
    # A gap in sparse IDs doesn't change which indexer a layer reads.
    partial = plan_sparse_layout(_SOURCES, _INDEXERS, layer_ids=[70, 66, 68])
    assert partial.groups == ((66,), (68, 70))
    assert partial.selection_owners() == {66: None, 68: 68, 70: 68}


def test_dense_and_split_device_budgets() -> None:
    model = SimpleNamespace(
        pretrained_config=MistralLarge4Config(
            num_hidden_layers=72,
            kv_source_layers=_SOURCES,
            index_sharing=["full" if full else "shared" for full in _INDEXERS],
        ),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
    )
    mapping = Mapping()
    assert MistralLarge4CacheManager.get_cache_size_per_token(model, mapping) == 47136
    assert _HandoffManager.get_cache_size_per_token(model, mapping) == 47136
    model.sparse_attention_config.enable_kv_cache_offload = True
    with pytest.raises(NotImplementedError, match="CTX handoff"):
        MistralLarge4CacheManager.get_cache_size_per_token(model, mapping)
    assert _HandoffManager.get_cache_size_per_token(model, mapping) == 45168

    manager = object.__new__(_HandoffManager)
    manager.pp_layers = list(range(72))
    manager.sparse_layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=3)
    manager._indexer_k_cache_layer_mask = _INDEXERS
    manager.index_head_dim = manager.quant_block_size = 128
    manager.use_fp4 = False
    assert manager.get_layer_bytes_per_token(68, Role.ALL) == 132
    assert manager.get_layer_bytes_per_token(69, Role.ALL) == 0
    assert manager.get_layer_bytes_per_token(71, Role.ALL) == 132
    assert sum(manager.get_layer_bytes_per_token(i, Role.ALL) for i in range(72)) == 45168
    assert VERIFY_TOKENS * 2048 == 8192 and MAX_INPUT_TOKENS == 10


def test_handoff_keeps_replicated_index_keys_together() -> None:
    manager = object.__new__(_HandoffManager)
    manager.layer_specs = None
    manager.num_kv_heads_per_layer = [int(i == src) for i, src in enumerate(_SOURCES)]
    partition = manager.get_disagg_pool_view_partition
    assert partition(LayerId(68), Role.INDEX_KEY) == partition(LayerId(71), Role.INDEX_KEY)
    assert partition(LayerId(68), Role.KEY) != partition(LayerId(71), Role.KEY)


def test_one_workspace_per_serial_model(monkeypatch: pytest.MonkeyPatch) -> None:
    shared_bytes = 123456
    monkeypatch.setattr(
        cache_manager.DSACacheManagerV2,
        "get_sparse_offload_scratch_bytes",
        lambda self, config: shared_bytes,
    )
    manager = object.__new__(_HandoffManager)
    manager.max_batch_size = 32
    manager.sparse_layout = None
    assert manager.get_sparse_offload_scratch_bytes(None) == shared_bytes
    # One union, one inverse, one attention map, four writes, a row ID and a unit count
    # per row, independent of the number of offloaded owners and graphs.
    for depth in (3, 33, 39, 45):
        manager.sparse_layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)
        assert manager.get_sparse_offload_scratch_bytes(None) == shared_bytes + 32 * 98328


def test_only_selected_owner_keys_acquire_sparse_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_max_seq_len = expected_dspark_manager_max_seq_len(disable_overlap_scheduler=False)

    # Exercise the real sparse_cache_config signature while stubbing the CUDA-only device limit.
    def declare_cache(**kwargs) -> SparseCacheConfig:
        assert kwargs == dict(
            num_selected_units=2048,
            unit_tokens=1,
            tokens_per_block=32,
            max_seq_len=expected_max_seq_len,
            gpu_cache_factor=1.5,
            max_in_flight_tokens=10,
            selection_id=-69,
            queries_per_request=4,
            max_resolvable_entries=cache_manager.sparse_resolve_max_cache_entries,
        )
        return real_sparse_cache_config(**{**kwargs, "max_resolvable_entries": None})

    monkeypatch.setattr(cache_manager, "sparse_cache_config", declare_cache)
    manager = object.__new__(_HandoffManager)
    manager.pp_layers = [35, 68, 69, 70, 71]
    manager.max_seq_len = expected_max_seq_len
    manager.sparse_layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=3)
    manager._selection_owners = manager.sparse_layout.selection_owners()
    manager._sparse_kv_offload = SimpleNamespace(gpu_cache_factor=1.5)
    manager._sparse_offload_topk = 2048
    manager._ml4_verify_tokens = VERIFY_TOKENS
    manager._ml4_max_input_tokens = MAX_INPUT_TOKENS
    manager.use_fp4 = False
    layers = []
    for local, layer in enumerate(manager.pp_layers):
        buffers = []
        if _SOURCES[layer] == layer:
            buffers.append(BufferConfig(role=Role.KEY, size=32 * 656))
        if _INDEXERS[layer]:
            buffers.append(BufferConfig(role=Role.INDEX_KEY, size=32 * 132))
        layers.append(AttentionLayerConfig(layer_id=LayerId(local), buffers=buffers))
    dense = KVCacheManagerConfig(
        tokens_per_block=32, cache_tiers=[GpuCacheTierConfig(quota=1 << 28)], layers=layers
    )
    split = manager._build_cache_config(dense)
    assert split.sparse_max_in_flight_tokens == MAX_INPUT_TOKENS
    assert split.sparse_queries_per_request == VERIFY_TOKENS
    assert all(not buf.is_sparse for layer in dense.layers for buf in layer.buffers)
    sparse_ids = [i for i, layer in enumerate(split.layers) if layer.sparse_cache is not None]
    assert sparse_ids == [1, 2, 3]
    for i in sparse_ids:
        assert split.layers[i].sparse_cache.num_selected_blocks == 2048
        assert split.layers[i].sparse_cache.max_cached_units == 12320
        assert split.layers[i].sparse_cache.wide_probe is True
    assert [{buf.role: buf.is_sparse for buf in layer.buffers} for layer in split.layers] == [
        {Role.KEY: False, Role.INDEX_KEY: False},
        {Role.KEY: True, Role.INDEX_KEY: False},
        {Role.KEY: True},
        {Role.KEY: True},
        {Role.INDEX_KEY: False},
    ]


def test_multidepth_build_cache_config_selection_ids_and_followers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-group _build_cache_config assigns distinct negative selection_ids and None for singletons."""
    from tensorrt_llm._torch.attention.backends.sparse import offload as sparse_offload
    from tensorrt_llm._torch.attention.backends.sparse.offload import SparseOffloadLayerDescriptor
    from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferId, LayerGroupId

    verify_followers = getattr(sparse_offload, "_verify_followers", None)
    expected_max_seq_len = expected_dspark_manager_max_seq_len(disable_overlap_scheduler=False)

    def declare_cache(**kwargs) -> SparseCacheConfig:
        assert kwargs["num_selected_units"] == 2048
        assert kwargs["unit_tokens"] == 1
        assert kwargs["tokens_per_block"] == 32
        assert kwargs["max_seq_len"] == expected_max_seq_len
        assert kwargs["max_in_flight_tokens"] == 10
        assert kwargs["queries_per_request"] == 4
        assert kwargs["max_resolvable_entries"] is cache_manager.sparse_resolve_max_cache_entries
        return real_sparse_cache_config(**{**kwargs, "max_resolvable_entries": None})

    monkeypatch.setattr(cache_manager, "sparse_cache_config", declare_cache)
    for depth in (3, 12, 24, 33, 39, 45):
        layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)

        class _DepthManager(MistralLarge4CacheManager):
            _sparse_handoff_depth = depth

        manager = object.__new__(_DepthManager)
        manager.pp_layers = list(range(72))
        manager.max_seq_len = expected_max_seq_len
        manager.sparse_layout = layout
        manager._selection_owners = layout.selection_owners()
        manager._sparse_kv_offload = SimpleNamespace(gpu_cache_factor=1.5)
        manager._sparse_offload_topk = 2048
        manager._ml4_verify_tokens = VERIFY_TOKENS
        manager._ml4_max_input_tokens = MAX_INPUT_TOKENS
        manager.use_fp4 = False
        layers = []
        for layer in range(72):
            buffers = []
            if _SOURCES[layer] == layer:
                buffers.append(BufferConfig(role=Role.KEY, size=32 * 656))
            if _INDEXERS[layer]:
                buffers.append(BufferConfig(role=Role.INDEX_KEY, size=32 * 132))
            layers.append(AttentionLayerConfig(layer_id=LayerId(layer), buffers=buffers))
        dense = KVCacheManagerConfig(
            tokens_per_block=32, cache_tiers=[GpuCacheTierConfig(quota=1 << 28)], layers=layers
        )
        split = manager._build_cache_config(dense)
        sparse_layers = [
            layer for layer in split.layers if getattr(layer, "sparse_cache", None) is not None
        ]
        assert [int(layer.layer_id) for layer in sparse_layers] == list(layout.offloaded)
        # Verify resident vs offloaded KEY buffers and untouched INDEX_KEY buffers.
        for layer in split.layers:
            lid = int(layer.layer_id)
            by_role = {buf.role: buf.is_sparse for buf in layer.buffers}
            if Role.KEY in by_role:
                assert by_role[Role.KEY] is (lid in layout.offloaded)
            if Role.INDEX_KEY in by_role:
                assert by_role[Role.INDEX_KEY] is False
        # Verify selection_id mapping across all groups (incl. singletons), and
        # _verify_followers when the multi-token offload runtime exposes it.
        descriptors = {}
        for layer in sparse_layers:
            lid = int(layer.layer_id)
            owner = manager._selection_owners[lid]
            expected_sel_id = None if owner is None else -(owner + 1)
            assert layer.sparse_cache.selection_id == expected_sel_id
            if verify_followers is not None:
                descriptors[lid] = SparseOffloadLayerDescriptor(
                    buffer_ids=(BufferId(LayerId(lid), Role.KEY),),
                    arena_base_addresses=(0x1000,),
                    arena_row_counts=(32 * depth * 12320,),
                    data_buffer_index=0,
                    scale_buffer_index=None,
                    group_id=LayerGroupId(0),
                    unit_tokens=1,
                    selection_owner=owner,
                    selection_id=expected_sel_id,
                )
        if verify_followers is not None:
            expected_next = {
                group[idx]: group[idx + 1]
                for group in layout.groups
                for idx in range(len(group) - 1)
            }
            assert verify_followers(descriptors) == expected_next
