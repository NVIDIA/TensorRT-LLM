# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`MiniMaxM31ZeroedKVCacheManagerV2` zeroes every pool view and sparse arena it allocated, with the base manager's
zero-init switched off (CPU, no model: the base allocation is replaced by views filled with ones)."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import cache_manager as stock
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import cache_manager

pytestmark = pytest.mark.cpu_only


def test_pools_are_zero_after_allocation(monkeypatch):
    monkeypatch.setattr(stock, "_KV_POOL_ZERO_INIT", False)
    arena = torch.ones(64, dtype=torch.uint8)
    views = {
        "kv": {(3, "HND"): torch.ones(2, 2, 1, 4, 8, dtype=torch.uint8)},
        "scales": {(3, "HND"): torch.ones(2, 2, 1, 4, 2, dtype=torch.uint8)},
        "index_k": {3: torch.ones(2, 1, 4, 72, dtype=torch.uint8), 4: None},
        "sink": torch.ones(2, 1, 4, 128),
    }

    def allocate(self, *args, **kwargs):
        # What the base allocation leaves behind with its zero-init off: views it never cleared.
        self._kv_buffers = views["kv"]
        self._block_scale_buffers = views["scales"]
        self._index_k_buffers = views["index_k"]
        self._nvfp4_index_k_sink = views["sink"]
        self._m3_arena_regions = {arena.data_ptr(): arena.numel()}

    def as_tensor(wrapper):
        assert wrapper.data_ptr() == arena.data_ptr() and list(wrapper.shape) == [arena.numel()]
        return arena

    monkeypatch.setattr(cache_manager.MiniMaxM31KVCacheManagerV2, "__init__", allocate)
    monkeypatch.setattr(cache_manager, "convert_to_torch_tensor", as_tensor)
    cache_manager.MiniMaxM31ZeroedKVCacheManagerV2()

    cleared = [
        *views["kv"].values(),
        *views["scales"].values(),
        views["index_k"][3],
        views["sink"],
        arena,
    ]
    assert all(not t.any() for t in cleared)
