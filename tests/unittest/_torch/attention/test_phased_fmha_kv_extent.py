# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV-pool page extent PhasedFmha libraries pass to their kernels."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.utils import (
    MAX_KV_POOL_INDEX,
    get_kv_pool_growth_bound_bytes,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _v2_extent(
    upper_bound: int,
    page_stride: int,
    layer_offset: int | None = None,
    rebalance: bool = True,
) -> int:
    impl = SimpleNamespace(
        get_page_index_upper_bound=lambda layer, role: upper_bound,
        get_page_stride=lambda layer, role: page_stride,
        get_page_index_converter=lambda layer, role: SimpleNamespace(
            layer_offset=layer_offset, expansion=2
        ),
    )
    manager = MagicMock(spec=KVCacheManagerV2)
    manager.impl = impl
    manager._use_per_layer_page_tables = layer_offset is not None
    manager.enable_kv_pool_rebalance = rebalance
    fmha = SimpleNamespace(attn=SimpleNamespace(local_layer_idx=0), _v2_growth_bound_cache=None)
    meta = SimpleNamespace(kv_cache_manager=manager)
    return PhasedFmha._get_total_num_blocks(fmha, meta)


def test_v2_extent_does_not_follow_pool_growth() -> None:
    """KV pool rebalancing grows pools in place after decode CUDA graphs captured the extent.

    The extent must not be the current page bound, or the pages a later grow adds
    lie beyond what the captured kernels read. It is a bound no pool can outgrow,
    so it stays the same as the pool grows.
    """
    stride = 64 * 1024
    before = _v2_extent(upper_bound=1000, page_stride=stride)
    after = _v2_extent(upper_bound=4000, page_stride=stride)
    assert before == after
    assert before >= get_kv_pool_growth_bound_bytes(torch.cuda.current_device()) // stride
    assert before >= 4000


def test_v2_extent_keeps_a_larger_current_bound_and_fits_int32() -> None:
    assert (
        _v2_extent(upper_bound=MAX_KV_POOL_INDEX - 1, page_stride=1 << 30) == MAX_KV_POOL_INDEX - 1
    )
    assert _v2_extent(upper_bound=1, page_stride=1) == MAX_KV_POOL_INDEX


def test_v2_extent_adds_the_layer_offset_of_per_layer_page_tables() -> None:
    """Per-layer page tables address the pool root, so the bound includes the layer offset."""
    stride = 64 * 1024
    shared = _v2_extent(upper_bound=1000, page_stride=stride)
    per_layer = _v2_extent(upper_bound=1000, page_stride=stride, layer_offset=3)
    assert per_layer == min(MAX_KV_POOL_INDEX, shared + 3 * 2)


def test_v2_extent_is_the_current_bound_without_rebalancing() -> None:
    """Without KV pool rebalancing the pools keep their startup size, so the extent is
    main's current page bound (plus the layer offset of per-layer page tables)."""
    stride = 64 * 1024
    assert _v2_extent(upper_bound=1000, page_stride=stride, rebalance=False) == 1000
    assert _v2_extent(upper_bound=4000, page_stride=stride, rebalance=False) == 4000
    assert (
        _v2_extent(upper_bound=1000, page_stride=stride, layer_offset=3, rebalance=False)
        == 1000 + 3 * 2
    )


def test_v2_growth_bound_is_computed_once_per_manager_and_layer() -> None:
    """The extent is read for every layer on each eager step; after the first call the
    V2 branch makes one binding call (the current bound), as before the growth bound."""
    stride_calls = []
    impl = SimpleNamespace(
        get_page_index_upper_bound=lambda layer, role: 1000,
        get_page_stride=lambda layer, role: stride_calls.append(layer) or 64 * 1024,
    )
    manager = MagicMock(spec=KVCacheManagerV2)
    manager.impl = impl
    manager._use_per_layer_page_tables = False
    manager.enable_kv_pool_rebalance = True
    fmha = SimpleNamespace(attn=SimpleNamespace(local_layer_idx=0), _v2_growth_bound_cache=None)
    meta = SimpleNamespace(kv_cache_manager=manager)
    first = PhasedFmha._get_total_num_blocks(fmha, meta)
    assert PhasedFmha._get_total_num_blocks(fmha, meta) == first
    assert stride_calls == [0]
    # Another layer (or manager) computes its own bound.
    fmha.attn.local_layer_idx = 1
    PhasedFmha._get_total_num_blocks(fmha, meta)
    assert stride_calls == [0, 1]


def test_v2_growth_bound_cache_does_not_keep_the_manager_alive() -> None:
    """KV-cache estimation shuts its manager down before the final one is built; an
    instance that is not called again must not keep the estimation manager (and its
    page tables) alive through the growth-bound cache."""
    manager = object.__new__(KVCacheManagerV2)
    manager.impl = SimpleNamespace(
        get_page_index_upper_bound=lambda layer, role: 1000,
        get_page_stride=lambda layer, role: 64 * 1024,
    )
    manager._use_per_layer_page_tables = False
    manager.enable_kv_pool_rebalance = True
    fmha = SimpleNamespace(attn=SimpleNamespace(local_layer_idx=0), _v2_growth_bound_cache=None)
    meta = SimpleNamespace(kv_cache_manager=manager)
    first = PhasedFmha._get_total_num_blocks(fmha, meta)
    assert fmha._v2_growth_bound_cache is not None
    alive = weakref.ref(manager)
    del manager, meta
    gc.collect()
    assert alive() is None

    # A new manager (possibly at the same address) computes its own bound.
    stride_calls = []
    other = object.__new__(KVCacheManagerV2)
    other.impl = SimpleNamespace(
        get_page_index_upper_bound=lambda layer, role: 1000,
        get_page_stride=lambda layer, role: stride_calls.append(layer) or 64 * 1024,
    )
    other._use_per_layer_page_tables = False
    other.enable_kv_pool_rebalance = True
    assert PhasedFmha._get_total_num_blocks(fmha, SimpleNamespace(kv_cache_manager=other)) == first
    assert stride_calls == [0]
