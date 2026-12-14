# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the host tables of the Kimi K3 Helix16 target's block-offset copy.

The FP4 MLA layout builds the pools' V offsets (``kv_offset``) unpinned, so this tree's one-launch
block-offset copy (``TRTLLM_GEN_HOST_BUNDLE=1``), which takes pinned host tables only, falls back
to the C++ copy on every step. ``K3UllCacheManager`` keeps the same values in pinned memory.
"""

from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.cache import k3_ull_cache_manager
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.cache.k3_ull_cache_manager import (
    K3UllCacheManager,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory needs a GPU")


def _manager(kv_offset):
    manager = object.__new__(K3UllCacheManager)
    manager.kv_offset = kv_offset
    return manager


def test_unpinned_offsets_are_pinned_once(monkeypatch):
    monkeypatch.setattr(k3_ull_cache_manager, "prefer_pinned", lambda: True)
    pinned = object()
    offsets = mock.Mock(
        is_pinned=mock.Mock(return_value=False), pin_memory=mock.Mock(return_value=pinned)
    )
    manager = _manager(offsets)

    manager._pin_block_offset_tables()

    assert manager.kv_offset is pinned
    offsets.pin_memory.assert_called_once_with()


@pytest.mark.parametrize("prefer_pinned, is_pinned", [(True, True), (False, False)])
def test_pinned_offsets_or_no_pinned_memory_keep_the_tensor(monkeypatch, prefer_pinned, is_pinned):
    monkeypatch.setattr(k3_ull_cache_manager, "prefer_pinned", lambda: prefer_pinned)
    offsets = mock.Mock(is_pinned=mock.Mock(return_value=is_pinned))
    manager = _manager(offsets)

    manager._pin_block_offset_tables()

    assert manager.kv_offset is offsets
    offsets.pin_memory.assert_not_called()


@needs_gpu
def test_layouts_offsets_are_pinned_with_their_values():
    index_scales = torch.ones(3, dtype=torch.int32, pin_memory=True)
    offsets = torch.zeros_like(index_scales)  # as the FP4 MLA layout builds them
    offsets[1] = 5
    assert not offsets.is_pinned()
    manager = _manager(offsets)

    manager._pin_block_offset_tables()

    assert manager.kv_offset.is_pinned()
    assert manager.kv_offset.dtype == torch.int32 and manager.kv_offset.tolist() == [0, 5, 0]


@needs_gpu
def test_one_launch_copy_takes_the_pinned_offsets_only():
    from tensorrt_llm._torch.pyexecutor.input_commit import block_offsets_copy_job

    pools, seqs, blocks = 3, 8, 64
    host = torch.zeros(pools, seqs, 2, blocks, dtype=torch.int32, pin_memory=True)
    dst = torch.zeros(pools, seqs, 2, blocks, dtype=torch.int32, device="cuda")
    copy_idx = torch.tensor([3, 1], dtype=torch.int32, pin_memory=True)
    scales = torch.ones(pools, dtype=torch.int32, pin_memory=True)
    manager = _manager(torch.zeros_like(scales))

    assert block_offsets_copy_job(host, dst, copy_idx, scales, manager.kv_offset) is None
    manager._pin_block_offset_tables()
    assert block_offsets_copy_job(host, dst, copy_idx, scales, manager.kv_offset) is not None
