# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash's context store sizes each context row on the host when KVCacheManagerV2's shared-page-table copy makes
the per-row count the row width; the GPU test checks that claim against the real copy kernel."""

import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.speculative.dflash import DFlashWorker, host_counted_block_width
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

POOLS, ROWS, WIDTH, PAGE = 2, 6, 16, 64


def _manager(per_layer: bool = False, pin: bool = False) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.host_kv_cache_block_offsets = torch.zeros(
        POOLS, ROWS, 2, WIDTH, dtype=torch.int32, pin_memory=pin
    )
    manager._use_per_layer_page_tables = per_layer
    return manager


def _metadata(manager, device: str = "cpu") -> SimpleNamespace:
    offsets = torch.zeros(POOLS, ROWS, 2, WIDTH, dtype=torch.int32, device=device)
    return SimpleNamespace(draft_kv_cache_manager=manager, draft_kv_cache_block_offsets=offsets)


COUNTED = [3 * PAGE, 5 * PAGE, 7 * PAGE]
FULL_ROWS = [WIDTH * PAGE] * 3


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "host_alloc, per_layer, expected",
    [
        (True, False, FULL_ROWS),  # the host knows the width
        (True, True, COUNTED),  # per-layer tables: the counts are read back
        (False, False, COUNTED),  # no opt-in (enable_host_ctx_alloc): the device read-back
    ],
)
def test_ctx_alloc_tokens(host_alloc, per_layer, expected):
    worker = object.__new__(DFlashWorker)
    worker._ctx_block_counts = torch.tensor([3, 5, 7, 0, 0, 0])
    worker._ctx_page_size = PAGE
    worker._ctx_unified_cache = False
    worker._ctx_counts_full_row = False
    worker._ctx_table_width = WIDTH
    worker._host_ctx_alloc_enabled = host_alloc
    assert worker._ctx_alloc_tokens(_metadata(_manager(per_layer=per_layer)), 3) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_copy_kernel_leaves_every_row_counted_at_full_width():
    """The refresh's count (one past the last entry >= 0) over rows the V2 copy wrote equals the row width.

    Rows mix real pages and BAD_PAGE_INDEX (front-dropped window blocks, unallocated tail);
    the destination starts at -1 so a column the copy skipped would show up as uncounted.
    """
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    rng = random.Random(0)
    manager = _manager(pin=True)
    host = manager.host_kv_cache_block_offsets
    for index in range(POOLS * ROWS * WIDTH):
        pool, row, col = index // (ROWS * WIDTH), index // WIDTH % ROWS, index % WIDTH
        host[pool, row, 0, col] = BAD_PAGE_INDEX if rng.random() < 0.4 else rng.randrange(0, 1000)
    meta = _metadata(manager, device="cuda")
    meta.draft_kv_cache_block_offsets.fill_(-1)
    rows = rng.sample(range(ROWS), 4)
    copy_batch_block_offsets_to_device(
        host,
        meta.draft_kv_cache_block_offsets,
        torch.tensor(rows, dtype=torch.int32, pin_memory=True),
        torch.tensor([2, 3], dtype=torch.int32, pin_memory=True),  # scales
        torch.tensor([1, 5], dtype=torch.int32, pin_memory=True),  # offsets
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()

    width = host_counted_block_width(meta)
    for pool in range(POOLS):
        written = meta.draft_kv_cache_block_offsets[pool, : len(rows), 0]
        # No entry is negative, so the count of entries >= 0 and the extent agree.
        device_counts = (written >= 0).sum(dim=1)
        assert device_counts.tolist() == [width] * len(rows)
