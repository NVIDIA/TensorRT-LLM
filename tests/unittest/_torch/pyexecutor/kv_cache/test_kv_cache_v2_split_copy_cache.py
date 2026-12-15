# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache manager V2's caches for copies of another attention-DP rank's context request (the context chunk
split, ``pyexecutor/ctx_split_prefill.py``), on real pools: a copy is created and grown page by page, its pages count
against the room the split reports, and freeing it gives every page and the index slot back."""

import gc
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

PAGE = 32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)


@pytest.fixture
def manager() -> Iterator[KVCacheManagerV2]:
    torch.cuda.init()
    mgr = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_gpu_total_bytes=4 << 20),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=PAGE,
        max_seq_len=4096,
        max_batch_size=4,
        max_num_tokens=128,
        mapping=Mapping(),
        dtype=DataType.HALF,
    )
    yield mgr
    mgr.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


def _copy(request_id: int = 11, prompt_len: int = 1000) -> SimpleNamespace:
    return SimpleNamespace(py_request_id=request_id, lora_task_id=None, prompt_len=prompt_len)


def test_copy_cache_grows_counts_against_the_room_and_frees(manager: KVCacheManagerV2) -> None:
    empty_room = manager.split_copy_headroom(0.9)
    copy = _copy()
    assert manager.create_split_copy_cache(copy, 100)
    assert manager.split_cache_holds(11, 100)
    assert not manager.split_cache_holds(11, 200)
    room = manager.split_copy_headroom(0.9)
    assert empty_room - room == (100 + PAGE - 1) // PAGE

    # growing takes only the new pages; a smaller size keeps the cache as it is
    assert manager.create_split_copy_cache(copy, 300)
    assert manager.split_cache_holds(11, 300)
    assert (
        room - manager.split_copy_headroom(0.9)
        == (300 + PAGE - 1) // PAGE - (100 + PAGE - 1) // PAGE
    )
    assert manager.create_split_copy_cache(copy, 50)
    assert manager.split_cache_holds(11, 300)

    # a ceiling below what is in use reports negative room
    assert manager.split_copy_headroom(0.0) < 0

    manager.free_split_copy_cache(11)
    assert 11 not in manager.kv_cache_map
    assert not manager.split_cache_holds(11, 1)
    assert manager.split_copy_headroom(0.9) == empty_room
    manager.free_split_copy_cache(11)  # a second free does nothing

    # the index slot came back with the pages: the same id can be copied again
    assert manager.create_split_copy_cache(copy, 64)
    manager.free_split_copy_cache(11)
