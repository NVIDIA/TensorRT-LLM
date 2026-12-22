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
"""CPU coverage for draft allocation readback on a single prefill request."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.speculative import dflash

pytestmark = pytest.mark.cpu_only


def _inputs(monkeypatch: pytest.MonkeyPatch) -> tuple:
    manager = object.__new__(KVCacheManagerV2)
    manager.max_batch_size = 1
    worker = object.__new__(dflash.DFlashWorker)
    torch.nn.Module.__init__(worker)
    worker._ergo_draft = True
    worker.mapping = SimpleNamespace(tp_size=16, enable_attention_dp=False)
    worker._ctx_buf_inited = worker._ctx_unified_cache = True
    worker._ctx_kv_manager = manager
    worker._ctx_pool_idx, worker._ctx_block_divisor, worker._ctx_block_offset = 1, 4, 2
    worker._ctx_page_size = 32
    worker._ctx_block_tables = torch.empty((2, 5), dtype=torch.int32)
    worker._ctx_block_counts = torch.zeros(2, dtype=torch.long)
    offsets = torch.full((2, 1, 2, 5), -1, dtype=torch.int32)
    # The first two pages have left the sliding window. The last page is unallocated.
    offsets[1, 0, 0, 2:4] = torch.tensor([10, 26])
    metadata = SimpleNamespace(
        num_contexts=1,
        num_seqs=1,
        num_ctx_tokens=3,
        request_ids=[19],
        kv_cache_manager=manager,
        kv_cache_block_offsets=offsets,
    )
    spec = SimpleNamespace(runtime_draft_len=8)

    def decode(src, divisor, table, counts, *, block_offset) -> None:
        encoded = src - block_offset
        table[0].copy_(encoded[0].clamp_min(0) // divisor)
        cols = torch.arange(1, src.shape[1] + 1)
        counts[0] = torch.where(encoded[0] >= 0, cols, 0).max()

    event = Mock()
    stream = Mock()
    stream.record_event.return_value = event
    empty = torch.empty

    def allocate(*args, pin_memory=False, **kwargs) -> torch.Tensor:
        return empty(*args, **kwargs)

    monkeypatch.setattr(dflash, "decode_draft_block_table", decode)
    monkeypatch.setattr(dflash, "prefer_pinned", lambda: True)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return worker, metadata, spec, stream


def test_readback_precedes_target_and_is_consumed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    worker, metadata, spec, stream = _inputs(monkeypatch)
    metadata.request_ids = (19,)
    worker.prepare_managed_draft_cache(None, spec, metadata, None)
    stream.record_event.assert_called_once_with()
    event = stream.record_event.return_value
    event.synchronize.assert_not_called()
    assert worker._ctx_block_tables[0].tolist() == [0, 0, 2, 6, 0]
    # The store reads the earlier host copy, even if the count buffer has been overwritten.
    worker._ctx_block_counts[0] = 1
    assert worker._ctx_alloc_tokens(metadata, 1) == [128]
    event.synchronize.assert_called_once_with()
    assert worker._ctx_alloc_tokens(metadata, 1) == [32]
    event.synchronize.assert_called_once_with()


@pytest.mark.parametrize("change", ["offsets", "request", "manager", "counts"])
def test_changed_binding_uses_current_counts(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    worker, metadata, spec, stream = _inputs(monkeypatch)
    worker.prepare_managed_draft_cache(None, spec, metadata, None)
    stream.record_event.assert_called_once_with()
    if change == "offsets":
        metadata.kv_cache_block_offsets = metadata.kv_cache_block_offsets.clone()
    elif change == "request":
        metadata.request_ids[0] += 1
    elif change == "manager":
        metadata.kv_cache_manager = object.__new__(KVCacheManagerV2)
    else:
        worker._ctx_block_counts = worker._ctx_block_counts.clone()
    worker._ctx_block_counts[0] = 2
    assert worker._ctx_alloc_tokens(metadata, 1) == [64]
    stream.record_event.return_value.synchronize.assert_not_called()


def test_only_single_request_tp16_prefill_starts_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    worker, metadata, spec, stream = _inputs(monkeypatch)
    for obj, field, value in (
        (worker, "_ergo_draft", False),
        (worker, "_ctx_unified_cache", False),
        (worker, "_ctx_buf_inited", False),
        (worker.mapping, "tp_size", 8),
        (worker.mapping, "enable_attention_dp", True),
        (metadata.kv_cache_manager, "max_batch_size", 2),
        (metadata, "num_contexts", 0),
        (metadata, "num_seqs", 2),
        (spec, "runtime_draft_len", 0),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(obj, field, value)
            worker.prepare_managed_draft_cache(None, spec, metadata, None)
    with monkeypatch.context() as mp:
        mp.setattr(dflash, "prefer_pinned", lambda: False)
        worker.prepare_managed_draft_cache(None, spec, metadata, None)
    stream.record_event.assert_not_called()

    # An intervening capture must invalidate the previous prefill, even for the same request.
    worker.prepare_managed_draft_cache(None, spec, metadata, None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    worker.prepare_managed_draft_cache(None, spec, metadata, None)
    stream.record_event.assert_called_once_with()
    worker._ctx_block_counts[0] = 3
    assert worker._ctx_alloc_tokens(metadata, 1) == [96]
    stream.record_event.return_value.synchronize.assert_not_called()
