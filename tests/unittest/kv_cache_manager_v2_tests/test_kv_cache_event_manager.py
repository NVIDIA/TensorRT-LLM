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

import gc
import os
import pickle
import sys
import threading
import time
import uuid
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, cast
from unittest.mock import Mock

import msgspec
import pytest
import zmq

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _augment_tokens_with_prompt_embeds,
)
from tensorrt_llm._torch.pyexecutor.kv_cache_events import (
    BlockStored,
    KVEventBatch,
    StreamingKVCacheEventManager,
    ZmqEventPublisher,
)
from tensorrt_llm._utils import KVCacheEventSerializer
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
from tensorrt_llm.llmapi.llm_args import KVEventsConfig
from tensorrt_llm.runtime.kv_cache_hash import (
    KV_CACHE_HASH_ALGO_V1,
    KV_CACHE_HASH_ALGO_V2_SHA256_64,
    hash_v1_block_key,
    truncate_sha256_hash_to_int64,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    KVCacheCreatedData,
    KVCacheEvent,
    KVCacheEventDiff,
    KVCacheEventManager,
    KVCacheRemovedData,
    KVCacheStoredBlockData,
    KVCacheStoredData,
    KVCacheUpdatedData,
    StreamingEventSink,
    UniqueToken,
)
from tensorrt_llm.serve.router_utils import BlockHashMixin

if not TYPE_CHECKING and find_spec("kv_cache_manager_v2") is not None:
    from kv_cache_manager_v2 import (
        CacheLevel,
        CudaStream,
        KVCacheManager,
        MmItemContext,
        ReuseScope,
        TokenId,
        _introspection,
        sequence_to_blockchain_keys,
    )
else:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CacheLevel,
        CudaStream,
        KVCacheManager,
        MmItemContext,
        ReuseScope,
        TokenId,
        _introspection,
        sequence_to_blockchain_keys,
    )

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# cuda_test_utils supplies temporary_sys_path, so its own path entry is added and
# removed by hand here; every later sibling import goes through that helper.
_ADDED_TEST_DIR = _TEST_DIR not in sys.path
if _ADDED_TEST_DIR:
    sys.path.insert(0, _TEST_DIR)
try:
    from cuda_test_utils import CachedCudaStream, init_cuda_once, temporary_sys_path  # noqa: E402
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

try:
    import torch
except ImportError:
    torch = None


with temporary_sys_path(_TEST_DIR):
    from test_kv_cache_manager_v2 import create_config


def _create_test_manager(
    event_manager,
    *,
    tokens_per_block=4,
    gpu_quota=16 << 20,
    host_quota=0,
    window_size=None,
    kv_buf_size=8192,
):
    return KVCacheManager(
        create_config(
            tokens_per_block=tokens_per_block,
            gpu_quota=gpu_quota,
            host_quota=host_quota,
            disk_quota=0,
            num_layers=2,
            window_size=window_size,
            sink_tokens=0,
            kv_buf_size=kv_buf_size,
        ),
        event_manager=event_manager,
    )


@pytest.fixture
def real_block_factory():
    init_cuda_once()
    gc.collect()
    gc.disable()
    managers = []
    blocks = []

    def create(event_manager, *, num_life_cycles=1, tokens_per_block=4):
        manager = _create_test_manager(
            event_manager,
            tokens_per_block=tokens_per_block,
            window_size=tokens_per_block if num_life_cycles == 2 else None,
        )
        managers.append(manager)

        def make(tokens, coverage_per_lc, *, parent=None, reuse_scope=None):
            block = _introspection.make_test_block(
                manager, tokens, coverage_per_lc, parent, reuse_scope
            )
            blocks.append(block)
            return block

        # Tests that attach a page to an existing block need the owning manager.
        make.manager = manager
        return make

    yield create

    for block in blocks:
        _introspection.close_test_block(block)
    blocks.clear()
    gc.collect()
    for manager in reversed(managers):
        manager.shutdown()
    gc.enable()


def _block_key(block):
    return _introspection.test_block_key(block)


def _blockchain_keys(tokens_per_block, tokens, reuse_scope=None):
    """Block keys for a token sequence, without the reuse-scope root the chain starts from."""
    keys = sequence_to_blockchain_keys(tokens_per_block, reuse_scope or ReuseScope(), tokens)
    next(keys, None)
    return [key for _, key in keys]


def _add_stored_block(event_manager, block):
    _introspection.event_manager_add_stored_block(event_manager, block)


def _add_stored_life_cycle(event_manager, block, life_cycle_id):
    _introspection.event_manager_add_stored_life_cycle(event_manager, block, life_cycle_id)


def _add_streaming_stored_block(event_sink, block):
    _introspection.streaming_event_sink_add_stored_block(event_sink, block)


def _add_streaming_stored_life_cycle(event_sink, block, life_cycle_id):
    _introspection.streaming_event_sink_add_stored_life_cycle(event_sink, block, life_cycle_id)


def _add_streaming_removed_block(event_sink, block):
    _introspection.streaming_event_sink_add_removed_block(event_sink, block)


def _add_streaming_removed_life_cycle(event_sink, block, life_cycle_id):
    _introspection.streaming_event_sink_add_removed_life_cycle(event_sink, block, life_cycle_id)


def _token_ids(start, end):
    return [TokenId(token_id) for token_id in range(start, end)]


def _flush_serialized_events(event_manager):
    event_manager.flush_iteration_events()
    return KVCacheEventSerializer.serialize(event_manager.get_latest_events(0))


def _stored_events(events):
    return [event for event in events if event["data"]["type"] == "stored"]


def _stored_block_hashes(events):
    return [
        block["block_hash"] for event in _stored_events(events) for block in event["data"]["blocks"]
    ]


def _stored_block_hashes_by_layer_group(events):
    return {
        event["layer_group_id"]: [block["block_hash"] for block in event["data"]["blocks"]]
        for event in _stored_events(events)
    }


def _stored_event_payloads(events):
    return [event["data"] for event in _stored_events(events)]


def _commit_and_close(manager, stream, tokens, *, input_tokens=None, reuse_scope=None):
    kv_cache = manager.create_kv_cache(input_tokens=input_tokens, reuse_scope=reuse_scope)
    assert kv_cache.resume(stream)
    kv_cache.capacity = len(input_tokens or []) + len(tokens)
    kv_cache.commit(tokens)
    kv_cache.close()
    del kv_cache
    gc.collect()


def test_event_manager_queue_and_stored_coalescing():
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo="v2_sha256",
    )
    event_manager.add_stored_event(
        None,
        [
            KVCacheStoredBlockData(
                "block0",
                [UniqueToken(1), UniqueToken(2)],
                cache_level=0,
                priority=35,
            )
        ],
    )
    event_manager.add_stored_event(
        "block0",
        [
            KVCacheStoredBlockData(
                "block1",
                [UniqueToken(3), UniqueToken(4)],
                cache_level=0,
                priority=35,
            )
        ],
    )

    event_manager.flush_iteration_events()
    event_objects = pickle.loads(pickle.dumps(event_manager.get_latest_events(0)))
    events = KVCacheEventSerializer.serialize(event_objects)

    assert len(events) == 1
    assert events[0]["hash_algo"] == "v2_sha256"
    assert [block["block_hash"] for block in events[0]["data"]["blocks"]] == [
        "block0",
        "block1",
    ]


@pytest.mark.parametrize("lora_id", [None, 0, 7, 2**64 - 1])
def test_native_streaming_sink_to_python_wire_structs(real_block_factory, lora_id):
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=8,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128, 1: 64})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, num_life_cycles=2, tokens_per_block=2)

        first = make_block(_token_ids(1, 3), [2, 2], reuse_scope=ReuseScope(lora_id=lora_id))
        partial = make_block(_token_ids(5, 7), [1, 2], parent=first)
        second = make_block(_token_ids(3, 5), [2, 2], parent=first)

        _add_streaming_stored_block(event_sink, first)
        _add_streaming_stored_block(event_sink, partial)
        _add_streaming_stored_life_cycle(event_sink, second, 1)
        _add_streaming_stored_life_cycle(event_sink, second, 0)
        # Native capture statistics are available before draining or publishing.
        assert manager.stored_blocks == 2
        assert manager.partial_blocks_suppressed == 1
        assert manager.non_target_life_cycles_ignored == 1
        assert manager.dropped_events == 0
        assert published == []
        manager.flush_iteration_events()

        first_hash = int.from_bytes(_block_key(first)[:8], byteorder="big", signed=True)
        second_hash = int.from_bytes(_block_key(second)[:8], byteorder="big", signed=True)
        assert len(published) == 1
        stored = published[0].events
        assert len(stored) == 1
        assert stored[0].block_hashes == [first_hash, second_hash]
        assert stored[0].parent_block_hash is None
        assert stored[0].token_ids == [1, 2, 3, 4]
        assert stored[0].lora_id == lora_id
        assert stored[0].lora_name is None
        wire_batch = msgspec.msgpack.decode(msgspec.msgpack.encode(published[0]), type=KVEventBatch)
        assert isinstance(wire_batch.events[0], BlockStored)
        assert wire_batch.events[0].lora_id == lora_id

        # Descendants retain the scope after their parent's event has been drained.
        third = make_block(_token_ids(7, 9), [2, 2], parent=second)
        _add_streaming_stored_block(event_sink, third)
        manager.flush_iteration_events()
        assert published[-1].events[0].parent_block_hash == second_hash
        assert published[-1].events[0].lora_id == lora_id

        _add_streaming_removed_life_cycle(event_sink, second, 1)
        _add_streaming_removed_block(event_sink, first)
        _add_streaming_removed_life_cycle(event_sink, second, 0)
        assert manager.removed_blocks == 2
        assert manager.non_target_life_cycles_ignored == 2
        manager.flush_iteration_events()

        assert len(published) == 3
        removed = published[2].events
        assert len(removed) == 1
        assert removed[0].block_hashes == [first_hash, second_hash]
        assert manager.stored_blocks == 3
        assert manager.removed_blocks == 2
        assert manager.partial_blocks_suppressed == 1
        assert manager.non_target_life_cycles_ignored == 2
        assert manager.dropped_events == 0
        _add_streaming_stored_block(event_sink, first)
        manager.flush_iteration_events()
        assert published[-1].events[0].block_hashes == [first_hash]
        assert published[-1].events[0].lora_id == lora_id
    finally:
        manager.shutdown()


def test_native_streaming_sink_tags_recurrent_checkpoints(
    real_block_factory: Callable[..., Callable[..., Any]],
) -> None:
    """Snapshots publish as tagged BlockStored under the attention block hash.

    Evicting the snapshot alone withdraws only the tagged event; restoring the attention
    page re-advertises a surviving snapshot.
    """
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(
            enable_kv_cache_events=True, publisher="null", publish_recurrent_checkpoints=True
        ),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=16,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        # In this fixture life cycle 0 is the windowed attention group and life cycle 1 the
        # full-attention group; 0 is the streaming target. The manager has no SSM layer, so
        # life cycle 1 stands in for the recurrent state by override. The manager's constructor
        # declares its registry to the sink, which replaces an override, so override after it.
        manager.set_layer_group_window_sizes({0: 128, 1: 64})
        published: list[KVEventBatch] = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, num_life_cycles=2, tokens_per_block=2)
        assert event_sink.publishes_recurrent_checkpoints is False  # no SSM life cycle
        manager.set_recurrent_life_cycles([1])
        assert event_sink.publishes_recurrent_checkpoints is True

        first = make_block(_token_ids(1, 3), [2, 0])
        # Attention page only at store time; the snapshot is attached and announced later,
        # as _commitBlock does.
        second = make_block(_token_ids(3, 5), [2, 0], parent=first)
        # A full attention block whose snapshot covers one of its two tokens: no checkpoint.
        short_snapshot = make_block(_token_ids(5, 7), [2, 1], parent=second)
        partial = make_block(_token_ids(7, 8), [1, 1], parent=short_snapshot)

        _add_streaming_stored_block(event_sink, first)
        _add_streaming_stored_block(event_sink, second)
        _add_streaming_stored_life_cycle(event_sink, second, 1)  # no page yet: nothing
        _introspection.add_test_block_page(make_block.manager, second, 1, 2)
        _add_streaming_stored_life_cycle(event_sink, second, 1)
        _add_streaming_stored_life_cycle(event_sink, second, 1)  # idempotent
        _add_streaming_stored_block(event_sink, short_snapshot)
        _add_streaming_stored_block(event_sink, partial)  # partial block: nothing published
        assert manager.stored_blocks == 3
        assert manager.recurrent_checkpoints_stored == 1
        # Announcing a block does not count its withheld snapshots; an install does, once.
        assert manager.recurrent_checkpoints_suppressed == 0
        # A short snapshot page on a full block, then a snapshot on a partial block.
        _add_streaming_stored_life_cycle(event_sink, short_snapshot, 1)
        _add_streaming_stored_life_cycle(event_sink, partial, 1)
        assert manager.recurrent_checkpoints_suppressed == 2
        # Re-announcing the blocks (page adoption, orphan re-attach, target restore) moves the
        # same pages and is not an install: no double count.
        _add_streaming_stored_block(event_sink, short_snapshot)
        _add_streaming_stored_block(event_sink, partial)
        assert manager.recurrent_checkpoints_suppressed == 2
        assert manager.non_target_life_cycles_ignored == 0
        manager.flush_iteration_events()

        first_hash = int.from_bytes(_block_key(first)[:8], byteorder="big", signed=True)
        second_hash = int.from_bytes(_block_key(second)[:8], byteorder="big", signed=True)
        third_hash = int.from_bytes(_block_key(short_snapshot)[:8], byteorder="big", signed=True)
        assert len(published) == 1
        attention = [e for e in published[0].events if e.group_idx is None]
        checkpoints = [e for e in published[0].events if e.group_idx is not None]
        assert [e.block_hashes for e in attention] == [[first_hash, second_hash], [third_hash]]
        assert all(e.kv_cache_spec_kind is None for e in attention)
        assert len(checkpoints) == 1
        assert checkpoints[0].block_hashes == [second_hash]
        assert checkpoints[0].parent_block_hash == first_hash
        assert checkpoints[0].token_ids == []
        # group_idx is the recurrent life cycle's id, as buffered events report it.
        assert checkpoints[0].group_idx == 1
        assert checkpoints[0].kv_cache_spec_kind == "mamba"
        wire_batch = msgspec.msgpack.decode(msgspec.msgpack.encode(published[0]), type=KVEventBatch)
        assert [e.kv_cache_spec_kind for e in wire_batch.events] == [None, "mamba", None]

        # Snapshot eviction alone: tagged removal, attention block stays.
        _add_streaming_removed_life_cycle(event_sink, second, 1)
        manager.flush_iteration_events()
        assert manager.recurrent_checkpoints_removed == 1
        assert manager.removed_blocks == 0
        removed = published[-1].events
        assert len(removed) == 1
        assert removed[0].block_hashes == [second_hash]
        assert removed[0].group_idx == 1
        assert removed[0].kv_cache_spec_kind == "mamba"

        # Re-announcing the snapshot publishes it again. Removing the attention page alone
        # withdraws the block and its checkpoint; restoring it re-advertises both.
        _add_streaming_stored_life_cycle(event_sink, second, 1)
        _add_streaming_removed_life_cycle(event_sink, second, 0)
        _add_streaming_stored_life_cycle(event_sink, second, 0)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == [
            "BlockStored",
            "BlockRemoved",
            "BlockRemoved",
            "BlockStored",
            "BlockStored",
        ]
        assert events[0].group_idx == 1
        assert {e.group_idx for e in events[1:3]} == {1, None}
        assert all(e.block_hashes == [second_hash] for e in events[1:3])
        assert [e.group_idx for e in events[3:]] == [None, 1]
        assert events[4].block_hashes == [second_hash]
        assert manager.recurrent_checkpoints_stored == 3
        assert manager.recurrent_checkpoints_removed == 2
        assert manager.removed_blocks == 1

        # A checkpoint whose attention parent is no longer published is not published either
        # (it would read as a root block). Withdraw the parent's target page, withdraw and
        # re-announce the child's snapshot: only the removals are published, and the skip is
        # recorded as a dropped event like the attention path does.
        assert manager.dropped_events == 0
        _add_streaming_removed_life_cycle(event_sink, first, 0)
        _add_streaming_removed_life_cycle(event_sink, second, 1)
        _add_streaming_stored_life_cycle(event_sink, second, 1)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == ["BlockRemoved", "BlockRemoved"]
        assert [e.group_idx for e in events] == [None, 1]
        assert events[0].block_hashes == [first_hash]
        assert events[1].block_hashes == [second_hash]
        assert manager.recurrent_checkpoints_stored == 3
        assert manager.recurrent_checkpoints_removed == 3
        assert manager.removed_blocks == 2
        assert manager.dropped_events == 1

        # Re-storing the parent's target page brings the child's checkpoint back with it.
        _add_streaming_stored_life_cycle(event_sink, first, 0)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == ["BlockStored", "BlockStored"]
        assert [e.group_idx for e in events] == [None, 1]
        assert events[0].block_hashes == [first_hash]
        assert events[1].block_hashes == [second_hash]
        assert events[1].parent_block_hash == first_hash
        assert events[1].kv_cache_spec_kind == "mamba"
        assert manager.recurrent_checkpoints_stored == 4
        assert manager.dropped_events == 1

        # Withdrawing and restoring only a target page keeps the snapshot page it carries: the
        # restore moves a counted page and counts nothing.
        assert manager.recurrent_checkpoints_suppressed == 2
        _add_streaming_removed_life_cycle(event_sink, short_snapshot, 0)
        _add_streaming_stored_life_cycle(event_sink, short_snapshot, 0)
        assert manager.recurrent_checkpoints_suppressed == 2
        assert manager.recurrent_checkpoints_stored == 4
        assert manager.dropped_events == 1
    finally:
        manager.shutdown()


def test_native_streaming_sink_recurrent_publishing_is_opt_in(
    real_block_factory: Callable[..., Callable[..., Any]],
) -> None:
    """Without publish_recurrent_checkpoints a recurrent life cycle stays ignored."""
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=8,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128, 1: 64})
        # The gate is closed, so the override is not forwarded: an invalid id must not raise.
        manager.set_recurrent_life_cycles([-1])
        assert event_sink.publishes_recurrent_checkpoints is False
        published: list[KVEventBatch] = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, num_life_cycles=2, tokens_per_block=2)
        first = make_block(_token_ids(1, 3), [2, 2])
        _add_streaming_stored_block(event_sink, first)
        _add_streaming_stored_life_cycle(event_sink, first, 1)
        manager.flush_iteration_events()
        assert manager.non_target_life_cycles_ignored == 1
        assert manager.recurrent_checkpoints_stored == 0
        assert len(published) == 1
        assert [e.group_idx for e in published[0].events] == [None]
    finally:
        manager.shutdown()


def test_native_streaming_sink_withdraws_published_checkpoints_after_disable(
    real_block_factory: Callable[..., Callable[..., Any]],
) -> None:
    """Closing the gate stops new checkpoints but still withdraws published ones.

    A snapshot evicted while publishing is off must still publish its tagged BlockRemoved,
    so no stale group keeps a later snapshot on that block from being published.
    """
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(
            enable_kv_cache_events=True, publisher="null", publish_recurrent_checkpoints=True
        ),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=16,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128, 1: 64})
        published: list[KVEventBatch] = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, num_life_cycles=2, tokens_per_block=2)
        manager.set_recurrent_life_cycles([1])

        first = make_block(_token_ids(1, 3), [2, 2])
        second = make_block(_token_ids(3, 5), [2, 2], parent=first)
        third = make_block(_token_ids(5, 7), [2, 2], parent=first)
        for block in (first, second, third):
            _add_streaming_stored_block(event_sink, block)
        manager.flush_iteration_events()
        first_hash = int.from_bytes(_block_key(first)[:8], byteorder="big", signed=True)
        second_hash = int.from_bytes(_block_key(second)[:8], byteorder="big", signed=True)
        assert [e.group_idx for e in published[-1].events] == [None, 1, None, 1, None, 1]
        assert manager.recurrent_checkpoints_stored == 3

        manager.set_publish_recurrent_checkpoints(False)
        assert event_sink.publishes_recurrent_checkpoints is False

        # Snapshot eviction with the gate closed: the tagged removal is still published and
        # the attention block stays.
        _add_streaming_removed_life_cycle(event_sink, first, 1)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == ["BlockRemoved"]
        assert events[0].block_hashes == [first_hash]
        assert events[0].group_idx == 1
        assert events[0].kv_cache_spec_kind == "mamba"
        assert manager.recurrent_checkpoints_removed == 1
        assert manager.removed_blocks == 0
        assert manager.non_target_life_cycles_ignored == 0

        # Block removal with the gate closed withdraws its published checkpoint too.
        _add_streaming_removed_block(event_sink, second)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == ["BlockRemoved", "BlockRemoved"]
        assert {e.group_idx for e in events} == {1, None}
        assert all(e.block_hashes == [second_hash] for e in events)
        assert manager.recurrent_checkpoints_removed == 2
        assert manager.removed_blocks == 1

        # While the gate is closed a new snapshot is not published.
        batches = len(published)
        _add_streaming_stored_life_cycle(event_sink, first, 1)
        manager.flush_iteration_events()
        assert len(published) == batches
        assert manager.non_target_life_cycles_ignored == 1
        assert manager.recurrent_checkpoints_stored == 3

        # Reopened: no stale group is left on `first`, so a new snapshot there publishes again.
        manager.set_publish_recurrent_checkpoints(True)
        assert event_sink.publishes_recurrent_checkpoints is True
        _add_streaming_stored_life_cycle(event_sink, first, 1)
        manager.flush_iteration_events()
        events = published[-1].events
        assert [type(e).__name__ for e in events] == ["BlockStored"]
        assert events[0].block_hashes == [first_hash]
        assert events[0].group_idx == 1
        assert manager.recurrent_checkpoints_stored == 4

        # `third` stayed advertised across the toggle: it is not published a second time.
        batches = len(published)
        _add_streaming_stored_block(event_sink, third)
        _add_streaming_stored_life_cycle(event_sink, third, 1)
        manager.flush_iteration_events()
        assert len(published) == batches
        assert manager.recurrent_checkpoints_stored == 4
    finally:
        manager.shutdown()


def test_native_streaming_sink_rejects_recurrent_target_overlap() -> None:
    event_sink = StreamingEventSink(max_entries=8)
    event_sink.set_target_life_cycle(0)
    with pytest.raises(ValueError):
        event_sink.set_recurrent_life_cycles([0])
    with pytest.raises(ValueError):
        event_sink.set_recurrent_life_cycles([-1])
    # Opting in without any recurrent life cycle publishes nothing.
    event_sink.set_publish_recurrent_checkpoints(True)
    assert event_sink.publishes_recurrent_checkpoints is False
    event_sink.set_recurrent_life_cycles([1])
    assert event_sink.publishes_recurrent_checkpoints is True


@pytest.mark.parametrize(
    "failure_stage", [None, "native_clear", "conversation_clear", "sharing_reset"]
)
def test_buffered_cache_reset_does_not_start_event_gather(failure_stage):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    gather = Mock(return_value=[[], []])
    wrapper = KVCacheManagerV2.__new__(KVCacheManagerV2)
    wrapper.event_manager = KVCacheEventManager(
        max_kv_event_entries=128,
        window_size=128,
        attention_dp_rank=1,
        attention_dp_gather=gather,
    )
    wrapper.impl = SimpleNamespace(clear_reusable_blocks=Mock())
    wrapper.conversation_manager = SimpleNamespace(clear=Mock())
    wrapper._sharing = SimpleNamespace(_on_reset=Mock())
    stages = {
        "native_clear": wrapper.impl.clear_reusable_blocks,
        "conversation_clear": wrapper.conversation_manager.clear,
        "sharing_reset": wrapper._sharing._on_reset,
    }
    error = RuntimeError("reset failed on this rank")
    if failure_stage is not None:
        stages[failure_stage].side_effect = error
        with pytest.raises(RuntimeError) as exc_info:
            wrapper.reset_reuse_state()
        assert exc_info.value is error
    else:
        wrapper.reset_reuse_state()

    # Buffered ADP publication must not introduce a reset-time collective.
    gather.assert_not_called()
    assert wrapper.event_manager.get_latest_events(0) == []
    wrapper.flush_iteration_events()
    gather.assert_called_once()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", ["open_cache", "conversation_clear"])
def test_reset_route_state_follows_native_cache_clear(case):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.route_capture import RouteCapture

    init_cuda_once()
    native = _create_test_manager(None)
    stream_holder = CachedCudaStream()
    tokens = _token_ids(1, 9)
    _commit_and_close(native, cast(CudaStream, stream_holder.handle), tokens)
    assert native.probe_reuse(input_tokens=tokens) == len(tokens)
    held = native.create_kv_cache() if case == "open_cache" else None
    wrapper = KVCacheManagerV2.__new__(KVCacheManagerV2)
    wrapper.impl = native
    wrapper.kv_cache_map = {42: held} if held is not None else {}
    wrapper.event_manager = None
    wrapper.conversation_manager = Mock()
    wrapper._sharing = None
    if case == "conversation_clear":
        wrapper.conversation_manager.clear.side_effect = RuntimeError("conversation clear failed")
    route_capture = RouteCapture(rank=0)
    route_capture._shared[1] = torch.ones((1, 1), dtype=torch.int16)
    executor = object.__new__(PyExecutor)
    executor.kv_cache_manager = wrapper
    executor.enable_joint_kv_cache_reuse = False
    executor.model_engine = SimpleNamespace(route_capture=route_capture)

    try:
        if case == "open_cache":
            PyExecutor.reset_prefix_cache(executor)
            assert native.probe_reuse(input_tokens=tokens) == 0
            assert not route_capture._shared
            assert 42 in route_capture._stale_rids
        else:
            with pytest.raises(RuntimeError, match="conversation clear failed"):
                PyExecutor.reset_prefix_cache(executor)
            assert native.probe_reuse(input_tokens=tokens) == 0
            assert not route_capture._shared
    finally:
        if held is not None:
            held.close()
        native.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("failure_stage", ["native_clear", "conversation_clear"])
def test_streaming_reset_failure_flushes_pending_events(failure_stage):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    init_cuda_once()
    events = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
    )
    events.set_layer_group_window_sizes({0: 128})
    published = []
    events._publisher.publish = lambda batch: published.append(batch) or True
    native = _create_test_manager(events.event_sink)
    wrapper = KVCacheManagerV2.__new__(KVCacheManagerV2)
    wrapper.impl = native
    wrapper.event_manager = events
    wrapper.conversation_manager = Mock()
    wrapper._sharing = None
    stream_holder = CachedCudaStream()
    _commit_and_close(native, cast(CudaStream, stream_holder.handle), _token_ids(1, 5))
    if failure_stage == "native_clear":
        wrapper.impl = SimpleNamespace(
            clear_reusable_blocks=Mock(side_effect=RuntimeError("native clear failed"))
        )
        expected_error = "native clear failed"
    else:
        wrapper.conversation_manager.clear.side_effect = RuntimeError("conversation clear failed")
        expected_error = "conversation clear failed"
    try:
        with pytest.raises(RuntimeError, match=expected_error):
            wrapper.reset_reuse_state()
        assert len(published) == 1
        wire_events = msgspec.msgpack.decode(msgspec.msgpack.encode(published[0]))[1]
        assert wire_events[0]["type"] == "BlockStored"
        assert (wire_events[-1]["type"] == "AllBlocksCleared") == (
            failure_stage == "conversation_clear"
        )
    finally:
        native.shutdown()
        events.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("populated", [False, True])
@pytest.mark.parametrize("operation", ["reset", "release"])
def test_streaming_cache_clear_is_published_while_idle_and_replayed(populated, operation):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.virtual_memory import RestoreMode

    init_cuda_once()
    endpoint = f"inproc://kv-reset-{uuid.uuid4().hex}"
    events = StreamingKVCacheEventManager(
        KVEventsConfig(
            enable_kv_cache_events=True,
            publisher="zmq",
            endpoint=endpoint,
            replay_endpoint=f"{endpoint}-replay",
        ),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
        max_entries=1,
    )
    events.set_layer_group_window_sizes({0: 128})
    manager = _create_test_manager(events.event_sink)
    wrapper = KVCacheManagerV2.__new__(KVCacheManagerV2)
    wrapper.impl = manager
    wrapper.event_manager = events
    wrapper.conversation_manager = None
    wrapper._sharing = None
    if operation == "release":
        wrapper = _make_sleep_event_wrapper(manager, events)
    stream_holder = CachedCudaStream()
    stream = cast(CudaStream, stream_holder.handle)
    replay = zmq.Context.instance().socket(zmq.DEALER)
    replay.setsockopt(zmq.RCVTIMEO, 5000)
    replay.setsockopt(zmq.SNDTIMEO, 5000)
    subscriber = zmq.Context.instance().socket(zmq.SUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")
    subscriber.setsockopt(zmq.RCVTIMEO, 5000)
    events.start()
    replay.connect(f"{endpoint}-replay")
    subscriber.connect(endpoint)

    def replay_through(expected_batches, start_seq):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            replay.send_multipart((b"", start_seq.to_bytes(8, "big")))
            batches = []
            while True:
                _, _, seq, payload = replay.recv_multipart()
                if seq == ZmqEventPublisher.END_SEQ:
                    break
                batches.append((int.from_bytes(seq, "big"), msgspec.msgpack.decode(payload)))
            if len(batches) >= expected_batches:
                return batches
        pytest.fail("Cache clear was not published without another inference iteration")

    def clear_cache():
        if operation == "reset":
            wrapper.reset_reuse_state()
        else:
            wrapper.release_memory(RestoreMode.NONE)
            enqueued = events.enqueued_batches
            wrapper.release_memory(RestoreMode.NONE)
            assert events.enqueued_batches == enqueued
            wrapper.materialize_memory()

    try:
        # Establish the SUB subscription using real clears, without relying on a
        # sleep or on future inference traffic to make the connection usable.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            clear_cache()
            if subscriber.poll(100):
                _, seq, payload = subscriber.recv_multipart()
                # A subscription may become ready after an earlier reset was
                # queued. Consume through this attempt before fixing the cursor.
                while int.from_bytes(seq, "big") < events.enqueued_batches - 1:
                    _, seq, payload = subscriber.recv_multipart()
                assert msgspec.msgpack.decode(payload)[1][-1] == {"type": "AllBlocksCleared"}
                start_seq = int.from_bytes(seq, "big") + 1
                break
        else:
            pytest.fail("Idle cache clear did not reach the live subscriber")

        if populated:
            _commit_and_close(manager, stream, _token_ids(1, 5))
        # Flush pending cache changes and the clear without an executor iteration
        # or explicit flush between the operation and replay.
        clear_cache()
        _, seq, payload = subscriber.recv_multipart()
        assert int.from_bytes(seq, "big") == start_seq
        assert msgspec.msgpack.decode(payload)[1][-1] == {"type": "AllBlocksCleared"}
        batches = replay_through(1, start_seq)
        first_events = batches[0][1][1]
        assert first_events[-1] == {"type": "AllBlocksCleared"}
        if populated:
            assert first_events[0]["type"] == "BlockStored"
            assert first_events[0]["token_ids"] == [1, 2, 3, 4]

        # Reusing the same tokens after reset must emit fresh stored data.
        _commit_and_close(manager, stream, _token_ids(1, 5))
        events.flush_iteration_events()
        clear_cache()
        batches = replay_through(3, start_seq)
        assert [seq for seq, _ in batches] == list(range(start_seq, start_seq + 3))
        assert batches[1][1][1][0]["type"] == "BlockStored"
        assert batches[1][1][1][0]["token_ids"] == [1, 2, 3, 4]
        assert batches[2][1][1][-1] == {"type": "AllBlocksCleared"}
        assert events.dropped_events == 0
    finally:
        replay.close(linger=0)
        subscriber.close(linger=0)
        manager.shutdown()
        events.shutdown()


def _make_sleep_event_wrapper(native, events):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    wrapper = KVCacheManagerV2.__new__(KVCacheManagerV2)
    wrapper.impl = native
    wrapper.event_manager = events
    wrapper._sleep_restore_mode = None
    wrapper.kv_cache_map = {}
    wrapper._fresh_pages_filled = {}
    wrapper.conversation_manager = None
    wrapper._sharing = None
    wrapper.validate_sleep_config = Mock()
    wrapper._restore_memory_bindings = Mock()
    return wrapper


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome", ["released", "recovered", "failed"])
def test_buffered_sleep_does_not_start_event_gather(outcome):
    from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError, RestoreMode

    gather = Mock(return_value=[[], []])
    events = KVCacheEventManager(
        max_kv_event_entries=128,
        window_size=128,
        attention_dp_rank=1,
        attention_dp_gather=gather,
    )
    native = Mock()
    native.is_memory_ready.return_value = outcome == "recovered"
    wrapper = _make_sleep_event_wrapper(native, events)
    if outcome == "released":
        wrapper.release_memory(RestoreMode.CPU)
    else:
        native.release_gpu_memory.side_effect = MemoryError("release failed")
        error = MemoryReleaseAbortedError if outcome == "recovered" else MemoryError
        with pytest.raises(error):
            wrapper.release_memory(RestoreMode.CPU)
    gather.assert_not_called()
    wrapper.flush_iteration_events()
    gather.assert_called_once()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode_name", ["NONE", "MEMSET", "CPU", "PINNED"])
@pytest.mark.parametrize("outcome", ["released", "recovered", "failed", "bindings", "cleanup"])
def test_streaming_sleep_flushes_events_after_native_release(mode_name, outcome):
    from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError, RestoreMode

    init_cuda_once()
    events = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
    )
    events.set_layer_group_window_sizes({0: 128})
    published = []
    events._publisher.publish = lambda batch: published.append(batch) or True
    native = _create_test_manager(events.event_sink, host_quota=16 << 20)
    wrapper = _make_sleep_event_wrapper(native, events)
    stream_holder = CachedCudaStream()
    _commit_and_close(native, cast(CudaStream, stream_holder.handle), _token_ids(1, 5))
    mode = getattr(RestoreMode, mode_name)
    discard = mode_name in ("NONE", "MEMSET")
    error = MemoryError("release failed after native cache changes")

    def fail_release(*, discard):
        native.release_gpu_memory(discard=discard)
        if outcome != "failed":
            native.materialize_gpu_memory()
        raise error

    if outcome in ("recovered", "failed", "bindings"):
        # Inject the failure boundary around real native state changes and events.
        wrapper.impl = SimpleNamespace(
            release_gpu_memory=fail_release,
            is_memory_ready=native.is_memory_ready,
            get_reuse_state_version=native.get_reuse_state_version,
        )
    if outcome == "bindings":
        wrapper._restore_memory_bindings.side_effect = RuntimeError("binding restore failed")
    if outcome == "cleanup":
        wrapper.conversation_manager = Mock()
        wrapper.conversation_manager.clear.side_effect = RuntimeError("conversation clear failed")
    try:
        if outcome == "released" or (outcome == "cleanup" and not discard):
            wrapper.release_memory(mode)
            assert wrapper._sleep_restore_mode == mode
        else:
            expected_error = {
                "recovered": MemoryReleaseAbortedError,
                "failed": MemoryError,
                "bindings": RuntimeError,
                "cleanup": RuntimeError,
            }[outcome]
            with pytest.raises(expected_error) as caught:
                wrapper.release_memory(mode)
            assert isinstance(caught.value, MemoryReleaseAbortedError) == (outcome == "recovered")
            assert wrapper._sleep_restore_mode == (mode if outcome == "cleanup" else None)
        assert len(published) == 1
        wire_events = msgspec.msgpack.decode(msgspec.msgpack.encode(published[0]))[1]
        assert wire_events[0]["type"] == "BlockStored"
        assert (wire_events[-1]["type"] == "AllBlocksCleared") == discard
        events.flush_iteration_events()
        assert len(published) == 1
    finally:
        native.materialize_gpu_memory()
        native.shutdown()
        events.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome", ["released", "recovered", "failed"])
@pytest.mark.parametrize("publish_failure", ["reject", "raise"])
def test_sleep_event_enqueue_failure_preserves_release_outcome(outcome, publish_failure):
    from tensorrt_llm._torch.pyexecutor.kv_cache_events import AllBlocksCleared
    from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError, RestoreMode

    events = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
    )
    events._event_source = Mock()
    events._event_source.drain_events.side_effect = [[AllBlocksCleared()], []]
    events._publisher.publish = Mock(return_value=False)
    if publish_failure == "raise":
        events._publisher.publish.side_effect = RuntimeError("publisher failed")
    native = Mock()
    native.is_memory_ready.return_value = outcome == "recovered"
    if outcome != "released":
        native.release_gpu_memory.side_effect = MemoryError("release failed")
    wrapper = _make_sleep_event_wrapper(native, events)
    try:
        if outcome == "released":
            wrapper.release_memory(RestoreMode.NONE)
        else:
            error = MemoryReleaseAbortedError if outcome == "recovered" else MemoryError
            with pytest.raises(error):
                wrapper.release_memory(RestoreMode.NONE)
        assert wrapper._sleep_restore_mode == (RestoreMode.NONE if outcome == "released" else None)
        assert events.dropped_batches == 1
        assert events.enqueued_batches == 0
    finally:
        events.shutdown()


@pytest.mark.cpu_only
def test_dropped_sleep_events_do_not_skip_other_manager_rollback(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache_events import AllBlocksCleared
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
    events = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
    )
    events._event_source = Mock()
    events._event_source.drain_events.side_effect = [[AllBlocksCleared()], []]
    events._publisher.publish = Mock(return_value=False)
    native = Mock()
    native.is_memory_ready.return_value = True
    native.release_gpu_memory.side_effect = MemoryError("release failed")
    wrapper = _make_sleep_event_wrapper(native, events)
    earlier = Mock(spec=KVCacheManagerV2)
    executor = object.__new__(PyExecutor)
    executor._is_kv_manager_v2 = True
    executor._sleeping_memory_tags = {ExecutorMemoryType.MODEL_ENGINE_MAIN}
    executor.llm_args = SimpleNamespace(sleep_config=SleepConfig())
    executor.resource_manager = SimpleNamespace(
        resource_managers={"main": earlier, "draft": wrapper}
    )
    try:
        with pytest.raises(MemoryReleaseAbortedError):
            executor.release_memory((ExecutorMemoryType.KV_CACHE,))
        earlier.materialize_memory.assert_called_once_with()
        wrapper._restore_memory_bindings.assert_called_once_with()
        assert wrapper._sleep_restore_mode is None
        assert executor._sleeping_memory_tags == {ExecutorMemoryType.MODEL_ENGINE_MAIN}
        assert events.dropped_batches == 1
    finally:
        events.shutdown()


def test_native_streaming_sink_separates_lora_scopes(real_block_factory):
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
    )
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(manager.event_sink, tokens_per_block=2)
        for lora_id in (None, 0, 7, 8):
            first = make_block(_token_ids(1, 3), [2], reuse_scope=ReuseScope(lora_id=lora_id))
            second = make_block(_token_ids(3, 5), [2], parent=first)
            _add_streaming_stored_block(manager.event_sink, first)
            _add_streaming_stored_block(manager.event_sink, second)
        manager.flush_iteration_events()
        stored = published[0].events
        assert [event.lora_id for event in stored] == [None, 0, 7, 8]
        assert all(event.token_ids == [1, 2, 3, 4] for event in stored)
        assert all(len(event.block_hashes) == 2 for event in stored)
        assert len({block_hash for event in stored for block_hash in event.block_hashes}) == 8
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    "uuid_a,uuid_b", [(None, None), ("frontend-a", "frontend-b"), ("", None), ("image-图片", None)]
)
def test_native_streaming_sink_preserves_multimodal_event_data(real_block_factory, uuid_a, uuid_b):
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
        max_entries=8,
        mm_token_id_offset=1000,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, tokens_per_block=4)
        digest_a = bytes(range(32))
        digest_b = bytes(reversed(range(32)))
        first = make_block([1, MmItemContext(digest_a, uuid_a), 1001, 1002], [4])
        gap = make_block([2, 3, 4, 5], [4], parent=first)
        continued = make_block([1003, 7, 1004, 1005], [4], parent=gap)
        last = make_block([1006, MmItemContext(digest_b, uuid_b), 1001, 9], [4], parent=continued)

        for block in (first, gap, continued, last):
            _add_streaming_stored_block(event_sink, block)
        manager.flush_iteration_events()

        assert len(published) == 1
        assert len(published[0].events) == 1
        stored = published[0].events[0]
        assert stored.token_ids == [
            1,
            digest_a.hex(),
            1001,
            1002,
            2,
            3,
            4,
            5,
            1003,
            7,
            1004,
            1005,
            1006,
            digest_b.hex(),
            1001,
            9,
        ]
        assert [
            [(key.hash, key.start_offset, key.uuid) for key in block_keys]
            for block_keys in stored.mm_keys
        ] == [
            [(digest_a.hex(), 0, uuid_a)],
            [],
            [(digest_a.hex(), 3, uuid_a), (digest_a.hex(), 4, uuid_a)],
            [(digest_a.hex(), 6, uuid_a), (digest_b.hex(), 0, uuid_b)],
        ]
        # UUIDs are event metadata, not an additional input to the block-key hash.
        digest_only_tokens = [
            bytes.fromhex(token) if isinstance(token, str) else token for token in stored.token_ids
        ]
        assert stored.block_hashes == [
            int.from_bytes(key[:8], byteorder="big", signed=True)
            for key in _blockchain_keys(4, digest_only_tokens)
        ]
        payload = msgspec.msgpack.encode(published[0])
        assert msgspec.msgpack.decode(payload, type=KVEventBatch) == published[0]
        wire_keys = msgspec.msgpack.decode(payload)[1][0]["mm_keys"]
        for actual_keys, expected_keys in zip(wire_keys, stored.mm_keys, strict=True):
            assert actual_keys == [
                {
                    "type": "mm_key",
                    "hash": key.hash,
                    "start_offset": key.start_offset,
                    **({"uuid": key.uuid} if key.uuid is not None else {}),
                }
                for key in expected_keys
            ]
        assert manager.stored_blocks == 4
        assert stored.trtllm_image_routing.version == 1
        assert stored.trtllm_image_routing.token_id_offset == 1000
        assert [[key.uuid for key in keys] for keys in stored.mm_keys] == [
            [uuid_a],
            [],
            [uuid_a] * 2,
            [uuid_a, uuid_b],
        ]
    finally:
        manager.shutdown()


@pytest.mark.parametrize("vlm", [False, True], ids=["text", "vlm"])
def test_native_streaming_sink_reports_prompt_embeds_rows_as_text(
    real_block_factory, vlm: bool
) -> None:
    """Prompt-embedding row keys hash like digests but are text in KV cache events."""
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=4,
        max_window_size=128,
        max_entries=8,
        mm_token_id_offset=1000,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, tokens_per_block=4)
        video = bytes(range(32))
        # vlm: a video item whose frame runs (ids above 1000) are split by rows on timestamp text.
        ids = [1, 50, 1001, 60, 1002, 1003, 61, 1004] if vlm else [1, 60, 2, 3, 4, 61, 5, 6]
        mask = [token in (60, 61) for token in ids]
        _, prompt_embeds = build_prompt_embeds(ids, torch.rand(sum(mask), 8), mask)
        tokens = list(ids)
        if vlm:
            tokens[1] = MmItemContext(video)
        tokens = _augment_tokens_with_prompt_embeds(
            tokens, prompt_embeds, 0, prompt_embeds.chunk_rows(0, len(ids))
        )
        rows = [tokens[3], tokens[6]] if vlm else [tokens[1], tokens[5]]
        assert all(
            isinstance(row, MmItemContext) and row.prompt_embed and row.uuid is None for row in rows
        )
        assert pickle.loads(pickle.dumps(rows[0])).prompt_embed

        first = make_block(tokens[:4], [4])
        second = make_block(tokens[4:], [4], parent=first)
        for block in (first, second):
            _add_streaming_stored_block(event_sink, block)
        manager.flush_iteration_events()

        stored = published[0].events[0]
        assert stored.token_ids == [
            token.digest.hex() if isinstance(token, MmItemContext) else token for token in tokens
        ]
        # The flag does not reach the block key: hashing the bare digests gives the same chain.
        raw_tokens = [
            token.digest if isinstance(token, MmItemContext) else token for token in tokens
        ]
        assert stored.block_hashes == [
            int.from_bytes(key[:8], byteorder="big", signed=True)
            for key in _blockchain_keys(4, raw_tokens)
        ]
        # Token lists handed back to Python keep the flag.
        returned = [block for block, _ in sequence_to_blockchain_keys(4, ReuseScope(), tokens)]
        assert [t for block in returned for t in block if getattr(t, "prompt_embed", False)] == rows
        mm_keys = [[(key.hash, key.start_offset) for key in keys] for keys in stored.mm_keys]
        if vlm:
            # Each frame run after a row still belongs to the video, across the block boundary too.
            assert mm_keys == [
                [(video.hex(), 0)],
                [(video.hex(), 2), (video.hex(), 4)],
            ]
            assert stored.trtllm_image_routing.token_id_offset == 1000
        else:
            assert mm_keys == [[], []]
            assert stored.trtllm_image_routing is None
    finally:
        manager.shutdown()


@pytest.mark.parametrize("overflow", [False, True])
def test_native_streaming_removals_are_never_dropped_by_the_entry_cap(real_block_factory, overflow):
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=2,
    )
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        event_sink = manager.event_sink
        make_block = real_block_factory(event_sink, tokens_per_block=2)
        first = make_block(_token_ids(1, 3), [2])
        second = make_block(_token_ids(3, 5), [2], parent=first)
        _add_streaming_stored_block(event_sink, first)
        _add_streaming_stored_block(event_sink, second)
        if overflow:
            third = make_block(_token_ids(5, 7), [2], parent=second)
            _add_streaming_stored_block(event_sink, third)

        # Both removal entry points must bypass the saturated store cap.
        _add_streaming_removed_block(event_sink, first)
        _add_streaming_removed_life_cycle(event_sink, second, 0)
        manager.flush_iteration_events()

        assert manager.stored_blocks == 2
        assert manager.removed_blocks == 2
        assert manager.dropped_events == int(overflow)
        assert len(published) == 1
        decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(published[0]))
        assert [event["type"] for event in decoded[1]] == ["BlockStored", "BlockRemoved"]
        expected_hashes = [
            int.from_bytes(_block_key(block)[:8], byteorder="big", signed=True)
            for block in (first, second)
        ]
        assert decoded[1][0]["block_hashes"] == expected_hashes
        assert decoded[1][1]["block_hashes"] == expected_hashes
    finally:
        manager.shutdown()


def test_native_streaming_sink_drops_descendants_of_unpublished_parent(real_block_factory):
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
        max_entries=1,
    )
    event_sink = manager.event_sink
    manager.start()
    try:
        manager.set_layer_group_window_sizes({0: 128})
        published = []
        manager._publisher.publish = lambda batch: published.append(batch) or True
        make_block = real_block_factory(event_sink, tokens_per_block=2)
        first = make_block(_token_ids(1, 3), [2])
        dropped_parent = make_block(_token_ids(3, 5), [2], parent=first)
        child = make_block(_token_ids(5, 7), [2], parent=dropped_parent)

        _add_streaming_stored_block(event_sink, first)
        _add_streaming_stored_block(event_sink, dropped_parent)
        manager.flush_iteration_events()
        _add_streaming_stored_block(event_sink, child)
        manager.flush_iteration_events()

        assert len(published) == 1
        assert published[0].events[0].token_ids == [1, 2]
        assert manager.stored_blocks == 1
        assert manager.dropped_events == 2
    finally:
        manager.shutdown()


def test_native_streaming_sink_rejects_negative_life_cycle_id():
    manager = StreamingKVCacheEventManager(
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        data_parallel_rank=0,
        block_size=2,
        max_window_size=128,
    )
    try:
        with pytest.raises(ValueError, match="lifeCycle must be non-negative"):
            manager.event_sink.set_target_life_cycle(-1)
    finally:
        manager.shutdown()


def test_event_manager_attention_dp_gather_callback():
    gathered_events = []

    def gather(local_events):
        gathered_events.extend(local_events)
        return [pickle.loads(pickle.dumps(local_events))]

    event_manager = KVCacheEventManager(
        max_kv_event_entries=2,
        window_size=128,
        attention_dp_rank=0,
        attention_dp_gather=gather,
    )
    event_manager.add_created_event([4])

    events = _flush_serialized_events(event_manager)

    assert len(gathered_events) == 1
    assert events[0]["attention_dp_rank"] == 0
    assert events[0]["data"]["num_blocks_per_cache_level"] == [4]


def test_event_data_pickle_round_trip_preserves_value_semantics():
    token = UniqueToken("token", 7)
    block = KVCacheStoredBlockData(
        "block",
        [token],
        cache_level=1,
        priority=35,
        mm_keys=[
            (b"short-mm-key", 3),
            (b"another-key", 5, "uuid"),
            (b"digest-key", 7, "routing-identity", True),
        ],
        cache_salt="salt",
    )
    diff = KVCacheEventDiff(0, 1)
    stored = KVCacheStoredData(None, [block])
    values = [
        token,
        KVCacheCreatedData([2, 3]),
        block,
        stored,
        KVCacheRemovedData(["block"]),
        diff,
        KVCacheUpdatedData("block", diff, None),
        KVCacheEvent(4, stored, 128, "same-hash-label", 1, 2),
    ]

    for value in values:
        assert pickle.loads(pickle.dumps(value)) == value


def test_event_manager_public_methods_drain_queue():
    manager = KVCacheEventManager(
        max_kv_event_entries=16,
        window_size=128,
        window_size_by_layer_group=None,
    )
    manager.set_layer_group_window_sizes({0: 64, 1: 96})

    manager.add_created_event([2, 3], layer_group_ids=[0, 1])
    manager.add_stored_event(
        None,
        [KVCacheStoredBlockData("block-0", [UniqueToken(1)], cache_level=0, priority=35)],
        layer_group_id=0,
    )
    manager.add_stored_event(
        "block-0",
        [KVCacheStoredBlockData("block-1", [UniqueToken(2)], cache_level=0, priority=35)],
        layer_group_id=0,
    )
    manager.add_removed_event(block_hash for block_hash in ("removed-0", "removed-1"))
    manager.add_updated_event(
        "updated",
        cache_level=KVCacheEventDiff(0, 1),
        priority=KVCacheEventDiff(35, 50),
        layer_group_id=1,
    )

    assert _flush_serialized_events(manager)
    assert manager.get_latest_events(0) == []
    assert manager.get_latest_events(-1) == []


def test_event_manager_unknown_raw_keys_are_noops():
    manager = KVCacheEventManager(max_kv_event_entries=4)

    manager.add_removed_event([b"short", b"still-not-a-radix-key"])
    manager.add_removed_life_cycle_event(b"short", 0)
    manager.add_updated_event(b"short")
    manager.add_updated_event(b"short", cache_level=KVCacheEventDiff(0, 1))

    assert _flush_serialized_events(manager) == []


def test_event_manager_disabled_queue_and_blocking_read():
    disabled = KVCacheEventManager(max_kv_event_entries=0)
    disabled.add_created_event([1])
    disabled.flush_iteration_events()
    assert disabled.get_latest_events(0) == []

    manager = KVCacheEventManager(max_kv_event_entries=1)
    result = []
    reader = threading.Thread(target=lambda: result.extend(manager.get_latest_events()))
    reader.start()
    time.sleep(0.05)
    assert reader.is_alive()
    manager.add_created_event([1])
    manager.flush_iteration_events()
    reader.join(timeout=1)
    assert not reader.is_alive()
    assert len(result) == 1


def test_updated_data_requires_a_cache_level_diff():
    with pytest.raises(TypeError):
        # pyrefly: ignore [missing-argument]
        KVCacheUpdatedData("block")


def test_v2_kv_cache_event_manager_serialization():
    event_manager = KVCacheEventManager(max_kv_event_entries=4, window_size=128)
    event_manager.add_created_event([2, 3])
    event_manager.add_stored_event(
        parent_hash=None,
        blocks=[
            KVCacheStoredBlockData(
                block_hash="abcd",
                tokens=[UniqueToken(1), UniqueToken(2)],
                cache_level=0,
                priority=0,
            )
        ],
    )
    event_manager.add_removed_event("abcd")

    event_manager.flush_iteration_events()
    events = KVCacheEventSerializer.serialize(event_manager.get_latest_events())

    assert [event["event_id"] for event in events] == [0, 1, 2]
    assert [event["hash_algo"] for event in events] == ["v2_sha256"] * 3
    assert events[0]["window_size"] == 128
    assert events[0]["data"] == {
        "type": "created",
        "num_blocks_per_cache_level": [2, 3],
    }
    assert events[1]["data"]["type"] == "stored"
    assert events[1]["data"]["parent_hash"] is None
    assert events[1]["data"]["blocks"][0]["block_hash"] == "abcd"
    assert events[1]["data"]["blocks"][0]["tokens"][0] == {
        "type": "unique_token",
        "token_id": 1,
        "token_extra_id": 0,
    }
    assert events[1]["data"]["blocks"][0]["mm_keys"] == []
    assert events[2]["data"] == {
        "type": "removed",
        "block_hashes": ["abcd"],
    }
    assert event_manager.get_latest_events(0) == []


def test_v2_kv_cache_event_manager_default_get_latest_events_waits():
    event_manager = KVCacheEventManager(max_kv_event_entries=4, window_size=128)
    events = []

    def get_events():
        events.extend(event_manager.get_latest_events())

    thread = threading.Thread(target=get_events)
    thread.start()
    time.sleep(0.05)

    assert thread.is_alive()

    event_manager.add_created_event([1])
    event_manager.flush_iteration_events()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert len(events) == 1
    assert isinstance(events[0].data, KVCacheCreatedData)
    assert events[0].data.num_blocks_per_cache_level == [1]


def test_v2_kv_cache_event_manager_uses_layer_group_window_size():
    event_manager = KVCacheEventManager(
        max_kv_event_entries=4,
        window_size=4096,
        window_size_by_layer_group={
            0: 128,
            1: 4096,
        },
    )

    event_manager.add_created_event([1], layer_group_ids=[0, 1])
    event_manager.flush_iteration_events()
    events = event_manager.get_latest_events(0)

    assert [event.layer_group_id for event in events] == [0, 1]
    assert [event.window_size for event in events] == [128, 4096]


def test_truncate_sha256_hash_to_int64_uses_unsigned_value():
    assert truncate_sha256_hash_to_int64(b"\x80" + b"\x00" * 31) == 1 << 63
    assert truncate_sha256_hash_to_int64(b"\xff" * 32) == (1 << 64) - 1


def test_v2_kv_cache_event_diff_positional_order_matches_v1():
    diff = KVCacheEventDiff(3, 5)

    assert diff.old_value == 3
    assert diff.new_value == 5


def test_v2_kv_cache_event_manager_drops_oldest_events():
    event_manager = KVCacheEventManager(max_kv_event_entries=2, window_size=128)
    event_manager.add_created_event([1])
    event_manager.add_stored_event(
        parent_hash=None,
        blocks=[
            KVCacheStoredBlockData(
                block_hash="stored",
                tokens=[UniqueToken(1)],
                cache_level=0,
                priority=0,
            )
        ],
    )
    event_manager.add_removed_event("a")
    event_manager.add_removed_event("b")

    event_manager.flush_iteration_events()
    events = KVCacheEventSerializer.serialize(event_manager.get_latest_events())

    assert [event["event_id"] for event in events] == [1, 2]
    assert events[0]["data"]["blocks"][0]["block_hash"] == "stored"
    assert events[1]["data"]["block_hashes"] == ["a", "b"]


def test_v2_kv_cache_event_manager_accepts_removed_iterables():
    event_manager = KVCacheEventManager(max_kv_event_entries=2, window_size=128)
    event_manager.add_removed_event(["a", "b"])

    event_manager.flush_iteration_events()
    events = KVCacheEventSerializer.serialize(event_manager.get_latest_events())

    assert len(events) == 1
    assert events[0]["data"] == {
        "type": "removed",
        "block_hashes": ["a", "b"],
    }


def test_v2_kv_cache_event_manager_coalesces_contiguous_stored_events(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2, tokens_per_block=2)
    block0 = make_block([1, 2], [2, 2])
    block1 = make_block([3, 4], [2, 2], parent=block0)

    _add_stored_block(event_manager, block0)
    _add_stored_block(event_manager, block1)
    events = _flush_serialized_events(event_manager)
    expected_hashes = [_block_key(block0).hex(), _block_key(block1).hex()]

    assert [event["data"]["type"] for event in events] == ["stored", "stored"]
    assert [event["layer_group_id"] for event in events] == [0, 1]
    assert [block["block_hash"] for block in events[0]["data"]["blocks"]] == expected_hashes
    assert [block["block_hash"] for block in events[1]["data"]["blocks"]] == expected_hashes
    assert events[0]["data"]["parent_hash"] is None
    assert events[1]["data"]["parent_hash"] is None


def test_v2_kv_cache_event_manager_serializes_layer_group_id():
    event_manager = KVCacheEventManager(max_kv_event_entries=4, window_size=128)
    event_manager.add_created_event([2, 3], [0, 1])

    events = _flush_serialized_events(event_manager)

    assert [event["layer_group_id"] for event in events] == [0, 1]
    assert [event["data"] for event in events] == [
        {"type": "created", "num_blocks_per_cache_level": [2, 3]},
        {"type": "created", "num_blocks_per_cache_level": [2, 3]},
    ]


def test_v2_kv_cache_event_manager_serializes_layer_group_kind(
    real_block_factory: Callable[..., Callable[..., Any]],
) -> None:
    """Kinds come from the manager's life cycle registry when the sink is installed."""
    event_manager = KVCacheEventManager(max_kv_event_entries=4, window_size=128)
    # create_config gives even layers the window: life cycle 0 is the sliding-window group,
    # life cycle 1 the full-attention group; 2 is not a life cycle of this manager.
    real_block_factory(event_manager, num_life_cycles=2, tokens_per_block=2)
    event_manager.add_created_event([2, 3], [0, 1, 2])

    events = _flush_serialized_events(event_manager)

    assert [event["layer_group_id"] for event in events] == [0, 1, 2]
    assert [event.get("layer_group_kind") for event in events] == [
        "sliding_window",
        "attention",
        None,
    ]


def test_kv_cache_event_serializer_emits_layer_group_kind_when_present() -> None:
    """The serializer reports the kind of events that carry one and omits it otherwise."""
    tagged = SimpleNamespace(
        event_id=1,
        data=KVCacheRemovedData(["abcd"]),
        window_size=128,
        hash_algo=None,
        attention_dp_rank=None,
        layer_group_id=1,
        layer_group_kind="mamba",
    )
    plain = SimpleNamespace(
        event_id=2,
        data=KVCacheRemovedData(["abcd"]),
        window_size=128,
        hash_algo=None,
        attention_dp_rank=None,
        layer_group_id=0,
    )
    serialized = KVCacheEventSerializer.serialize([tagged, plain])
    assert serialized[0]["layer_group_kind"] == "mamba"
    assert "layer_group_kind" not in serialized[1]


def test_v2_kv_cache_event_pickle_keeps_layer_group_kind() -> None:
    event = KVCacheEvent(4, KVCacheRemovedData(["abcd"]), 128, None, None, 1, "mamba")
    assert event.layer_group_kind == "mamba"
    assert pickle.loads(pickle.dumps(event)) == event
    assert event != KVCacheEvent(4, KVCacheRemovedData(["abcd"]), 128, None, None, 1, None)


def test_v2_kv_cache_event_manager_sha256_64_compatibility_mode(real_block_factory):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V2_SHA256_64,
    )
    make_block = real_block_factory(event_manager, tokens_per_block=2)
    block0 = make_block([1, 2], [2])
    block1 = make_block([3, 4], [2], parent=block0)

    _add_stored_block(event_manager, block0)
    _add_stored_block(event_manager, block1)
    event_manager.add_removed_event(_block_key(block0))
    events = _flush_serialized_events(event_manager)

    expected_block0_hash = truncate_sha256_hash_to_int64(_block_key(block0))
    expected_block1_hash = truncate_sha256_hash_to_int64(_block_key(block1))
    assert [event["hash_algo"] for event in events] == [
        KV_CACHE_HASH_ALGO_V2_SHA256_64,
        KV_CACHE_HASH_ALGO_V2_SHA256_64,
    ]
    assert events[0]["data"]["type"] == "stored"
    assert events[0]["data"]["parent_hash"] is None
    assert [block["block_hash"] for block in events[0]["data"]["blocks"]] == [
        expected_block0_hash,
        expected_block1_hash,
    ]
    assert events[1]["data"] == {
        "type": "removed",
        "block_hashes": [expected_block0_hash],
    }
    assert all(isinstance(block_hash, int) for block_hash in events[1]["data"]["block_hashes"])


def test_v2_kv_cache_event_manager_v1_hash_algo_matches_v1_block_key_hash(
    real_block_factory,
):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V1,
    )
    make_block = real_block_factory(event_manager)
    block0 = make_block([1, 2, 3, 4], [4])
    block1 = make_block([5, 6], [2], parent=block0)

    _add_stored_block(event_manager, block0)
    _add_stored_block(event_manager, block1)
    events = _flush_serialized_events(event_manager)

    assert events[0]["hash_algo"] == KV_CACHE_HASH_ALGO_V1
    assert events[0]["data"]["parent_hash"] is None
    assert [block["block_hash"] for block in events[0]["data"]["blocks"]] == [
        924206229973855,
        6875034662206558884,
    ]
    assert all(isinstance(block["block_hash"], int) for block in events[0]["data"]["blocks"])


def test_v2_root_key_distinguishes_lora_from_cache_salt_id():
    def root_key(scope):
        # The first pair a blockchain yields is the reuse-scope root itself.
        return next(iter(sequence_to_blockchain_keys(1, scope, [])))[1]

    assert root_key(ReuseScope()) != root_key(ReuseScope(lora_id=123))
    assert root_key(ReuseScope()) != root_key(ReuseScope(salt="123"))
    assert root_key(ReuseScope(lora_id=123)) != root_key(ReuseScope(salt="123"))
    assert root_key(ReuseScope(lora_id=123, salt="456")) != root_key(
        ReuseScope(lora_id=456, salt="123")
    )


def test_v2_kv_cache_event_manager_v1_hash_algo_mixes_cache_salt_id(real_block_factory):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V1,
    )
    make_block = real_block_factory(event_manager)
    block0 = make_block([1, 2, 3, 4], [4], reuse_scope=ReuseScope(salt="123"))
    block1 = make_block([5, 6], [2], parent=block0)

    _add_stored_block(event_manager, block0)
    _add_stored_block(event_manager, block1)
    events = _flush_serialized_events(event_manager)

    assert events[0]["hash_algo"] == KV_CACHE_HASH_ALGO_V1
    salt_id = KVCacheEventManager._hash_cache_salt("123")
    first_hash = hash_v1_block_key([1, 2, 3, 4], cache_salt_id=salt_id)
    assert [block["block_hash"] for block in events[0]["data"]["blocks"]] == [
        first_hash,
        hash_v1_block_key([5, 6], parent_hash=first_hash, cache_salt_id=salt_id),
    ]


def test_v2_kv_cache_event_manager_v1_hash_reads_root_reuse_scope(real_block_factory):
    def hashes_for(reuse_scope):
        event_manager = KVCacheEventManager(
            max_kv_event_entries=8,
            window_size=128,
            hash_algo=KV_CACHE_HASH_ALGO_V1,
        )
        make_block = real_block_factory(event_manager)
        block0 = make_block([1, 2, 3, 4], [4], reuse_scope=reuse_scope)
        block1 = make_block([5, 6], [2], parent=block0)
        _add_stored_block(event_manager, block0)
        _add_stored_block(event_manager, block1)
        return _stored_block_hashes(_flush_serialized_events(event_manager))

    scope_hashes = hashes_for(ReuseScope(lora_id=11, salt="22"))
    assert scope_hashes != hashes_for(ReuseScope(lora_id=99, salt="22"))
    assert scope_hashes != hashes_for(ReuseScope())


def test_v2_kv_cache_event_manager_v1_hash_recomputes_removed_parent(
    real_block_factory,
):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V1,
    )
    make_block = real_block_factory(event_manager)
    block0 = make_block([1, 2, 3, 4], [4])
    block1 = make_block([5, 6], [2], parent=block0)

    _add_stored_block(event_manager, block0)
    event_manager.add_removed_event(_block_key(block0))
    _add_stored_block(event_manager, block1)
    stored_events = _stored_events(_flush_serialized_events(event_manager))

    assert stored_events[-1]["data"]["parent_hash"] == 924206229973855
    assert stored_events[-1]["data"]["blocks"][0]["block_hash"] == 6875034662206558884


def test_v2_kv_cache_event_manager_v1_hash_algo_matches_cpp_hasher():
    _tb = pytest.importorskip("tensorrt_llm.bindings")
    block_key_type = _tb.internal.batch_manager.BlockKey
    block_key_hasher = _tb.internal.batch_manager.BlockKeyHasher

    parent_hash = block_key_hasher.hash(block_key_type([1, 2, 3, 4]))
    child_hash = block_key_hasher.hash(block_key_type([5, 6]), parent_hash)
    lora_hash = block_key_hasher.hash(block_key_type([1, 2, 3, 4], 123))

    assert KVCacheEventManager._hash_block_key([1, 2, 3, 4], 0, None, None) == parent_hash
    assert KVCacheEventManager._hash_block_key([5, 6], parent_hash, None, None) == child_hash
    assert KVCacheEventManager._hash_block_key([1, 2, 3, 4], 0, 123, None) == lora_hash


def test_v2_kv_cache_event_manager_v1_hash_events_match_cpp_hasher(real_block_factory):
    _tb = pytest.importorskip("tensorrt_llm.bindings")
    block_key_type = _tb.internal.batch_manager.BlockKey
    block_key_hasher = _tb.internal.batch_manager.BlockKeyHasher
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V1,
    )
    make_block = real_block_factory(event_manager)
    block0 = make_block([1, 2, 3, 4], [4])
    block1 = make_block([5, 6], [2], parent=block0)

    _add_stored_block(event_manager, block0)
    _add_stored_block(event_manager, block1)
    events = _flush_serialized_events(event_manager)

    parent_hash = block_key_hasher.hash(block_key_type([1, 2, 3, 4]))
    child_hash = block_key_hasher.hash(block_key_type([5, 6]), parent_hash)
    assert _stored_block_hashes(events) == [parent_hash, child_hash]


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v1_and_v2_managers_emit_same_v1_hash_stored_events():
    import tensorrt_llm
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager as KVCacheManagerV1
    from tensorrt_llm.bindings.internal.testing import (
        simulate_prefill_completion_only_use_for_testing,
    )
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.sampling_params import SamplingParams

    init_cuda_once()
    gc.collect()
    gc.disable()

    tokens_per_block = 4
    max_seq_len = 128
    prompt_tokens = list(range(1, 2 * tokens_per_block + 2))
    reusable_tokens = _token_ids(prompt_tokens[0], prompt_tokens[-1])
    event_buffer_max_size = 16
    manager_v1 = None
    manager_v2 = None
    try:
        kv_cache_config_v1 = KvCacheConfig(
            event_buffer_max_size=event_buffer_max_size,
            enable_block_reuse=True,
            max_tokens=256,
            use_kv_cache_manager_v2=False,
        )
        manager_v1 = KVCacheManagerV1(
            kv_cache_config=kv_cache_config_v1,
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=1,
            mapping=Mapping(),
        )
        manager_v1.flush_iteration_events()
        manager_v1.get_latest_events(10)

        sampling_params = SamplingParams()
        req = LlmRequest(
            request_id=0,
            max_new_tokens=1,
            input_tokens=prompt_tokens,
            sampling_config=tensorrt_llm.bindings.SamplingConfig(
                sampling_params._get_sampling_config()
            ),
            is_streaming=False,
        )
        manager_v1.impl.add_sequence_batch([(req.py_request_id, req.prompt_len, 1)], [req])
        simulate_prefill_completion_only_use_for_testing(req)
        manager_v1.free_resources(req)
        manager_v1.flush_iteration_events()
        v1_events = KVCacheEventSerializer.serialize(manager_v1.get_latest_events(10))

        event_manager_v2 = KVCacheEventManager(
            max_kv_event_entries=event_buffer_max_size,
            window_size=max_seq_len,
            hash_algo=KV_CACHE_HASH_ALGO_V1,
        )
        manager_v2 = _create_test_manager(
            event_manager_v2,
            tokens_per_block=tokens_per_block,
        )
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        _commit_and_close(manager_v2, stream, reusable_tokens)
        v2_events = _flush_serialized_events(event_manager_v2)

        assert all(
            event["hash_algo"] == KV_CACHE_HASH_ALGO_V1 for event in _stored_events(v2_events)
        )
        assert _stored_event_payloads(v2_events) == _stored_event_payloads(v1_events)
    finally:
        gc.enable()
        if manager_v1 is not None:
            manager_v1.shutdown()
        if manager_v2 is not None:
            manager_v2.shutdown()


def test_v2_kv_cache_event_manager_unknown_hash_algo_raises():
    with pytest.raises(ValueError, match="Unsupported V2 KV cache event hash algorithm"):
        KVCacheEventManager(
            max_kv_event_entries=4,
            window_size=128,
            hash_algo="unknown_hash_algo",
        )


def test_v2_kv_cache_event_manager_gathers_attention_dp_events_on_rank_zero():
    remote_manager = KVCacheEventManager(
        max_kv_event_entries=4,
        window_size=128,
        attention_dp_rank=1,
    )
    remote_manager.add_created_event([3])
    remote_manager.flush_iteration_events()
    remote_event_objects = remote_manager.get_latest_events()
    remote_events = KVCacheEventSerializer.serialize(remote_event_objects)
    assert remote_events[0]["attention_dp_rank"] == 1

    gathered_local_events = []

    def gather(local_events):
        gathered_local_events.extend(local_events)
        return [
            local_events,
            remote_event_objects,
        ]

    event_manager = KVCacheEventManager(
        max_kv_event_entries=4,
        window_size=128,
        attention_dp_rank=0,
        attention_dp_gather=gather,
    )
    event_manager.add_created_event([2])

    events = _flush_serialized_events(event_manager)

    assert len(gathered_local_events) == 1
    assert [event["attention_dp_rank"] for event in events] == [0, 1]
    assert [event["data"]["num_blocks_per_cache_level"] for event in events] == [
        [2],
        [3],
    ]


def test_v2_kv_cache_event_manager_attention_dp_nonzero_rank_sends_without_publishing():
    gathered_local_events = []

    def gather(local_events):
        gathered_local_events.extend(local_events)
        return [
            [],
            local_events,
        ]

    event_manager = KVCacheEventManager(
        max_kv_event_entries=1,
        window_size=128,
        attention_dp_rank=1,
        attention_dp_gather=gather,
    )
    event_manager.add_created_event([2])
    event_manager.add_created_event([3])

    events = _flush_serialized_events(event_manager)

    assert len(gathered_local_events) == 1
    assert gathered_local_events[0].attention_dp_rank == 1
    assert KVCacheEventSerializer.serialize(gathered_local_events)[0]["data"][
        "num_blocks_per_cache_level"
    ] == [3]
    assert events == []


def test_v2_kv_cache_event_manager_attention_dp_rank_zero_uses_dp_capacity():
    remote_manager = KVCacheEventManager(
        max_kv_event_entries=2,
        window_size=128,
        attention_dp_rank=1,
    )
    remote_manager.add_created_event([10])
    remote_manager.add_created_event([11])
    remote_manager.flush_iteration_events()
    remote_event_objects = remote_manager.get_latest_events()

    def gather(local_events):
        return [
            local_events,
            remote_event_objects,
        ]

    event_manager = KVCacheEventManager(
        max_kv_event_entries=1,
        window_size=128,
        attention_dp_rank=0,
        attention_dp_gather=gather,
    )
    event_manager.add_created_event([1])
    event_manager.add_created_event([2])

    events = _flush_serialized_events(event_manager)

    assert [event["attention_dp_rank"] for event in events] == [0, 1]
    assert [event["data"]["num_blocks_per_cache_level"] for event in events] == [
        [2],
        [11],
    ]


def test_v2_kv_cache_event_manager_serializes_updated_event():
    event_manager = KVCacheEventManager(max_kv_event_entries=2, window_size=128)
    event_manager.add_updated_event(
        "abcd",
        cache_level=KVCacheEventDiff(old_value=0, new_value=1),
        priority=KVCacheEventDiff(old_value=1, new_value=2),
    )

    event_manager.flush_iteration_events()
    events = KVCacheEventSerializer.serialize(event_manager.get_latest_events())

    assert len(events) == 1
    assert events[0]["hash_algo"] == "v2_sha256"
    assert events[0]["data"] == {
        "type": "updated",
        "block_hash": "abcd",
        "cache_level": {
            "type": "event_diff",
            "new_value": 1,
            "old_value": 0,
        },
        "priority": {
            "type": "event_diff",
            "new_value": 2,
            "old_value": 1,
        },
    }


def test_v2_kv_cache_event_manager_uses_stored_registry_for_removed_event(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager)
    block = make_block([1, 2], [2])
    block_hash = _block_key(block).hex()

    _add_stored_block(event_manager, block)
    event_manager.add_removed_event(_block_key(block))
    event_manager.add_removed_event(_block_key(block))
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == ["stored", "removed"]
    assert [event["layer_group_id"] for event in events] == [0, 0]
    assert events[0]["data"]["blocks"][0]["block_hash"] == block_hash
    assert "layer_groups" not in events[0]["data"]["blocks"][0]
    assert events[1]["data"]["block_hashes"] == [block_hash]
    assert "layer_groups" not in events[1]["data"]


@pytest.mark.parametrize("ancestor_coverage", [1, 4])
def test_v2_kv_cache_event_manager_derives_mm_keys_across_blocks(
    real_block_factory, ancestor_coverage
):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8, window_size=128, mm_token_id_offset=1000
    )
    make_block = real_block_factory(event_manager)
    digest_a = bytes(range(32))
    digest_b = bytes(reversed(range(32)))
    uuid_a = "frontend-h-a"
    first = make_block([1, MmItemContext(digest_a, uuid_a), 1001, 1002], [ancestor_coverage])
    gap = make_block([2, 3, 4, 5], [ancestor_coverage], parent=first)
    continued = make_block([1003, 7, 1004, 1005], [4], parent=gap)
    last = make_block([1006, digest_b, 1001, 9], [4], parent=continued)

    # The digest must survive a text-only block, including ancestors whose
    # incomplete page coverage prevents them from publishing stored events.
    for block in (first, gap, continued, last):
        _add_stored_block(event_manager, block)
    events = _flush_serialized_events(event_manager)
    mm_keys_by_hash = {
        block["block_hash"]: block["mm_keys"]
        for event in _stored_events(events)
        for block in event["data"]["blocks"]
    }
    expected = {
        _block_key(continued).hex(): [
            {
                "type": "mm_key",
                "hash": digest_a.hex(),
                "uuid": uuid_a,
                "start_offset": 3,
            },
            {
                "type": "mm_key",
                "hash": digest_a.hex(),
                "uuid": uuid_a,
                "start_offset": 4,
            },
        ],
        _block_key(last).hex(): [
            {
                "type": "mm_key",
                "hash": digest_a.hex(),
                "uuid": uuid_a,
                "start_offset": 6,
            },
            {"type": "mm_key", "hash": digest_b.hex(), "start_offset": 0},
        ],
    }
    if ancestor_coverage == 4:
        expected[_block_key(first).hex()] = [
            {
                "type": "mm_key",
                "hash": digest_a.hex(),
                "uuid": uuid_a,
                "start_offset": 0,
            }
        ]
        expected[_block_key(gap).hex()] = []
    assert mm_keys_by_hash == expected


def test_v2_kv_cache_event_manager_preserves_mm_keys_after_life_cycle_removal(real_block_factory):
    event_manager = KVCacheEventManager(
        max_kv_event_entries=8, window_size=128, mm_token_id_offset=1000
    )
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    mm_hash = bytes(range(32))
    uuid = "frontend-routing-identity-" + "x" * 1024
    assert uuid != mm_hash.hex()[:16]
    block = make_block([MmItemContext(mm_hash, uuid), 1001], [2, 2])
    block_key = _block_key(block)

    _add_stored_block(event_manager, block)
    events = _flush_serialized_events(event_manager)

    expected_mm_keys = [
        {
            "type": "mm_key",
            "hash": mm_hash.hex(),
            "uuid": uuid,
            "start_offset": 0,
        }
    ]
    assert events[0]["data"]["blocks"][0]["mm_keys"] == expected_mm_keys
    assert events[1]["data"]["blocks"][0]["mm_keys"] == expected_mm_keys

    # Lifecycle removal does not change the block's normalized token stream.
    event_manager.add_removed_life_cycle_event(block_key, 0)
    event_manager.add_removed_life_cycle_event(block_key, 1)
    _flush_serialized_events(event_manager)
    _add_stored_life_cycle(event_manager, block, 0)
    events = _flush_serialized_events(event_manager)
    assert events[0]["data"]["blocks"][0]["mm_keys"] == expected_mm_keys

    event_manager.add_removed_event(block_key)
    _flush_serialized_events(event_manager)
    _add_stored_life_cycle(event_manager, block, 1)
    events = _flush_serialized_events(event_manager)
    assert events[0]["data"]["blocks"][0]["mm_keys"] == expected_mm_keys


def test_v2_kv_cache_event_manager_requires_mm_token_encoding(real_block_factory):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager)
    mm_hash = bytes(range(32))
    block = make_block([mm_hash, 1001], [2])

    _add_stored_block(event_manager, block)
    events = _flush_serialized_events(event_manager)
    stored_block = events[0]["data"]["blocks"][0]
    assert stored_block["mm_keys"] == []
    assert [token["token_id"] for token in stored_block["tokens"]] == [mm_hash.hex(), 1001]


def test_v2_kv_cache_event_manager_omits_partial_life_cycle_coverage(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    block = make_block([1, 2], [2, 1])

    _add_stored_block(event_manager, block)
    events = _flush_serialized_events(event_manager)

    assert [event["layer_group_id"] for event in events] == [0]
    assert _stored_block_hashes(events) == [_block_key(block).hex()]

    _add_stored_life_cycle(event_manager, block, 1)
    assert _flush_serialized_events(event_manager) == []


def test_v2_kv_cache_event_manager_emits_partial_life_cycle_removed_events(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    block = make_block([1, 2], [2, 2])
    block_hash = _block_key(block).hex()

    _add_stored_block(event_manager, block)
    event_manager.add_removed_life_cycle_event(_block_key(block), 0)
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == [
        "stored",
        "stored",
        "removed",
    ]
    assert [event["layer_group_id"] for event in events] == [0, 1, 0]
    assert events[0]["data"]["blocks"][0]["block_hash"] == block_hash
    assert events[1]["data"]["blocks"][0]["block_hash"] == block_hash
    assert events[2]["data"]["block_hashes"] == [block_hash]

    event_manager.add_removed_life_cycle_event(_block_key(block), 1)
    event_manager.add_removed_life_cycle_event(_block_key(block), 1)
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == ["removed"]
    assert events[0]["layer_group_id"] == 1
    assert events[0]["data"]["block_hashes"] == [block_hash]


def test_v2_kv_cache_event_manager_whole_block_removal_clears_life_cycle_state(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    block = make_block([1, 2], [2, 2])
    block_hash = _block_key(block).hex()

    _add_stored_block(event_manager, block)
    event_manager.add_removed_life_cycle_event(_block_key(block), 0)
    event_manager.add_removed_event(_block_key(block))
    event_manager.add_removed_event(_block_key(block))
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == [
        "stored",
        "stored",
        "removed",
        "removed",
    ]
    assert [event["layer_group_id"] for event in events] == [0, 1, 0, 1]
    assert events[2]["data"]["block_hashes"] == [block_hash]
    assert events[3]["data"]["block_hashes"] == [block_hash]


def test_v2_kv_cache_event_manager_readds_life_cycle_emits_stored_event(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    block = make_block([1, 2], [2, 2])
    key = _block_key(block)
    block_hash = key.hex()

    _add_stored_block(event_manager, block)
    event_types = [event["data"]["type"] for event in _flush_serialized_events(event_manager)]
    assert event_types == ["stored", "stored"]

    event_manager.add_removed_life_cycle_event(key, 0)
    _add_stored_life_cycle(event_manager, block, 0)
    event_manager.add_removed_life_cycle_event(key, 1)
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == [
        "removed",
        "stored",
        "removed",
    ]
    assert [event["layer_group_id"] for event in events] == [0, 0, 1]
    assert events[0]["data"]["block_hashes"] == [block_hash]
    assert events[1]["data"]["blocks"][0]["block_hash"] == block_hash
    assert events[2]["data"]["block_hashes"] == [block_hash]

    event_manager.add_removed_life_cycle_event(key, 0)
    events = _flush_serialized_events(event_manager)
    assert [event["data"]["type"] for event in events] == ["removed"]
    assert events[0]["layer_group_id"] == 0
    assert events[0]["data"]["block_hashes"] == [block_hash]


def test_v2_kv_cache_event_manager_serializes_only_fully_covered_life_cycle_tokens(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager, num_life_cycles=2)
    block = make_block([1, 2], [2, 1])

    _add_stored_block(event_manager, block)
    events = _flush_serialized_events(event_manager)

    assert [event["layer_group_id"] for event in events] == [0]
    assert [token["token_id"] for token in events[0]["data"]["blocks"][0]["tokens"]] == [1, 2]

    _add_stored_life_cycle(event_manager, block, 1)
    assert _flush_serialized_events(event_manager) == []


def test_v2_kv_cache_event_manager_reemits_stored_after_all_life_cycles_were_removed(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager)
    block = make_block([1, 2], [2])
    key = _block_key(block)

    _add_stored_block(event_manager, block)
    event_manager.add_removed_life_cycle_event(key, 0)
    event_types = [event["data"]["type"] for event in _flush_serialized_events(event_manager)]
    assert event_types == ["stored", "removed"]

    _add_stored_life_cycle(event_manager, block, 0)
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == ["stored"]
    assert events[0]["layer_group_id"] == 0
    assert events[0]["data"]["blocks"][0]["block_hash"] == key.hex()


def test_v2_kv_cache_event_manager_flushes_removed_before_updated_event(
    real_block_factory,
):
    event_manager = KVCacheEventManager(max_kv_event_entries=8, window_size=128)
    make_block = real_block_factory(event_manager)
    removed_block = make_block([1, 2], [2])
    updated_block = make_block([3, 4], [2])
    removed_key = _block_key(removed_block)
    updated_key = _block_key(updated_block)

    _add_stored_block(event_manager, removed_block)
    _add_stored_block(event_manager, updated_block)
    _flush_serialized_events(event_manager)

    event_manager.add_removed_event(removed_key)
    event_manager.add_updated_event(
        updated_key,
        cache_level=KVCacheEventDiff(old_value=0, new_value=1),
        layer_group_id=0,
    )
    events = _flush_serialized_events(event_manager)

    assert [event["data"]["type"] for event in events] == ["removed", "updated"]
    assert events[0]["data"]["block_hashes"] == [removed_key.hex()]
    assert events[1]["data"]["block_hash"] == updated_key.hex()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_stored_events_match_block_hash_chain():
    init_cuda_once()
    gc.collect()
    gc.disable()

    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=128)
    manager = None
    try:
        tokens_per_block = 4
        manager = _create_test_manager(event_manager, tokens_per_block=tokens_per_block)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        tokens = _token_ids(0, 2 * tokens_per_block)

        _commit_and_close(manager, stream, tokens)
        events = _flush_serialized_events(event_manager)

        stored_events = _stored_events(events)
        assert len(stored_events) == 1

        chain = _blockchain_keys(tokens_per_block, tokens)
        expected_hashes = [key.hex() for key in chain]

        assert _stored_block_hashes(stored_events) == expected_hashes
        assert stored_events[0]["hash_algo"] == "v2_sha256"
        assert stored_events[0]["data"]["parent_hash"] is None
        assert [
            block["block_hash"] for block in stored_events[0]["data"]["blocks"]
        ] == expected_hashes
        assert [
            token["token_id"] for token in stored_events[0]["data"]["blocks"][0]["tokens"]
        ] == list(range(tokens_per_block))
        assert [
            token["token_id"] for token in stored_events[0]["data"]["blocks"][1]["tokens"]
        ] == list(range(tokens_per_block, 2 * tokens_per_block))

        event_manager.add_updated_event(
            bytes.fromhex(expected_hashes[0]),
            cache_level=KVCacheEventDiff(old_value=0, new_value=1),
            layer_group_id=0,
        )
        updated_events = _flush_serialized_events(event_manager)
        assert updated_events[0]["data"]["block_hash"] == expected_hashes[0]
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_duck_typed_reuse_scope_preserves_string_salt() -> None:
    init_cuda_once()
    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=128)
    manager = _create_test_manager(event_manager)
    try:
        scopes = [
            SimpleNamespace(lora_id=None, salt=None),
            SimpleNamespace(lora_id=None, salt="tenant-中文"),
        ]
        for scope in scopes:
            cache = manager.create_kv_cache(scope)
            try:
                assert cache.reuse_scope.salt == scope.salt
            finally:
                cache.close()
    finally:
        manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hash_algo", ["v1_block_key", "v2_sha256", "v2_sha256_64"])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_event_salt_after_root_destruction_and_reattachment(hash_algo, deduplicate):
    init_cuda_once()
    events = KVCacheEventManager(max_kv_event_entries=64, hash_algo=hash_algo)
    manager = _create_test_manager(events)
    scope = ReuseScope(salt="tenant-中文\x00scope")
    blocks = []

    def make(tokens, *, parent=None, reuse_scope=scope):
        block = _introspection.make_test_block(manager, tokens, [len(tokens)], parent, reuse_scope)
        blocks.append(block)
        return block

    try:
        first = make(_token_ids(1, 5))
        child = make(_token_ids(5, 9), parent=first)
        _add_stored_block(events, first)
        _add_stored_block(events, child)

        manager.clear_reusable_blocks()
        # Queued payloads own their salt even after the originating root is gone.
        stored = [
            event["data"]
            for event in _flush_serialized_events(events)
            if event["data"]["type"] == "stored"
        ]
        assert [block["cache_salt"] for data in stored for block in data["blocks"]] == [
            scope.salt
        ] * 2
        for block in (first, child):
            with pytest.raises(RuntimeError, match="orphan"):
                _add_stored_block(events, block)

        # Occupy another root before recreating the original scope.
        make(_token_ids(1, 5), reuse_scope=ReuseScope(salt="other-tenant"))
        if deduplicate:
            make(_token_ids(1, 5))
        _introspection.reattach_test_block(manager, first, reuse_scope=scope)
        _introspection.reattach_test_block(manager, child, parent=first)
        _flush_serialized_events(events)
        _add_stored_block(events, first)
        _add_stored_block(events, child)
        stored = [
            event["data"]
            for event in _flush_serialized_events(events)
            if event["data"]["type"] == "stored"
        ]
        assert [block["cache_salt"] for data in stored for block in data["blocks"]] == [
            scope.salt
        ] * 2
        assert manager.probe_reuse(scope, _token_ids(1, 9)) == 8
    finally:
        for block in reversed(blocks):
            _introspection.close_test_block(block)
        manager.shutdown()


@pytest.mark.parametrize("cache_salt", [None, "", "tenant-A", "tenant-中文", "a\x00b"])
def test_v2_reuse_matches_string_salt(cache_salt: str | None) -> None:
    init_cuda_once()
    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=128)
    manager = _create_test_manager(event_manager)
    try:
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prefix = _token_ids(1, 9)
        _commit_and_close(
            manager,
            stream,
            prefix,
            reuse_scope=ReuseScope(salt=cache_salt),
        )
        for other_salt in (None, "", "tenant-A", "tenant-中文", "a\x00b", "a"):
            assert manager.probe_reuse(ReuseScope(salt=other_salt), prefix) == (
                len(prefix) if other_salt == cache_salt else 0
            )
    finally:
        manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "hash_algo", [KV_CACHE_HASH_ALGO_V1, "v2_sha256", KV_CACHE_HASH_ALGO_V2_SHA256_64]
)
@pytest.mark.parametrize("cache_salt", [None, "", "tenant-A", "tenant-中文", "a\x00b"])
def test_v2_stored_events_preserve_original_salt_after_request_close(
    hash_algo: str, cache_salt: str | None
) -> None:
    init_cuda_once()
    event_manager = KVCacheEventManager(
        max_kv_event_entries=16, window_size=128, hash_algo=hash_algo
    )
    manager = _create_test_manager(event_manager)
    try:
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        scope = ReuseScope(salt=cache_salt)
        prefix = _token_ids(1, 9)
        _commit_and_close(manager, stream, prefix, reuse_scope=scope)
        del scope
        initial = _flush_serialized_events(event_manager)
        assert len(_stored_block_hashes(initial)) == 2

        # The cached prefix and salt must survive the first request; only the new tail is stored.
        _commit_and_close(
            manager,
            stream,
            _token_ids(9, 11),
            input_tokens=prefix,
            reuse_scope=ReuseScope(salt=cache_salt),
        )
        extension = _flush_serialized_events(event_manager)
        assert len(_stored_block_hashes(extension)) == 1
        assert set(_stored_block_hashes(initial)).isdisjoint(_stored_block_hashes(extension))
        blocks = [
            block
            for event in _stored_events(initial + extension)
            for block in event["data"]["blocks"]
        ]
        assert [block["cache_salt"] for block in blocks] == [cache_salt] * 3
        assert [token["token_id"] for token in blocks[-1]["tokens"]] == [9, 10]
        router = BlockHashMixin()
        router._init_block_hashing(tokens_per_block=4)
        expected_hashes = router._compute_block_hashes(
            [list(range(1, 12))], hash_algo=hash_algo, cache_salt=cache_salt
        )[0]
        assert [block["block_hash"] for block in blocks] == expected_hashes

        assert manager.probe_reuse(ReuseScope(salt=cache_salt), prefix) == len(prefix)
    finally:
        manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_v1_hash_events_include_cache_salt_from_kv_cache():
    init_cuda_once()
    gc.collect()
    gc.disable()

    event_manager = KVCacheEventManager(
        max_kv_event_entries=16,
        window_size=128,
        hash_algo=KV_CACHE_HASH_ALGO_V1,
    )
    manager = None
    try:
        tokens_per_block = 4
        manager = _create_test_manager(event_manager, tokens_per_block=tokens_per_block)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)

        _commit_and_close(
            manager,
            stream,
            _token_ids(1, 7),
            reuse_scope=ReuseScope(salt="123"),
        )
        events = _flush_serialized_events(event_manager)

        salt_id = KVCacheEventManager._hash_cache_salt("123")
        first_hash = hash_v1_block_key([1, 2, 3, 4], cache_salt_id=salt_id)
        assert _stored_block_hashes(events) == [
            first_hash,
            hash_v1_block_key([5, 6], parent_hash=first_hash, cache_salt_id=salt_id),
        ]
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_reused_prefix_does_not_emit_duplicate_stored_events():
    init_cuda_once()
    gc.collect()
    gc.disable()

    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=128)
    manager = None
    try:
        tokens_per_block = 4
        manager = _create_test_manager(event_manager, tokens_per_block=tokens_per_block)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        prefix_tokens = _token_ids(0, 2 * tokens_per_block)
        new_tokens = _token_ids(2 * tokens_per_block, 3 * tokens_per_block)

        _commit_and_close(manager, stream, prefix_tokens)
        first_events = _flush_serialized_events(event_manager)
        prefix_hashes = _stored_block_hashes(first_events)
        assert len(prefix_hashes) == 2

        _commit_and_close(
            manager,
            stream,
            new_tokens,
            input_tokens=prefix_tokens,
        )
        reuse_events = _flush_serialized_events(event_manager)
        reused_hashes = _stored_block_hashes(reuse_events)

        block0_key, block1_key, block2_key = _blockchain_keys(
            tokens_per_block, [*prefix_tokens, *new_tokens]
        )
        prefix_keys = [block0_key, block1_key]

        assert prefix_hashes == [key.hex() for key in prefix_keys]
        assert reused_hashes == [block2_key.hex()]
        assert not (set(prefix_hashes) & set(reused_hashes))
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_mm_partial_commit_reuses_actual_longer_block():
    init_cuda_once()
    gc.collect()
    gc.disable()
    event_manager = KVCacheEventManager(
        max_kv_event_entries=16, window_size=128, mm_token_id_offset=1000
    )
    manager = None
    try:
        manager = _create_test_manager(event_manager, tokens_per_block=8)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        digest = bytes(range(32))
        tokens = [0, digest, 1001, 1002, 1003, 5, 6, 7]
        _commit_and_close(manager, stream, tokens)
        first_events = _flush_serialized_events(event_manager)
        first_block = _stored_events(first_events)[0]["data"]["blocks"][0]
        assert first_block["mm_keys"] == [
            {"type": "mm_key", "hash": digest.hex(), "start_offset": 0}
        ]

        # A shorter commit is already covered by the existing longer sibling.
        # Event metadata follows that actual block, with no partial-key entry.
        _commit_and_close(manager, stream, tokens[:6])
        assert _stored_events(_flush_serialized_events(event_manager)) == []

        manager.clear_reusable_blocks()
        removal_events = _flush_serialized_events(event_manager)
        assert [
            block_hash
            for event in removal_events
            if event["data"]["type"] == "removed"
            for block_hash in event["data"]["block_hashes"]
        ] == [first_block["block_hash"]]

        _commit_and_close(manager, stream, tokens[:6])
        partial_events = _flush_serialized_events(event_manager)
        partial_block = _stored_events(partial_events)[0]["data"]["blocks"][0]
        assert partial_block["block_hash"] != first_block["block_hash"]
        assert len(partial_block["tokens"]) == 6
        assert partial_block["mm_keys"] == first_block["mm_keys"]
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_removed_events_match_stored_hashes():
    init_cuda_once()
    gc.collect()
    gc.disable()

    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=128)
    manager = None
    try:
        tokens_per_block = 4
        manager = _create_test_manager(event_manager, tokens_per_block=tokens_per_block)
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        tokens = _token_ids(0, 2 * tokens_per_block)

        _commit_and_close(manager, stream, tokens)
        stored_events = _flush_serialized_events(event_manager)
        stored_hashes = _stored_block_hashes(stored_events)
        assert len(stored_hashes) == 2

        manager.clear_reusable_blocks()
        removal_events = _flush_serialized_events(event_manager)
        removed_hashes = [
            block_hash
            for event in removal_events
            if event["data"]["type"] == "removed"
            for block_hash in event["data"]["block_hashes"]
        ]

        assert set(removed_hashes) == set(stored_hashes)
        assert len(removed_hashes) == len(stored_hashes)
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_removed_event_emitted_when_last_level_page_is_dropped():
    init_cuda_once()
    gc.collect()
    gc.disable()

    # A small sliding window keeps the SWA worst-case min_slots floor at a few
    # blocks per pool group so the GPU level can be shrunk below the committed
    # block count. (The deadlock-safety floor reserves the whole window, so a
    # large window would make the resize-down infeasible.) With more committed
    # blocks than fit after the shrink, the surplus reusable pages are dropped.
    #
    # Sizing matters for covering both layer groups. create_config alternates
    # sliding_window_size by layer id, so layer group 0 is SWA and layer group 1 is full
    # attention, and both share one pool group holding num_blocks * 2 pages. The pool
    # group's floor is the sum of the two per-lifecycle floors: the SWA floor is
    # num_sink_blocks + ceil((window - 1) / tokens_per_block) + 1 == 2 (the +1 is
    # headroom for the slot-count oscillation as the window slides), and a full-attention
    # lifecycle inherits the largest SWA floor, so the pool group cannot shrink below
    # 2 + 2 == 4 slots. Eviction drops the stale SWA pages of layer group 0 first, so
    # num_blocks must exceed the count that layer group 0 alone can absorb
    # (num_blocks * 2 - 4 > num_blocks, i.e. num_blocks > 4) for the surplus to reach
    # layer group 1 and exercise removal reporting for both groups.
    tokens_per_block = 8
    window_size = 8
    num_blocks = 6
    event_manager = KVCacheEventManager(max_kv_event_entries=16, window_size=window_size)
    manager = None
    try:
        manager = _create_test_manager(
            event_manager,
            tokens_per_block=tokens_per_block,
            gpu_quota=24 << 20,
            window_size=window_size,
            kv_buf_size=1 << 20,
        )
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_cache = manager.create_kv_cache()
        assert kv_cache.resume(stream)
        kv_cache.capacity = tokens_per_block * num_blocks
        kv_cache.commit(_token_ids(0, tokens_per_block * num_blocks))

        stored_events = _flush_serialized_events(event_manager)
        stored_hashes_by_layer_group = _stored_block_hashes_by_layer_group(stored_events)
        assert set(stored_hashes_by_layer_group) == {0, 1}
        assert stored_hashes_by_layer_group[0] == stored_hashes_by_layer_group[1]

        kv_cache.close()
        del kv_cache
        gc.collect()

        assert manager.resize(CacheLevel(0), 8 << 20)
        removal_events = _flush_serialized_events(event_manager)
        removed_hashes_by_layer_group: dict[int, list] = {}
        for event in removal_events:
            if event["data"]["type"] == "removed":
                removed_hashes_by_layer_group.setdefault(event["layer_group_id"], []).extend(
                    event["data"]["block_hashes"]
                )

        # The shrink drops 12 - 4 == 8 pages: all 6 stale SWA pages of layer group 0 plus 2
        # from layer group 1. Both layer groups therefore report removals, every removed
        # hash must have been stored earlier for that same layer group, and each dropped
        # page must be reported exactly once (removal is announced either per lifecycle or
        # via whole-block removal when the last lifecycle page goes, never both).
        assert set(removed_hashes_by_layer_group) == {0, 1}
        for layer_group_id, removed_hashes in removed_hashes_by_layer_group.items():
            assert removed_hashes
            assert len(removed_hashes) == len(set(removed_hashes))
            for removed_hash in removed_hashes:
                assert removed_hash in stored_hashes_by_layer_group[layer_group_id]
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
def test_v2_kv_cache_event_manager_emits_updated_on_level_migration():
    init_cuda_once()
    gc.collect()
    gc.disable()

    # See test_v2_removed_event_emitted_when_last_level_page_is_dropped for why
    # a small window is used: it keeps the min_slots floor low enough that the
    # GPU level can be shrunk below the committed block count, forcing surplus
    # reusable pages to migrate to host.
    #
    # More committed blocks and a deeper shrink than the removed-event test are
    # used here on purpose: the GPU eviction/migration walks the two attention
    # pool groups in insertion order, so the surplus must exceed the first pool
    # group's block count for the second pool group to also migrate — only then
    # do both layer groups emit an "updated" (GPU -> host) event.
    tokens_per_block = 8
    window_size = 8
    num_blocks = 8
    event_manager = KVCacheEventManager(max_kv_event_entries=64, window_size=window_size)
    manager = None
    try:
        manager = _create_test_manager(
            event_manager,
            tokens_per_block=tokens_per_block,
            gpu_quota=32 << 20,
            host_quota=32 << 20,
            window_size=window_size,
            kv_buf_size=1 << 20,
        )
        stream_holder = CachedCudaStream()
        stream = cast(CudaStream, stream_holder.handle)
        kv_cache = manager.create_kv_cache()
        assert kv_cache.resume(stream)
        kv_cache.capacity = tokens_per_block * num_blocks
        kv_cache.commit([TokenId(token_id) for token_id in range(tokens_per_block * num_blocks)])

        stored_events = _flush_serialized_events(event_manager)
        stored_hashes_by_layer_group = _stored_block_hashes_by_layer_group(stored_events)
        assert set(stored_hashes_by_layer_group) == {0, 1}
        assert stored_hashes_by_layer_group[0] == stored_hashes_by_layer_group[1]

        kv_cache.close()
        del kv_cache
        gc.collect()

        assert manager.resize(CacheLevel(0), 12 << 20)

        event_manager.flush_iteration_events()
        events = KVCacheEventSerializer.serialize(event_manager.get_latest_events())
        updated_events = [event for event in events if event["data"]["type"] == "updated"]

        # Pages evicted from GPU under memory pressure migrate to host, emitting
        # an "updated" event (cache_level 0 -> 1) for each affected layer group.
        assert updated_events
        assert {event["layer_group_id"] for event in updated_events} == {0, 1}
        for event in updated_events:
            assert event["data"]["cache_level"] == {
                "type": "event_diff",
                "old_value": 0,
                "new_value": 1,
            }
            assert event["data"]["priority"] is None
            assert (
                event["data"]["block_hash"] in stored_hashes_by_layer_group[event["layer_group_id"]]
            )
    finally:
        gc.enable()
        if manager is not None:
            manager.shutdown()
