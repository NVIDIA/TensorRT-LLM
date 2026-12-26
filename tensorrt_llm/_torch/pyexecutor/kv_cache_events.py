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
#
# This module defines TensorRT-LLM's KV cache event wire format: msgpack event batches
# published over ZeroMQ in the three-frame (topic, seq, payload) framing that external
# KV-cache-aware routers expect. Each event encodes as a map tagged with a "type" key,
# the form documented for custom router backends, so routers consume these batches
# without translation. This differs from vLLM's vllm/distributed/kv_events.py, whose
# structs set array_like=True and encode as tagged positional arrays; keeping the map
# form leaves field order out of the wire contract. The batch envelope is positional
# in both.

from __future__ import annotations

import queue
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections import deque
from itertools import count
from queue import Queue
from typing import Any, Iterator, Optional

import msgspec
import zmq

from tensorrt_llm.llmapi.llm_args import KVEventsConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime import kv_cache_manager_v2 as kv_cache_manager_v2_runtime
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheEvent

# Subscribers decode block hashes as 64-bit ints, so a bytes value would fail the
# decode for the entire batch.
ExternalBlockHash = int
EventTokenId = int | str


class EventBatch(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    """KV cache event wire batch envelope."""

    ts: float
    events: list[Any]
    data_parallel_rank: int | None = None


class KVCacheWireEvent(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag=True,
):
    """Base class for KV cache event wire messages."""


class MultimodalKey(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag="mm_key",
):
    """One continuous multimodal segment within a stored block."""

    hash: str
    start_offset: int
    uuid: str | None = None


class ImageRoutingMetadata(msgspec.Struct, frozen=True, gc=False):
    """Versioned digest-first image normalization metadata for KV routers."""

    version: int
    token_id_offset: int


class BlockStored(KVCacheWireEvent):
    """A sequence of full KV cache blocks was stored."""

    block_hashes: list[ExternalBlockHash]
    parent_block_hash: ExternalBlockHash | None
    token_ids: list[EventTokenId]
    block_size: int
    lora_id: int | None
    medium: str | None
    lora_name: str | None
    extra_keys: list[tuple[Any, ...] | None] | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None
    locality: str | None = None
    # Aligned one-for-one with block_hashes when multimodal decoding is enabled.
    mm_keys: list[list[MultimodalKey]] | None = None
    trtllm_image_routing: ImageRoutingMetadata | None = None


class BlockRemoved(KVCacheWireEvent):
    """A sequence of KV cache blocks was removed."""

    block_hashes: list[ExternalBlockHash]
    medium: str | None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    locality: str | None = None


class AllBlocksCleared(KVCacheWireEvent):
    """All KV cache blocks were cleared."""


class KVEventBatch(EventBatch):
    """A batch containing only KV cache lifecycle events."""

    events: list[BlockStored | BlockRemoved | AllBlocksCleared]


class EventPublisher(ABC):
    """Publishes KV cache event wire batches for one cache rank."""

    def __init__(self, data_parallel_rank: int = 0) -> None:
        self._data_parallel_rank = data_parallel_rank

    def start(self) -> None:
        """Acquire external resources.

        Split from ``__init__`` so constructing a publisher has no side effects: the
        owner can build it early, finish its own validation, and only then commit to
        binding sockets and running threads.
        """

    @abstractmethod
    def publish(self, events: EventBatch) -> bool:
        """Enqueue an event batch without blocking the scheduler."""

    @abstractmethod
    def shutdown(self) -> None:
        """Flush pending batches and stop the publisher."""


class NullEventPublisher(EventPublisher):
    """Drains event batches locally without external I/O."""

    def publish(self, events: EventBatch) -> bool:
        return True

    def shutdown(self) -> None:
        return


class ZmqEventPublisher(EventPublisher):
    """Publishes event batches over the three-frame ZeroMQ wire protocol.

    Delivery is best effort, but loss is observable: :meth:`publish` reserves a sequence
    number per accepted batch, so a dropped batch leaves a gap. Subscribers must treat a
    gap -- including a replay that starts above the requested ``start_seq`` because
    ``buffer_steps`` evicted older batches -- as lost KV-cache state and resynchronize.
    """

    SHUTDOWN_TIMEOUT = 1.0
    REPLAY_BATCHES_PER_TICK = 64
    END_SEQ = (-1).to_bytes(8, "big", signed=True)

    def __init__(
        self,
        data_parallel_rank: int,
        endpoint: str = "tcp://*:5557",
        replay_endpoint: str | None = None,
        buffer_steps: int = 10_000,
        hwm: int = 100_000,
        max_queue_size: int = 100_000,
        topic: str = "",
    ) -> None:
        super().__init__(data_parallel_rank)
        self._event_queue = Queue[Optional[tuple[int, EventBatch]]](maxsize=max_queue_size)
        self._buffer = deque[tuple[int, bytes]](maxlen=buffer_steps)
        self._ctx = zmq.Context.instance()
        self._pub: Optional[zmq.Socket] = None
        self._replay: Optional[zmq.Socket] = None
        self._replay_client_id: bytes | None = None
        self._replay_entries: Iterator[tuple[int, bytes]] | None = None
        self._rank = data_parallel_rank
        self._endpoint = self.offset_endpoint_port(endpoint, self._rank)
        self._replay_endpoint = self.offset_endpoint_port(replay_endpoint, self._rank)
        self._hwm = hwm
        self._seq_gen = count()
        self._topic_bytes = topic.encode("utf-8")
        self._running = True
        self._shutdown_lock = threading.Lock()
        self.enqueued_batches = 0
        self.published_batches = 0
        self._queue_full_drops = 0
        self._send_error_drops = 0
        self._topic = topic
        # Nothing is bound and no thread runs until start(); see EventPublisher.start().
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        try:
            self._socket_setup()
        except Exception:
            # start() never returns on failure, so close whatever was opened rather
            # than leaking it on the shared context.
            if self._pub is not None:
                self._pub.close(linger=0)
                self._pub = None
            if self._replay is not None:
                self._replay.close(linger=0)
                self._replay = None
            raise
        self._thread = threading.Thread(
            target=self._publisher_thread,
            daemon=True,
            name=f"trtllm-kv-events-rank-{self._rank}",
        )
        self._thread.start()
        logger.info(
            f"Started streaming KV event publisher rank={self._rank} "
            f"endpoint={self._endpoint} topic={self._topic!r}"
        )

    @property
    def dropped_batches(self) -> int:
        # Two independent writers: the scheduler thread bumps _queue_full_drops
        # (queue full) and the publisher thread bumps _send_error_drops (send
        # failure). Each counter has a single writer, so the sum needs no lock.
        return self._queue_full_drops + self._send_error_drops

    def publish(self, events: EventBatch) -> bool:
        if not self._running:
            return False
        if events.data_parallel_rank is None:
            events.data_parallel_rank = self._data_parallel_rank
        # Reserve the sequence number here rather than in the publisher thread, so a
        # batch lost to a full queue or a failed send leaves a detectable gap instead of
        # a contiguous stream that hides the loss. publish() is the only allocator.
        seq = next(self._seq_gen)
        try:
            self._event_queue.put_nowait((seq, events))
            self.enqueued_batches += 1
            return True
        except queue.Full:
            self._queue_full_drops += 1
            drops = self._queue_full_drops
            if drops == 1 or (drops & (drops - 1) == 0):
                logger.warning(
                    f"Dropping streaming KV event batch on rank={self._rank} because "
                    f"the publisher queue is full; seq={seq} will be missing from the "
                    f"stream; dropped_batches={self.dropped_batches}"
                )
            return False

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if not self._running:
                return
            self._running = False
            try:
                self._event_queue.put_nowait(None)
            except queue.Full:
                # The thread exits after draining the full queue.
                pass
        if self._thread is not None:
            self._thread.join(timeout=self.SHUTDOWN_TIMEOUT)
            if self._thread.is_alive():
                logger.warning(
                    f"Streaming KV event publisher rank={self._rank} did not stop "
                    f"within {self.SHUTDOWN_TIMEOUT:.1f}s"
                )
        logger.info(
            f"Stopped streaming KV event publisher rank={self._rank} "
            f"enqueued_batches={self.enqueued_batches} "
            f"published_batches={self.published_batches} "
            f"dropped_batches={self.dropped_batches}"
        )

    def _socket_setup(self) -> None:
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.set_hwm(self._hwm)
        if not self._endpoint:
            raise ValueError("KV event publisher endpoint must not be empty")
        if not self._endpoint.startswith(("tcp://", "ipc://", "inproc://")):
            raise ValueError(f"Unsupported KV event endpoint scheme: {self._endpoint!r}")
        # The publisher owns its endpoint and subscribers connect to it, so the
        # PUB socket always binds -- including explicit-host TCP binds like
        # tcp://0.0.0.0:5557 that the previous '*'-only heuristic wrongly
        # treated as connect targets (silently dropping every event).
        self._pub.bind(self._endpoint)

        if self._replay_endpoint is not None:
            self._replay = self._ctx.socket(zmq.ROUTER)
            self._replay.setsockopt(zmq.SNDHWM, self._hwm)
            self._replay.setsockopt(zmq.SNDTIMEO, 0)
            self._replay.bind(self._replay_endpoint)

    def _publisher_thread(self) -> None:
        encoder = msgspec.msgpack.Encoder()
        assert self._pub is not None
        try:
            while self._running or not self._event_queue.empty():
                if self._replay is not None:
                    try:
                        if self._replay_entries is None and self._replay.poll(0):
                            self._start_replay()
                        if self._replay_entries is not None:
                            self._service_replay_chunk()
                    except Exception:
                        self._replay_entries = None
                        self._replay_client_id = None
                        logger.error(
                            "Failed to service streaming KV event replay request\n"
                            f"{traceback.format_exc()}"
                        )
                try:
                    item = self._event_queue.get(
                        timeout=0 if self._replay_entries is not None else 0.1
                    )
                except queue.Empty:
                    continue
                if item is None:
                    self._event_queue.task_done()
                    break
                seq, event = item
                try:
                    payload = encoder.encode(event)
                    self._pub.send_multipart(
                        (
                            self._topic_bytes,
                            seq.to_bytes(8, "big"),
                            payload,
                        )
                    )
                    self._buffer.append((seq, payload))
                    self.published_batches += 1
                except Exception:
                    self._send_error_drops += 1
                    logger.error(
                        f"Failed to publish streaming KV event batch rank={self._rank}; "
                        f"seq={seq} will be missing from the stream\n"
                        f"{traceback.format_exc()}"
                    )
                    time.sleep(0.1)
                finally:
                    self._event_queue.task_done()
        finally:
            self._pub.close(linger=0)
            if self._replay is not None:
                self._replay.close(linger=0)

    def _start_replay(self) -> None:
        assert self._replay is not None
        frame = self._replay.recv_multipart()
        if len(frame) != 3:
            logger.warning(f"Invalid streaming KV event replay request: {frame}")
            return
        client_id, _, start_seq_bytes = frame
        start_seq = int.from_bytes(start_seq_bytes, "big")
        self._replay_client_id = client_id
        self._replay_entries = iter(
            tuple((seq, payload) for seq, payload in self._buffer if seq >= start_seq)
        )

    def _service_replay_chunk(self) -> None:
        assert self._replay is not None
        assert self._replay_client_id is not None
        assert self._replay_entries is not None
        for _ in range(self.REPLAY_BATCHES_PER_TICK):
            try:
                seq, payload = next(self._replay_entries)
            except StopIteration:
                try:
                    self._replay.send_multipart(
                        (self._replay_client_id, b"", b"", self.END_SEQ, b""),
                        flags=zmq.DONTWAIT,
                    )
                except zmq.Again:
                    logger.warning("Dropping KV event replay end marker: replay client is slow")
                self._replay_entries = None
                self._replay_client_id = None
                return
            try:
                self._replay.send_multipart(
                    (
                        self._replay_client_id,
                        b"",
                        self._topic_bytes,
                        seq.to_bytes(8, "big"),
                        payload,
                    ),
                    flags=zmq.DONTWAIT,
                )
            except zmq.Again:
                logger.warning("Dropping KV event replay: replay client is slow")
                self._replay_entries = None
                self._replay_client_id = None
                return

    @staticmethod
    def offset_endpoint_port(endpoint: str | None, data_parallel_rank: int) -> str | None:
        """Apply the base-port-plus-rank endpoint convention (each rank binds base_port + rank)."""
        if not endpoint:
            return endpoint
        # Match the scheme with startswith so detection agrees with
        # _socket_setup (substring tests misclassify hosts like "ipc-host").
        # ipc/inproc have no port; give each rank a distinct suffix instead.
        if endpoint.startswith(("inproc://", "ipc://")):
            return endpoint if data_parallel_rank == 0 else f"{endpoint}_dp{data_parallel_rank}"
        if endpoint.startswith("tcp://"):
            host_port = endpoint[len("tcp://") :]
            if ":" not in host_port:
                raise ValueError(f"TCP KV event endpoint must include a port: {endpoint!r}")
            last_colon_idx = endpoint.rfind(":")
            base_addr = endpoint[:last_colon_idx]
            port_text = endpoint[last_colon_idx + 1 :]
            # Validate the port value up front so a bad port names the endpoint
            # instead of surfacing as an opaque int()/ZeroMQ bind error on ranks > 0.
            if not (port_text.isdigit() and 1 <= int(port_text) <= 65_535):
                raise ValueError(
                    f"TCP KV event endpoint must have a port in [1, 65535]: {endpoint!r}"
                )
            if data_parallel_rank == 0:
                return endpoint
            base_port = int(port_text)
            new_port = base_port + data_parallel_rank
            if new_port > 65_535:
                raise ValueError(
                    f"KV event endpoint port exceeds 65535 for rank {data_parallel_rank}"
                )
            return f"{base_addr}:{new_port}"
        raise ValueError("Invalid endpoint: must start with 'inproc://', 'ipc://', or 'tcp://'")


def _tcp_base_port(endpoint: str | None) -> int | None:
    """Return the base port of a TCP endpoint, or None if it is not TCP."""
    if not endpoint or not endpoint.startswith("tcp://"):
        return None
    last_colon_idx = endpoint.rfind(":")
    port_text = endpoint[last_colon_idx + 1 :]
    if not port_text.isdigit():
        return None
    return int(port_text)


def validate_streaming_support(
    config: KVEventsConfig,
    *,
    pp_size: int,
    cp_size: int,
    ranks_per_host: int,
    data_parallel_size: int,
    has_cp_ulysses: bool = False,
    enable_attention_dp: bool = False,
) -> None:
    """Reject streaming-KV-event configurations the engine cannot honour.

    Split out of ``KVCacheManagerV2.__init__`` so the preconditions are testable
    without building a manager, which needs a GPU.

    Ulysses CP without attention DP (e.g. CEP8/CEP16) replicates the full logical
    token sequence on every rank, so rank 0 publishes exact full-sequence radix
    blocks at ``_ledger_tokens_per_block`` granularity. Helix CP and CP+ADP remain
    unsupported.
    """
    if pp_size > 1:
        raise ValueError("Streaming KV events do not support pipeline parallelism")
    if cp_size > 1 and not (has_cp_ulysses and not enable_attention_dp and data_parallel_size == 1):
        raise ValueError(
            "Streaming KV events only support context parallelism with Ulysses CP and "
            "enable_attention_dp=False"
        )
    validate_endpoint_ranges(config, ranks_per_host, data_parallel_size)


def validate_endpoint_ranges(
    config: KVEventsConfig, ranks_per_host: int, data_parallel_size: int
) -> None:
    """Reject endpoint configurations the per-rank binding cannot honour.

    Ranks bind ``base_port + rank`` using their **global** rank, so each rank's port is
    distinct cluster-wide and the sockets span ``[base, base + world - 1]``. Two things
    can go wrong, and both are checked on every rank -- before any socket is created and
    before the initialization collectives -- so all ranks fail identically rather than
    one aborting while its peers wait in an all-reduce:

    * The span can run past port 65535. ``ZmqEventPublisher.__init__`` resolves
      ``base_port + rank`` itself, but only raises on the ranks that actually overflow.
    * The publish and replay spans can intersect. Only ranks co-located on one host
      contend for a port, and a host holds a contiguous run of ranks, so the required
      spacing between the two base ports is the per-host rank count, not the total.
    """
    world = max(1, data_parallel_size)
    pub_base = _tcp_base_port(config.endpoint)
    replay_base = _tcp_base_port(config.replay_endpoint)

    for name, endpoint, base_port in (
        ("endpoint", config.endpoint, pub_base),
        ("replay_endpoint", config.replay_endpoint, replay_base),
    ):
        if base_port is None:
            continue
        highest = base_port + world - 1
        if highest > 65_535:
            raise ValueError(
                f"KV event {name} {endpoint!r} does not fit {world} rank(s): ranks bind "
                f"base_port+rank, so the highest would be {highest}, above the maximum "
                f"port 65535. Use a base port at or below {65_535 - world + 1}."
            )

    if pub_base is None or replay_base is None:
        return
    span = max(1, ranks_per_host)
    distance = abs(pub_base - replay_base)
    if distance < span:
        raise ValueError(
            f"KV event endpoint {config.endpoint!r} and replay_endpoint "
            f"{config.replay_endpoint!r} overlap: ranks bind base_port+rank by global "
            f"rank, so with {world} rank(s) the publish sockets span "
            f"[{pub_base}, {pub_base + world - 1}] and the replay sockets span "
            f"[{replay_base}, {replay_base + world - 1}]. Ranks co-located on a host "
            f"contend for ports, so the base ports must be at least {span} apart (the "
            f"per-host rank count) but are {distance} apart."
        )


def create_event_publisher(config: KVEventsConfig, data_parallel_rank: int) -> EventPublisher:
    """Create the configured publisher for one cache rank."""
    if config.publisher == "null":
        return NullEventPublisher(data_parallel_rank)
    if config.publisher == "zmq":
        return ZmqEventPublisher(
            data_parallel_rank=data_parallel_rank,
            endpoint=config.endpoint,
            replay_endpoint=config.replay_endpoint,
            buffer_steps=config.buffer_steps,
            hwm=config.hwm,
            max_queue_size=config.max_queue_size,
            topic=config.topic,
        )
    raise ValueError(f"Unsupported KV event publisher: {config.publisher!r}")


class _StreamingEventSource:
    """Own the native sink and translate its semantic DTOs to wire structs."""

    def __init__(
        self,
        *,
        block_size: int,
        max_entries: int,
        mm_token_id_offset: int | None,
    ) -> None:
        if mm_token_id_offset is not None and mm_token_id_offset < 0:
            raise ValueError("mm_token_id_offset must be non-negative")
        self._block_size = block_size
        self._include_mm_keys = mm_token_id_offset is not None
        self._mm_token_id_offset = mm_token_id_offset
        self._event_sink = kv_cache_manager_v2_runtime.StreamingEventSink(
            max_entries=max_entries,
            mm_token_id_offset=mm_token_id_offset,
        )

    @property
    def event_sink(self) -> kv_cache_manager_v2_runtime.StreamingEventSink:
        return self._event_sink

    def set_target_life_cycle(self, life_cycle_id: int) -> None:
        self._event_sink.set_target_life_cycle(life_cycle_id)

    def set_publish_recurrent_checkpoints(self, enabled: bool) -> None:
        self._event_sink.set_publish_recurrent_checkpoints(enabled)

    def set_recurrent_life_cycles(self, life_cycle_ids: list[int]) -> None:
        self._event_sink.set_recurrent_life_cycles(list(life_cycle_ids))

    def drain_events(self) -> list[BlockStored | BlockRemoved | AllBlocksCleared]:
        result: list[BlockStored | BlockRemoved | AllBlocksCleared] = []
        for event in self._event_sink.drain_iteration_events():
            if isinstance(event, kv_cache_manager_v2_runtime.StreamingBlockStoredData):
                # Recurrent-state checkpoints carry the recurrent layer group's id and the kind
                # "mamba"; attention events leave both None (and the keys off the wire).
                mm_keys = (
                    [
                        [
                            MultimodalKey(
                                hash=bytes(key[0]).hex(),
                                start_offset=key[1],
                                uuid=key[2] if len(key) >= 3 else None,
                            )
                            for key in block_keys
                        ]
                        for block_keys in event.mm_keys
                    ]
                    if self._include_mm_keys
                    else None
                )
                result.append(
                    BlockStored(
                        block_hashes=list(event.block_hashes),
                        parent_block_hash=event.parent_block_hash,
                        token_ids=list(event.token_ids),
                        block_size=self._block_size,
                        lora_id=event.lora_id,
                        medium="GPU",
                        lora_name=None,
                        group_idx=event.group_idx,
                        kv_cache_spec_kind=event.kv_cache_spec_kind,
                        mm_keys=mm_keys,
                        trtllm_image_routing=(
                            ImageRoutingMetadata(
                                version=1, token_id_offset=self._mm_token_id_offset
                            )
                            if mm_keys is not None
                            and self._mm_token_id_offset is not None
                            and any(mm_keys)
                            else None
                        ),
                    )
                )
            elif isinstance(event, kv_cache_manager_v2_runtime.StreamingBlockRemovedData):
                result.append(
                    BlockRemoved(
                        block_hashes=list(event.block_hashes),
                        medium="GPU",
                        group_idx=event.group_idx,
                        kv_cache_spec_kind=event.kv_cache_spec_kind,
                    )
                )
            elif isinstance(event, kv_cache_manager_v2_runtime.StreamingAllBlocksClearedData):
                result.append(AllBlocksCleared())
            else:
                raise TypeError(f"Unsupported native streaming KV event: {type(event)!r}")
        return result


class StreamingKVCacheEventManager:
    """Publish iteration batches captured by the native streaming event sink."""

    def __init__(
        self,
        config: KVEventsConfig,
        *,
        data_parallel_rank: int,
        block_size: int,
        max_window_size: int,
        max_entries: int = 50_000,
        mm_token_id_offset: int | None = None,
    ) -> None:
        self._rank = data_parallel_rank
        self._publisher = create_event_publisher(config, data_parallel_rank)
        self._max_window_size = max_window_size
        self.publish_recurrent_checkpoints = config.publish_recurrent_checkpoints
        self._event_source = _StreamingEventSource(
            block_size=block_size,
            max_entries=max_entries,
            mm_token_id_offset=mm_token_id_offset,
        )
        if self.publish_recurrent_checkpoints:
            # The sink derives the recurrent life cycles from the manager's registry when it
            # is installed; this only opens the gate.
            self._event_source.set_publish_recurrent_checkpoints(True)
        self._closed = False
        self.enqueued_batches = 0
        self.enqueued_events = 0
        self.dropped_batches = 0

    @property
    def stored_blocks(self) -> int:
        return self.event_sink.stats.stored_blocks

    @property
    def removed_blocks(self) -> int:
        return self.event_sink.stats.removed_blocks

    @property
    def partial_blocks_suppressed(self) -> int:
        return self.event_sink.stats.partial_blocks_suppressed

    @property
    def non_target_life_cycles_ignored(self) -> int:
        return self.event_sink.stats.non_target_life_cycles_ignored

    @property
    def dropped_events(self) -> int:
        return self.event_sink.stats.dropped_events

    @property
    def recurrent_checkpoints_stored(self) -> int:
        return self.event_sink.stats.recurrent_checkpoints_stored

    @property
    def recurrent_checkpoints_removed(self) -> int:
        return self.event_sink.stats.recurrent_checkpoints_removed

    @property
    def recurrent_checkpoints_suppressed(self) -> int:
        return self.event_sink.stats.recurrent_checkpoints_suppressed

    def start(self) -> None:
        """Bind the publisher's sockets and start its background thread."""
        self._publisher.start()

    def get_source_descriptor(self) -> dict[str, str | int] | None:
        """Describe a live ZMQ publisher for OpenEngine node discovery."""
        publisher = self._publisher
        if not isinstance(publisher, ZmqEventPublisher):
            return None
        thread = publisher._thread
        if not publisher._running or thread is None or not thread.is_alive():
            return None
        return {
            "rank": self._rank,
            "endpoint": publisher._endpoint,
            "replay_endpoint": publisher._replay_endpoint or "",
        }

    def set_layer_group_window_sizes(self, window_sizes: dict[int, int]) -> None:
        target_ids = [
            int(life_cycle_id)
            for life_cycle_id, window_size in window_sizes.items()
            if int(window_size) == self._max_window_size
        ]
        if not target_ids and window_sizes:
            largest_window = max(window_sizes.values())
            target_ids = [
                int(life_cycle_id)
                for life_cycle_id, window_size in window_sizes.items()
                if window_size == largest_window
            ]
        if not target_ids:
            raise ValueError("Streaming KV events require an attention KV cache life cycle")
        target_life_cycle_id = min(target_ids)
        self._event_source.set_target_life_cycle(target_life_cycle_id)
        logger.info(
            "Streaming KV event fast path selected "
            f"lifecycle_id={target_life_cycle_id} "
            f"window_size={self._max_window_size}"
        )

    def set_publish_recurrent_checkpoints(self, enabled: bool) -> None:
        """Open or close the gate for tagged recurrent-state checkpoint events.

        The sink itself knows the recurrent life cycles (every non-PRIVATE SSM life cycle of the
        manager it is installed in). Checkpoint events use the attention block's hash with
        ``group_idx`` = that life cycle's id and ``kv_cache_spec_kind="mamba"``; attention
        events stay untagged.

        The gate covers new publications only. Closing it withdraws nothing by itself: an
        already published checkpoint stays advertised while its snapshot is cached and its
        tagged ``BlockRemoved`` is still published with the gate closed. Reopening it does not
        publish a still-advertised checkpoint twice.
        """
        self.publish_recurrent_checkpoints = enabled
        self._event_source.set_publish_recurrent_checkpoints(enabled)

    def set_recurrent_life_cycles(self, life_cycle_ids: list[int]) -> None:
        """Override the sink's recurrent life cycles (tests); a no-op while the gate is closed."""
        if not self.publish_recurrent_checkpoints or not life_cycle_ids:
            return
        self._event_source.set_recurrent_life_cycles(list(life_cycle_ids))

    def add_created_event(
        self,
        num_blocks_per_cache_level: Any,
        layer_group_ids: Any = None,
    ) -> None:
        """Accept the common manager notification; streaming publishes no creation event."""
        return

    def flush_iteration_events(self) -> None:
        if self._closed:
            return
        events = self._event_source.drain_events()
        if not events:
            return
        batch = KVEventBatch(
            ts=time.time(),
            events=events,
            data_parallel_rank=self._rank,
        )
        try:
            if self._publisher.publish(batch):
                self.enqueued_batches += 1
                self.enqueued_events += len(events)
            else:
                self.dropped_batches += 1
        except Exception:
            self.dropped_batches += 1
            logger.error(
                f"Dropping streaming KV event iteration batch on rank={self._rank}\n"
                f"{traceback.format_exc()}"
            )

    @property
    def event_sink(self) -> kv_cache_manager_v2_runtime.StreamingEventSink:
        """Return the native sink installed in KVCacheManager."""
        return self._event_source.event_sink

    def get_latest_events(self, timeout_ms: float | None = None) -> list[KVCacheEvent]:
        # Streaming publishing pushes events out-of-band, so the pull API has
        # nothing to return. Return empty instead of raising so callers of the
        # buffered polling path degrade cleanly rather than erroring.
        return []

    def shutdown(self) -> None:
        if self._closed:
            return
        self.flush_iteration_events()
        self._closed = True
        self._publisher.shutdown()
        stats = self.event_sink.stats
        logger.info(
            "Streaming KV event fast path "
            f"rank={self._rank} "
            f"stored_blocks={stats.stored_blocks} "
            f"removed_blocks={stats.removed_blocks} "
            f"partial_blocks_suppressed={stats.partial_blocks_suppressed} "
            f"non_target_life_cycles_ignored={stats.non_target_life_cycles_ignored} "
            f"dropped_events={stats.dropped_events} "
            f"recurrent_checkpoints_stored={self.recurrent_checkpoints_stored} "
            f"recurrent_checkpoints_removed={self.recurrent_checkpoints_removed} "
            f"recurrent_checkpoints_suppressed={self.recurrent_checkpoints_suppressed} "
            f"enqueued_batches={self.enqueued_batches} "
            f"dropped_batches={self.dropped_batches}"
        )
