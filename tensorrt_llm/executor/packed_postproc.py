# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Peer response batches for the trusted, internal postprocessing queues."""

from __future__ import annotations

import pickle  # nosec B403 - only trusted MPI peers and their postprocessing workers
import struct
from typing import NamedTuple, Protocol, cast

from .._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from ..logger import logger

_ID = struct.Struct("<Q")


class StreamingClients(Protocol):
    """Streams with parameters on their postprocessing lane and no rank-zero transforms."""

    def add(self, client: int) -> None:
        """Register ``client`` when its lane receives the initial parameters."""
        ...

    def discard(self, client: int) -> None:
        """Remove ``client`` when the stream ends."""
        ...

    def accepts(self, metadata: bytes, lane: int, lanes: int) -> bool:
        """Check that every ID in ``metadata`` is registered and maps to ``lane`` of ``lanes``."""
        ...


def is_wire_id(value: int | None) -> bool:
    """Return whether ``value`` fits the unsigned 64-bit wire format."""
    return value is not None and 0 <= value < 1 << 64


def postproc_lane(client: int, lanes: int) -> int:
    """Route ``client`` to one of ``lanes`` workers."""
    return client % lanes


def _pack_ids(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}Q", *values)


class PythonStreamingClients:
    """Match the native metadata scan when the host extension is unavailable."""

    def __init__(self) -> None:
        self._clients: set[int] = set()

    def add(self, client: int) -> None:
        self._clients.add(client)

    def discard(self, client: int) -> None:
        self._clients.discard(client)

    def accepts(self, metadata: bytes, lane: int, lanes: int) -> bool:
        if not metadata or len(metadata) % _ID.size or not 0 <= lane < lanes:
            return False
        return all(
            postproc_lane(client, lanes) == lane and client in self._clients
            for (client,) in _ID.iter_unpack(metadata)
        )


def streaming_clients() -> StreamingClients:
    """Load the CPU extension only for a worker that uses packed responses."""
    try:
        from .. import _postproc
    except ImportError as exc:
        logger.warning_once(
            f"Cannot load _postproc. Using the Python streaming scan: {exc}", key="postproc_import"
        )
        return PythonStreamingClients()
    return _postproc.StreamingClients()


class PackedPostprocDelivery(NamedTuple):
    """A peer's unchanged pickle of streaming updates for a single lane."""

    payload: bytes

    def responses(self) -> list[LlmResponse]:
        """Decode the same peer payload on fallback or at its destination."""
        return pickle.loads(self.payload)  # nosec B301


class PackedPostprocBucket(NamedTuple):
    """Each little-endian uint64 in metadata identifies one response in delivery order."""

    lane: int
    metadata: bytes
    delivery: PackedPostprocDelivery
    request_ids: bytes

    def touches_ended_group(self, ended: dict[int, int | None]) -> bool:
        """The parent request ID identifies a closed sequence group, even on a peer."""
        return any(key in ended for (key,) in _ID.iter_unpack(self.request_ids))


def _can_pack(response: LlmResponse) -> bool:
    if (
        response.has_error()
        or response.ends_sequence_group
        or not is_wire_id(response.request_id)
        or not is_wire_id(response.client_id)
    ):
        return False
    result = response.result
    if (
        type(result) is not LlmResult
        or result.is_final
        or result.return_perf_metrics
        or result.time_breakdown_metrics is not None
        or type(result._result) is not bytes
    ):
        return False
    return (
        type(result._py_result) is PyResult
        and result._py_result.can_pack_stream_update()
        and "generation_logits" not in vars(result)
    )


def pack_postproc_responses(
    responses: list[tuple[int, LlmResponse]], *, lanes: int
) -> list[tuple[int, LlmResponse | PackedPostprocBucket]]:
    """Group updates by lane without reordering a client's responses.

    Args:
        responses: Request keys and responses in peer delivery order.
        lanes: Number of IPC postprocessing workers.
    """
    output: list[tuple[int, LlmResponse | PackedPostprocBucket]] = []
    buckets: dict[int, list[LlmResponse]] = {}
    pending: set[int] = set()

    def flush(lane: int) -> None:
        batch = buckets.pop(lane)
        clients = [cast(int, r.client_id) for r in batch]
        pending.difference_update(clients)
        metadata = _pack_ids(clients)
        request_ids = _pack_ids([r.request_id for r in batch])
        delivery = PackedPostprocDelivery(pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL))
        output.append((-1, PackedPostprocBucket(lane, metadata, delivery, request_ids)))

    for key, response in responses:
        client = response.client_id if type(response) is LlmResponse else None
        if client is not None and _can_pack(response):
            buckets.setdefault(postproc_lane(client, lanes), []).append(response)
            pending.add(client)
            continue
        if client is None or response.ends_sequence_group:
            # A group error can close a parent key shared by multiple responses.
            for lane in list(buckets):
                flush(lane)
        elif client in pending:
            flush(postproc_lane(client, lanes))
        output.append((key, response))
    for lane in list(buckets):
        flush(lane)
    return output
