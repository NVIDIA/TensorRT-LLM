# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Peer response batches for the trusted, internal postprocessing queues."""

from __future__ import annotations

import pickle  # nosec B403 - only trusted MPI peers and their postprocessing workers
import struct
from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from .._torch.pyexecutor.llm_request import LlmResponse

_ID = struct.Struct("<Q")


class StreamingClients(Protocol):
    """Streams with parameters on their postprocessing lane and no rank-zero transforms."""

    def add(self, client: int) -> None: ...
    def discard(self, client: int) -> None: ...
    def accepts(self, metadata: bytes, lane: int, lanes: int) -> bool: ...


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
            client % lanes == lane and client in self._clients
            for (client,) in _ID.iter_unpack(metadata)
        )


def streaming_clients() -> StreamingClients:
    """Load the CPU extension only for a worker that uses packed responses."""
    try:
        from .. import _postproc
    except ImportError:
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
    from .._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult

    if (
        type(response) is not LlmResponse
        or response.has_error()
        or response.ends_sequence_group
        or not 0 <= response.request_id < 1 << 64
        or response.client_id is None
        or not 0 <= response.client_id < 1 << 64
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
    # Keep tensor ownership and exported handles visible to the normal cleanup path.
    snapshot = result._py_result
    return (
        type(snapshot) is PyResult
        and snapshot._streaming
        and snapshot._context_logits is None
        and snapshot._generation_logits is None
        and snapshot._log_probs is None
        and snapshot.context_prompt_logprob_rows is None
        and snapshot.context_prompt_last_logprobs is None
        and snapshot._mm_embeddings is None
        and snapshot._mrope_position_ids is None
        and snapshot._mrope_position_deltas is None
        and snapshot._additional_context_outputs is None
        and snapshot._additional_generation_outputs is None
        and snapshot._encoder_output is None
        and "generation_logits" not in vars(result)
    )


def pack_postproc_responses(
    responses: list[tuple[int, LlmResponse]], *, lanes: int
) -> list[tuple[int, LlmResponse | PackedPostprocBucket]]:
    """Pack runs of stream updates. An ordinary record is an ordering barrier."""
    output: list[tuple[int, LlmResponse | PackedPostprocBucket]] = []
    buckets: dict[int, list[LlmResponse]] = {}

    def flush() -> None:
        for lane, batch in buckets.items():
            metadata = struct.pack(f"<{len(batch)}Q", *(r.client_id for r in batch))
            request_ids = struct.pack(f"<{len(batch)}Q", *(r.request_id for r in batch))
            delivery = PackedPostprocDelivery(pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL))
            output.append((-1, PackedPostprocBucket(lane, metadata, delivery, request_ids)))
        buckets.clear()

    for key, response in responses:
        if _can_pack(response) and response.client_id is not None:
            buckets.setdefault(response.client_id % lanes, []).append(response)
        else:
            if buckets:
                flush()
            output.append((key, response))
    flush()
    return output
