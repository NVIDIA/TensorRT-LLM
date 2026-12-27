# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ZeroMQ-free helpers for reading worker KV capacity and load metrics into engine.v1 protos."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence, Sized

from ..contracts.engine.v1.bindings import control_pb2

__all__ = [
    "read_kv_capacity_proto",
    "read_load_info_proto",
]


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        return int(value)
    return 0


def _number(row: Mapping[str, object], *names: str) -> int:
    for name in names:
        val = row.get(name)
        if val is not None:
            return _as_int(val)
    return 0


def read_kv_capacity_proto(worker: object) -> control_pb2.KvCapacityResponse:
    """Read runtime KV cache capacity from ``worker`` into a ``KvCapacityResponse``.

    Args:
        worker: Rank-0 worker instance exposing ``get_kv_cache_capacity()``.

    Returns:
        Populated ``control_pb2.KvCapacityResponse`` (all zeros if unavailable).
    """
    getter = getattr(worker, "get_kv_cache_capacity", None)
    raw = getter() if callable(getter) else None
    row: Mapping[str, object] = raw if isinstance(raw, Mapping) else {}
    blocks = _number(row, "maxNumBlocks", "max_num_blocks", "max_blocks")
    tokens_per_block = _number(row, "tokensPerBlock", "tokens_per_block")
    return control_pb2.KvCapacityResponse(
        max_blocks=blocks,
        tokens_per_block=tokens_per_block,
        max_tokens=_number(row, "maxNumTokens", "max_num_tokens", "max_tokens")
        or blocks * tokens_per_block,
        host_blocks=_number(row, "hostBlocks", "host_blocks", "hostNumBlocks"),
        kv_events_enabled=bool(row.get("kvEventsEnabled", row.get("kv_events_enabled", False))),
    )


def read_load_info_proto(
    worker: object,
    *,
    fallback_to_engine_counts: bool = True,
) -> control_pb2.LoadInfo:
    """Read engine load and KV block counters from ``worker`` into a ``LoadInfo`` proto.

    Uses per-rank rows from ``worker.get_kv_cache_load()`` when the KV load
    tracker is active. When ``fallback_to_engine_counts`` is true and no KV
    load row is available, falls back to ``engine.active_requests`` /
    ``waiting_queue`` / ``executor_request_queue``. Returns an empty
    ``LoadInfo`` (leaving ``sampled_at_unix_nanos`` unset) if no source
    provides a sample.

    Args:
        worker: Rank-0 worker instance.
        fallback_to_engine_counts: Whether to synthesize a load sample from
            engine request queues when ``get_kv_cache_load()`` is empty.

    Returns:
        Populated ``control_pb2.LoadInfo``, or an empty message if unreadable.
    """
    getter = getattr(worker, "get_kv_cache_load", None)
    raw: object = None
    if callable(getter):
        if fallback_to_engine_counts:
            try:
                raw = getter()
            except (ImportError, AttributeError, RuntimeError):
                raw = None
        else:
            raw = getter()
    row: Mapping[str, object] = raw if isinstance(raw, Mapping) else {}
    engine = getattr(worker, "engine", None)
    active = getattr(engine, "active_requests", None)
    waiting = getattr(engine, "waiting_queue", None)
    intake = getattr(engine, "executor_request_queue", None)
    has_engine_counts = active is not None or waiting is not None or intake is not None
    if not row and not (fallback_to_engine_counts and has_engine_counts):
        return control_pb2.LoadInfo()

    raw_ranks = row.get("ranks", row.get("per_dp_rank", ()))
    ranks: list[Mapping[str, object]] = (
        [r for r in raw_ranks if isinstance(r, Mapping)]
        if isinstance(raw_ranks, Sequence) and not isinstance(raw_ranks, (str, bytes))
        else []
    )

    waiting_count = len(waiting) if isinstance(waiting, Sized) else 0
    get_qsize = getattr(intake, "get_request_queue_size", None)
    intake_count = _as_int(get_qsize()) if callable(get_qsize) else 0
    pending = waiting_count + intake_count

    running = sum(_number(rank, "runningRequests", "running_requests") for rank in ranks)
    if (
        running == 0
        and "running_requests" not in row
        and (not ranks or not getattr(engine, "enable_attention_dp", False))
    ):
        if isinstance(active, Sized):
            running = len(active)

    client_map = getattr(worker, "_client_id_to_request_id", None)
    default_inflight = len(client_map) if isinstance(client_map, Sized) else 0

    raw_inflight = row.get("inflight_handles")
    inflight = _as_int(raw_inflight) if raw_inflight is not None else default_inflight

    raw_running = row.get("running_requests")
    running_requests = _as_int(raw_running) if raw_running is not None else running

    raw_queued = row.get("queued_requests")
    if raw_queued is not None:
        queued_requests = _as_int(raw_queued)
    elif row.get("waiting_requests") is not None:
        queued_requests = _as_int(row["waiting_requests"])
    else:
        queued_requests = pending

    used = _number(row, "usedKvBlocks", "kv_blocks_used")
    total = _number(row, "totalKvBlocks", "kv_blocks_total")
    response = control_pb2.LoadInfo(
        kv_blocks_used=used,
        kv_blocks_total=total,
        inflight_handles=inflight,
        running_requests=running_requests,
        queued_requests=queued_requests,
        running_tokens=_number(row, "runningTokens", "running_tokens"),
        waiting_tokens=_number(row, "waitingTokens", "waiting_tokens"),
    )
    if row:
        response.kv_blocks_free = max(0, total - used)

    sampled = _number(row, "timestampUnixNanos", "sampled_at_unix_nanos")
    if sampled:
        response.sampled_at_unix_nanos = sampled
    elif not row:
        response.sampled_at_unix_nanos = time.time_ns()

    for rank in ranks:
        dp = response.per_dp_rank.add(
            dp_rank=_number(rank, "rank", "dp_rank"),
            running_requests=_number(rank, "runningRequests", "running_requests"),
            queued_requests=_number(rank, "queuedRequests", "queued_requests"),
            kv_blocks_used=_number(rank, "usedKvBlocks", "kv_blocks_used"),
            kv_blocks_total=_number(rank, "totalKvBlocks", "kv_blocks_total"),
            running_tokens=_number(rank, "runningTokens", "running_tokens"),
            waiting_tokens=_number(rank, "waitingTokens", "waiting_tokens"),
        )
        rank_sampled = _number(rank, "timestampUnixNanos", "sampled_at_unix_nanos")
        if rank_sampled:
            dp.sampled_at_unix_nanos = rank_sampled
    return response
