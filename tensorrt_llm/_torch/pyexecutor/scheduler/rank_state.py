# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention-DP rank-state transport types."""

from __future__ import annotations

from dataclasses import MISSING, Field, dataclass, field, fields, replace
from typing import ClassVar, NamedTuple

from ..kv_cache_stats import ConversationActivityStats


class RankTransferOutcomes(NamedTuple):
    success: int
    error: int
    timeout: int

    @classmethod
    def wire_size(cls) -> int:
        return len(cls._fields)

    @classmethod
    def deserialize(cls, values: list[int | float]) -> RankTransferOutcomes:
        if len(values) != cls.wire_size() or any(
            value < 0 or value != int(value) for value in values
        ):
            raise ValueError("Transfer outcome counters must be nonnegative integers")
        return cls(*(int(value) for value in values))


# Attention DP deserializes one RankState per DP rank on every pass, and
# dataclasses.fields() builds a new tuple on each call. A dataclass's fields are
# fixed once it is defined, so they are read once per class.
_FIELDS_CACHE: dict[type, tuple[Field, ...]] = {}


def _dataclass_fields(cls: type) -> tuple[Field, ...]:
    """``dataclasses.fields(cls)``, read once per class."""
    cached = _FIELDS_CACHE.get(cls)
    if cached is None:
        cached = _FIELDS_CACHE[cls] = fields(cls)
    return cached


class RankKvCacheStats(NamedTuple):
    """Immutable rank-local KV snapshot containing only transportable scalars."""

    max_num_blocks: int
    free_num_blocks: int
    used_num_blocks: int
    tokens_per_block: int
    alloc_total_blocks: int
    alloc_new_blocks: int
    reused_blocks: int
    missed_blocks: int
    cache_hit_rate: float
    host_slab_bytes: int = 0
    num_page_table_reuses: int = 0
    num_page_table_row_updates: int = 0
    num_page_table_full_builds: int = 0
    page_table_full_build_ms: float = 0.0

    @classmethod
    def wire_size(cls) -> int:
        """Return the number of scalar fields in a KV snapshot.

        Returns:
            Number of fields in the named tuple's wire schema.
        """
        return len(cls._fields)

    @classmethod
    def deserialize(cls, data: list[int | float]) -> RankKvCacheStats:
        """Restore a KV snapshot from its scalar wire fields.

        Args:
            data: The snapshot's fields in declaration order.

        Returns:
            The immutable KV snapshot.

        Raises:
            ValueError: The snapshot has an unexpected number of fields.
        """
        if len(data) != cls.wire_size():
            raise ValueError(f"KV snapshot requires {cls.wire_size()} fields")
        return cls(*_typed_fields(cls, data, ("cache_hit_rate", "page_table_full_build_ms")))


class RankSchedulingCounters(NamedTuple):
    """A rank's scheduling counters since its previous record, named as InflightBatchingStats fields."""

    num_skipped_forward_ctx_chunks: int = 0
    num_dropped_ctx_chunks: int = 0
    num_reverted_ctx_tokens: int = 0
    num_deferred_gen_receives: int = 0
    gen_receive_ready_wait_ms: float = 0.0
    num_gen_init_cap_holds: int = 0
    num_gen_init_transfer_budget_holds: int = 0
    num_ctx_decoder_hold_passes: int = 0
    num_ctx_decoder_held_requests: int = 0

    @classmethod
    def wire_size(cls) -> int:
        return len(cls._fields)

    @classmethod
    def deserialize(cls, data: list[int | float]) -> RankSchedulingCounters:
        """Restore the counters from their scalar wire fields; raises ValueError on a wrong size."""
        if len(data) != cls.wire_size():
            raise ValueError(f"Scheduling counters require {cls.wire_size()} fields")
        return cls(*_typed_fields(cls, data, ("gen_receive_ready_wait_ms",)))


def _typed_fields(cls, data: list[int | float], float_fields: tuple[str, ...]) -> list[int | float]:
    return [
        float(value) if name in float_fields else int(value)
        for name, value in zip(cls._fields, data)
    ]


class RankSpecDecodingStats(NamedTuple):
    """Immutable rank-local speculative-decoding counters for one iteration."""

    num_draft_tokens: int
    num_accepted_tokens: int
    num_requests_with_draft_tokens: int

    @classmethod
    def wire_size(cls) -> int:
        """Return the number of scalar fields in a speculative-decoding snapshot.

        Returns:
            Number of fields in the named tuple's wire schema.
        """
        return len(cls._fields)

    @classmethod
    def deserialize(cls, data: list[int | float]) -> RankSpecDecodingStats:
        """Restore the counters from their scalar wire fields.

        Args:
            data: Draft tokens, accepted draft tokens and requests with draft tokens.

        Returns:
            The immutable speculative-decoding snapshot.

        Raises:
            ValueError: The snapshot has an unexpected number of fields.
        """
        if len(data) != cls.wire_size():
            raise ValueError(f"Speculative-decoding snapshot requires {cls.wire_size()} fields")
        return cls(int(data[0]), int(data[1]), int(data[2]))


# The keys of ``AdaptiveRuntime.counters`` in the order of RankMoeLoadBalancerStats' fields.
_MOE_COUNTER_KEYS = (
    "windows",
    "installs",
    "installedLayers",
    "copiedBytes",
    "imbalance",
    "enabled",
    "decisions",
    "decisionWindow",
    "decisionReason",
    "predictedGainMs",
    "movedLayers",
    "replicas",
)


class RankMoeLoadBalancerStats(NamedTuple):
    """Adaptive-MoE counters captured by the owning rank: cumulative windows, installs, installed
    layers and copied bytes, the latest window's imbalance and whether the balancer runs; then the
    decisions made and, of the latest (-1 and 0 before one), its window, its reason index, its
    predicted gain in ms per decode step, the layers it moved and the replicas it copied."""

    windows: int
    installs: int
    installed_layers: int
    copied_bytes: int = 0
    imbalance: float = 0.0
    enabled: int = 0
    decisions: int = 0
    decision_window: int = -1
    decision_reason: int = -1
    predicted_gain_ms: float = 0.0
    moved_layers: int = 0
    replicas: int = 0

    @classmethod
    def wire_size(cls) -> int:
        return len(cls._fields)

    @classmethod
    def deserialize(cls, data: list[int | float]) -> RankMoeLoadBalancerStats:
        """Restore an immutable counter snapshot, rejecting an incorrect field count."""
        if len(data) != cls.wire_size():
            raise ValueError(f"MoE snapshot requires {cls.wire_size()} fields")
        return cls(*_typed_fields(cls, data, ("imbalance", "predicted_gain_ms")))

    @classmethod
    def of(cls, counters: dict[str, int | float]) -> RankMoeLoadBalancerStats:
        """From the balancer's counters (``AdaptiveRuntime.counters``)."""
        return cls(*(counters[key] for key in _MOE_COUNTER_KEYS))

    def as_dict(self) -> dict[str, int | float]:
        """The counters by their ``AdaptiveRuntime.counters`` keys."""
        return dict(zip(_MOE_COUNTER_KEYS, self))


@dataclass
class RankIterStatsPayload:
    """Per-rank iteration payload piggybacked on the ADP allgather."""

    # Legacy scalar widths are independent of the optional snapshot fields.
    _ITER_STATS_FIELD_COUNT: ClassVar[int] = 9
    _KV_LOAD_FIELD_COUNT: ClassVar[int] = 3
    _SNAPSHOT_WIRE_VERSION: ClassVar[int] = -3
    _OBSERVATIONS_WIRE_VERSION: ClassVar[int] = -5
    # The observations layout with one more presence flag, for the MoE load-balancer
    # counters that follow the observations.
    _MOE_WIRE_VERSION: ClassVar[int] = -6
    _QUEUED_WIRE_VERSION: ClassVar[int] = -4
    _QUEUED_FIELDS: ClassVar[tuple[str, ...]] = (
        "num_queued_context_requests",
        "num_queued_ctx_tokens",
        "num_queued_gen_requests",
        "num_queued_gen_kv_tokens",
    )
    _SNAPSHOT_HEADER_SIZE: ClassVar[int] = 6

    has_iter_stats: int = 0
    iter_stats_iter: int = -1
    num_context_requests: int = 0
    num_ctx_tokens: int = 0
    num_ctx_kv_tokens: int = 0
    num_gen_requests: int = 0
    num_gen_kv_tokens: int = 0
    num_paused_requests: int = 0
    num_paused_kv_tokens: int = 0
    kv_used_blocks: int = -1
    kv_total_blocks: int = -1
    kv_load_timestamp_ns: int = 0
    kv_cache_stats: RankKvCacheStats | None = None
    cross_kv_cache_stats: RankKvCacheStats | None = None
    specdec_stats: RankSpecDecodingStats | None = None
    scheduling_counters: RankSchedulingCounters | None = None
    num_queued_context_requests: int = 0
    num_queued_ctx_tokens: int = 0
    num_queued_gen_requests: int = 0
    num_queued_gen_kv_tokens: int = 0
    # Current activity is refreshed at each routing exchange, independently
    # of the sampled iteration whose counters travel in this payload.
    has_pending_work: bool = False
    kv_transfer_outcomes: tuple[int, int, int] | None = None
    conversation_activity: ConversationActivityStats | None = None
    moe_load_balancer_stats: RankMoeLoadBalancerStats | None = None

    def serialize(self, include_kv_cache_load: bool = False) -> list[int | float]:
        """Serialize to a flat list for allgather transport."""
        values: list[int | float] = [
            self.has_iter_stats,
            self.iter_stats_iter,
            self.num_context_requests,
            self.num_ctx_tokens,
            self.num_ctx_kv_tokens,
            self.num_gen_requests,
            self.num_gen_kv_tokens,
            self.num_paused_requests,
            self.num_paused_kv_tokens,
        ]
        if include_kv_cache_load:
            values.extend(
                [
                    self.kv_used_blocks,
                    self.kv_total_blocks,
                    self.kv_load_timestamp_ns,
                ]
            )
        snapshots = (
            self.kv_cache_stats,
            self.cross_kv_cache_stats,
            self.specdec_stats,
            self.scheduling_counters,
        )
        queued_values = [getattr(self, name) for name in self._QUEUED_FIELDS]
        observations = (self.kv_transfer_outcomes, self.conversation_activity)
        has_moe_stats = self.moe_load_balancer_stats is not None
        # The MoE layout extends the observations layout, so it carries their flags too.
        has_observations = has_moe_stats or any(value is not None for value in observations)
        has_extended_stats = any(queued_values) or self.has_pending_work or has_observations
        if any(snapshot is not None for snapshot in snapshots) or has_extended_stats:
            version = self._SNAPSHOT_WIRE_VERSION
            if has_moe_stats:
                version = self._MOE_WIRE_VERSION
            elif has_observations:
                version = self._OBSERVATIONS_WIRE_VERSION
            elif has_extended_stats:
                version = self._QUEUED_WIRE_VERSION
            values = [
                version,
                int(include_kv_cache_load),
                *(int(snapshot is not None) for snapshot in snapshots),
                *(int(value is not None) for value in observations if has_observations),
                *((1,) if has_moe_stats else ()),
                *values,
            ]
            for snapshot in snapshots:
                if snapshot is not None:
                    values.extend(snapshot)
        if has_extended_stats:
            values.extend(queued_values)
            values.append(int(self.has_pending_work))
        for observation in observations:
            if observation is not None:
                values.extend(observation)
        if has_moe_stats:
            values.extend(self.moe_load_balancer_stats)
        return values

    @classmethod
    def snapshot_payload_size(cls, data: list[int | float]) -> int:
        """Read the size of a versioned snapshot payload from its header.

        Args:
            data: Payload header followed by scalar fields and optional rank-state tail.

        Returns:
            Number of fields belonging to the iteration payload.

        Raises:
            ValueError: The header is incomplete or contains an unsupported version or flag.
        """
        has_observations = bool(data) and data[0] <= cls._OBSERVATIONS_WIRE_VERSION
        has_moe_stats = bool(data) and data[0] == cls._MOE_WIRE_VERSION
        header_size = cls._SNAPSHOT_HEADER_SIZE + 2 * has_observations + has_moe_stats
        if (
            len(data) < header_size
            or data[0]
            not in (
                cls._SNAPSHOT_WIRE_VERSION,
                cls._QUEUED_WIRE_VERSION,
                cls._OBSERVATIONS_WIRE_VERSION,
                cls._MOE_WIRE_VERSION,
            )
            or any(flag not in (0, 1) for flag in data[1:header_size])
        ):
            raise ValueError("Invalid snapshot payload header")
        return (
            header_size
            + cls._ITER_STATS_FIELD_COUNT
            + int(data[1]) * cls._KV_LOAD_FIELD_COUNT
            + int(data[2] + data[3]) * RankKvCacheStats.wire_size()
            + int(data[4]) * RankSpecDecodingStats.wire_size()
            + int(data[5]) * RankSchedulingCounters.wire_size()
            + (
                RankTransferOutcomes.wire_size() * int(data[6])
                + ConversationActivityStats.wire_size() * int(data[7])
                if has_observations
                else 0
            )
            + (RankMoeLoadBalancerStats.wire_size() * int(data[8]) if has_moe_stats else 0)
            + (len(cls._QUEUED_FIELDS) + 1 if data[0] <= cls._QUEUED_WIRE_VERSION else 0)
        )

    @classmethod
    def deserialize(cls, data: list[int | float]) -> RankIterStatsPayload:
        """Deserialize a flat payload, filling omitted trailing defaults."""
        values = list(data)
        if values and values[0] < 0:
            expected_size = cls.snapshot_payload_size(values)
            if len(values) != expected_size:
                raise ValueError(f"Snapshot payload requires {expected_size} fields")
            has_observations = values[0] <= cls._OBSERVATIONS_WIRE_VERSION
            has_moe_stats = values[0] == cls._MOE_WIRE_VERSION
            header_size = cls._SNAPSHOT_HEADER_SIZE + 2 * has_observations + has_moe_stats
            scalar_end = (
                header_size
                + cls._ITER_STATS_FIELD_COUNT
                + int(values[1]) * cls._KV_LOAD_FIELD_COUNT
            )
            result = cls(*values[header_size:scalar_end])
            cursor = scalar_end
            if values[2]:
                result.kv_cache_stats = RankKvCacheStats.deserialize(
                    values[cursor : cursor + RankKvCacheStats.wire_size()]
                )
                cursor += RankKvCacheStats.wire_size()
            if values[3]:
                result.cross_kv_cache_stats = RankKvCacheStats.deserialize(
                    values[cursor : cursor + RankKvCacheStats.wire_size()]
                )
                cursor += RankKvCacheStats.wire_size()
            if values[4]:
                result.specdec_stats = RankSpecDecodingStats.deserialize(
                    values[cursor : cursor + RankSpecDecodingStats.wire_size()]
                )
                cursor += RankSpecDecodingStats.wire_size()
            if values[5]:
                result.scheduling_counters = RankSchedulingCounters.deserialize(
                    values[cursor : cursor + RankSchedulingCounters.wire_size()]
                )
                cursor += RankSchedulingCounters.wire_size()
            if values[0] <= cls._QUEUED_WIRE_VERSION:
                queue_end = cursor + len(cls._QUEUED_FIELDS)
                for name, value in zip(cls._QUEUED_FIELDS, values[cursor:queue_end]):
                    setattr(result, name, int(value))
                result.has_pending_work = bool(values[queue_end])
                cursor = queue_end + 1
            if has_observations and values[6]:
                end = cursor + RankTransferOutcomes.wire_size()
                result.kv_transfer_outcomes = RankTransferOutcomes.deserialize(values[cursor:end])
                cursor = end
            if has_observations and values[7]:
                end = cursor + ConversationActivityStats.wire_size()
                result.conversation_activity = ConversationActivityStats.deserialize(
                    values[cursor:end]
                )
                cursor = end
            if has_moe_stats and values[8]:
                result.moe_load_balancer_stats = RankMoeLoadBalancerStats.deserialize(
                    values[cursor : cursor + RankMoeLoadBalancerStats.wire_size()]
                )
            return result
        scalar_field_count = cls._ITER_STATS_FIELD_COUNT + cls._KV_LOAD_FIELD_COUNT
        if len(values) > scalar_field_count:
            raise ValueError(
                f"RankIterStatsPayload has {len(values)} fields, expected at most "
                f"{scalar_field_count}"
            )
        return cls(*values)


@dataclass
class RankState:
    """Per-rank state exchanged before attention-DP request assignment."""

    rank: int
    num_active_requests: int = 0
    num_active_tokens: int = 0
    num_retiring_requests: int = 0
    num_pending_new_requests: int = 0
    """Rank 0's snapshot of not-yet-fetched requests (request queue +
    accumulated), piggybacked on the allgather so every rank can skip the
    request-count probe broadcast (or the whole fetch) on the busy path.
    Always 0 on non-zero ranks and when the fetch hint is disabled."""
    iter_stats: RankIterStatsPayload = field(default_factory=RankIterStatsPayload)
    num_context_requests: int = 0
    num_generation_requests: int = 0
    num_connector_transfers: int = 0
    connector_poll_failed: bool = False
    # Decode work for the decode deferral plan (adp_decode_defer): requests in
    # generation, their prompt tokens, how many of them the rank holds in its next
    # pass if asked, and the fewest prompt tokens among those. On the wire only
    # with include_decode_work.
    num_decode_requests: int = 0
    num_decode_tokens: int = 0
    num_decode_holdable: int = 0
    num_decode_hold_tokens: int = 0

    def copy_iter_stats_from(self, iter_stats_payload: RankIterStatsPayload | None) -> None:
        if iter_stats_payload is not None:
            self.iter_stats = replace(iter_stats_payload)

    def serialize(
        self, include_kv_cache_load: bool = False, include_decode_work: bool = False
    ) -> list[int | float]:
        """Serialize to a flat list for allgather transport.

        ``include_decode_work`` appends the four decode-work counters; the
        receiver must deserialize with the same flag.
        """
        values = [
            self.rank,
            self.num_active_requests,
            self.num_active_tokens,
            self.num_retiring_requests,
            self.num_pending_new_requests,
            *self.iter_stats.serialize(include_kv_cache_load),
            self.num_context_requests,
            self.num_generation_requests,
            self.num_connector_transfers,
            int(self.connector_poll_failed),
        ]
        if include_decode_work:
            values.extend(
                [
                    self.num_decode_requests,
                    self.num_decode_tokens,
                    self.num_decode_holdable,
                    self.num_decode_hold_tokens,
                ]
            )
        return values

    @classmethod
    def deserialize(cls, data: list[int | float], include_decode_work: bool = False) -> RankState:
        """Deserialize from a flat list received via allgather.

        With ``include_decode_work`` the last four values are the decode-work
        counters (see ``serialize``).
        """
        values = list(data)
        decode_work = (0, 0, 0, 0)
        if include_decode_work:
            if len(values) < 5:
                raise ValueError("RankState payload is missing the decode-work counters")
            decode_work = tuple(values[-4:])
            values = values[:-4]
        state = cls._deserialize_base(values)
        (
            state.num_decode_requests,
            state.num_decode_tokens,
            state.num_decode_holdable,
            state.num_decode_hold_tokens,
        ) = decode_work
        return state

    @classmethod
    def _deserialize_base(cls, values: list[int | float]) -> RankState:
        prefix_field_count = 5
        if not values:
            raise ValueError("RankState payload is missing required field rank")
        if len(values) > prefix_field_count and values[prefix_field_count] < 0:
            stats_field_count = RankIterStatsPayload.snapshot_payload_size(
                values[prefix_field_count:]
            )
            if len(values) != prefix_field_count + stats_field_count + 4:
                raise ValueError("Snapshot rank state requires four trailing fields")
        else:
            # Legacy messages have optional load telemetry and two or four tail
            # fields. Keep their framing independent of the Python dataclass size.
            telemetry_field_count = (
                RankIterStatsPayload._ITER_STATS_FIELD_COUNT
                + RankIterStatsPayload._KV_LOAD_FIELD_COUNT
            )
            telemetry_payload_size = prefix_field_count + telemetry_field_count + 2
            stats_field_count = (
                telemetry_field_count
                if len(values) >= telemetry_payload_size
                else RankIterStatsPayload._ITER_STATS_FIELD_COUNT
            )
        max_field_count = prefix_field_count + stats_field_count + 4
        if len(values) > max_field_count:
            raise ValueError(
                f"RankState payload has {len(values)} fields, expected at most {max_field_count}"
            )
        rank_values = values[:prefix_field_count]
        # Only a legacy payload misses prefix fields; fields() is slow per call.
        missing_fields = (
            _dataclass_fields(cls)[len(rank_values) : prefix_field_count]
            if len(rank_values) < prefix_field_count
            else ()
        )
        for field_info in missing_fields:
            if field_info.default is not MISSING:
                rank_values.append(field_info.default)
            elif field_info.default_factory is not MISSING:
                rank_values.append(field_info.default_factory())
            else:
                raise ValueError(f"RankState payload is missing required field {field_info.name}")
        stats_end = prefix_field_count + stats_field_count
        return cls(
            rank=rank_values[0],
            num_active_requests=rank_values[1],
            num_active_tokens=rank_values[2],
            num_retiring_requests=rank_values[3],
            num_pending_new_requests=rank_values[4],
            iter_stats=RankIterStatsPayload.deserialize(values[prefix_field_count:stats_end]),
            num_context_requests=values[stats_end] if len(values) > stats_end else 0,
            num_generation_requests=values[stats_end + 1] if len(values) > stats_end + 1 else 0,
            num_connector_transfers=values[stats_end + 2] if len(values) > stats_end + 2 else 0,
            connector_poll_failed=bool(values[stats_end + 3])
            if len(values) > stats_end + 3
            else False,
        )
