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

from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, cast


class ConversationActivityStats(NamedTuple):
    """Bounded-window activity snapshot; identity data stays in the owning manager."""

    unique_10m: int
    complete_10m: int
    overflow_entries_10m: int
    overflow_bytes_10m: int
    unique_1h: int
    complete_1h: int
    overflow_entries_1h: int
    overflow_bytes_1h: int
    refresh_after_ms: int = 0

    @classmethod
    def wire_size(cls) -> int:
        return len(cls._fields)

    @classmethod
    def deserialize(cls, values: list[int | float]) -> "ConversationActivityStats":
        """Restore the activity snapshot from its integer wire fields."""
        if len(values) != cls.wire_size() or any(
            value < 0 or value != int(value) for value in values
        ):
            raise ValueError("Conversation activity requires nonnegative integer fields")
        activity = cls(*(int(value) for value in values))
        if activity.complete_10m not in (0, 1) or activity.complete_1h not in (0, 1):
            raise ValueError("Conversation activity requires boolean completeness")
        return activity

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            window: dict(
                zip(
                    ("unique", "complete", "overflowEntries", "overflowIdentityBytes"),
                    self[offset : offset + 4],
                )
            )
            for window, offset in (("10m", 0), ("1h", 4))
        }


KV_CACHE_ITERATION_STATS_REUSE_KEYS = (
    "iterReusedBlocks",
    "iterFullReusedBlocks",
    "iterPartialReusedBlocks",
    "iterMissedBlocks",
    "iterCacheHitRate",
)

# Hot pool groups hold no cold blocks, and cold levels group lifecycles independently of the hot
# level, so a hot pool-group id cannot index a cold level at all. Cold blocks are reported only by
# kvCacheIterationStatsByColdPoolGroup, in that view's own numbering.
KV_CACHE_ITERATION_STATS_POOL_GROUP_KEYS = (
    "primaryMaxNumBlocks",
    "primaryFreeNumBlocks",
    "primaryUsedNumBlocks",
    "primaryEvictableNumBlocks",
    "primaryPeakFreeNumBlocks",
    "primaryPeakUsedNumBlocks",
    "primaryPeakEvictableNumBlocks",
    "iterAllocTotalBlocks",
    "iterAllocNewBlocks",
    "iterGenAllocBlocks",
    "iterOnboardBlocks",
    "iterOnboardBytes",
    "iterOffloadBlocks",
    "iterOffloadBytes",
    "iterIntraDeviceCopyBlocks",
    "iterIntraDeviceCopyBytes",
    "iterHostDroppedBlocks",
    "iterHostDroppedBytes",
)

# Subset of KV_CACHE_ITERATION_STATS_POOL_GROUP_KEYS reported per cold pool group. The primary_* keys
# are omitted because a cold group holds no GPU blocks, and the iter* delta keys because they are not
# tracked per cold group -- emitting them would report an untracked quantity as a measured zero.
KV_CACHE_ITERATION_STATS_COLD_POOL_GROUP_KEYS = (
    "secondaryMaxNumBlocks",
    "secondaryFreeNumBlocks",
    "secondaryUsedNumBlocks",
    "secondaryEvictableNumBlocks",
    "secondaryPeakFreeNumBlocks",
    "secondaryPeakUsedNumBlocks",
    "secondaryPeakEvictableNumBlocks",
    "secondaryRetainedCopyNumBlocks",
)


@dataclass(slots=True)
class KVCacheV2PoolGroupIterationStats:
    pool_group_id: int
    slot_size: tuple[int, ...]
    window_sizes: tuple[int, ...]
    stats: Any


@dataclass(slots=True)
class KVCacheV2LifeCycleIterationStats:
    life_cycle_id: int
    pool_group_id: int
    window_size: int | None
    kind: str
    stats: Any
    # Reuse block counts split by the cache level the reused pages were resident on. Indexed by
    # CacheLevel, so entry i is the i-th configured tier -- a deployment with a hot and a cold GPU
    # level gets two distinct entries rather than one merged "gpu" bucket. Empty when the life
    # cycle recorded no reuse this iteration.
    full_reused_blocks_by_level: list[int] = field(default_factory=list)
    partial_reused_blocks_by_level: list[int] = field(default_factory=list)
    # The share of `stats.iter_full_reused_blocks` a KV connector loaded from an external store
    # rather than matching on device. Those blocks sit on no cache level, so they are the part of
    # the full reuse count that `full_reused_blocks_by_level` does not cover.
    connector_reused_blocks: int = 0


@dataclass(slots=True)
class KVCacheV2SsmSnapshotIterationStats:
    iter_snapshot_lookups: int
    iter_snapshot_hits: int
    iter_snapshot_misses: int
    iter_reused_tokens: int
    iter_unreused_tokens: int
    iter_aligned_snapshot_hits: int
    iter_unaligned_snapshot_hits: int

    @property
    def iter_snapshot_hit_rate(self) -> float:
        if self.iter_snapshot_hits == 0 or self.iter_snapshot_lookups == 0:
            return 0.0
        return self.iter_snapshot_hits / self.iter_snapshot_lookups


@dataclass(slots=True)
class KVCacheV2SsmLifeCycleIterationStats:
    life_cycle_id: int
    pool_group_id: int
    snapshot_stats: KVCacheV2SsmSnapshotIterationStats
    window_size: None = field(default=None, init=False)
    kind: Literal["ssm"] = field(default="ssm", init=False)


@dataclass(slots=True)
class DiskIoIterationStats:
    """Disk tier I/O, host-reserve, and context-onboarding stats collected since the last drain.

    Delta fields accumulate across drains; fields in ``DISK_IO_GAUGE_FIELDS`` hold the latest value.
    """

    read_bytes: int = 0
    write_bytes: int = 0
    required_write_bytes: int = 0
    background_write_bytes: int = 0
    read_ops: int = 0
    write_ops: int = 0
    read_errors: int = 0
    write_errors: int = 0
    busy_time_ns: int = 0
    queue_depth: int = 0
    pending_write_bytes: int = 0
    reserve_evicted_pages: int = 0
    reserve_deferred_pages: int = 0
    failed_pages: int = 0
    onboarded_requests: int = 0
    onboard_failures: int = 0
    retained_copies: int = 0
    onboard_wait_ms: float = 0.0
    onboards_in_flight: int = 0


@dataclass(slots=True)
class KVCacheV2IterationStatsReport:
    by_window_size: dict[int, Any]
    by_pool_group: dict[int, KVCacheV2PoolGroupIterationStats]
    by_life_cycle: dict[
        int, KVCacheV2LifeCycleIterationStats | KVCacheV2SsmLifeCycleIterationStats
    ] = field(default_factory=dict)
    # Keyed by *cold* pool-group id, which is unrelated to the hot ids used by by_pool_group.
    by_cold_pool_group: dict[int, KVCacheV2PoolGroupIterationStats] = field(default_factory=dict)
    # Preemption counters for this iteration. resumed_requests counts recoveries
    # only -- a request's initial admission also drives a SUSPENDED->ACTIVE
    # transition internally, but it is not a preemption and is excluded.
    suspended_requests: int = 0
    resumed_requests: int = 0
    # Blocks the disk-prefetch mechanism actually migrated from disk to host during this
    # iteration. Counts prefetch movement only, not reuse hits served from disk.
    disk_prefetch_blocks: int = 0
    # Disk tier I/O, host-reserve, and context-onboarding stats for this iteration;
    # None when no disk tier is configured.
    disk_io_stats: DiskIoIterationStats | None = None
    # Initial current-residency cached-token attribution for requests admitted during this
    # iteration, indexed by cache level so entry i is the i-th configured tier.
    cached_tokens_by_level: list[int] = field(default_factory=list)
    # Readable tier name per cache level, in level order. Lets consumers label the level-indexed
    # counters above without hard-coding a gpu/host/disk split.
    cache_level_tiers: list[str] = field(default_factory=list)
    # Prompt tokens a KV connector loaded from an external store for requests admitted during
    # this iteration. They sit on no cache level, so cached_tokens_by_level does not count them.
    # None when no connector can serve tokens.
    connector_cached_tokens: int | None = None
    storage_stats: list[dict[str, int | tuple[int, ...]]] = field(default_factory=list)
    num_conversations: int | None = None
    # Local reuse forfeited to KV connector block alignment this iteration, as
    # (tokens the connector served, tokens recomputed). None without alignment.
    alignment_forfeited_tokens: tuple[int, int] | None = None


def serialize_kv_cache_iteration_stats(stats, keys: tuple[str, ...] | None = None) -> dict:
    fields = {
        "primaryMaxNumBlocks": stats.primary_max_num_blocks,
        "primaryFreeNumBlocks": stats.primary_free_num_blocks,
        "primaryUsedNumBlocks": stats.primary_used_num_blocks,
        "primaryEvictableNumBlocks": stats.primary_evictable_num_blocks,
        "primaryPeakFreeNumBlocks": stats.primary_peak_free_num_blocks,
        "primaryPeakUsedNumBlocks": stats.primary_peak_used_num_blocks,
        "primaryPeakEvictableNumBlocks": stats.primary_peak_evictable_num_blocks,
        "secondaryMaxNumBlocks": stats.secondary_max_num_blocks,
        "secondaryFreeNumBlocks": stats.secondary_free_num_blocks,
        "secondaryUsedNumBlocks": stats.secondary_used_num_blocks,
        "secondaryEvictableNumBlocks": stats.secondary_evictable_num_blocks,
        "secondaryPeakFreeNumBlocks": stats.secondary_peak_free_num_blocks,
        "secondaryPeakUsedNumBlocks": stats.secondary_peak_used_num_blocks,
        "secondaryPeakEvictableNumBlocks": stats.secondary_peak_evictable_num_blocks,
        "secondaryRetainedCopyNumBlocks": stats.secondary_retained_copy_num_blocks,
        "iterAllocTotalBlocks": stats.iter_alloc_total_blocks,
        "iterAllocNewBlocks": stats.iter_alloc_new_blocks,
        "iterReusedBlocks": stats.iter_reused_blocks,
        "iterFullReusedBlocks": stats.iter_full_reused_blocks,
        "iterPartialReusedBlocks": stats.iter_partial_reused_blocks,
        "iterMissedBlocks": stats.iter_missed_blocks,
        "iterCacheHitRate": stats.iter_cache_hit_rate,
        "iterGenAllocBlocks": stats.iter_gen_alloc_blocks,
        "iterOnboardBlocks": stats.iter_onboard_blocks,
        "iterOnboardBytes": stats.iter_onboard_bytes,
        "iterOffloadBlocks": stats.iter_offload_blocks,
        "iterOffloadBytes": stats.iter_offload_bytes,
        "iterIntraDeviceCopyBlocks": stats.iter_intra_device_copy_blocks,
        "iterIntraDeviceCopyBytes": stats.iter_intra_device_copy_bytes,
        "iterHostDroppedBlocks": stats.iter_host_dropped_blocks,
        "iterHostDroppedBytes": stats.iter_host_dropped_bytes,
    }
    if keys is None:
        return fields
    return {key: fields[key] for key in keys}


DISK_IO_GAUGE_FIELDS: frozenset[str] = frozenset(
    {
        "queue_depth",
        "pending_write_bytes",
        "reserve_deferred_pages",
        "retained_copies",
        "onboards_in_flight",
    }
)


def fold_secondary_disk_page_stats(
    target: DiskIoIterationStats, secondary: DiskIoIterationStats
) -> None:
    """Add a secondary manager's local disk page counters into the primary report."""
    target.reserve_evicted_pages += secondary.reserve_evicted_pages
    target.reserve_deferred_pages += secondary.reserve_deferred_pages
    target.failed_pages += secondary.failed_pages
    target.retained_copies += secondary.retained_copies


def serialize_disk_io_iteration_stats(
    stats: DiskIoIterationStats,
) -> dict[str, int | float]:
    """Serialize a DiskIoIterationStats sample into the camelCase iterDiskIo JSON payload."""
    return {
        "readBytes": stats.read_bytes,
        "writeBytes": stats.write_bytes,
        "requiredWriteBytes": stats.required_write_bytes,
        "backgroundWriteBytes": stats.background_write_bytes,
        "readOps": stats.read_ops,
        "writeOps": stats.write_ops,
        "readErrors": stats.read_errors,
        "writeErrors": stats.write_errors,
        "busyTimeMs": stats.busy_time_ns / 1e6,
        "queueDepth": stats.queue_depth,
        "pendingWriteBytes": stats.pending_write_bytes,
        "reserveEvictedPages": stats.reserve_evicted_pages,
        "reserveDeferredPages": stats.reserve_deferred_pages,
        "failedPages": stats.failed_pages,
        "onboardedRequests": stats.onboarded_requests,
        "onboardFailures": stats.onboard_failures,
        "retainedCopies": stats.retained_copies,
        "onboardWaitMs": stats.onboard_wait_ms,
        "onboardsInFlight": stats.onboards_in_flight,
    }


def serialize_ssm_snapshot_iteration_stats(
    stats: KVCacheV2SsmSnapshotIterationStats,
) -> dict:
    return {
        "iterSnapshotLookups": stats.iter_snapshot_lookups,
        "iterSnapshotHits": stats.iter_snapshot_hits,
        "iterSnapshotMisses": stats.iter_snapshot_misses,
        "iterSnapshotHitRate": stats.iter_snapshot_hit_rate,
        "iterReusedTokens": stats.iter_reused_tokens,
        "iterUnreusedTokens": stats.iter_unreused_tokens,
        "iterAlignedSnapshotHits": stats.iter_aligned_snapshot_hits,
        "iterUnalignedSnapshotHits": stats.iter_unaligned_snapshot_hits,
    }


def _serialize_v2_window_iteration_stats(stats) -> dict:
    """Serialize a V2 window bucket, dropping the cold-tier fields.

    A window bucket is keyed by the hot grouping, and cold levels group lifecycles independently, so
    no window owns a cold pool group. V2 reports cold blocks only in
    ``kvCacheIterationStatsByColdPoolGroup``. Derived from the full field set rather than a second
    hard-coded key list so that new fields are picked up automatically.
    """
    return {
        key: value
        for key, value in serialize_kv_cache_iteration_stats(stats).items()
        if not key.startswith("secondary")
    }


def append_kv_cache_iteration_stats(stats_dict: dict, kv_iter_stats) -> None:
    if kv_iter_stats is None:
        return
    if isinstance(kv_iter_stats, KVCacheV2IterationStatsReport):
        by_window_size = kv_iter_stats.by_window_size
        by_pool_group = kv_iter_stats.by_pool_group
        serialize_window = _serialize_v2_window_iteration_stats
    else:
        by_window_size = kv_iter_stats
        by_pool_group = None
        # Legacy V1 windows carry their own cold-tier counters; leave that payload untouched.
        serialize_window = serialize_kv_cache_iteration_stats

    stats_dict["kvCacheIterationStats"] = {
        str(window_size): serialize_window(stats) for window_size, stats in by_window_size.items()
    }
    if by_pool_group is None:
        return

    stats_dict["iterSuspendedRequests"] = kv_iter_stats.suspended_requests
    stats_dict["iterResumedRequests"] = kv_iter_stats.resumed_requests
    stats_dict["iterDiskPrefetchBlocks"] = kv_iter_stats.disk_prefetch_blocks
    if kv_iter_stats.disk_io_stats is not None:
        stats_dict["iterDiskIo"] = serialize_disk_io_iteration_stats(kv_iter_stats.disk_io_stats)
    stats_dict["iterCachedTokensByLevel"] = list(kv_iter_stats.cached_tokens_by_level)
    if kv_iter_stats.cache_level_tiers:
        stats_dict["kvCacheLevelTiers"] = list(kv_iter_stats.cache_level_tiers)
    if kv_iter_stats.storage_stats:
        stats_dict["kvCacheStorageStats"] = [
            {**row, "slotSize": list(cast(tuple[int, ...], row["slotSize"]))}
            for row in kv_iter_stats.storage_stats
        ]
    if kv_iter_stats.num_conversations is not None:
        stats_dict["kvCacheNumConversations"] = kv_iter_stats.num_conversations
    if kv_iter_stats.connector_cached_tokens is not None:
        stats_dict["iterConnectorCachedTokens"] = kv_iter_stats.connector_cached_tokens
    if kv_iter_stats.alignment_forfeited_tokens is not None:
        served, recomputed = kv_iter_stats.alignment_forfeited_tokens
        stats_dict["iterAlignmentForfeitedConnectorTokens"] = served
        stats_dict["iterAlignmentForfeitedRecomputedTokens"] = recomputed

    stats_dict["kvCacheIterationStatsByPoolGroup"] = {
        str(pool_group_id): {
            "poolGroupId": stats.pool_group_id,
            "slotSize": list(stats.slot_size),
            "windowSizes": list(stats.window_sizes),
            **serialize_kv_cache_iteration_stats(
                stats.stats, KV_CACHE_ITERATION_STATS_POOL_GROUP_KEYS
            ),
        }
        for pool_group_id, stats in by_pool_group.items()
    }

    # Keyed by cold pool-group id, not hot. A cold group spanning several hot groups is attributed to
    # none of them above, so this is the only complete account of host/disk blocks.
    if kv_iter_stats.by_cold_pool_group:
        stats_dict["kvCacheIterationStatsByColdPoolGroup"] = {
            str(cold_pool_group_id): {
                "coldPoolGroupId": stats.pool_group_id,
                "slotSize": list(stats.slot_size),
                "windowSizes": list(stats.window_sizes),
                **serialize_kv_cache_iteration_stats(
                    stats.stats, KV_CACHE_ITERATION_STATS_COLD_POOL_GROUP_KEYS
                ),
            }
            for cold_pool_group_id, stats in kv_iter_stats.by_cold_pool_group.items()
        }

    if not kv_iter_stats.by_life_cycle:
        return

    stats_by_life_cycle = {}
    for life_cycle_id, stats in kv_iter_stats.by_life_cycle.items():
        serialized = {
            "lifeCycleId": stats.life_cycle_id,
            "poolGroupId": stats.pool_group_id,
            "windowSize": stats.window_size,
            "kind": stats.kind,
        }
        if isinstance(stats, KVCacheV2SsmLifeCycleIterationStats):
            serialized["snapshotStats"] = serialize_ssm_snapshot_iteration_stats(
                stats.snapshot_stats
            )
        else:
            serialized.update(
                serialize_kv_cache_iteration_stats(stats.stats, KV_CACHE_ITERATION_STATS_REUSE_KEYS)
            )
            # Indexed by cache level, so the arrays are as long as the configured tier list.
            if stats.full_reused_blocks_by_level:
                serialized["iterFullReusedBlocksByLevel"] = list(stats.full_reused_blocks_by_level)
            if stats.partial_reused_blocks_by_level:
                serialized["iterPartialReusedBlocksByLevel"] = list(
                    stats.partial_reused_blocks_by_level
                )
            serialized["iterConnectorReusedBlocks"] = stats.connector_reused_blocks
        stats_by_life_cycle[str(life_cycle_id)] = serialized
    stats_dict["kvCacheIterationStatsByLifecycle"] = stats_by_life_cycle
