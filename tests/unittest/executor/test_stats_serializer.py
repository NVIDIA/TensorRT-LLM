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
"""Tests for _stats_serializer with kvCacheIterationStats injection."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.iteration_stats import IterationStatsRecord
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
    KVCacheV2IterationStatsReport,
    KVCacheV2LifeCycleDesc,
    KVCacheV2LifeCycleIterationStats,
    KVCacheV2PoolGroupIterationStats,
    KVCacheV2SsmLifeCycleIterationStats,
    KVCacheV2SsmSnapshotIterationStats,
)
from tensorrt_llm.executor.base_worker import BaseWorker

pytestmark = pytest.mark.cpu_only


def _make_mock_iteration_stats(kv_cache_stats_json=None):
    """Create a mock IterationStats object with to_json_str()."""
    base = {
        "iter": 1,
        "iterLatencyMS": 10.5,
        "gpuMemUsage": 1024,
        "cpuMemUsage": 0,
        "pinnedMemUsage": 0,
    }
    if kv_cache_stats_json is not None:
        base["kvCacheStats"] = kv_cache_stats_json

    mock = MagicMock()
    mock.to_json_str.return_value = json.dumps(base)
    return mock


def _make_mock_kv_iter_stats(
    window_size=16,
    primary_used=10,
    primary_max=20,
    primary_evictable=0,
    primary_peak_free=None,
    primary_peak_used=None,
    primary_peak_evictable=None,
    secondary_max=None,
    secondary_free=0,
    secondary_used=0,
    secondary_evictable=0,
    secondary_peak_free=None,
    secondary_peak_used=None,
    secondary_peak_evictable=None,
    secondary_retained_copy=0,
    reused=5,
    full_reused=4,
    partial_reused=1,
    missed=3,
    gen_alloc=2,
):
    """Create a mock KvCacheIterationStats nanobind object."""
    primary_free = primary_max - primary_used
    if primary_peak_free is None:
        primary_peak_free = primary_free
    if primary_peak_used is None:
        primary_peak_used = primary_used
    if primary_peak_evictable is None:
        primary_peak_evictable = primary_evictable
    if secondary_max is None:
        secondary_max = secondary_free + secondary_used
    if secondary_peak_free is None:
        secondary_peak_free = secondary_free
    if secondary_peak_used is None:
        secondary_peak_used = secondary_used
    if secondary_peak_evictable is None:
        secondary_peak_evictable = secondary_evictable
    s = SimpleNamespace(
        primary_max_num_blocks=primary_max,
        primary_free_num_blocks=primary_free,
        primary_used_num_blocks=primary_used,
        primary_evictable_num_blocks=primary_evictable,
        primary_peak_free_num_blocks=primary_peak_free,
        primary_peak_used_num_blocks=primary_peak_used,
        primary_peak_evictable_num_blocks=primary_peak_evictable,
        secondary_max_num_blocks=secondary_max,
        secondary_free_num_blocks=secondary_free,
        secondary_used_num_blocks=secondary_used,
        secondary_evictable_num_blocks=secondary_evictable,
        secondary_peak_free_num_blocks=secondary_peak_free,
        secondary_peak_used_num_blocks=secondary_peak_used,
        secondary_peak_evictable_num_blocks=secondary_peak_evictable,
        secondary_retained_copy_num_blocks=secondary_retained_copy,
        iter_alloc_total_blocks=reused + missed,
        iter_alloc_new_blocks=missed,
        iter_reused_blocks=reused,
        iter_full_reused_blocks=full_reused,
        iter_partial_reused_blocks=partial_reused,
        iter_missed_blocks=missed,
        iter_cache_hit_rate=reused / (reused + missed) if (reused + missed) > 0 else 0.0,
        iter_gen_alloc_blocks=gen_alloc,
        iter_onboard_blocks=1,
        iter_onboard_bytes=4096,
        iter_offload_blocks=0,
        iter_offload_bytes=0,
        iter_intra_device_copy_blocks=2,
        iter_intra_device_copy_bytes=8192,
        iter_host_dropped_blocks=0,
        iter_host_dropped_bytes=0,
    )
    return {window_size: s}


class TestStatsSerializer:
    def test_native_json_is_not_decoded_for_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tensorrt_llm._torch.pyexecutor import iteration_stats

        native = _make_mock_iteration_stats()
        record = IterationStatsRecord(native, attention_dp_rank=3, host_step_time_ms=12.5)
        expected = record.to_dict()
        with monkeypatch.context() as patch:
            patch.setattr(
                iteration_stats.json,
                "loads",
                MagicMock(side_effect=AssertionError("native JSON was decoded")),
            )
            wire = BaseWorker._stats_serializer(record)
        assert json.loads(wire) == expected

    def test_named_record_preserves_all_wire_fields(self):
        iter_stats = _make_mock_iteration_stats()
        req_stats = MagicMock()
        req_stats.to_json_str.return_value = json.dumps({"id": 42})
        loop = {"kind": "loop", "per_iter": {"iter": 9, "globalRank": 4}}
        record = IterationStatsRecord(
            iteration_stats=iter_stats,
            request_stats=[req_stats],
            attention_dp_rank=3,
            host_step_time_ms=12.5,
            prev_device_step_time_ms=1.25,
            scheduler_mode="overlap",
            gpu_forward_time_ms=4.25,
            mm_encoder_stats={"gpuTimesMS": [2.5]},
            executor_loop=loop,
        )
        expected = {
            **json.loads(iter_stats.to_json_str()),
            "requestStats": [{"id": 42}],
            "attentionDpRank": 3,
            "hostStepTimeMS": 12.5,
            "prevDeviceStepTimeMS": 1.25,
            "schedulerMode": "overlap",
            "gpuForwardTimeMS": 4.25,
            "executorLoop": loop,
            "multimodalEncoderStats": {"gpuTimesMS": [2.5]},
        }
        assert json.loads(BaseWorker._stats_serializer(record)) == expected
        assert json.loads(BaseWorker._stats_serializer(tuple(record))) == expected

    @pytest.mark.parametrize("field_count", range(2, 15))
    def test_legacy_tuple_prefixes_and_future_trailing_fields(self, field_count):
        iter_stats = _make_mock_iteration_stats()
        loop = {"kind": "loop", "per_iter": {"iter": 9}}
        legacy = (
            iter_stats,
            None,
            None,
            3,
            12.5,
            1.25,
            "overlap",
            4.25,
            {"gpuTimesMS": [2.5]},
            loop,
            True,
            None,
            {"windows": 3, "installs": 1, "installedLayers": 2},
            "future field",
        )[:field_count]
        expected = {
            **json.loads(iter_stats.to_json_str()),
            "attentionDpRank": 3 if field_count >= 4 else 0,
        }
        for required_fields, key, value in (
            (5, "hostStepTimeMS", 12.5),
            (6, "prevDeviceStepTimeMS", 1.25),
            (7, "schedulerMode", "overlap"),
            (8, "gpuForwardTimeMS", 4.25),
            (9, "multimodalEncoderStats", {"gpuTimesMS": [2.5]}),
            (10, "executorLoop", loop),
            (11, "isQueueSnapshot", True),
            (13, "moeLoadBalancerStats", {"windows": 3, "installs": 1, "installedLayers": 2}),
        ):
            if field_count >= required_fields:
                expected[key] = value
        assert json.loads(BaseWorker._stats_serializer(legacy)) == expected

    def test_tagged_per_rank_dictionary_preserves_wire_fields(self):
        stats = {
            "iter": 9,
            "rank": 3,
            "kvCacheStats": {"maxNumBlocks": 10, "usedNumBlocks": 4},
        }
        assert json.loads(BaseWorker._stats_serializer(("per_rank_dict", stats))) == stats

    @pytest.mark.parametrize("times", [[], [0.0, 2.5]])
    def test_serializer_encoder_gpu_samples(self, times):
        iter_stats = _make_mock_iteration_stats()
        stats = (iter_stats, None, None, 0, None, None, "overlap", None, {"gpuTimesMS": times})
        result = json.loads(BaseWorker._stats_serializer(stats))
        assert result["multimodalEncoderStats"]["gpuTimesMS"] == times
        legacy = json.loads(BaseWorker._stats_serializer(stats[:8]))
        assert "multimodalEncoderStats" not in legacy

    def test_serializer_marks_queue_snapshots(self):
        iter_stats = _make_mock_iteration_stats()
        measured = IterationStatsRecord(
            iter_stats,
            host_step_time_ms=6.0,
            prev_device_step_time_ms=4.0,
            scheduler_mode="overlap",
            gpu_forward_time_ms=2.0,
        )
        snapshot = measured._replace(
            host_step_time_ms=0.0,
            prev_device_step_time_ms=0.0,
            gpu_forward_time_ms=0.0,
            is_queue_snapshot=True,
        )
        assert json.loads(BaseWorker._stats_serializer(snapshot))["isQueueSnapshot"] is True
        assert snapshot.to_dict()["isQueueSnapshot"] is True
        assert "isQueueSnapshot" not in json.loads(BaseWorker._stats_serializer(measured))
        # A tuple from before the marker existed is a measured record.
        assert "isQueueSnapshot" not in json.loads(
            BaseWorker._stats_serializer(tuple(measured)[:10])
        )

    def test_serializer_without_kv_iter_stats(self):
        """Legacy 2-tuple and 3-tuple with None should produce same output."""
        iter_stats = _make_mock_iteration_stats()

        # 3-tuple with None kv_iter_stats
        result = BaseWorker._stats_serializer((iter_stats, None, None))
        d = json.loads(result)
        assert "iter" in d
        assert "kvCacheIterationStats" not in d

    def test_serializer_with_kv_iter_stats(self):
        """KvCacheIterationStats should appear when provided."""
        iter_stats = _make_mock_iteration_stats(
            kv_cache_stats_json={"maxNumBlocks": 20, "usedNumBlocks": 10}
        )
        kv_iter = _make_mock_kv_iter_stats(
            window_size=16,
            primary_used=10,
            primary_max=20,
            reused=5,
            full_reused=4,
            partial_reused=1,
            missed=3,
            gen_alloc=2,
        )

        result = BaseWorker._stats_serializer((iter_stats, None, kv_iter))
        d = json.loads(result)

        # Existing kvCacheStats should still be present
        assert "kvCacheStats" in d

        # New kvCacheIterationStats should be present
        assert "kvCacheIterationStats" in d
        iter_kv = d["kvCacheIterationStats"]
        assert "16" in iter_kv  # window size key as string

        ws_stats = iter_kv["16"]
        assert ws_stats["primaryMaxNumBlocks"] == 20
        assert ws_stats["primaryUsedNumBlocks"] == 10
        assert ws_stats["primaryFreeNumBlocks"] == 10
        assert ws_stats["primaryPeakFreeNumBlocks"] == 10
        assert ws_stats["primaryPeakUsedNumBlocks"] == 10
        assert ws_stats["primaryPeakEvictableNumBlocks"] == 0
        assert ws_stats["secondaryPeakFreeNumBlocks"] == 0
        assert ws_stats["secondaryPeakUsedNumBlocks"] == 0
        assert ws_stats["secondaryPeakEvictableNumBlocks"] == 0
        assert ws_stats["secondaryRetainedCopyNumBlocks"] == 0
        assert ws_stats["iterReusedBlocks"] == 5
        assert ws_stats["iterFullReusedBlocks"] == 4
        assert ws_stats["iterPartialReusedBlocks"] == 1
        assert ws_stats["iterMissedBlocks"] == 3
        assert ws_stats["iterGenAllocBlocks"] == 2
        assert ws_stats["iterOnboardBlocks"] == 1
        assert ws_stats["iterOnboardBytes"] == 4096
        assert ws_stats["iterOffloadBlocks"] == 0
        assert ws_stats["iterOffloadBytes"] == 0
        assert ws_stats["iterIntraDeviceCopyBlocks"] == 2
        assert ws_stats["iterIntraDeviceCopyBytes"] == 8192
        assert ws_stats["iterCacheHitRate"] == pytest.approx(5 / 8)

    def test_serializer_multiple_window_sizes(self):
        """Multiple window sizes should all appear in output."""
        iter_stats = _make_mock_iteration_stats()
        kv_iter = _make_mock_kv_iter_stats(
            window_size=16,
            primary_used=5,
            primary_max=10,
            reused=2,
            full_reused=2,
            partial_reused=0,
            missed=1,
            gen_alloc=0,
        )
        # Add a second window size
        kv_iter[64] = _make_mock_kv_iter_stats(
            window_size=64,
            primary_used=8,
            primary_max=16,
            reused=3,
            full_reused=1,
            partial_reused=2,
            missed=2,
            gen_alloc=1,
        )[64]

        result = BaseWorker._stats_serializer((iter_stats, None, kv_iter))
        d = json.loads(result)

        iter_kv = d["kvCacheIterationStats"]
        assert "16" in iter_kv
        assert "64" in iter_kv
        assert iter_kv["16"]["primaryMaxNumBlocks"] == 10
        assert iter_kv["64"]["primaryMaxNumBlocks"] == 16

    def test_serializer_with_request_stats(self):
        """Request stats and kv iter stats should coexist."""
        iter_stats = _make_mock_iteration_stats()
        kv_iter = _make_mock_kv_iter_stats()

        req_stat = MagicMock()
        req_stat.to_json_str.return_value = json.dumps({"id": 42})

        result = BaseWorker._stats_serializer((iter_stats, [req_stat], kv_iter))
        d = json.loads(result)

        assert "requestStats" in d
        assert len(d["requestStats"]) == 1
        assert d["requestStats"][0]["id"] == 42
        assert "kvCacheIterationStats" in d

    def test_serializer_none_on_off_interval(self):
        """When kv_iter_stats is None (off-interval), field should be absent."""
        iter_stats = _make_mock_iteration_stats()

        result = BaseWorker._stats_serializer((iter_stats, None, None))
        d = json.loads(result)
        assert "kvCacheIterationStats" not in d

    def test_serializer_legacy_2_tuple(self):
        """Legacy 2-tuple without third element should work."""
        iter_stats = _make_mock_iteration_stats()

        result = BaseWorker._stats_serializer((iter_stats, None))
        d = json.loads(result)
        assert "kvCacheIterationStats" not in d

    def test_serializer_attention_dp_rank_tag(self):
        """ADP 4-tuple should carry the supplied attention-DP rank."""
        iter_stats = _make_mock_iteration_stats()

        result = BaseWorker._stats_serializer((iter_stats, None, None, 3))
        d = json.loads(result)
        assert d["attentionDpRank"] == 3

    def test_serializer_none_attention_dp_rank_defaults_zero(self):
        """Fixed-shape 4-tuples use None for non-ADP and serialize as rank 0."""
        iter_stats = _make_mock_iteration_stats()

        result = BaseWorker._stats_serializer((iter_stats, None, None, None))
        d = json.loads(result)
        assert d["attentionDpRank"] == 0

    def test_serializer_8_tuple_emits_new_timing_and_scheduler_mode(self):
        """8-tuple shape with batch-matched gpuForwardTimeMS.

        ``PyExecutor._append_iter_stats`` now emits an 8-tuple carrying the
        per-loop CPU wall (slot 4), the ping-pong GPU forward time (slot 5),
        the per-record schedulerMode tag (slot 6), and the batch-matched GPU
        forward time (slot 7). The serializer must surface each under its
        expected JSON key so /metrics consumers do not need iterLatencyMS for
        FPM wall_time.

        ``prevDeviceStepTimeMS`` is set to None to also guard the first-iter
        case where the ping-pong event pair has no prior measurement: the
        key must be omitted (not serialized as null or 0.0) so consumers can
        distinguish "unavailable" from a real zero.
        """
        iter_stats = _make_mock_iteration_stats()
        result = BaseWorker._stats_serializer(
            (iter_stats, None, None, None, 12.5, None, "overlap", 4.25)
        )
        d = json.loads(result)
        assert d["hostStepTimeMS"] == 12.5
        assert "prevDeviceStepTimeMS" not in d
        assert d["schedulerMode"] == "overlap"
        assert d["gpuForwardTimeMS"] == 4.25

    def test_loop_observation_keeps_its_identity_separate_from_the_batch(self):
        iter_stats = _make_mock_iteration_stats()
        loop = {
            "kind": "loop",
            "per_iter": {
                "iter": 9,
                "loopSequence": 12,
                "globalRank": 4,
                "numFetchedRequestsTotal": 17,
            },
        }
        result = BaseWorker._stats_serializer(
            (iter_stats, None, None, None, 12.5, None, "overlap", 4.25, None, loop)
        )
        data = json.loads(result)
        assert data["executorLoop"] == loop
        assert data["hostStepTimeMS"] == 12.5
        assert data["executorLoop"]["per_iter"]["iter"] == 9
        # Old tuple producers retain their original shape and do not gain fake loops.
        assert "executorLoop" not in json.loads(BaseWorker._stats_serializer((iter_stats, None)))

    def test_record_emits_the_moe_load_balancer_stats(self):
        """The record's MoE load balancer counters serialize as moeLoadBalancerStats.

        None omits the key. The counters are ``BaseMoeLoadBalancer.iteration_stats``.
        """
        iter_stats = _make_mock_iteration_stats()
        counters = {"windows": 3, "installs": 1, "installedLayers": 2}
        result = BaseWorker._stats_serializer(
            IterationStatsRecord(
                iter_stats, scheduler_mode="non_overlap", moe_load_balancer_stats=counters
            )
        )
        assert json.loads(result)["moeLoadBalancerStats"] == counters
        result = BaseWorker._stats_serializer(
            IterationStatsRecord(iter_stats, scheduler_mode="non_overlap")
        )
        assert "moeLoadBalancerStats" not in json.loads(result)

    def test_serializer_with_v2_pool_group_stats(self):
        """KV cache manager V2 stats should include pool group breakdown."""
        iter_stats = _make_mock_iteration_stats()
        by_window = _make_mock_kv_iter_stats(
            window_size=16,
            primary_used=10,
            primary_max=20,
            primary_evictable=2,
            primary_peak_free=12,
            primary_peak_used=15,
            primary_peak_evictable=4,
            secondary_max=8,
            secondary_free=5,
            secondary_used=3,
            secondary_evictable=1,
            secondary_peak_free=6,
            secondary_peak_used=4,
            secondary_peak_evictable=2,
            reused=5,
            full_reused=4,
            partial_reused=1,
            missed=3,
            gen_alloc=2,
        )
        pool_group_stats = _make_mock_kv_iter_stats(
            window_size=16,
            primary_used=10,
            primary_max=20,
            primary_evictable=2,
            primary_peak_free=12,
            primary_peak_used=15,
            primary_peak_evictable=4,
            secondary_max=8,
            secondary_free=5,
            secondary_used=3,
            secondary_evictable=1,
            secondary_peak_free=6,
            secondary_peak_used=4,
            secondary_peak_evictable=2,
            reused=0,
            full_reused=0,
            partial_reused=0,
            missed=0,
            gen_alloc=2,
        )[16]
        life_cycle_stats = _make_mock_kv_iter_stats(
            window_size=16,
            primary_used=0,
            primary_max=0,
            reused=5,
            full_reused=4,
            partial_reused=1,
            missed=3,
            gen_alloc=0,
        )[16]
        kv_iter = KVCacheV2IterationStatsReport(
            by_window,
            {
                7: KVCacheV2PoolGroupIterationStats(
                    pool_group_id=7,
                    slot_size=(2 << 20,),
                    window_sizes=(16, 64),
                    stats=pool_group_stats,
                    life_cycle_ids=(3,),
                    regions=("fp4_mla_latent",),
                )
            },
            {
                3: KVCacheV2LifeCycleIterationStats(
                    life_cycle_id=3,
                    pool_group_id=7,
                    window_size=16,
                    kind="attention",
                    stats=life_cycle_stats,
                    full_reused_blocks_by_level=[1, 1, 0],
                    partial_reused_blocks_by_level=[0, 1, 0],
                    connector_reused_blocks=2,
                    region="fp4_mla_latent",
                ),
                4: KVCacheV2SsmLifeCycleIterationStats(
                    life_cycle_id=4,
                    pool_group_id=8,
                    snapshot_stats=KVCacheV2SsmSnapshotIterationStats(
                        iter_snapshot_lookups=4,
                        iter_snapshot_hits=3,
                        iter_snapshot_misses=1,
                        iter_reused_tokens=96,
                        iter_unreused_tokens=32,
                        iter_aligned_snapshot_hits=2,
                        iter_unaligned_snapshot_hits=1,
                    ),
                ),
            },
            # Cold pool groups use their own numbering, unrelated to the hot id 7 above.
            {
                0: KVCacheV2PoolGroupIterationStats(
                    pool_group_id=0,
                    slot_size=(4 << 20,),
                    window_sizes=(16, 64),
                    stats=pool_group_stats,
                    life_cycle_ids=(3, 4),
                    regions=("fp4_mla_latent",),
                )
            },
            life_cycles={
                3: KVCacheV2LifeCycleDesc(
                    life_cycle_id=3,
                    pool_group_id=7,
                    window_size=16,
                    kind="attention",
                    region="fp4_mla_latent",
                ),
                4: KVCacheV2LifeCycleDesc(
                    life_cycle_id=4, pool_group_id=8, window_size=None, kind="ssm"
                ),
                5: KVCacheV2LifeCycleDesc(
                    life_cycle_id=5,
                    pool_group_id=9,
                    window_size=None,
                    kind="ssm",
                    region="replay_state",
                ),
            },
        )

        result = BaseWorker._stats_serializer((iter_stats, None, kv_iter))
        d = json.loads(result)

        assert d["kvCacheIterationStats"]["16"]["iterReusedBlocks"] == 5
        assert d["kvCacheIterationStats"]["16"]["primaryPeakFreeNumBlocks"] == 12
        assert d["kvCacheIterationStats"]["16"]["primaryPeakUsedNumBlocks"] == 15
        assert d["kvCacheIterationStats"]["16"]["primaryPeakEvictableNumBlocks"] == 4
        # Cold blocks are reported only by the cold pool-group view: a window bucket is keyed by the
        # hot grouping and cold levels group lifecycles independently, so no window owns a cold group.
        assert not [key for key in d["kvCacheIterationStats"]["16"] if key.startswith("secondary")]
        assert "kvCacheIterationStatsByPoolGroup" in d
        pool_group = d["kvCacheIterationStatsByPoolGroup"]["7"]
        assert pool_group["poolGroupId"] == 7
        assert pool_group["slotSize"] == [2 << 20]
        assert pool_group["windowSizes"] == [16, 64]
        # A pool group names the life cycles it holds and the regions among them, so its block
        # counts are attributed by the grouping itself rather than by a window size.
        assert pool_group["lifeCycleIds"] == [3]
        assert pool_group["regions"] == ["fp4_mla_latent"]
        assert pool_group["primaryPeakFreeNumBlocks"] == 12
        assert pool_group["primaryPeakUsedNumBlocks"] == 15
        assert pool_group["primaryPeakEvictableNumBlocks"] == 4
        assert pool_group["iterGenAllocBlocks"] == 2
        assert "iterReusedBlocks" not in pool_group
        assert "iterMissedBlocks" not in pool_group
        assert "iterCacheHitRate" not in pool_group
        # A hot pool group cannot index a cold level, so it reports no cold blocks either.
        assert not [key for key in pool_group if key.startswith("secondary")]

        # The cold view is the sole account of cold blocks, in its own pool-group numbering, and it
        # omits the primary_* and iter* fields that do not apply to a cold group.
        cold_group = d["kvCacheIterationStatsByColdPoolGroup"]["0"]
        assert cold_group["coldPoolGroupId"] == 0
        assert cold_group["slotSize"] == [4 << 20]
        assert cold_group["windowSizes"] == [16, 64]
        assert cold_group["lifeCycleIds"] == [3, 4]
        assert cold_group["regions"] == ["fp4_mla_latent"]
        assert cold_group["secondaryMaxNumBlocks"] == 8
        assert cold_group["secondaryFreeNumBlocks"] == 5
        assert cold_group["secondaryUsedNumBlocks"] == 3
        assert cold_group["secondaryPeakFreeNumBlocks"] == 6
        assert cold_group["secondaryPeakUsedNumBlocks"] == 4
        assert cold_group["secondaryPeakEvictableNumBlocks"] == 2
        assert cold_group["secondaryRetainedCopyNumBlocks"] == 0
        assert not [key for key in cold_group if key.startswith("primary")]
        assert not [key for key in cold_group if key.startswith("iter")]
        assert "kvCacheIterationStatsByLifecycle" in d
        life_cycle = d["kvCacheIterationStatsByLifecycle"]["3"]
        assert life_cycle["lifeCycleId"] == 3
        assert life_cycle["poolGroupId"] == 7
        assert life_cycle["windowSize"] == 16
        assert life_cycle["kind"] == "attention"
        # A region's life cycle is labelled with the region; a layer config's carries no label.
        assert life_cycle["region"] == "fp4_mla_latent"
        assert life_cycle["iterReusedBlocks"] == 5
        assert life_cycle["iterMissedBlocks"] == 3
        assert "iterGenAllocBlocks" not in life_cycle
        # Indexed by cache level, so a deployment with a hot and a cold GPU level reports them
        # separately instead of merging both into one "gpu" bucket.
        assert life_cycle["iterFullReusedBlocksByLevel"] == [1, 1, 0]
        assert life_cycle["iterPartialReusedBlocksByLevel"] == [0, 1, 0]
        # Connector-loaded blocks sit on no cache level: they are the rest of the full reuse.
        assert life_cycle["iterConnectorReusedBlocks"] == 2
        # An SSM life cycle carries no block-level reuse split.
        assert "iterFullReusedBlocksByLevel" not in d["kvCacheIterationStatsByLifecycle"]["4"]
        ssm_life_cycle = d["kvCacheIterationStatsByLifecycle"]["4"]
        assert ssm_life_cycle == {
            "lifeCycleId": 4,
            "poolGroupId": 8,
            "windowSize": None,
            "kind": "ssm",
            "snapshotStats": {
                "iterSnapshotLookups": 4,
                "iterSnapshotHits": 3,
                "iterSnapshotMisses": 1,
                "iterSnapshotHitRate": 0.75,
                "iterReusedTokens": 96,
                "iterUnreusedTokens": 32,
                "iterAlignedSnapshotHits": 2,
                "iterUnalignedSnapshotHits": 1,
            },
        }
        # The descriptors list every life cycle, so a region with no activity in this iteration
        # is still named; the per-lifecycle stats above list only the active ones.
        assert d["kvCacheLifeCycles"] == {
            "3": {
                "lifeCycleId": 3,
                "poolGroupId": 7,
                "windowSize": 16,
                "kind": "attention",
                "region": "fp4_mla_latent",
            },
            "4": {"lifeCycleId": 4, "poolGroupId": 8, "windowSize": None, "kind": "ssm"},
            "5": {
                "lifeCycleId": 5,
                "poolGroupId": 9,
                "windowSize": None,
                "kind": "ssm",
                "region": "replay_state",
            },
        }
        assert "5" not in d["kvCacheIterationStatsByLifecycle"]

    def test_serializer_emits_v2_suspend_resume_counters(self) -> None:
        """V2 suspend/resume (preemption) counts surface as top-level iteration keys.

        Suspend/resume is a per-request, manager-level event, so the counters must
        appear at the top level of the stats dict, not nested inside the per-pool-group
        breakdown. This is the black-box signal a test uses to confirm the V2
        ACTIVE<->SUSPENDED state machine fired (offload/onboard bytes stay 0 on
        suspend, so they are the wrong proxy).
        """
        iter_stats = _make_mock_iteration_stats()
        by_window = _make_mock_kv_iter_stats(window_size=16)
        pool_group_stats = _make_mock_kv_iter_stats(window_size=16)[16]
        kv_iter = KVCacheV2IterationStatsReport(
            by_window,
            {
                0: KVCacheV2PoolGroupIterationStats(
                    pool_group_id=0,
                    slot_size=(2 << 20,),
                    window_sizes=(16,),
                    stats=pool_group_stats,
                )
            },
            suspended_requests=2,
            resumed_requests=1,
            disk_prefetch_blocks=7,
            cached_tokens_by_level=[5, 2, 1],
            cache_level_tiers=["gpu", "host", "disk"],
            connector_cached_tokens=4,
        )

        result = BaseWorker._stats_serializer((iter_stats, None, kv_iter))
        d = json.loads(result)

        assert d["iterSuspendedRequests"] == 2
        assert d["iterResumedRequests"] == 1
        assert d["iterDiskPrefetchBlocks"] == 7
        assert d["iterCachedTokensByLevel"] == [5, 2, 1]
        assert d["kvCacheLevelTiers"] == ["gpu", "host", "disk"]
        assert d["iterConnectorCachedTokens"] == 4
        # Manager-level, not nested inside the per-pool-group breakdown.
        pool_group = d["kvCacheIterationStatsByPoolGroup"]["0"]
        assert "iterSuspendedRequests" not in pool_group
        assert "iterResumedRequests" not in pool_group
