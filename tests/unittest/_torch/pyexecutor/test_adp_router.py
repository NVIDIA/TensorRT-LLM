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

"""Tests for ADP (Attention Data Parallelism) abstractions.

Tests for:
- RankState serialization/deserialization
- ADPRouter interface and DefaultADPRouter
- Piggybacking per-rank iter-stats payloads on the existing ADP allgather
- Strict/relaxed attention-DP request routing while respecting rank capacity
- KV-balanced admission of generation-only requests
"""

import inspect
import json
import random
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

import tensorrt_llm._torch.pyexecutor.scheduler.adp_router as adp_router_module
from tensorrt_llm._torch.pyexecutor.adp_iter_stats import ADPIterStatsBuffer
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import ConversationActivityStats
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.request_utils import get_from_waiting_queue
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    KV_BALANCE_MAX_SKIPPED_ROUNDS,
    KV_BALANCE_WINDOW,
    ADPRouter,
    ConversationAwareADPRouter,
    DefaultADPRouter,
    KVCacheAwareADPRouter,
    RankIterStatsPayload,
    RankState,
    WorkAwareADPRouter,
    _num_input_tokens,
    build_active_requests_for_overlap,
    count_retiring_requests,
    is_retiring_request,
    plan_kv_balanced_admission,
)
from tensorrt_llm._torch.pyexecutor.scheduler.gen_admission_queue import (
    TIER_OLDEST,
    GenAdmissionConfig,
    GenAdmissionWaitingQueue,
)
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import (
    RankKvCacheStats,
    RankMoeLoadBalancerStats,
    RankSchedulingCounters,
    RankSpecDecodingStats,
)
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import PriorityWaitingQueue
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig
from tensorrt_llm.scheduling_params import SchedulingParams

pytestmark = pytest.mark.cpu_only


class _MockRequest(MagicMock):
    """Mock executor Request whose ``num_input_tokens`` mirrors the real binding
    (it equals ``len(input_token_ids)``) instead of an auto-generated child mock,
    so the routers' cheap token-count reads work without setting it per call site.
    """

    @property
    def num_input_tokens(self):
        return len(self.input_token_ids)


def _mock_dist(tp_rank=0, tp_size=1, has_cp_helix=False, has_pp=False):
    """Create a mock Distributed object for testing."""
    dist = MagicMock()
    dist.tp_rank = tp_rank
    dist.tp_size = tp_size
    dist.has_cp_helix = has_cp_helix
    dist.cp_size = 2 if has_cp_helix else 1
    dist.mapping.has_pp.return_value = has_pp
    return dist


def _as_state_payload(values):
    """Mirror one row of the int64 array returned by tp_allgather_int64."""
    return np.asarray(values, dtype=np.int64)


def _cp_rank_row(
    requests: int = 0,
    tokens: int = 0,
    pending: int = 0,
    releases: tuple[tuple[int, int | None], ...] = (),
    retiring: int = 0,
    holds: int = 0,
) -> list[int]:
    fits_inline = len(releases) <= 32 and all(
        0 <= request_id < 1 << 63 and (parent is None or 0 <= parent < 1 << 63)
        for request_id, parent in releases
    )
    values = [
        value
        for request_id, parent in releases
        if fits_inline
        for value in (request_id, -1 if parent is None else parent)
    ]
    values.extend([0, -1] * (32 - len(values) // 2))
    return [
        requests,
        tokens,
        retiring,
        pending,
        len(releases) if fits_inline else -1,
        *values,
        holds,
    ]


def _assert_allgathered_state(dist, expected_values):
    dist.tp_allgather_int64.assert_called_once()
    (payload,) = dist.tp_allgather_int64.call_args.args
    assert list(payload) == list(expected_values)


def create_mock_request_with_py_schedule_params(
    attention_dp_rank=None,
    attention_dp_relax=False,
    *,
    input_token_ids: list[int] | None = None,
) -> _MockRequest:
    mock_request = _MockRequest()
    if attention_dp_rank is not None:
        mock_schedule_params = Mock()
        mock_schedule_params.attention_dp_rank = attention_dp_rank
        mock_schedule_params.attention_dp_relax = attention_dp_relax
        mock_schedule_params.configure_mock(
            attention_dp_rank=attention_dp_rank,
            attention_dp_relax=attention_dp_relax,
        )
        mock_request.py_scheduling_params = mock_schedule_params
    else:
        mock_request.py_scheduling_params = None
    mock_request.py_conversation_params = None
    mock_request.input_token_ids = [1, 2, 3] if input_token_ids is None else input_token_ids
    return mock_request


def _make_request_item(req_id, num_tokens=10, target_dp_rank=None, attention_dp_relax=True):
    """Create a mock RequestQueueItem for testing."""
    item = MagicMock()
    item.id = req_id
    item.child_req_ids = None
    item.num_input_tokens = None
    scheduling_params = MagicMock()
    scheduling_params.attention_dp_rank = target_dp_rank
    scheduling_params.attention_dp_relax = attention_dp_relax
    item.request = _MockRequest()
    item.request.py_scheduling_params = scheduling_params
    item.request.py_conversation_params = None
    item.request.input_token_ids = list(range(num_tokens))
    return item


def append_to_waiting_queue(waiting_queue, rank, attention_dp_relax):
    req_id = len(waiting_queue)
    waiting_queue.add_request(
        RequestQueueItem(
            req_id,
            create_mock_request_with_py_schedule_params(
                attention_dp_rank=rank,
                attention_dp_relax=attention_dp_relax,
            ),
        )
    )


def _assign(
    all_ranks_num_active_requests,
    all_ranks_num_active_tokens,
    new_requests,
    max_num_active_requests,
):
    """Helper: call DefaultADPRouter.route_requests with flat-list args."""
    tp_size = len(all_ranks_num_active_requests)
    states = [
        RankState(
            rank=i,
            num_active_requests=all_ranks_num_active_requests[i],
            num_active_tokens=all_ranks_num_active_tokens[i],
        )
        for i in range(tp_size)
    ]
    dist = _mock_dist(tp_size=tp_size)
    return DefaultADPRouter(dist=dist).route_requests(states, new_requests, max_num_active_requests)


@pytest.fixture
def attention_dp_config():
    return {"tp_size": 4, "max_num_active_requests": 8}


@pytest.fixture
def all_ranks_num_active_requests():
    return [2, 1, 3, 0]


@pytest.fixture
def all_ranks_num_active_tokens():
    return [10, 5, 15, 8]


def _retiring_request(prompt_len=100):
    """Active request that has produced its final token (state 14)."""
    return Mock(
        py_orig_prompt_len=prompt_len,
        cached_tokens=0,
        state=LlmRequestState.GENERATION_TO_COMPLETE,
    )


class TestBuildActiveRequestsForOverlap:
    def test_empty(self):
        assert build_active_requests_for_overlap([]) == []
        assert count_retiring_requests([]) == 0

    def test_drops_generation_to_complete(self):
        reqs = [_retiring_request(), _retiring_request(), _retiring_request()]
        assert build_active_requests_for_overlap(reqs) == []
        assert count_retiring_requests(reqs) == 3

    @pytest.mark.parametrize(
        "state",
        [
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_IN_PROGRESS,
            LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
            LlmRequestState.DISAGG_GENERATION_INIT,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_TRANS_ERROR,
        ],
    )
    def test_other_states_still_count_as_load(self, state):
        req = Mock(state=state)
        assert is_retiring_request(req) is False
        assert build_active_requests_for_overlap([req]) == [req]
        assert count_retiring_requests([req]) == 0

    def test_mixed_preserves_order_of_survivors(self):
        keep_a = Mock(state=LlmRequestState.GENERATION_IN_PROGRESS)
        keep_b = Mock(state=LlmRequestState.DISAGG_GENERATION_INIT)
        reqs = [keep_a, _retiring_request(), keep_b, _retiring_request()]
        assert build_active_requests_for_overlap(reqs) == [keep_a, keep_b]
        assert count_retiring_requests(reqs) == 2

    def test_returns_a_new_list(self):
        reqs = [Mock(state=LlmRequestState.GENERATION_IN_PROGRESS)]
        filtered = build_active_requests_for_overlap(reqs)
        assert filtered is not reqs
        filtered.clear()
        assert len(reqs) == 1

    def test_bare_mock_is_not_retiring(self):
        req = Mock(py_orig_prompt_len=10)
        assert build_active_requests_for_overlap([req]) == [req]
        assert count_retiring_requests([req]) == 0


class TestRankState:
    @pytest.mark.parametrize("outcomes", [None, (13, 2, 3)])
    @pytest.mark.parametrize("activity", [None, ConversationActivityStats(3, 1, 0, 2, 9, 0, 1, 4)])
    def test_rank_observations_roundtrip(self, outcomes, activity):
        payload = RankIterStatsPayload(
            kv_cache_stats=RankKvCacheStats(20, 12, 8, 16, 10, 4, 6, 2, 0.75),
            scheduling_counters=RankSchedulingCounters(num_deferred_gen_receives=3),
            has_pending_work=True,
            num_queued_context_requests=2,
            kv_transfer_outcomes=outcomes,
            conversation_activity=activity,
        )
        state = RankState(rank=2, iter_stats=payload, num_connector_transfers=5)
        for include_load in (False, True):
            assert RankState.deserialize(state.serialize(include_load)) == state
        wire = payload.serialize(include_kv_cache_load=True)
        with pytest.raises(ValueError):
            RankIterStatsPayload.deserialize(wire[:-1])
        if activity is not None:
            wire[-4] = 2  # The 1h completeness field must be boolean.
            with pytest.raises(ValueError):
                RankIterStatsPayload.deserialize(wire)

    # RankState is the wire payload shared across attention-DP ranks. Keep its
    # serialization stable because iter-stats now ride on the same allgather.
    def test_creation(self):
        state = RankState(rank=0, num_active_requests=5, num_active_tokens=100)
        assert state.rank == 0
        assert state.num_active_requests == 5
        assert state.num_active_tokens == 100

    def test_serialize(self) -> None:
        state = RankState(rank=0, num_active_requests=5, num_active_tokens=100)
        # rank, active, tokens, retiring, pending_new, the iter-stats payload, then the
        # forward work (context, generation), connector counters and pending releases
        assert state.serialize() == [
            0,
            5,
            100,
            0,
            0,
            *RankIterStatsPayload().serialize(),
            0,
            0,
            0,
            0,
            -1,
        ]

    def test_deserialize(self):
        state = RankState.deserialize(data=[2, 3, 50])
        assert state.rank == 2
        assert state.num_active_requests == 3
        assert state.num_active_tokens == 50
        assert state.num_pending_new_requests == 0

    def test_roundtrip(self):
        original = RankState(
            rank=1, num_active_requests=10, num_active_tokens=200, num_pending_new_requests=7
        )
        restored = RankState.deserialize(data=original.serialize())
        assert original == restored
        assert restored.num_pending_new_requests == 7

    def test_roundtrip_with_retiring_requests(self):
        original = RankState(
            rank=1,
            num_active_requests=10,
            num_active_tokens=200,
            num_retiring_requests=3,
        )
        restored = RankState.deserialize(data=original.serialize())
        assert original == restored
        assert restored.num_retiring_requests == 3

    def test_pending_request_id_release_roundtrip(self) -> None:
        state = RankState(rank=1, num_pending_request_id_releases=2)
        assert RankState.deserialize(state.serialize()) == state

    @pytest.mark.parametrize(
        "wire,has_pending_work",
        [
            ([2, 1, 3, 1, 4, 0, -1, 0, 0, 0, 0, 0, 0, 0, 2, 3, 1, 1], False),
            (
                [
                    2,
                    1,
                    3,
                    1,
                    4,
                    -4,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    7,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    2,
                    3,
                    1,
                    1,
                ],
                True,
            ),
        ],
    )
    def test_decodes_prior_rank_state_messages(
        self, wire: list[int], has_pending_work: bool
    ) -> None:
        """Payloads without the pending-release trailer remain readable."""
        expected = RankState(
            rank=2,
            num_active_requests=1,
            num_active_tokens=3,
            num_retiring_requests=1,
            num_pending_new_requests=4,
            iter_stats=(
                RankIterStatsPayload(has_iter_stats=1, iter_stats_iter=7, has_pending_work=True)
                if has_pending_work
                else RankIterStatsPayload()
            ),
            num_context_requests=2,
            num_generation_requests=3,
            num_connector_transfers=1,
            connector_poll_failed=True,
        )
        assert RankState.deserialize(wire) == expected

    @pytest.mark.parametrize("packed", [False, True])
    def test_pending_request_id_release_reaches_adp_rank_state(self, packed: bool) -> None:
        dist = _mock_dist(tp_rank=1, tp_size=2)
        router = DefaultADPRouter(dist=dist)
        if packed:
            dist.allgather_ints.side_effect = lambda payload: [payload]
            states, extras = router.gather_all_rank_states_with_extras(
                [], [0, 0, 0], num_pending_request_id_releases=1
            )
            assert extras == [[0, 0, 0]]
        else:
            dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
            states = router.gather_all_rank_states([], num_pending_request_id_releases=1)
        assert states[0].num_pending_request_id_releases == 1

    def test_defaults(self):
        state = RankState(rank=0)
        assert state.num_active_requests == 0
        assert state.num_active_tokens == 0
        assert state.num_retiring_requests == 0
        assert state.num_pending_new_requests == 0
        assert state.iter_stats.has_iter_stats == 0
        assert state.iter_stats.iter_stats_iter == -1

    def test_copy_iter_stats_from_clones_payload(self):
        state = RankState(rank=0)
        payload = RankIterStatsPayload(has_iter_stats=1, iter_stats_iter=7)

        state.copy_iter_stats_from(payload)

        assert state.iter_stats == payload
        assert state.iter_stats is not payload

    @pytest.mark.parametrize("include_kv_cache_load", [False, True])
    @pytest.mark.parametrize("cache_presence", [(True, False), (False, True), (True, True)])
    def test_kv_snapshot_roundtrip_preserves_tail(
        self, include_kv_cache_load: bool, cache_presence: tuple[bool, bool]
    ) -> None:
        """Preserve snapshots, optional load telemetry and all routing tail fields."""
        primary = RankKvCacheStats(100, 80, 20, 16, 40, 30, 7, 5, 0.375)
        # A measured all-zero cache is different from an absent snapshot.
        cross = RankKvCacheStats(0, 0, 0, 0, 0, 0, 0, 0, 0.0)
        payload = RankIterStatsPayload(
            has_iter_stats=1,
            iter_stats_iter=9,
            num_gen_requests=5,
            kv_used_blocks=22 if include_kv_cache_load else -1,
            kv_total_blocks=200 if include_kv_cache_load else -1,
            kv_load_timestamp_ns=123 if include_kv_cache_load else 0,
            kv_cache_stats=primary if cache_presence[0] else None,
            cross_kv_cache_stats=cross if cache_presence[1] else None,
        )
        state = RankState(
            rank=1,
            num_active_requests=7,
            num_active_tokens=321,
            num_retiring_requests=2,
            iter_stats=payload,
            num_context_requests=3,
            num_generation_requests=4,
            num_connector_transfers=6,
            connector_poll_failed=True,
        )

        assert RankIterStatsPayload.deserialize(payload.serialize(include_kv_cache_load)) == payload
        assert RankState.deserialize(state.serialize(include_kv_cache_load)) == state

    @pytest.mark.parametrize(
        "include_kv_cache_load,with_snapshots,has_pending_work",
        [(False, False, False), (True, False, True), (False, True, True), (True, True, False)],
    )
    def test_queued_stats_roundtrip_preserves_routing_tail(
        self,
        include_kv_cache_load: bool,
        with_snapshots: bool,
        has_pending_work: bool,
    ) -> None:
        payload = RankIterStatsPayload(
            has_iter_stats=1,
            iter_stats_iter=9,
            num_queued_context_requests=2,
            num_queued_ctx_tokens=300,
            num_queued_gen_requests=1,
            num_queued_gen_kv_tokens=400,
            has_pending_work=has_pending_work,
            kv_cache_stats=(
                RankKvCacheStats(10, 8, 2, 16, 3, 2, 1, 1, 0.5) if with_snapshots else None
            ),
            # The queued fields follow every snapshot in the frame.
            scheduling_counters=(
                RankSchedulingCounters(1, 2, 3, 4, 5.5, 6, 7, 8, 9) if with_snapshots else None
            ),
        )
        state = RankState(
            rank=1,
            iter_stats=payload,
            num_connector_transfers=7,
            connector_poll_failed=True,
        )
        wire = state.serialize(include_kv_cache_load)
        assert wire[5] == -4  # Payload version follows the five-field rank prefix.
        assert RankState.deserialize(wire) == state
        assert RankState.deserialize(wire[:-1]) == state
        with pytest.raises(ValueError, match="four trailing fields"):
            RankState.deserialize(wire[:-2])

    @pytest.mark.parametrize("include_kv_cache_load", [False, True])
    def test_pending_work_roundtrip_without_sampled_stats(
        self,
        include_kv_cache_load: bool,
    ) -> None:
        payload = RankIterStatsPayload(has_pending_work=True)
        state = RankState(rank=1, iter_stats=payload, num_connector_transfers=7)
        wire = state.serialize(include_kv_cache_load)
        assert wire[5] == -4  # Payload version follows the five-field rank prefix.
        assert RankState.deserialize(wire) == state
        assert not RankState.deserialize(wire).iter_stats.has_iter_stats

    def test_snapshot_wire_schema_is_stable(self) -> None:
        """Pin field order and the complete versioned frame independently of roundtrips."""
        assert RankSpecDecodingStats._fields == (
            "num_draft_tokens",
            "num_accepted_tokens",
            "num_requests_with_draft_tokens",
        )
        assert RankKvCacheStats._fields == (
            "max_num_blocks",
            "free_num_blocks",
            "used_num_blocks",
            "tokens_per_block",
            "alloc_total_blocks",
            "alloc_new_blocks",
            "reused_blocks",
            "missed_blocks",
            "cache_hit_rate",
            "host_slab_bytes",
            "num_page_table_reuses",
            "num_page_table_row_updates",
            "num_page_table_full_builds",
            "page_table_full_build_ms",
        )
        state = RankState(
            rank=1,
            num_active_requests=7,
            num_active_tokens=321,
            num_retiring_requests=2,
            iter_stats=RankIterStatsPayload(
                has_iter_stats=1,
                iter_stats_iter=9,
                num_context_requests=2,
                num_ctx_tokens=33,
                num_ctx_kv_tokens=44,
                num_gen_requests=5,
                num_gen_kv_tokens=66,
                num_paused_requests=7,
                num_paused_kv_tokens=88,
                kv_used_blocks=22,
                kv_total_blocks=200,
                kv_load_timestamp_ns=123,
                kv_cache_stats=RankKvCacheStats(100, 80, 20, 16, 40, 30, 7, 5, 0.375),
                cross_kv_cache_stats=RankKvCacheStats(60, 45, 15, 32, 25, 18, 4, 3, 0.25),
                specdec_stats=RankSpecDecodingStats(15, 9, 5),
            ),
            num_context_requests=3,
            num_generation_requests=4,
            num_connector_transfers=6,
            connector_poll_failed=True,
        )
        expected = [
            1,
            7,
            321,
            2,
            0,  # Rank state prefix.
            -3,
            1,
            1,
            1,
            1,
            0,  # Version and load/primary/cross/speculative-decoding/counters presence flags.
            1,
            9,
            2,
            33,
            44,
            5,
            66,
            7,
            88,  # Iteration scalars.
            22,
            200,
            123,  # Routing load telemetry.
            100,
            80,
            20,
            16,
            40,
            30,
            7,
            5,
            0.375,
            0,
            0,
            0,
            0,
            0.0,  # Primary KV snapshot.
            60,
            45,
            15,
            32,
            25,
            18,
            4,
            3,
            0.25,
            0,
            0,
            0,
            0,
            0.0,  # Cross KV snapshot.
            15,
            9,
            5,  # Speculative-decoding snapshot.
            3,
            4,
            6,
            1,  # Scheduling and connector tail.
            -1,
        ]

        assert state.serialize(include_kv_cache_load=True) == expected
        assert RankState.deserialize(expected) == state

    def test_kv_snapshot_invalid_framing_is_rejected(self) -> None:
        """Reject incomplete snapshots instead of consuming routing fields as KV values."""
        state = RankState(
            rank=0,
            iter_stats=RankIterStatsPayload(
                has_iter_stats=1,
                iter_stats_iter=9,
                kv_cache_stats=RankKvCacheStats(10, 8, 2, 16, 3, 2, 1, 1, 0.5),
            ),
        )
        wire = state.serialize()
        for invalid in (wire[:-2], [*wire, 0]):
            with pytest.raises(ValueError, match="four trailing fields"):
                RankState.deserialize(invalid)
        wire[6] = 2  # The routing-load presence flag must be 0 or 1.
        with pytest.raises(ValueError, match="header"):
            RankState.deserialize(wire)
        with pytest.raises(ValueError, match="requires"):
            RankIterStatsPayload.deserialize(state.iter_stats.serialize()[:-1])

    @pytest.mark.parametrize("include_kv_cache_load", [False, True])
    @pytest.mark.parametrize("include_kv_cache_stats", [False, True])
    def test_specdec_snapshot_roundtrip_preserves_tail(
        self, include_kv_cache_load: bool, include_kv_cache_stats: bool
    ) -> None:
        """Carry rank-local speculative-decoding counters with or without a KV snapshot."""
        payload = RankIterStatsPayload(
            has_iter_stats=1,
            iter_stats_iter=7,
            num_context_requests=2,
            num_gen_requests=5,
            kv_used_blocks=4 if include_kv_cache_load else -1,
            kv_total_blocks=10 if include_kv_cache_load else -1,
            kv_load_timestamp_ns=123 if include_kv_cache_load else 0,
            kv_cache_stats=(
                RankKvCacheStats(10, 8, 2, 16, 3, 2, 1, 1, 0.5) if include_kv_cache_stats else None
            ),
            specdec_stats=RankSpecDecodingStats(15, 9, 5),
        )
        state = RankState(
            rank=2,
            num_active_requests=7,
            num_active_tokens=100,
            num_retiring_requests=1,
            iter_stats=payload,
            num_context_requests=2,
            num_generation_requests=5,
            num_connector_transfers=3,
            connector_poll_failed=True,
        )

        assert RankIterStatsPayload.deserialize(payload.serialize(include_kv_cache_load)) == payload
        assert RankState.deserialize(state.serialize(include_kv_cache_load)) == state
        # Zero counters are a measurement and stay distinct from an absent snapshot.
        idle = replace(payload, specdec_stats=RankSpecDecodingStats(0, 0, 0))
        assert RankIterStatsPayload.deserialize(idle.serialize(include_kv_cache_load)) == idle


class TestDefaultADPRouter:
    # Router tests model strict placement, relaxed placement, and capacity
    # handling so ADP ranks report consistent load and iter-stats state.
    def test_interface_compliance(self):
        router = DefaultADPRouter(dist=_mock_dist())
        assert isinstance(router, ADPRouter)

    def test_empty_requests(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        result, expected = router.route_requests(states, [], max_num_active_requests=10)
        assert result == {0: [], 1: []}
        assert expected >= 0

    def test_balanced_distribution(self):
        dist = _mock_dist()
        router = DefaultADPRouter(dist=dist)
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        reqs = [_make_request_item(i, num_tokens=10) for i in range(4)]
        router.gather_prefix_matches(reqs)
        dist.tp_allgather.assert_not_called()
        result, _ = router.route_requests(states, reqs, max_num_active_requests=10)
        total_assigned = sum(len(v) for v in result.values())
        assert total_assigned == 4
        assert abs(len(result[0]) - len(result[1])) <= 1

    def test_target_dp_rank_respected(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req = _make_request_item(1, target_dp_rank=1, attention_dp_relax=False)
        result, _ = router.route_requests(states, [req], max_num_active_requests=10)
        assert len(result[1]) == 1
        assert result[1][0].id == 1

    def test_target_dp_rank_at_capacity_falls_through(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=2, num_active_tokens=20),
        ]
        req = _make_request_item(1, target_dp_rank=1, attention_dp_relax=False)
        result, _ = router.route_requests(states, [req], max_num_active_requests=2)
        assert len(result[0]) == 1
        assert len(result[1]) == 0

    def test_default_attention_dp_relax_is_relaxed(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req_relax = _make_request_item(1, target_dp_rank=0)
        req_relax.request.py_scheduling_params = SchedulingParams(attention_dp_rank=0)
        req_strict = _make_request_item(2, target_dp_rank=0, attention_dp_relax=False)

        result, _ = router.route_requests(
            states, [req_relax, req_strict], max_num_active_requests=1
        )

        assert result[0] == [req_strict]
        assert req_relax in result[1]

    def test_favors_less_loaded_rank(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [
            RankState(rank=0, num_active_requests=3, num_active_tokens=300),
            RankState(rank=1, num_active_requests=1, num_active_tokens=100),
        ]
        reqs = [_make_request_item(i, num_tokens=50) for i in range(4)]
        result, _ = router.route_requests(states, reqs, max_num_active_requests=10)
        assert len(result[1]) >= len(result[0])
        assert sum(len(v) for v in result.values()) == 4

    def test_single_rank(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [RankState(rank=0, num_active_requests=0, num_active_tokens=0)]
        reqs = [_make_request_item(i) for i in range(5)]
        result, expected = router.route_requests(states, reqs, max_num_active_requests=10)
        assert len(result[0]) == 5
        assert expected == 5

    def test_four_ranks(self):
        router = DefaultADPRouter(dist=_mock_dist())
        states = [RankState(rank=i, num_active_requests=0, num_active_tokens=0) for i in range(4)]
        reqs = [_make_request_item(i, num_tokens=10) for i in range(8)]
        result, _ = router.route_requests(states, reqs, max_num_active_requests=10)
        total = sum(len(v) for v in result.values())
        assert total == 8
        for rank_reqs in result.values():
            assert len(rank_reqs) == 2

    def test_create_rank_state_default(self):
        dist = _mock_dist(tp_rank=0, has_cp_helix=False)
        router = DefaultADPRouter(dist=dist)
        req1 = Mock(py_orig_prompt_len=100)
        req2 = Mock(py_orig_prompt_len=200)
        state = router.create_rank_state(active_requests=[req1, req2], new_requests=[])
        assert state.rank == 0
        assert state.num_active_requests == 2
        assert state.num_active_tokens == 300

    def test_create_rank_state_does_not_filter_retiring_itself(self):
        dist = _mock_dist(tp_rank=0, has_cp_helix=False)
        router = DefaultADPRouter(dist=dist)
        active = [
            Mock(py_orig_prompt_len=100, state=LlmRequestState.GENERATION_IN_PROGRESS),
            _retiring_request(prompt_len=200),
        ]
        state = router.create_rank_state(active_requests=active, new_requests=[])
        assert state.num_active_requests == 2
        assert state.num_active_tokens == 300

    def test_gather_all_rank_states_excludes_retiring(self):
        dist = _mock_dist(tp_rank=0, has_cp_helix=False)
        router = DefaultADPRouter(dist=dist, has_seq_slot_headroom=True)
        active = [
            Mock(py_orig_prompt_len=100, state=LlmRequestState.GENERATION_IN_PROGRESS),
            _retiring_request(prompt_len=200),
            _retiring_request(prompt_len=300),
        ]
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states(active_requests=active)

        assert len(states) == 1
        assert states[0].num_active_requests == 1
        assert states[0].num_retiring_requests == 2
        assert states[0].num_active_tokens == 100
        assert len(active) == 3

    def test_gather_all_rank_states_reports_zero_when_all_retiring(self):
        dist = _mock_dist(tp_rank=0, has_cp_helix=False)
        router = DefaultADPRouter(dist=dist, has_seq_slot_headroom=True)
        active = [_retiring_request(), _retiring_request()]
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states(active_requests=active)

        assert states[0].num_active_requests == 0
        assert states[0].num_active_tokens == 0
        assert states[0].num_retiring_requests == 2

    def test_gather_all_rank_states_keeps_retiring_without_headroom(self):
        dist = _mock_dist(tp_rank=0, has_cp_helix=False, has_pp=True)
        router = DefaultADPRouter(dist=dist, has_seq_slot_headroom=False)
        assert router.exclude_retiring_requests is False
        active = [
            Mock(py_orig_prompt_len=100, state=LlmRequestState.GENERATION_IN_PROGRESS),
            _retiring_request(prompt_len=200),
            _retiring_request(prompt_len=300),
        ]
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states(active_requests=active)

        assert states[0].num_active_requests == 3
        assert states[0].num_retiring_requests == 0
        assert states[0].num_active_tokens == 600

    def test_exclude_retiring_requests_follows_the_seat_pool_headroom(self):
        for has_pp in (False, True):
            dist = _mock_dist(has_pp=has_pp)
            assert (
                DefaultADPRouter(dist=dist, has_seq_slot_headroom=True).exclude_retiring_requests
                is True
            )
            assert (
                DefaultADPRouter(dist=dist, has_seq_slot_headroom=False).exclude_retiring_requests
                is False
            )

    def test_router_factory_requires_the_headroom_flag(self):
        params = inspect.signature(ADPRouter.create).parameters
        assert params["has_seq_slot_headroom"].default is inspect.Parameter.empty

    def test_router_constructors_default_to_no_headroom(self):
        for cls in (
            DefaultADPRouter,
            ConversationAwareADPRouter,
            KVCacheAwareADPRouter,
            WorkAwareADPRouter,
        ):
            default = inspect.signature(cls.__init__).parameters["has_seq_slot_headroom"].default
            assert default is False, cls.__name__

    @pytest.mark.parametrize("has_seq_slot_headroom", [True, False])
    def test_router_factory_propagates_the_headroom_flag(self, has_seq_slot_headroom):
        dist = _mock_dist(tp_size=2)
        mgr = Mock(enable_block_reuse=True)
        configs = [
            None,
            Mock(
                kv_cache_routing_conversation_affinity=False,
                enable_kv_cache_aware_routing=True,
                kv_cache_routing_load_balance_weight=1.0,
                kv_cache_routing_match_rate_threshold=0.1,
                kv_cache_routing_fair_share_multiplier=2.0,
                kv_cache_routing_cold_start_warmup=False,
                kv_cache_routing_account_for_in_transfer=False,
            ),
            Mock(
                kv_cache_routing_conversation_affinity=True,
                kv_cache_routing_max_sessions=1 << 16,
                kv_cache_routing_fair_share_multiplier=2.0,
                kv_cache_routing_new_conv_placement="round_robin",
            ),
            Mock(
                kv_cache_routing_conversation_affinity=False,
                enable_kv_cache_aware_routing=False,
                enable_work_aware_routing=True,
            ),
        ]
        built = set()
        for attention_dp_config in configs:
            router = ADPRouter.create(
                dist=dist,
                has_seq_slot_headroom=has_seq_slot_headroom,
                kv_cache_manager=mgr,
                attention_dp_config=attention_dp_config,
                kv_connector_manager=Mock(capacity_only=False, shares_prefixes_across_ranks=True),
            )
            built.add(type(router).__name__)
            assert router.exclude_retiring_requests is has_seq_slot_headroom
        # Anti-vacuity: the four configs must actually reach four branches.
        assert built == {
            "DefaultADPRouter",
            "KVCacheAwareADPRouter",
            "ConversationAwareADPRouter",
            "WorkAwareADPRouter",
        }

    def test_router_factory_uses_default_router_for_kv_cache_aware_routing_under_helix(self):
        attention_dp_config = Mock(
            kv_cache_routing_conversation_affinity=False,
            enable_kv_cache_aware_routing=True,
        )

        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2, has_cp_helix=True),
            has_seq_slot_headroom=False,
            kv_cache_manager=Mock(enable_block_reuse=True),
            attention_dp_config=attention_dp_config,
        )

        assert type(router) is DefaultADPRouter

    def test_create_rank_state_cp_helix(self):
        dist = _mock_dist(tp_rank=1, has_cp_helix=True)
        router = DefaultADPRouter(dist=dist)
        req1 = Mock(total_input_len_cp=150)
        req2 = Mock(total_input_len_cp=250)
        state = router.create_rank_state(active_requests=[req1, req2], new_requests=[])
        assert state.rank == 1
        assert state.num_active_requests == 2
        assert state.num_active_tokens == 400

    def test_gather_all_rank_states(self):
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=False)
        # Short (older-format) payloads exercise deserialize's trailing-default fill.
        dist.tp_allgather_int64.return_value = [
            _as_state_payload([0, 1, 10]),
            _as_state_payload([1, 2, 20]),
        ]
        router = DefaultADPRouter(dist=dist)
        req = Mock(py_orig_prompt_len=10)
        states = router.gather_all_rank_states([req])
        assert len(states) == 2
        assert states[0] == RankState(rank=0, num_active_requests=1, num_active_tokens=10)
        assert states[1] == RankState(rank=1, num_active_requests=2, num_active_tokens=20)
        _assert_allgathered_state(
            dist, RankState(rank=0, num_active_requests=1, num_active_tokens=10).serialize()
        )

    @pytest.mark.parametrize("include_kv_cache_load", [False, True])
    def test_gather_all_rank_states_piggybacks_iter_stats(
        self, include_kv_cache_load: bool
    ) -> None:
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=False)
        pending = RankIterStatsPayload(
            has_iter_stats=1,
            iter_stats_iter=7,
            num_context_requests=2,
            num_ctx_tokens=128,
            num_ctx_kv_tokens=16,
            num_gen_requests=3,
            num_gen_kv_tokens=1024,
            num_paused_requests=1,
            num_paused_kv_tokens=256,
            kv_used_blocks=4 if include_kv_cache_load else -1,
            kv_total_blocks=10 if include_kv_cache_load else -1,
            kv_load_timestamp_ns=123 if include_kv_cache_load else 0,
        )
        expected_local = RankState(
            rank=0,
            num_active_requests=1,
            num_active_tokens=10,
            iter_stats=pending,
            num_context_requests=2,
            num_generation_requests=3,
            num_connector_transfers=5,
            connector_poll_failed=True,
        )
        rank1 = RankState(rank=1, num_active_requests=2, num_active_tokens=20)
        dist.tp_allgather_int64.return_value = [
            _as_state_payload(expected_local.serialize(include_kv_cache_load)),
            _as_state_payload(rank1.serialize(include_kv_cache_load)),
        ]

        router = DefaultADPRouter(dist=dist)
        req = Mock(py_orig_prompt_len=10)
        states = router.gather_all_rank_states(
            [req],
            iter_stats_payload=pending,
            forward_work=(2, 3),
            num_connector_transfers=5,
            connector_poll_failed=True,
            include_kv_cache_load=include_kv_cache_load,
        )

        assert states[0] == expected_local
        assert states[1] == rank1
        _assert_allgathered_state(dist, expected_local.serialize(include_kv_cache_load))

    @pytest.mark.parametrize(
        "num_connector_transfers,connector_poll_failed", [(0, False), (3, True)]
    )
    def test_gather_all_rank_states_takes_max_load_across_helix_cp(
        self, num_connector_transfers: int, connector_poll_failed: bool
    ) -> None:
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=True)
        # One row per CP rank: [num_active_requests, num_active_tokens] of this
        # DP rank. The peer CP rank still holds a 20-token request that this CP
        # rank already retired.
        dist.cp_allgather_int64.return_value = np.array([_cp_rank_row(1, 10), _cp_rank_row(2, 30)])
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
        router = DefaultADPRouter(dist=dist)

        [state] = router.gather_all_rank_states(
            [Mock(total_input_len_cp=10)],
            num_connector_transfers=num_connector_transfers,
            connector_poll_failed=connector_poll_failed,
        )

        dist.cp_allgather_int64.assert_called_once_with(_cp_rank_row(1, 10))
        assert state == RankState(
            rank=0,
            num_active_requests=2,
            num_active_tokens=30,
            num_connector_transfers=num_connector_transfers,
            connector_poll_failed=connector_poll_failed,
        )

    def test_gather_all_rank_states_skips_cp_gather_without_helix(self):
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=False)
        dist.tp_allgather_int64.return_value = [
            _as_state_payload([0, 1, 10]),
            _as_state_payload([1, 2, 20]),
        ]
        router = DefaultADPRouter(dist=dist)

        router.gather_all_rank_states([Mock(py_orig_prompt_len=10)])

        dist.cp_allgather_int64.assert_not_called()

    @pytest.mark.parametrize("has_cp_helix", [False, True])
    def test_pending_retirement_uses_the_same_intake_choice_across_cp(
        self, has_cp_helix: bool
    ) -> None:
        pending_by_group = []
        for cp_rank in range(2):
            group = []
            for dp_rank in range(2):
                dist = _mock_dist(tp_rank=dp_rank, tp_size=2, has_cp_helix=has_cp_helix)
                dist.cp_size = 2
                dist.cp_allgather_int64.return_value = np.array(
                    [_cp_rank_row(), _cp_rank_row(pending=int(dp_rank == 1))]
                )
                dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
                [state] = DefaultADPRouter(dist=dist).gather_all_rank_states(
                    [], num_pending_request_id_releases=int(dp_rank == 1 and cp_rank == 1)
                )
                group.append(state.num_pending_request_id_releases)
            pending_by_group.append(group)

        assert pending_by_group == [[0, 1], [0, 1]]

    @pytest.mark.parametrize("has_cp_helix", [False, True])
    def test_cp_held_lane_shares_retiring_work_without_retirement_vote(
        self, has_cp_helix: bool
    ) -> None:
        for cp_rank in range(2):
            dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=has_cp_helix)
            dist.cp_size = 2
            dist.cp_allgather_int64.return_value = np.array(
                [_cp_rank_row(), _cp_rank_row(retiring=1, holds=1)]
            )
            dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

            [state] = DefaultADPRouter(dist=dist).gather_all_rank_states(
                [], num_retiring_request_id_holds=int(cp_rank == 1)
            )

            dist.cp_allgather_int64.assert_called_once_with(
                _cp_rank_row(retiring=int(cp_rank == 1), holds=int(cp_rank == 1))
            )
            assert state.num_retiring_requests == 1
            assert RankState.deserialize(state.serialize()).num_retiring_requests == 1
            assert state.num_pending_request_id_releases == 0

    def test_cp_hold_keeps_real_retirement_visible_across_replicas(self) -> None:
        for cp_rank in range(2):
            dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=True)
            dist.cp_size = 2
            dist.cp_allgather_int64.return_value = np.asarray(
                [_cp_rank_row(retiring=1), _cp_rank_row(retiring=1, holds=1)]
            )
            dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
            active = [_retiring_request()] if cp_rank == 0 else []

            [state] = DefaultADPRouter(
                dist=dist, has_seq_slot_headroom=True
            ).gather_all_rank_states(active, num_retiring_request_id_holds=int(cp_rank == 1))

            assert state.num_retiring_requests == 2
            assert RankState.deserialize(state.serialize()).num_retiring_requests == 2

    @pytest.mark.parametrize("helix", [False, True])
    def test_cp_retirements_share_load_exchange_without_an_object_gather(self, helix):
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=helix)
        dist.cp_size = 2
        local = ((1 << 40, None),)
        remote = ((1 << 40, 0),)
        dist.cp_allgather_int64.side_effect = lambda row: np.asarray(
            [row, _cp_rank_row(pending=1, releases=remote)]
        )
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
        router = DefaultADPRouter(dist=dist)

        [state] = router.gather_all_rank_states(
            [], num_pending_request_id_releases=1, local_request_id_releases=local
        )

        assert state.num_pending_request_id_releases == 1
        assert router.take_cp_request_id_releases(local) == (local, remote)
        dist.cp_allgather.assert_not_called()

    @pytest.mark.parametrize(
        "records,peer",
        [
            (((1 << 63, None),), ((7, None),)),
            (((1 << 40, 1 << 63),), ((7, None),)),
            (tuple((index + (1 << 40), None) for index in range(33)), ((7, None),)),
            (((7, None),), ((1 << 63, None),)),
        ],
    )
    def test_cp_retirements_fall_back_together_for_wide_or_many_ids(self, records, peer):
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=True)
        dist.cp_size = 2
        dist.cp_allgather_int64.side_effect = lambda row: np.asarray(
            [row, _cp_rank_row(pending=len(peer), releases=peer)]
        )
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
        dist.cp_allgather.return_value = [records, peer]
        router = DefaultADPRouter(dist=dist)

        router.gather_all_rank_states(
            [], num_pending_request_id_releases=len(records), local_request_id_releases=records
        )

        assert router.take_cp_request_id_releases(records) == (records, peer)
        dist.cp_allgather.assert_called_once_with(records, small_payload=True)

    def test_cp_parked_retirement_is_a_fetch_hint_not_an_object_gather(self):
        dist = _mock_dist(tp_rank=0, tp_size=2, has_cp_helix=True)
        dist.cp_size = 2
        dist.cp_allgather_int64.side_effect = lambda row: np.asarray([row, _cp_rank_row(pending=1)])
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
        router = DefaultADPRouter(dist=dist)

        [state] = router.gather_all_rank_states([], num_pending_request_id_releases=1)

        assert state.num_pending_request_id_releases == 1
        assert router.take_cp_request_id_releases(()) == ((), ())
        dist.cp_allgather.assert_not_called()

    def test_helix_cp_ranks_route_a_new_request_to_the_same_dp_rank(self):
        # Token counts of the active requests on each (CP rank, DP rank). A
        # rank-local cancel retired a DP rank 0 request on CP rank 0 only, so
        # CP rank 1 still sees DP rank 0 as full.
        active_tokens = {
            (0, 0): [10],
            (0, 1): [50],
            (1, 0): [10, 10],
            (1, 1): [50],
        }
        cp_ranks = dp_ranks = (0, 1)
        max_num_active_requests = 2

        def route(states):
            dist = _mock_dist(tp_rank=0, tp_size=len(dp_ranks))
            assigned, _ = DefaultADPRouter(dist=dist).route_requests(
                states, [_make_request_item(7)], max_num_active_requests
            )
            return {dp_rank: [req.id for req in reqs] for dp_rank, reqs in assigned.items()}

        def own_state(cp_rank, dp_rank):
            tokens = active_tokens[(cp_rank, dp_rank)]
            return RankState(
                rank=dp_rank, num_active_requests=len(tokens), num_active_tokens=sum(tokens)
            )

        def gathered_state(cp_rank, dp_rank):
            """The state that (cp_rank, dp_rank) contributes to its TP gather."""
            dist = _mock_dist(tp_rank=dp_rank, tp_size=len(dp_ranks), has_cp_helix=True)
            dist.cp_allgather_int64.return_value = np.array(
                [
                    _cp_rank_row(
                        len(active_tokens[(cp, dp_rank)]),
                        sum(active_tokens[(cp, dp_rank)]),
                    )
                    for cp in cp_ranks
                ]
            )
            dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])
            requests = [Mock(total_input_len_cp=t) for t in active_tokens[(cp_rank, dp_rank)]]
            [state] = DefaultADPRouter(dist=dist).gather_all_rank_states(requests)
            return state

        # Routing on each CP rank's own view splits the request.
        own_routes = [route([own_state(cp, dp) for dp in dp_ranks]) for cp in cp_ranks]
        assert own_routes == [{0: [7], 1: []}, {0: [], 1: [7]}]

        # With the CP-max load, both CP ranks see DP rank 0 as full and pick DP rank 1.
        cp_max_routes = [route([gathered_state(cp, dp) for dp in dp_ranks]) for cp in cp_ranks]
        assert cp_max_routes == [{0: [], 1: [7]}] * len(cp_ranks)

    def test_kv_load_payload_only_changes_wire_shape_when_enabled(self) -> None:
        payload = RankIterStatsPayload(
            kv_used_blocks=4,
            kv_total_blocks=10,
            kv_load_timestamp_ns=123,
        )
        state = RankState(
            rank=0,
            iter_stats=payload,
            num_context_requests=2,
            num_generation_requests=3,
            num_connector_transfers=5,
            connector_poll_failed=True,
        )

        disabled = state.serialize()
        # rank, active requests, active tokens, retiring requests, pending-request
        # hint, the 9 iteration stats, 2 forward-work counters, 2 connector counters,
        # and the pending-release trailer.
        assert len(disabled) == 19
        restored = RankState.deserialize(disabled)
        assert restored.num_context_requests == 2
        assert restored.num_generation_requests == 3
        assert restored.num_connector_transfers == 5
        assert restored.connector_poll_failed
        assert restored.iter_stats.kv_used_blocks == -1
        enabled = state.serialize(include_kv_cache_load=True)
        assert len(enabled) == 22
        restored = RankState.deserialize(enabled)
        assert restored.iter_stats.kv_used_blocks == 4
        assert restored.num_context_requests == 2
        assert restored.num_generation_requests == 3
        assert restored.num_connector_transfers == 5
        assert restored.connector_poll_failed
        for wire in (disabled, enabled):
            legacy = RankState.deserialize(wire[:-3])
            assert legacy.num_context_requests == 2
            assert legacy.num_generation_requests == 3
            assert legacy.num_connector_transfers == 0
            assert not legacy.connector_poll_failed


def test_schedule_attention_dp_requests_scheduled_requests(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    new_requests = [req1, req2]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 2
    assert req1 in result
    assert req2 in result


def test_schedule_attention_dp_requests_scheduled_requests_other_ranks(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=False),
    )
    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(attention_dp_rank=2, attention_dp_relax=False),
    )
    new_requests = [req1, req2]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )

    result = all_ranks_new_requests[0]
    assert len(result) == 0

    assert len(all_ranks_new_requests[1]) == 1
    assert req1 in all_ranks_new_requests[1]
    assert len(all_ranks_new_requests[2]) == 1
    assert req2 in all_ranks_new_requests[2]


def test_schedule_attention_dp_requests_unscheduled_requests(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True),
    )
    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=True),
    )
    new_requests = [req1, req2]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 1
    assert req1 in result


def test_schedule_attention_dp_requests_unscheduled_no_capacity(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    all_ranks_num_active_requests[0] = 8
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True),
    )
    new_requests = [req1]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 0


def test_schedule_attention_dp_requests_mixed_scenarios(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req_scheduled_current = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    req_scheduled_other = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=False),
    )
    req_unscheduled_current = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True),
    )
    req_unscheduled_other = RequestQueueItem(
        4,
        create_mock_request_with_py_schedule_params(attention_dp_rank=2, attention_dp_relax=True),
    )
    new_requests = [
        req_scheduled_current,
        req_scheduled_other,
        req_unscheduled_current,
        req_unscheduled_other,
    ]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 2
    assert req_scheduled_current in result
    assert req_unscheduled_current in result


def test_schedule_attention_dp_requests_empty_lists(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        [],
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 0


def test_schedule_attention_dp_requests_serve_default_relax_None_does_not_crash(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    """Regression: trtllm-serve produces SchedulingParams with attention_dp_relax=None.

    openai_server.py builds ``SchedulingParams(agent_hierarchy=...)`` on every
    chat request, leaving ``attention_dp_rank`` and ``attention_dp_relax`` at
    their dataclass default of None. With >=2 such requests in one scheduling
    iteration, ``sorted(new_requests, key=get_relax_value)`` previously raised
    ``TypeError: '<' not supported between instances of 'NoneType' and
    'NoneType'`` because the key returned None for every item.

    Why prior coverage missed it:
      * Every ADP CI E2E test calls ``LLM(...).generate`` where
        ``request.scheduling_params`` is None, so ``base_worker`` leaves
        ``py_scheduling_params=None`` and ``get_relax_value`` short-circuits
        on the ``if scheduling_params is None`` branch.
      * The mock factory in this file defaults ``attention_dp_relax=False``,
        not None, so existing unit tests never construct the buggy shape.

    Use the real ``SchedulingParams`` dataclass so the test tracks the actual
    production default — if it ever flips back to None this stays accurate.
    """
    from tensorrt_llm.scheduling_params import SchedulingParams

    def _make_serve_shaped_request(req_id):
        mock_request = Mock()
        mock_request.py_scheduling_params = SchedulingParams()
        mock_request.input_token_ids = [1, 2, 3]
        return RequestQueueItem(req_id, mock_request)

    new_requests = [_make_serve_shaped_request(i) for i in range(4)]

    # No raise = sort key is None-safe. All four items have
    # attention_dp_rank=None so they fall into remaining_unscheduled and
    # then balance across ranks; with capacity 8 per rank they all land.
    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )

    total_assigned = sum(len(reqs) for reqs in all_ranks_new_requests.values())
    assert total_assigned == 4


def test_schedule_attention_dp_requests_expected_num_active_calculation(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True),
    )
    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=True),
    )
    new_requests = [req1, req2]

    _, expected_num_active_requests = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    assert expected_num_active_requests == 3


def test_schedule_attention_dp_requests_relaxed_requests_distributed(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    """Test that relaxed requests are distributed via balancing."""
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True),
    )
    new_requests = [req1]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    total_assigned = sum(len(v) for v in all_ranks_new_requests.values())
    assert total_assigned == 1
    assert req1 in [r for reqs in all_ranks_new_requests.values() for r in reqs]


def test_schedule_attention_dp_requests_no_scheduling_when_capacity_exceeded(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    all_ranks_num_active_requests[0] = 8
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    new_requests = [req1]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 0


def test_filter_and_schedule_integration(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    req_schedulable = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=0,
            attention_dp_relax=False,
            input_token_ids=[1, 2, 3, 4],
        ),
    )
    req_relax = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=0,
            attention_dp_relax=True,
            input_token_ids=[1, 2],
        ),
    )
    req_no_params = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(attention_dp_rank=None),
    )
    new_requests = [req_schedulable, req_relax, req_no_params]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 2
    assert req_schedulable in result
    assert req_relax in result


def test_filter_and_schedule_with_capacity_limits(
    attention_dp_config, all_ranks_num_active_requests, all_ranks_num_active_tokens
):
    all_ranks_num_active_requests[0] = 7
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=0,
            attention_dp_relax=False,
            input_token_ids=[1, 2, 3, 4],
        ),
    )
    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=0,
            attention_dp_relax=False,
            input_token_ids=[1, 2, 3],
        ),
    )
    new_requests = [req1, req2]

    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        attention_dp_config["max_num_active_requests"],
    )
    result = all_ranks_new_requests[0]
    assert len(result) == 1
    assert req1 in result


def test_achieve_max_num_active_requests(attention_dp_config):
    max_num_active_requests = attention_dp_config["max_num_active_requests"]
    req_list = []
    req_id = 0
    for rank in range(4):
        for _ in range(5):
            req_list.append(
                RequestQueueItem(
                    req_id,
                    create_mock_request_with_py_schedule_params(
                        attention_dp_rank=rank, attention_dp_relax=False
                    ),
                )
            )
            req_id += 1
            req_list.append(
                RequestQueueItem(
                    req_id,
                    create_mock_request_with_py_schedule_params(
                        attention_dp_rank=rank, attention_dp_relax=True
                    ),
                )
            )
            req_id += 1

    all_ranks_num_active_requests = [5, 6, 3, 7]
    waiting_queue = FCFSWaitingQueue()
    waiting_queue.add_requests(req_list)
    available = max_num_active_requests * 4 - sum(all_ranks_num_active_requests)

    result = get_from_waiting_queue(
        waiting_queue,
        available,
        True,
        max_num_active_requests,
        all_ranks_num_active_requests,
    )
    assert len(result) == available


@pytest.mark.parametrize(
    "max_num_active_requests,all_ranks_num_active_requests,request_configs,all_ranks_expected_req_ids",
    [
        (3, [0, 0, 0, 0], [(None, True)] * 7, {0: [0, 1], 1: [2, 3], 2: [4, 5], 3: [6]}),
        (3, [1, 2, 3, 0], [(None, True)] * 13, {0: [0, 1], 1: [2], 2: [], 3: [3, 4, 5]}),
        (
            3,
            [0, 0, 0, 0],
            [(None, True)] * 13,
            {0: [0, 1, 3], 1: [2, 4, 6], 2: [5, 7, 9], 3: [8, 10, 11]},
        ),
        (3, [3, 3, 3, 0], [], {0: [], 1: [], 2: [], 3: []}),
        (3, [3, 1, 3, 0], [(0, False), (0, True)], {0: [], 1: [1], 2: [], 3: []}),
        (3, [3, 2, 3, 3], [(0, False), (0, True)], {0: [], 1: [1], 2: [], 3: []}),
        (3, [2, 1, 3, 0], [(1, False), (3, False)], {0: [], 1: [0], 2: [], 3: [1]}),
        (3, [3, 3, 3, 1], [(0, True), (1, True), (2, True)], {0: [], 1: [], 2: [], 3: [0, 1]}),
        (3, [3, 3, 3, 0], [(0, False), (1, True), (3, False)], {0: [], 1: [], 2: [], 3: [2, 1]}),
    ],
)
def test_attention_dp_scheduling_cases(
    max_num_active_requests,
    all_ranks_num_active_requests,
    request_configs,
    all_ranks_expected_req_ids,
):
    """Test attention DP scheduling with various scenarios."""
    waiting_queue = FCFSWaitingQueue()
    for rank, relax in request_configs:
        append_to_waiting_queue(waiting_queue, rank, relax)

    num_ranks = len(all_ranks_num_active_requests)
    total_num_active_requests = sum(all_ranks_num_active_requests)
    total_max = max_num_active_requests * num_ranks

    new_requests = get_from_waiting_queue(
        waiting_queue,
        total_max - total_num_active_requests,
        True,
        max_num_active_requests,
        all_ranks_num_active_requests,
    )

    all_ranks_num_active_tokens = [10 + i * 5 for i in range(num_ranks)]
    all_ranks_new_requests, _ = _assign(
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        new_requests,
        max_num_active_requests,
    )

    assert len(all_ranks_new_requests) == num_ranks
    for rank, reqs in all_ranks_new_requests.items():
        req_ids = [req.id for req in reqs]
        assert req_ids == all_ranks_expected_req_ids[rank]


def test_balance_requests_across_ranks_empty_requests():
    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}
    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        [],
        all_ranks_new_requests,
        [2, 1, 3, 0],
        [20, 10, 30, 5],
        3,
    )
    for rank in range(4):
        assert len(result[rank]) == 0


def test_balance_requests_across_ranks_single_request():
    """Test balance_requests_across_ranks with a single request."""
    req = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3, 4, 5],  # 5 tokens
        ),
    )
    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}
    all_ranks_num_active_requests = [1, 2, 0, 1]  # Rank 2 has lowest count
    all_ranks_num_active_tokens = [10, 20, 5, 15]
    expected_num_active_requests = 2

    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        [req],
        all_ranks_new_requests,
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        expected_num_active_requests,
    )

    # Request should be assigned to rank 2 (lowest active count)
    assert len(result[0]) == 0
    assert len(result[1]) == 0
    assert len(result[2]) == 1
    assert len(result[3]) == 0
    assert result[2][0] == req


def test_balance_requests_across_ranks_multiple_requests():
    """Test balance_requests_across_ranks with multiple requests."""
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3],  # 3 tokens
        ),
    )

    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3, 4, 5, 6],  # 6 tokens
        ),
    )

    req3 = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2],  # 2 tokens
        ),
    )

    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}
    all_ranks_num_active_requests = [0, 1, 2, 1]
    all_ranks_num_active_tokens = [5, 15, 25, 10]
    expected_num_active_requests = 2

    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        [req1, req2, req3],
        all_ranks_new_requests,
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        expected_num_active_requests,
    )

    # Requests sorted by token count (descending), assigned to ranks with lowest active count
    # req2 (6 tokens) -> rank 0 (0 active)
    # req3 (2 tokens) -> rank 0 (1 active, still has capacity)
    # req1 (3 tokens) -> rank 3 (1 active)
    assert len(result[0]) == 2
    assert len(result[1]) == 0
    assert len(result[2]) == 0
    assert len(result[3]) == 1

    assert result[0][0] == req2
    assert result[0][1] == req3
    assert result[3][0] == req1


def test_balance_requests_across_ranks_capacity_limits():
    """Test balance_requests_across_ranks respects capacity limits."""
    requests = []
    for i in range(4):
        req = RequestQueueItem(
            i,
            create_mock_request_with_py_schedule_params(
                attention_dp_rank=None,
                input_token_ids=[1] * (i + 1),  # Variable token counts
            ),
        )
        requests.append(req)

    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}
    all_ranks_num_active_requests = [1, 1, 1, 1]  # All ranks start with 1
    all_ranks_num_active_tokens = [10, 10, 10, 10]
    expected_num_active_requests = 2

    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        requests,
        all_ranks_new_requests,
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        expected_num_active_requests,
    )

    # Each rank can only take 1 more request (1 + 1 = 2 = expected_num_active_requests)
    total_assigned = sum(len(rank_requests) for rank_requests in result.values())
    assert total_assigned == 4

    for rank in range(4):
        assert len(result[rank]) <= 1


def test_balance_requests_across_ranks_heap_ordering():
    """Test that balance_requests_across_ranks uses heap ordering correctly."""
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3],  # 3 tokens
        ),
    )

    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3],  # 3 tokens
        ),
    )

    req3 = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3],  # 3 tokens
        ),
    )

    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}
    # Rank 0 has highest active count, should get requests last
    all_ranks_num_active_requests = [3, 1, 0, 2]
    all_ranks_num_active_tokens = [30, 10, 5, 20]
    expected_num_active_requests = 4

    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        [req1, req2, req3],
        all_ranks_new_requests,
        all_ranks_num_active_requests,
        all_ranks_num_active_tokens,
        expected_num_active_requests,
    )

    # Requests assigned in order of lowest active count first
    # Rank 2: 0 active -> gets req1 and req2 (has capacity for 4)
    # Rank 1: 1 active -> gets req3
    # Rank 3: 2 active -> gets nothing
    # Rank 0: 3 active -> gets nothing
    assert len(result[0]) == 0
    assert len(result[1]) == 1
    assert len(result[2]) == 2
    assert len(result[3]) == 0

    assert result[1][0] == req3
    assert result[2][0] == req1
    assert result[2][1] == req2


def test_balance_requests_across_ranks_token_count_sorting():
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1],
        ),
    )

    req2 = RequestQueueItem(
        2,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3, 4, 5],
        ),
    )

    req3 = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(
            attention_dp_rank=None,
            input_token_ids=[1, 2, 3],
        ),
    )

    all_ranks_new_requests = {0: [], 1: [], 2: [], 3: []}

    dist = _mock_dist()
    result = DefaultADPRouter(dist=dist)._balance_requests_across_ranks(
        [req1, req2, req3],
        all_ranks_new_requests,
        [0, 0, 0, 0],
        [5, 5, 5, 5],
        2,
    )

    assert len(result[0]) == 1
    assert len(result[1]) == 1
    assert len(result[2]) == 1
    assert len(result[3]) == 0
    assert result[0][0] == req2
    assert result[1][0] == req3
    assert result[2][0] == req1


class TestKVCacheAwareADPRouterRouting:
    """Routing behavior of KVCacheAwareADPRouter."""

    def _make_router(
        self,
        tp_size=2,
        tp_rank=0,
        lbw=1.0,
        match_rate_threshold=0.1,
        fair_share_multiplier=2.0,
        prefix_matches=None,
    ):
        dist = _mock_dist(tp_rank=tp_rank, tp_size=tp_size)
        # Echo the payload back for every rank: rank-state gathers use the
        # int64 gather, prefix-match gathers the object gather.
        dist.tp_allgather_int64 = lambda data: np.asarray([list(data) for _ in range(tp_size)])
        dist.tp_allgather = lambda data: [list(data) for _ in range(tp_size)]
        kv_cache_manager = MagicMock()
        kv_cache_manager.enable_block_reuse = True
        router = KVCacheAwareADPRouter(
            dist=dist,
            kv_cache_manager=kv_cache_manager,
            load_balance_weight=lbw,
            match_rate_threshold=match_rate_threshold,
            fair_share_multiplier=fair_share_multiplier,
        )
        if prefix_matches is None:
            # Default: rank 0 has 0 match, rank 1 has 50 match on req 1.
            prefix_matches = [
                {0: 0, 1: 0},
                {0: 0, 1: 50},
            ]
        router._all_ranks_prefix_matches = prefix_matches
        return router

    def _rank_states(self, tp_size, active_reqs=None, active_tokens=None):
        active_reqs = active_reqs or [0] * tp_size
        active_tokens = active_tokens or [0] * tp_size
        return [
            RankState(
                rank=r, num_active_requests=active_reqs[r], num_active_tokens=active_tokens[r]
            )
            for r in range(tp_size)
        ]

    def test_cache_affinity_wins(self):
        """50/100 = 50% match is well above the 0.1 default gate, so the
        request must land on the rank holding the cache (rank 1)."""
        router = self._make_router(tp_size=2, lbw=0.5)
        req = _make_request_item(req_id=1, num_tokens=100)
        result, _ = router.route_requests(self._rank_states(2), [req], max_num_active_requests=10)
        assert result[0] == []
        assert result[1] == [req]

    def test_default_attention_dp_relax_is_relaxed(self):
        router = self._make_router(tp_size=2)
        req_relax = _make_request_item(1, target_dp_rank=0)
        req_relax.request.py_scheduling_params = SchedulingParams(attention_dp_rank=0)
        req_strict = _make_request_item(2, target_dp_rank=0, attention_dp_relax=False)

        result, _ = router.route_requests(
            self._rank_states(2), [req_relax, req_strict], max_num_active_requests=1
        )

        assert result[0] == [req_strict]
        assert req_relax in result[1]

    def test_match_rate_threshold_gates_cache_affinity(self):
        """With rank 0 loaded but holding cache, and rank 1 idle with no
        cache:
        - threshold below the hit rate (0.5 < 0.6) keeps cache affinity
          active and routes to rank 0.
        - threshold above the hit rate (0.7 >= 0.6) suppresses affinity
          and the idle rank 1 wins on load.
        """
        prefix_matches = [{1: 60}, {1: 0}]
        states = [
            RankState(rank=0, num_active_requests=1, num_active_tokens=100),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]

        router_active = self._make_router(
            tp_size=2,
            lbw=0.1,
            match_rate_threshold=0.5,
            prefix_matches=prefix_matches,
        )
        req = _make_request_item(req_id=1, num_tokens=100)
        result_active, _ = router_active.route_requests(states, [req], max_num_active_requests=10)
        assert result_active[0] == [req]
        assert result_active[1] == []

        router_gated = self._make_router(
            tp_size=2,
            lbw=0.1,
            match_rate_threshold=0.7,
            prefix_matches=prefix_matches,
        )
        req = _make_request_item(req_id=1, num_tokens=100)
        result_gated, _ = router_gated.route_requests(states, [req], max_num_active_requests=10)
        assert result_gated[0] == []
        assert result_gated[1] == [req]

    def test_cached_prefix_must_offset_extra_work(self) -> None:
        requests = [_make_request_item(i, num_tokens=8192) for i in range(2)]
        router = self._make_router(
            fair_share_multiplier=1.0, prefix_matches=[{0: 1024, 1: 1024}, {}]
        )
        router.prefer_cached_prefix = True

        # A short shared prefix cannot offset the first request's 7168 uncached tokens.
        result, _ = router.route_requests(self._rank_states(2), requests, max_num_active_requests=2)
        assert result == {0: requests[:1], 1: requests[1:]}

        # The second request can bypass fair share when its match covers that work.
        router._all_ranks_prefix_matches[0][1] = 7168
        result, _ = router.route_requests(self._rank_states(2), requests, max_num_active_requests=2)
        assert result == {0: requests, 1: []}

    def test_fair_share_multiplier_caps_per_rank(self):
        """With 8 requests all preferring rank 0 (cache hit), a loose
        multiplier lets rank 0 absorb them all; a strict multiplier=1.0
        evicts rank 0 at the fair share and spreads the remainder across
        the other ranks."""
        tp_size = 4
        # rank 0 has an 80-token match on every req; other ranks have none.
        prefix_matches = [{i: 80 for i in range(8)}] + [
            {i: 0 for i in range(8)} for _ in range(tp_size - 1)
        ]
        states = [
            RankState(rank=r, num_active_requests=0, num_active_tokens=0) for r in range(tp_size)
        ]

        # Loose (multiplier=4.0 -> cap = 4 * ceil(8/4) = 8): rank 0 takes all.
        router_loose = self._make_router(
            tp_size=tp_size,
            lbw=0.1,
            match_rate_threshold=0.0,
            fair_share_multiplier=4.0,
            prefix_matches=prefix_matches,
        )
        reqs_loose = [_make_request_item(req_id=i, num_tokens=100) for i in range(8)]
        result_loose, _ = router_loose.route_requests(
            states, reqs_loose, max_num_active_requests=100
        )
        assert len(result_loose[0]) == 8
        for r in range(1, tp_size):
            assert result_loose[r] == []

        # Strict (multiplier=1.0 -> cap = ceil(8/4) = 2): rank 0 evicted
        # after 2; remaining 6 spread across ranks 1..3.
        router_strict = self._make_router(
            tp_size=tp_size,
            lbw=0.1,
            match_rate_threshold=0.0,
            fair_share_multiplier=1.0,
            prefix_matches=prefix_matches,
        )
        reqs_strict = [_make_request_item(req_id=i, num_tokens=100) for i in range(8)]
        result_strict, _ = router_strict.route_requests(
            states, reqs_strict, max_num_active_requests=100
        )
        assert len(result_strict[0]) == 2
        assert sum(len(result_strict[r]) for r in range(1, tp_size)) == 6


def _make_conv_request_item(
    req_id,
    conversation_id,
    target_dp_rank=None,
    attention_dp_relax=True,
    num_tokens=10,
    subagent_affinity_id=None,
):
    """Mock RequestQueueItem carrying conversation params."""
    item = MagicMock()
    item.id = req_id
    item.child_req_ids = None
    item.num_input_tokens = None
    scheduling_params = MagicMock()
    scheduling_params.attention_dp_rank = target_dp_rank
    scheduling_params.attention_dp_relax = attention_dp_relax
    # Default: no sub-agent affinity override (else a bare MagicMock attribute
    # would be truthy and shadow conversation_id in _conversation_id).
    scheduling_params.subagent_affinity_id = subagent_affinity_id
    item.request = _MockRequest()
    item.request.py_scheduling_params = scheduling_params
    item.request.py_conversation_params = None
    if conversation_id is not None:
        item.request.py_conversation_params = ConversationParams(conversation_id=conversation_id)
    item.request.input_token_ids = list(range(num_tokens))
    item.request.py_orig_prompt_len = num_tokens
    item.request.py_disaggregated_params = None
    return item


class TestConversationAwareADPRouterConversationId:
    """_conversation_id is the rank-affinity key: the sub-agent parent-affinity id
    (from scheduling_params, set at the disagg edge from SUBAGENT_AFFINITY_HEADER)
    when present, else the request's own conversation_id -- so sibling sub-agents
    co-locate on the parent's rank without their conversation_id being rewritten."""

    def test_prefers_subagent_affinity_id(self):
        item = _make_conv_request_item(1, "own-id", subagent_affinity_id="parent-id")
        assert ConversationAwareADPRouter._conversation_id(item) == "parent-id"

    def test_falls_back_to_conversation_id(self):
        item = _make_conv_request_item(1, "own-id")
        assert ConversationAwareADPRouter._conversation_id(item) == "own-id"

    def test_affinity_id_used_without_own_conversation_id(self):
        # Parent-only request: no own conversation_id, but the affinity id pins it.
        item = _make_conv_request_item(1, None, subagent_affinity_id="parent-id")
        assert ConversationAwareADPRouter._conversation_id(item) == "parent-id"

    def test_none_when_neither_present(self):
        item = _make_conv_request_item(1, None)
        assert ConversationAwareADPRouter._conversation_id(item) is None

    def test_siblings_collapse_to_parent_rank_key(self):
        # Two siblings with distinct own ids but the same parent affinity id must
        # yield the same routing key, so the router pins them to one rank.
        a = _make_conv_request_item(1, "own-a", subagent_affinity_id="parent-id")
        b = _make_conv_request_item(2, "own-b", subagent_affinity_id="parent-id")
        assert (
            ConversationAwareADPRouter._conversation_id(a)
            == ConversationAwareADPRouter._conversation_id(b)
            == "parent-id"
        )


_CONV_PLACEMENTS = ["round_robin", "least_queued", "least_tokens", "least_prefill"]


class TestConversationAwareADPRouter:
    """Routing behavior of ConversationAwareADPRouter (explicit conv->rank)."""

    @staticmethod
    def _router(tp_size=4, max_sessions=1 << 16, placement="round_robin"):
        return ConversationAwareADPRouter(
            dist=_mock_dist(tp_size=tp_size),
            max_sessions=max_sessions,
            new_conv_placement=placement,
        )

    @staticmethod
    def _states(tp_size, active=None):
        active = active or [0] * tp_size
        return [
            RankState(rank=r, num_active_requests=active[r], num_active_tokens=active[r] * 10)
            for r in range(tp_size)
        ]

    @staticmethod
    def _route(router, states, items, cap=1000):
        assign, _ = router.route_requests(states, items, max_num_active_requests=cap)
        pos = {}
        for rank, lst in assign.items():
            for it in lst:
                pos[it.id] = rank
        return pos

    def test_interface_compliance(self):
        assert isinstance(self._router(), ADPRouter)

    def test_model_router_keeps_unweighted_active_load(self) -> None:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
            K31ConversationPrefixADPRouter,
        )

        cfg = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_new_conv_placement="least_prefill",
            kv_cache_routing_cached_token_weight=0.5,
        )
        router = K31ConversationPrefixADPRouter.from_config(
            dist=_mock_dist(tp_size=2),
            has_seq_slot_headroom=False,
            kv_cache_manager=None,
            attention_dp_config=cfg,
        )
        active = [Mock(is_context_init_state=False, prompt_len=32_768)]
        assert router.create_rank_state(active, []).num_active_tokens == 0
        opener = _make_conv_request_item(0, "A", target_dp_rank=0, num_tokens=32_768)
        self._route(router, self._states(2), [opener])
        returning = _make_conv_request_item(1, "A", num_tokens=32_776)
        states = [RankState(rank=0), RankState(rank=1, num_active_tokens=100)]
        assert self._route(router, states, [returning, _make_conv_request_item(2, "B")]) == {
            1: 0,
            2: 0,
        }

    def test_partial_prefill_weights_only_processed_tokens(self) -> None:
        router = ConversationAwareADPRouter(
            dist=_mock_dist(), new_conv_placement="least_prefill", cached_token_weight=0.5
        )
        active = Mock(
            is_context_init_state=True,
            prompt_len=8192,
            context_current_position=4096,
            context_remaining_length=4096,
        )
        assert router.create_rank_state([active], []).num_active_tokens == 6144

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_cached_weight_only_affects_opted_in_least_prefill(self, placement: str) -> None:
        cfg = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_new_conv_placement=placement,
        )
        assert cfg.kv_cache_routing_cached_token_weight == 0
        assert cfg.kv_cache_routing_cached_token_threshold == 0
        active = [Mock(is_context_init_state=False, prompt_len=32_768, py_orig_prompt_len=32_768)]
        for weight in (0.0, 0.01):
            cfg.kv_cache_routing_cached_token_weight = weight
            router = ADPRouter.create(
                dist=_mock_dist(), has_seq_slot_headroom=True, attention_dp_config=cfg
            )
            expected = int(32_768 * weight) if placement == "least_prefill" else 32_768
            assert router.create_rank_state(active, []).num_active_tokens == expected

    def test_first_turn_round_robin(self):
        """First request of each conversation spreads one-per-rank (RR)."""
        router = self._router(tp_size=4)
        items = [_make_conv_request_item(i, f"conv{i}") for i in range(4)]
        pos = self._route(router, self._states(4), items)
        assert sorted(pos.values()) == [0, 1, 2, 3]

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_subsequent_turns_are_sticky(self, placement: str) -> None:
        """Later turns of a conversation return to its first-turn rank."""
        router = self._router(tp_size=4, placement=placement)
        convs = ["A", "B", "C", "D"]
        first = [_make_conv_request_item(i, convs[i]) for i in range(4)]
        pos1 = self._route(router, self._states(4), first)
        home = {convs[i]: pos1[i] for i in range(4)}
        # A new batch of second turns (fresh ids) for the same conversations.
        second = [_make_conv_request_item(100 + i, convs[i]) for i in range(4)]
        pos2 = self._route(router, self._states(4), second)
        for i in range(4):
            assert pos2[100 + i] == home[convs[i]]

    def test_parent_and_child_turns_share_rank(self):
        router = self._router(tp_size=4)
        states = self._states(4)
        parent = _make_conv_request_item(1, "parent", target_dp_rank=2)
        assert self._route(router, states, [parent])[1] == 2

        turns = [
            _make_conv_request_item(2, "child-a", subagent_affinity_id="parent"),
            _make_conv_request_item(3, "child-b", subagent_affinity_id="parent"),
            _make_conv_request_item(4, "child-a", subagent_affinity_id="parent"),
        ]
        for turn in turns:
            assert self._route(router, states, [turn])[turn.id] == 2

    @pytest.mark.parametrize("stripped", [False, True])
    @pytest.mark.parametrize(
        "weight, threshold, length, cached_load",
        [
            (0.0, 0, 32_768, 0),
            (0.01, 24_576, 32_768, 327),
            (0.01, 24_576, 24_576, 0),
            (0.01, 24_576, 24_577, 245),
            (0.02, 4096, 8192, 163),
            (0.02, 0, 8192, 163),
        ],
    )
    def test_least_prefill_counts_long_cached_prompts(
        self, weight: float, threshold: int, length: int, cached_load: int, stripped: bool
    ) -> None:
        dist = _mock_dist(tp_size=2)
        cfg = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_new_conv_placement="least_prefill",
            kv_cache_routing_cached_token_weight=weight,
            kv_cache_routing_cached_token_threshold=threshold,
        )
        router = ADPRouter.create(
            dist=dist,
            has_seq_slot_headroom=True,
            attention_dp_config=AttentionDpConfig.model_validate(cfg.model_dump()),
        )
        dist.tp_allgather.assert_not_called()
        active = [
            Mock(is_context_init_state=False, prompt_len=length),
            Mock(
                is_context_init_state=True,
                prompt_len=length,
                context_current_position=length - 8,
                context_remaining_length=8,
            ),
        ]
        assert router.create_rank_state(active, []).num_active_tokens == 8 + 2 * cached_load

        # Both the root and the peer account for the prefix omitted by prompt-tail transport.
        def turn(req_id: int, size: int, rank: int | None = None) -> MagicMock:
            item = _make_conv_request_item(
                req_id, "A", target_dp_rank=rank, num_tokens=1 if stripped else size - 16
            )
            item.request.py_prompt_trimmed_prefix = 16
            if stripped:
                item.num_input_tokens = size - 16
            return item

        self._route(router, self._states(2), [turn(0, length - 8, 0)])
        returning = turn(1, length)
        states = [RankState(rank=0), RankState(rank=1, num_active_tokens=100)]
        placed = self._route(router, states, [returning, _make_conv_request_item(2, "B")])
        assert placed == {1: 0, 2: int(cached_load > 0)}
        assert returning.request.py_uncached_prefill_tokens == 8

    def test_uncached_prefill_estimate_published_while_demotion_is_on(self):
        """Opener: the whole prompt; a later turn on its rank: its growth since the previous turn
        there; a turn that overflows to another rank: its whole prompt."""
        router = self._router(tp_size=2)
        router.set_publish_uncached_estimate(True)
        opener = _make_conv_request_item(0, "A", num_tokens=5000)
        self._route(router, self._states(2), [opener])
        assert opener.request.py_uncached_prefill_tokens == 5000
        turn2 = _make_conv_request_item(1, "A", num_tokens=5300)
        self._route(router, self._states(2), [turn2])
        assert turn2.request.py_uncached_prefill_tokens == 300
        home = router._conv_to_rank["A"]
        full = self._states(2)
        full[home] = RankState(rank=home, num_active_requests=5, num_active_tokens=50)
        overflow = _make_conv_request_item(3, "A", num_tokens=5600)
        assert self._route(router, full, [overflow], cap=5)[3] != home
        assert overflow.request.py_uncached_prefill_tokens == 5600
        # Back on its rank, a turn is measured against the last prompt that rank served.
        turn4 = _make_conv_request_item(4, "A", num_tokens=5900)
        assert self._route(router, self._states(2), [turn4])[4] == home
        assert turn4.request.py_uncached_prefill_tokens == 600
        off = _make_conv_request_item(2, "B", num_tokens=5000)
        self._route(self._router(tp_size=2), self._states(2), [off])
        assert not isinstance(off.request.py_uncached_prefill_tokens, int)

    def test_uncached_prefill_estimate_follows_the_subagent_not_its_parent(self):
        """Sub-agents share their parent's rank but not its prompt history."""
        router = self._router(tp_size=2)
        router.set_publish_uncached_estimate(True)
        self._route(
            router, self._states(2), [_make_conv_request_item(0, "parent", num_tokens=9000)]
        )
        child = _make_conv_request_item(1, "child", num_tokens=4000, subagent_affinity_id="parent")
        self._route(router, self._states(2), [child])
        assert child.request.py_uncached_prefill_tokens == 4000
        child_turn2 = _make_conv_request_item(
            2, "child", num_tokens=4500, subagent_affinity_id="parent"
        )
        self._route(router, self._states(2), [child_turn2])
        assert child_turn2.request.py_uncached_prefill_tokens == 500

    def test_no_conversation_id_falls_back_and_is_not_recorded(self):
        router = self._router(tp_size=4)
        items = [_make_conv_request_item(i, None) for i in range(8)]
        pos = self._route(router, self._states(4), items)
        assert len(pos) == 8
        # Nothing recorded for conversation-less requests.
        assert dict(router._conv_to_rank) == {}
        # Round-robin spread keeps ranks within one of each other.
        counts = [sum(1 for v in pos.values() if v == r) for r in range(4)]
        assert max(counts) - min(counts) <= 1

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_routing_is_deterministic_across_ranks(self, placement: str) -> None:
        """Two independent instances (= two TP ranks) must agree exactly, or
        the no-broadcast allgather protocol would deadlock."""
        convs = ["A", "B", "C", None, "A", "B", "E", None, "C"]

        def run():
            router = self._router(tp_size=4, placement=placement)
            items = [
                _make_conv_request_item(i, convs[i], num_tokens=(i + 1) * 13)
                for i in range(len(convs))
            ]
            return self._route(router, self._states(4), items)

        assert run() == run()

    def test_lru_eviction_bounds_map(self):
        router = self._router(tp_size=2, max_sessions=2)
        items = [_make_conv_request_item(i, f"c{i}") for i in range(5)]
        self._route(router, self._states(2), items)
        assert len(router._conv_to_rank) == 2
        assert set(router._conv_to_rank) == {"c3", "c4"}

    def test_explicit_target_dp_rank_establishes_binding(self):
        router = self._router(tp_size=4)
        first = _make_conv_request_item(1, "A", target_dp_rank=2, attention_dp_relax=False)
        assert self._route(router, self._states(4), [first])[1] == 2
        assert router._conv_to_rank["A"] == 2

        second = _make_conv_request_item(2, "A")
        assert self._route(router, self._states(4), [second])[2] == 2

    def test_existing_binding_wins_over_later_explicit_target(self):
        router = self._router(tp_size=4)
        first = _make_conv_request_item(1, "A", target_dp_rank=2, attention_dp_relax=False)
        self._route(router, self._states(4), [first])

        second = _make_conv_request_item(2, "A", target_dp_rank=1, attention_dp_relax=False)
        assert self._route(router, self._states(4), [second])[2] == 2
        assert router._conv_to_rank["A"] == 2

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_sticky_overflow_keeps_mapping(self, placement: str) -> None:
        """When the home rank is saturated at the HARD cap (max_num_active_requests),
        the turn overflows off home but the conversation stays mapped home (so it
        returns home next batch once that rank has capacity). Stickiness uses the
        hard cap -- not the soft fair-share -- so a conversation's KV prefix stays
        resident on one rank in the common case."""
        router = self._router(tp_size=2, placement=placement)
        # Seed conv A -> rank 0.
        self._route(router, self._states(2), [_make_conv_request_item(1, "A")])
        home = router._conv_to_rank["A"]
        # Fill the home rank to the hard cap, route A again -> must overflow off home...
        states = self._states(2)
        states[home] = RankState(rank=home, num_active_requests=5, num_active_tokens=50)
        pos = self._route(router, states, [_make_conv_request_item(2, "A")], cap=5)
        assert pos[2] != home
        # ...but the mapping is unchanged so it can return home later.
        assert router._conv_to_rank["A"] == home

    def test_create_rank_state(self):
        router = ConversationAwareADPRouter(dist=_mock_dist(tp_rank=2))
        req1 = Mock(py_orig_prompt_len=100)
        req2 = Mock(py_orig_prompt_len=50)
        state = router.create_rank_state(active_requests=[req1, req2], new_requests=[])
        assert state.rank == 2
        assert state.num_active_requests == 2
        assert state.num_active_tokens == 150

    def test_gather_all_rank_states_excludes_retiring(self):
        dist = _mock_dist(tp_rank=2)
        router = ConversationAwareADPRouter(dist=dist, has_seq_slot_headroom=True)
        active = [
            Mock(py_orig_prompt_len=100, state=LlmRequestState.GENERATION_IN_PROGRESS),
            _retiring_request(prompt_len=50),
        ]
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states(active_requests=active)

        assert states[0].num_active_requests == 1
        assert states[0].num_retiring_requests == 1
        assert states[0].num_active_tokens == 100

    def test_factory_selects_conversation_router(self):
        cfg = MagicMock()
        cfg.kv_cache_routing_conversation_affinity = True
        cfg.kv_cache_routing_max_sessions = 8
        router = ADPRouter.create(
            dist=_mock_dist(),
            has_seq_slot_headroom=True,
            kv_cache_manager=None,
            attention_dp_config=cfg,
        )
        assert isinstance(router, ConversationAwareADPRouter)
        assert router._max_sessions == 8
        # A mocked (non-string) placement value must fall back to round_robin.
        assert router._new_conv_placement == "round_robin"

    @staticmethod
    def _lq_router(tp_size=4):
        return ConversationAwareADPRouter(
            dist=_mock_dist(tp_size=tp_size), new_conv_placement="least_queued"
        )

    def test_least_queued_places_new_conversation_on_least_loaded_rank(self):
        router = self._lq_router()
        pos = self._route(
            router, self._states(4, active=[5, 1, 3, 4]), [_make_conv_request_item(1, "A")]
        )
        assert pos[1] == 1
        assert router._conv_to_rank["A"] == 1

    def test_least_queued_fills_valleys_within_one_batch(self):
        """The shared count accumulator spreads a burst valley-first:
        [3, 0, 2, 3] + 4 new conversations ends level at [3, 3, 3, 3]."""
        items = [_make_conv_request_item(i, f"c{i}") for i in range(4)]
        pos = self._route(self._lq_router(), self._states(4, active=[3, 0, 2, 3]), items)
        placed = [sum(1 for v in pos.values() if v == r) for r in range(4)]
        assert placed == [0, 3, 1, 0]

    def test_least_queued_sticky_returns_unaffected(self):
        """A later turn returns to its pinned rank even when it is the busiest."""
        router = self._lq_router()
        home = self._route(
            router, self._states(4, active=[2, 0, 1, 1]), [_make_conv_request_item(1, "A")]
        )[1]
        assert home == 1
        pos = self._route(
            router, self._states(4, active=[0, 9, 0, 0]), [_make_conv_request_item(2, "A")], cap=100
        )
        assert pos[2] == home

    def test_least_queued_routing_is_deterministic_across_ranks(self):
        convs = ["A", "B", None, "A", "C", None, "B"]

        def run():
            items = [_make_conv_request_item(i, convs[i]) for i in range(len(convs))]
            return self._route(self._lq_router(), self._states(4, active=[2, 5, 0, 1]), items)

        assert run() == run()

    @pytest.mark.parametrize(
        "placement, expected_rank",
        [("round_robin", 0), ("least_queued", 1), ("least_tokens", 2), ("least_prefill", 2)],
    )
    def test_new_conv_placement_config(self, placement: str, expected_rank: int) -> None:
        """The serialized public config selects each strategy."""
        cfg = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_max_sessions=8,
            kv_cache_routing_new_conv_placement=placement,
        )
        cfg = AttentionDpConfig.model_validate(cfg.model_dump())
        router = ADPRouter.create(
            dist=_mock_dist(tp_size=3),
            has_seq_slot_headroom=True,
            kv_cache_manager=None,
            attention_dp_config=cfg,
        )
        assert isinstance(router, ConversationAwareADPRouter)
        assert router._max_sessions == 8
        assert router._new_conv_placement == placement
        states = [
            RankState(rank=0, num_active_requests=3, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=1, num_active_tokens=500),
            RankState(rank=2, num_active_requests=2, num_active_tokens=10),
        ]
        assert self._route(router, states, [_make_conv_request_item(1, "A")])[1] == expected_rank

    def test_unknown_new_conv_placement(self) -> None:
        with pytest.raises(ValueError, match="kv_cache_routing_new_conv_placement"):
            AttentionDpConfig(kv_cache_routing_new_conv_placement="banana")
        # Keep the direct-constructor fallback for callers without validated config.
        bad = ConversationAwareADPRouter(dist=_mock_dist(tp_size=4), new_conv_placement="banana")
        assert bad._new_conv_placement == "round_robin"

    @pytest.mark.parametrize("has_conversation_id", [True, False])
    def test_least_tokens_accumulates_same_batch_load(self, has_conversation_id: bool) -> None:
        router = self._router(tp_size=4, placement="least_tokens")
        items = [
            _make_conv_request_item(i, f"c{i}" if has_conversation_id else None, num_tokens=tokens)
            for i, tokens in enumerate([500, 500, 100, 100, 100])
        ]
        pos = self._route(router, self._states(4), items)
        assert [pos[i] for i in range(5)] == [0, 1, 2, 3, 2]
        if has_conversation_id:
            assert dict(router._conv_to_rank) == {f"c{i}": pos[i] for i in range(5)}
        else:
            assert dict(router._conv_to_rank) == {}

    def test_least_tokens_ties_use_request_count_then_rotating_cursor(self) -> None:
        router = self._router(tp_size=3, placement="least_tokens")
        states = [
            RankState(rank=r, num_active_requests=count, num_active_tokens=100)
            for r, count in enumerate([2, 1, 1])
        ]
        assert self._route(router, states, [_make_conv_request_item(1, "A")])[1] == 1
        # Fresh rank snapshots replace prior load; only the tie cursor persists.
        states = [RankState(rank=r, num_active_requests=1, num_active_tokens=100) for r in range(3)]
        assert self._route(router, states, [_make_conv_request_item(2, "B")])[2] == 2
        assert self._route(router, states, [_make_conv_request_item(3, "C")])[3] == 0

    @pytest.mark.parametrize("placement_source", ["explicit", "sticky"])
    def test_least_tokens_counts_explicit_and_sticky_batch_load(
        self, placement_source: str
    ) -> None:
        router = self._router(tp_size=2, placement="least_tokens")
        if placement_source == "sticky":
            self._route(router, self._states(2), [_make_conv_request_item(0, "A")])
            first = _make_conv_request_item(1, "A", num_tokens=500)
        else:
            first = _make_conv_request_item(
                1, "A", target_dp_rank=0, attention_dp_relax=False, num_tokens=500
            )
        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=1, num_active_tokens=100),
        ]
        pos = self._route(router, states, [first, _make_conv_request_item(2, "B")])
        assert pos == {1: 0, 2: 1}
        assert router._conv_to_rank["A"] == 0

    def test_factory_default_when_disabled(self):
        cfg = MagicMock()
        cfg.kv_cache_routing_conversation_affinity = False
        cfg.enable_kv_cache_aware_routing = False
        cfg.enable_work_aware_routing = False
        router = ADPRouter.create(
            dist=_mock_dist(),
            has_seq_slot_headroom=True,
            kv_cache_manager=None,
            attention_dp_config=cfg,
        )
        assert isinstance(router, DefaultADPRouter)

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_returned_expected_covers_every_rank(self, placement: str) -> None:
        """Regression: returned expected_num_active_requests must be >= every
        rank's post-assignment active count, else
        py_executor._pad_attention_dp_dummy_request asserts and the executor
        hangs. A sticky storm (one conversation hammered) must not push its home
        rank past expected."""
        router = self._router(tp_size=8, placement=placement)
        states = self._states(8)
        # 40 requests for the SAME conversation: hard-cap stickiness concentrates
        # all of them on the home rank, pushing it well past the pre-loop soft
        # `expected`. The post-loop re-bump must lift `expected` to cover the home
        # rank's actual count, else _pad_attention_dp_dummy_request asserts.
        items = [_make_conv_request_item(i, "A") for i in range(40)]
        assign, expected = router.route_requests(states, items, max_num_active_requests=256)
        final = [states[r].num_active_requests + len(assign[r]) for r in range(8)]
        assert all(expected >= f for f in final), (expected, final)
        assert sum(len(v) for v in assign.values()) == 40  # nothing dropped

    @pytest.mark.parametrize("placement", _CONV_PLACEMENTS)
    def test_new_conversations_never_exceed_slot_capacity(self, placement: str) -> None:
        """Regression: the spreading target must be clamped to
        max_num_active_requests. Unclamped it reaches 2 * fair_share, so a rank
        already holding every sequence slot still passes the `< soft_cap` gate
        and add_slot later raises NoFreeSlotsError mid-collective."""
        router = self._router(tp_size=4, placement=placement)
        cap = 64
        # 2 * ceil((184 + 8) / 4) = 96 > cap, so an unclamped target would
        # incorrectly admit the full rank 3.
        states = self._states(4, active=[40, 40, 40, cap])
        # Make the full rank token-light so least_tokens must check capacity.
        states[3].num_active_tokens = cap
        items = [_make_conv_request_item(i, None) for i in range(8)]
        assign, expected = router.route_requests(states, items, max_num_active_requests=cap)
        final = [states[r].num_active_requests + len(assign[r]) for r in range(4)]
        assert all(f <= cap for f in final), final
        assert expected <= cap
        assert sum(len(v) for v in assign.values()) == 8  # nothing dropped


class TestStrictConversationAffinity:
    """kv_cache_routing_strict_conversation_affinity on the executor's admission
    (waiting queue) and routing path, with two ranks that must agree."""

    CAP = 2

    @staticmethod
    def _rank(tp_rank: int):
        config = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            kv_cache_routing_strict_conversation_affinity=True,
            kv_cache_routing_strict_affinity_max_wait_iters=2,
        )
        router = ADPRouter.create(
            dist=_mock_dist(tp_rank=tp_rank, tp_size=2),
            has_seq_slot_headroom=False,
            attention_dp_config=config,
        )
        return router, FCFSWaitingQueue()

    def _iteration(self, ranks, active, arrivals):
        """Each rank enqueues its own copy of the arrivals, then admits and routes."""
        placements = []
        for router, queue in ranks:
            for req_id, conv_id in arrivals:
                request = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=1)
                request.py_scheduling_params = None  # pyrefly: ignore [missing-attribute]
                # pyrefly: ignore [missing-attribute]
                request.py_conversation_params = ConversationParams(conversation_id=conv_id)
                queue.add_request(RequestQueueItem(req_id, request))
            admitted = get_from_waiting_queue(
                queue,
                len(active) * self.CAP - sum(active),
                enable_attention_dp=True,
                max_num_active_requests=self.CAP,
                all_ranks_num_active_requests=active,
                router=router,
            )
            states = [RankState(rank=r, num_active_requests=n) for r, n in enumerate(active)]
            assignment, _ = router.route_requests(states, admitted, self.CAP)
            placements.append({it.id: rank for rank, items in assignment.items() for it in items})
        assert placements[0] == placements[1]
        return placements[0]

    def test_later_turn_waits_for_its_conversation_rank(self) -> None:
        ranks = [self._rank(tp_rank) for tp_rank in range(2)]
        assert self._iteration(ranks, [0, 0], [(0, "a"), (1, "b")]) == {0: 0, 1: 1}
        # "a"'s rank is full: its next turn waits instead of overflowing to a rank without
        # its prefix, and the request behind it is admitted.
        assert self._iteration(ranks, [2, 1], [(10, "a"), (11, "c")]) == {11: 1}
        assert self._iteration(ranks, [1, 1], []) == {10: 0}
        # A new conversation ahead of a reserved turn cannot take its slot.
        assert self._iteration(ranks, [1, 1], [(12, "d"), (13, "a")]) == {12: 1, 13: 0}
        # After max_wait_iters passes the turn overflows; the binding stays.
        assert self._iteration(ranks, [2, 0], [(14, "a")]) == {}
        assert self._iteration(ranks, [2, 0], []) == {}
        assert self._iteration(ranks, [2, 0], []) == {14: 1}
        assert self._iteration(ranks, [0, 0], [(15, "a")]) == {15: 0}


class TestWorkAwareADPRouter:
    """Work-aware routing: ranks balanced by estimated uncached prefill."""

    @staticmethod
    def _item(
        req_id,
        prompt_len,
        conversation_id=None,
        *,
        target_dp_rank=None,
        attention_dp_relax=True,
        child_req_ids=None,
        subagent_affinity_id=None,
    ):
        scheduling_params = None
        if target_dp_rank is not None or subagent_affinity_id is not None:
            scheduling_params = SchedulingParams(
                attention_dp_rank=target_dp_rank,
                attention_dp_relax=attention_dp_relax,
                subagent_affinity_id=subagent_affinity_id,
            )
        request = SimpleNamespace(
            num_input_tokens=prompt_len,
            py_scheduling_params=scheduling_params,
            py_conversation_params=None
            if conversation_id is None
            else ConversationParams(conversation_id=conversation_id),
        )
        return RequestQueueItem(req_id, request, child_req_ids=child_req_ids)

    @staticmethod
    def _states(*rank_loads):
        """One RankState per (num_active_requests, num_active_tokens) pair."""
        return [
            RankState(rank=r, num_active_requests=a, num_active_tokens=t)
            for r, (a, t) in enumerate(rank_loads)
        ]

    @classmethod
    def _route(cls, router, items, states=None, max_num_active_requests=8):
        if states is None:
            states = cls._states((0, 0), (0, 0))
        return router.route_requests(states, items, max_num_active_requests)

    @staticmethod
    def _ranks(assigned):
        return {item.id: rank for rank, items in assigned.items() for item in items}

    @staticmethod
    def _enabled_config():
        cfg = AttentionDpConfig(enable_work_aware_routing=True)
        return AttentionDpConfig.model_validate(cfg.model_dump())

    @staticmethod
    def _create(attention_dp_config, kv_connector_manager, is_estimating_kv_cache=False):
        return ADPRouter.create(
            dist=_mock_dist(tp_size=2),
            has_seq_slot_headroom=True,
            kv_cache_manager=SimpleNamespace(
                enable_block_reuse=True, is_estimating_kv_cache=is_estimating_kv_cache
            ),
            attention_dp_config=attention_dp_config,
            kv_connector_manager=kv_connector_manager,
        )

    def test_interface_compliance(self):
        assert isinstance(WorkAwareADPRouter(_mock_dist(tp_size=2)), ADPRouter)

    @staticmethod
    def _sharing_connector():
        return Mock(capacity_only=False, shares_prefixes_across_ranks=True)

    @pytest.mark.parametrize(
        "kv_connector_manager",
        [
            None,
            Mock(capacity_only=True, shares_prefixes_across_ranks=False),
            # Moves KV, but this server's prompts do not come back on every
            # rank: a mooncake-store consumer or producer, or its host-tier chain.
            Mock(capacity_only=False, shares_prefixes_across_ranks=False),
        ],
        ids=["no_connector", "capacity_only", "not_shared"],
    )
    def test_factory_falls_back_without_a_prefix_sharing_connector(self, kv_connector_manager):
        with patch.object(adp_router_module.logger, "warning") as warning:
            router = self._create(self._enabled_config(), kv_connector_manager)
        assert type(router) is DefaultADPRouter
        warning.assert_called_once()
        assert "enable_work_aware_routing" in warning.call_args.args[0]

    def test_factory_default_when_work_aware_routing_is_off(self):
        router = self._create(AttentionDpConfig(), self._sharing_connector())
        assert type(router) is DefaultADPRouter

    def test_estimation_executor_falls_back_silently(self):
        """The estimation executor has no connector; the final executor decides."""
        with patch.object(adp_router_module.logger, "warning") as warning:
            router = self._create(self._enabled_config(), None, is_estimating_kv_cache=True)
        assert type(router) is DefaultADPRouter
        warning.assert_not_called()

    def test_estimate_is_prompt_growth_within_a_conversation(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        steps = [
            (1, 100_000, "conv", 100_000),
            # The next turn reuses the previous prompt; only the growth is prefilled.
            (2, 102_000, "conv", 2_000),
            # A shrinking prompt (non-monotonic turn) has no usable predecessor.
            (3, 50_000, "conv", 50_000),
            # No conversation id: the whole prompt.
            (4, 7_000, None, 7_000),
            # An identical resubmission still counts one token.
            (5, 50_000, "conv", 1),
        ]
        for req_id, prompt_len, conversation_id, expected_work in steps:
            item = self._item(req_id, prompt_len, conversation_id)
            self._route(router, [item])
            assert item.request.py_uncached_prefill_tokens == expected_work, req_id

    def test_a_side_request_keeps_its_conversations_history(self):
        """Requests that share a conversation id but not a prefix (an agent's side
        calls under one session id) do not erase the main thread's history."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        for req_id, prompt_len, expected_work in [
            (1, 120_000, 120_000),
            (2, 6_000, 6_000),
            (3, 123_000, 3_000),
        ]:
            item = self._item(req_id, prompt_len, "session")
            self._route(router, [item])
            assert item.request.py_uncached_prefill_tokens == expected_work, req_id

    def test_requests_of_one_pass_use_the_history_from_before_it(self):
        """A sibling routed in the same pass has not computed its prompt yet."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        self._route(router, [self._item(1, 10_000, "c")])
        second, third = self._item(2, 12_000, "c"), self._item(3, 15_000, "c")
        self._route(router, [second, third])
        assert second.request.py_uncached_prefill_tokens == 2_000
        assert third.request.py_uncached_prefill_tokens == 5_000
        assert router._conv_prompt_lens["c"] == (10_000, 12_000, 15_000)

    def test_conversation_history_is_bounded(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        bound = WorkAwareADPRouter.CONVERSATION_HISTORY
        for i in range(bound + 3):
            self._route(router, [self._item(i, 1_000 * (i + 1), "c")])
        assert router._conv_prompt_lens["c"] == tuple(1_000 * (i + 1) for i in range(3, bound + 3))

    def test_large_prefill_and_small_requests_land_on_different_ranks(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        seeds = [
            self._item(1000 + i, 130_000, conv) for i, conv in enumerate(("a", "b", "c", "whale"))
        ]
        self._route(router, seeds)
        # Same prompt length everywhere, but "whale" brings 100K new tokens and the
        # three others 2K each. Prompt-length balancing would split them 2/2.
        items = [
            self._item(10, 230_000, "whale"),
            self._item(11, 132_000, "a"),
            self._item(12, 132_000, "b"),
            self._item(13, 132_000, "c"),
        ]
        assigned, expected = self._route(router, items)
        ranks = self._ranks(assigned)
        assert ranks[10] != ranks[11] == ranks[12] == ranks[13]
        assert expected == 3

    def test_new_requests_go_to_the_rank_with_less_outstanding_work(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        assigned, _ = self._route(
            router, [self._item(20, 3_000)], states=self._states((0, 50_000), (0, 1_000))
        )
        assert [item.id for item in assigned[1]] == [20]
        assert assigned[0] == []

    def test_expected_count_covers_every_rank_and_respects_capacity(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        items = [self._item(30 + i, 1_000) for i in range(3)]
        assigned, expected = self._route(
            router, items, states=self._states((2, 0), (0, 10**9)), max_num_active_requests=3
        )
        # Rank 0 is least loaded but full after one more request; the rest spill over.
        assert len(assigned[0]) == 1
        assert len(assigned[1]) == 2
        assert expected == 3

    def test_rank_state_counts_only_requests_still_in_context(self):
        router = WorkAwareADPRouter(_mock_dist(tp_rank=1, tp_size=2))
        self._route(router, [self._item(1, 6_000, "x")])
        # Request 40 is estimated at 3_000 (growth over request 1), 41 at 5_000.
        self._route(router, [self._item(40, 9_000, "x"), self._item(41, 5_000)])
        table_before = list(router._estimated_work.items())
        prefilling = SimpleNamespace(
            py_request_id=40,
            is_context_init_state=True,
            py_orig_prompt_len=9_000,
            context_current_position=0,
            context_remaining_length=9_000,
            py_connector_allocation_reported=False,
        )
        # Prefilled, now handing its KV to a generation server.
        transferring = SimpleNamespace(
            py_request_id=41,
            is_context_init_state=False,
            state=LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS,
            is_generation_only_request=False,
            py_orig_prompt_len=5_000,
        )
        unknown = SimpleNamespace(
            py_request_id=99,
            is_context_init_state=True,
            py_orig_prompt_len=700,
            context_current_position=0,
            context_remaining_length=700,
            py_connector_allocation_reported=False,
        )
        state = router.create_rank_state([prefilling, transferring, unknown], [])
        assert (state.rank, state.num_active_requests, state.num_active_tokens) == (1, 3, 3_700)
        # Read-only: no insertion and no LRU touch.
        assert list(router._estimated_work.items()) == table_before

    def test_rank_state_counts_a_started_prefill_by_its_remaining_context(self):
        """Once the connector answers for the allocation, the exact remaining context counts.

        It counts even when it exceeds the estimate, for example when the pool serves less than the
        earlier prompt.
        """
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        self._route(router, [self._item(1, 6_000, "x")])
        item = self._item(2, 9_000, "x")
        self._route(router, [item])
        assert item.request.py_uncached_prefill_tokens == 3_000
        large = self._item(3, 100_000, "y")
        self._route(router, [large])
        assert large.request.py_uncached_prefill_tokens == 100_000

        def started(req_id, prompt_len, served_end):
            return SimpleNamespace(
                py_request_id=req_id,
                is_context_init_state=True,
                py_orig_prompt_len=prompt_len,
                context_current_position=served_end,
                context_remaining_length=prompt_len - served_end,
                py_connector_allocation_reported=True,
            )

        # The pool served less than the earlier prompt: the remainder exceeds the estimate.
        assert router.create_rank_state([started(2, 9_000, 3_000)], []).num_active_tokens == 6_000
        # A remainder below the estimate counts too, not the estimate.
        assert (
            router.create_rank_state([started(3, 100_000, 90_000)], []).num_active_tokens == 10_000
        )

    def test_rank_state_counts_a_request_parked_for_a_connector_load(self):
        """It prefills the rest of its prompt once the load lands."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        self._route(router, [self._item(1, 6_000, "x")])
        items = [self._item(2, 9_000, "x"), self._item(4, 9_000, "x")]
        self._route(router, items)
        assert [item.request.py_uncached_prefill_tokens for item in items] == [3_000, 3_000]

        def parked(req_id, served_end):
            return SimpleNamespace(
                py_request_id=req_id,
                is_context_init_state=False,
                state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
                is_generation_only_request=False,
                py_orig_prompt_len=9_000,
                context_current_position=served_end,
                context_remaining_length=9_000 - served_end,
                # Set before the park, once the connector answered.
                py_connector_allocation_reported=True,
            )

        # A generation-only request in the same state receives its KV instead.
        receiving = SimpleNamespace(
            py_request_id=3,
            is_context_init_state=False,
            state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            is_generation_only_request=True,
            py_orig_prompt_len=4_000,
        )
        # The pool serves less than the estimate assumed: the exact rest counts.
        state = router.create_rank_state([parked(2, 4_000), receiving], [])
        assert state.num_active_tokens == 5_000
        # An offer honoured with nothing (the load is awaited, then discarded).
        state = router.create_rank_state([parked(4, 0)], [])
        assert state.num_active_tokens == 9_000

    def test_rank_state_caps_an_unanswered_estimate_at_the_remaining_context(self):
        """A first chunk dropped after scheduling keeps its cursor at the local match."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        self._route(router, [self._item(1, 6_000, "x")])
        items = [self._item(2, 9_000, "x"), self._item(3, 9_000, "x")]
        self._route(router, items)
        assert [item.request.py_uncached_prefill_tokens for item in items] == [3_000, 3_000]

        def held(req_id, local_match):
            return SimpleNamespace(
                py_request_id=req_id,
                is_context_init_state=True,
                py_orig_prompt_len=9_000,
                context_current_position=local_match,
                context_remaining_length=9_000 - local_match,
                py_connector_allocation_reported=False,
            )

        # The pool still serves the earlier prompt, beyond the local match.
        assert router.create_rank_state([held(2, 2_000)], []).num_active_tokens == 3_000
        # The local match already covers more than the estimate credits.
        assert router.create_rank_state([held(3, 7_000)], []).num_active_tokens == 2_000

    def test_explicit_rank_requests_are_charged(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        strict = self._item(1, 5_000, target_dp_rank=0, attention_dp_relax=False)
        relaxed = self._item(2, 100)
        assigned, _ = self._route(
            router, [relaxed, strict], states=self._states((0, 0), (2, 1_000))
        )
        # Charged, the loads are [5_000, 1_000]; uncharged, [0, 1_000] would pull
        # the relaxed request onto rank 0.
        assert self._ranks(assigned) == {1: 0, 2: 1}

    def test_child_ids_inherit_the_estimate(self):
        """Each n>1 sequence counts its parent's estimate in the rank's load."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        self._route(router, [self._item(6, 1_000, "c")])
        self._route(router, [self._item(7, 1_300, "c", child_req_ids=[501, 502])])
        sequences = [
            SimpleNamespace(
                py_request_id=req_id,
                is_context_init_state=True,
                py_orig_prompt_len=1_300,
                context_current_position=0,
                context_remaining_length=1_300,
                py_connector_allocation_reported=False,
            )
            for req_id in (7, 501, 502)
        ]
        assert router.create_rank_state(sequences, []).num_active_tokens == 3 * 300

    def test_an_n_greater_than_one_request_needs_a_slot_per_sequence(self):
        """An n=3 request becomes three active requests, so it goes where all three fit."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        item = self._item(7, 1_000, child_req_ids=[71, 72])
        assigned, expected = self._route(
            router, [item], states=self._states((3, 0), (1, 5_000)), max_num_active_requests=4
        )
        # Rank 0 is idle but has one slot left; rank 1 fits all three sequences.
        assert self._ranks(assigned) == {7: 1}
        assert expected == 4

    def test_a_request_no_rank_fits_goes_where_room_is_left(self):
        """Admission checks only the total, so no rank may fit every sequence;
        a rank with some room still beats a full one with less load."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=3))
        item = self._item(7, 1_000, child_req_ids=[71, 72])
        assigned, _ = self._route(
            router,
            [item],
            states=self._states((4, 0), (2, 50_000), (2, 40_000)),
            max_num_active_requests=4,
        )
        assert self._ranks(assigned) == {7: 2}

    def test_an_n_greater_than_one_request_adds_the_estimate_per_sequence(self):
        """Each sequence counts its estimate at the next gather, so routing charges it now."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        parent = self._item(1, 1_000, child_req_ids=[11, 12])
        single = self._item(2, 500)
        assigned, expected = self._route(
            router, [parent, single], states=self._states((0, 0), (0, 1_500))
        )
        # Three sequences of 1_000 make rank 0 the busier one.
        assert self._ranks(assigned) == {1: 0, 2: 1}
        assert expected == 3

    def test_explicit_rank_children_take_slots_too(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        strict = self._item(
            1, 1_000, target_dp_rank=0, attention_dp_relax=False, child_req_ids=[11, 12]
        )
        relaxed = self._item(2, 100)
        assigned, expected = self._route(
            router,
            [relaxed, strict],
            states=self._states((0, 0), (0, 2_500)),
            max_num_active_requests=3,
        )
        # The strict request's three sequences fill rank 0 and load it with 3_000.
        assert self._ranks(assigned) == {1: 0, 2: 1}
        assert expected == 3

    def test_a_relaxed_explicit_request_keeps_its_rank_only_if_every_sequence_fits(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        first = self._item(1, 1_000, target_dp_rank=0, child_req_ids=[11, 12])
        second = self._item(2, 1_000, target_dp_rank=0, child_req_ids=[21, 22])
        # Rank 0 is busier, so balanced placement alone would start on rank 1.
        assigned, expected = self._route(
            router,
            [first, second],
            states=self._states((0, 5_000), (0, 0)),
            max_num_active_requests=3,
        )
        # The first keeps its rank and fills it; the second would make it 6 sequences.
        assert self._ranks(assigned) == {1: 0, 2: 1}
        assert expected == 3

    def test_a_relaxed_explicit_request_spills_when_a_strict_one_fills_its_rank(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        strict = self._item(
            1, 1_000, target_dp_rank=0, attention_dp_relax=False, child_req_ids=[11, 12]
        )
        relaxed = self._item(2, 100, target_dp_rank=0)
        assigned, _ = self._route(
            router,
            [relaxed, strict],
            states=self._states((0, 0), (0, 0)),
            max_num_active_requests=3,
        )
        assert self._ranks(assigned) == {1: 0, 2: 1}

    def test_strict_requests_stay_on_their_rank(self):
        """Admission reserves one slot per strict request, so routing must not move one."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        first = self._item(
            1, 1_000, target_dp_rank=0, attention_dp_relax=False, child_req_ids=[11, 12]
        )
        second = self._item(2, 1_000, target_dp_rank=0, attention_dp_relax=False)
        assigned, _ = self._route(
            router, [first, second], states=self._states((0, 0), (0, 0)), max_num_active_requests=3
        )
        assert self._ranks(assigned) == {1: 0, 2: 0}

    def test_history_is_recorded_in_queue_order(self):
        """Strict requests are placed first, but the history keeps the order requests came in."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        relaxed = self._item(1, 1_000, "c")
        strict = self._item(2, 2_000, "c", target_dp_rank=0, attention_dp_relax=False)
        self._route(router, [relaxed, strict])
        assert router._conv_prompt_lens["c"] == (1_000, 2_000)
        # The next turn extends the longer prompt and is charged only its growth.
        follow_up = self._item(3, 2_100, "c")
        self._route(router, [follow_up])
        assert follow_up.request.py_uncached_prefill_tokens == 100

    def test_estimate_published_only_when_enabled(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        first = self._item(1, 1_000, "a")
        self._route(router, [first])
        assert not hasattr(first.request, "py_uncached_prefill_tokens")
        router.set_publish_uncached_estimate(True)
        second = self._item(2, 1_500, "a")
        self._route(router, [second])
        assert second.request.py_uncached_prefill_tokens == 500

    def test_estimate_keyed_by_own_conversation_id(self):
        """Sub-agents share their parent's affinity id but not its prompt history."""
        router = WorkAwareADPRouter(_mock_dist(tp_size=2))
        router.set_publish_uncached_estimate(True)
        parent = self._item(0, 3_000, "parent")
        self._route(router, [parent])
        assert parent.request.py_uncached_prefill_tokens == 3_000
        # Keyed by the affinity id, this would count as 1_000 of growth over the parent.
        child = self._item(1, 4_000, "child", subagent_affinity_id="parent")
        self._route(router, [child])
        assert child.request.py_uncached_prefill_tokens == 4_000
        child_turn2 = self._item(2, 4_500, "child", subagent_affinity_id="parent")
        self._route(router, [child_turn2])
        assert child_turn2.request.py_uncached_prefill_tokens == 500
        # The parent's history is its own too: growth over its 3_000 prompt.
        parent_turn2 = self._item(3, 3_200, "parent")
        self._route(router, [parent_turn2])
        assert parent_turn2.request.py_uncached_prefill_tokens == 200

    def test_routing_is_deterministic_across_ranks(self):
        """Every rank routes the same inputs, so placements and tables must agree."""

        def batches():
            return [
                [self._item(1, 8_000, "A"), self._item(2, 3_000, "B"), self._item(3, 500)],
                [
                    self._item(4, 9_000, "A", child_req_ids=[40, 41]),
                    self._item(5, 2_000, "C", target_dp_rank=1, attention_dp_relax=False),
                    self._item(6, 3_500, "B"),
                ],
                [
                    self._item(7, 12_000, "A"),
                    self._item(8, 1_000, "C"),
                    self._item(9, 700, target_dp_rank=0),
                ],
            ]

        def run(tp_rank):
            router = WorkAwareADPRouter(_mock_dist(tp_rank=tp_rank, tp_size=2))
            results = []
            for batch in batches():
                assigned, expected = self._route(
                    router, batch, states=self._states((1, 2_000), (0, 0))
                )
                results.append(
                    (
                        {rank: [item.id for item in items] for rank, items in assigned.items()},
                        expected,
                    )
                )
            return router, results

        r0, results0 = run(0)
        r1, results1 = run(1)
        assert results0 == results1
        assert list(r0._conv_prompt_lens.items()) == list(r1._conv_prompt_lens.items())
        assert list(r0._estimated_work.items()) == list(r1._estimated_work.items())

    def test_routing_matches_when_prompts_go_only_to_owners(self):
        """Under prompts_to_owners, rank 0 routes the requests with their prompts.

        The other ranks route copies whose request holds a one-token
        placeholder and whose queue item carries the real length; placements
        and tables must still agree.
        """
        batch = [(1, 500, "B"), (2, 8_000, "A"), (3, 400, None), (4, 3_000, "B")]

        def run(tp_rank, without_prompts):
            router = WorkAwareADPRouter(_mock_dist(tp_rank=tp_rank, tp_size=2))
            items = []
            for req_id, prompt_len, conversation_id in batch:
                item = self._item(req_id, prompt_len, conversation_id)
                if without_prompts:
                    # As RequestBroadcaster's `_without_prompt` sends it.
                    item.request.num_input_tokens = 1
                    item = replace(item, num_input_tokens=prompt_len)
                items.append(item)
            assigned, expected = self._route(router, items)
            return router, self._ranks(assigned), expected

        r0, ranks0, expected0 = run(0, without_prompts=False)
        r1, ranks1, expected1 = run(1, without_prompts=True)
        assert (ranks1, expected1) == (ranks0, expected0)
        assert ranks0 == {1: 1, 2: 0, 3: 1, 4: 1}
        assert list(r1._conv_prompt_lens.items()) == list(r0._conv_prompt_lens.items())
        assert list(r1._estimated_work.items()) == list(r0._estimated_work.items())
        assert r1._estimated_work[2] == 8_000

    def test_lru_tables_are_bounded(self):
        router = WorkAwareADPRouter(_mock_dist(tp_size=2), max_entries=2)
        for i in range(5):
            self._route(router, [self._item(i, 1_000 + i, f"c{i}")])
        assert list(router._conv_prompt_lens) == ["c3", "c4"]
        assert list(router._estimated_work) == [3, 4]

    @pytest.mark.parametrize(
        "other_mode",
        [
            "kv_cache_routing_conversation_affinity",
            "enable_kv_cache_aware_routing",
            "enable_kv_balanced_admission",
        ],
    )
    def test_work_aware_rejects_other_routing_modes(self, other_mode):
        with pytest.raises(ValueError, match="enable_work_aware_routing"):
            AttentionDpConfig(enable_work_aware_routing=True, **{other_mode: True})

    def test_work_aware_config_alone_validates(self):
        cfg = AttentionDpConfig(enable_work_aware_routing=True)
        assert cfg.enable_work_aware_routing is True
        assert AttentionDpConfig().enable_work_aware_routing is False


class TestNumInputTokens:
    """The cheap token-count accessor used by the routers (avoids copying the
    full input_token_ids list just to count it)."""

    def test_none_request(self):
        assert _num_input_tokens(None) == 0

    def test_prefers_num_input_tokens_without_touching_token_list(self):
        """When num_input_tokens is available it must be used, and the heavy
        input_token_ids getter must NOT be accessed."""

        class _Req:
            num_input_tokens = 1234

            @property
            def input_token_ids(self):  # materializing it would be a regression
                raise AssertionError("input_token_ids must not be materialized")

        assert _num_input_tokens(_Req()) == 1234


def _gen_item(
    req_id,
    num_tokens,
    priority=DEFAULT_REQUEST_PRIORITY,
    request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY,
):
    request = SimpleNamespace(
        num_input_tokens=num_tokens,
        request_type=request_type,
        py_scheduling_params=None,
        py_conversation_params=None,
        priority=priority,
    )
    return RequestQueueItem(req_id, request)


def _gen_queue(token_counts):
    return FCFSWaitingQueue([_gen_item(i, n) for i, n in enumerate(token_counts)])


def _states(tokens, active):
    return [
        RankState(rank=r, num_active_requests=a, num_active_tokens=t)
        for r, (t, a) in enumerate(zip(tokens, active))
    ]


def _ids(items):
    return [item.id for item in items]


def _kv_router(tp_size):
    return DefaultADPRouter(dist=_mock_dist(tp_size=tp_size), kv_balanced_admission=True)


@pytest.mark.parametrize(
    "tokens,loads,counts,slots,budget,forced,groups,expected",
    [
        # More candidates than slots: closest to the mean load.
        ([5000, 200, 1500], [15000, 6000], [3, 3], 4, 2, None, None, [(0, 1), (1, 0)]),
        ([1, 2, 3, 4, 5], [0, 0, 0], [2, 0, 3], 2, 5, None, None, [(1, 1), (0, 1)]),
        # The largest request count is not raised while another rank can take the request.
        ([100, 100, 100], [0, 50000, 60000], [2, 1, 1], 16, 2, None, None, [(0, 1), (1, 2)]),
        ([20000], [100000, 10000, 95000, 99000], [6, 4, 2, 2], 16, 1, None, None, [(0, 1)]),
        # Whole window: largest first, best fit below the KV maximum.
        ([1000, 9000], [0, 5000], [0, 0], 4, 4, None, None, [(1, 0), (0, 1)]),
        ([30000], [100000, 20000, 60000], [4, 3, 3], 16, 1, None, None, [(0, 2)]),
        # Forced candidates first.
        ([9000, 100], [100, 50], [0, 0], 1, 1, [True, False], None, [(0, 1)]),
        # Groups go in order, even against a better fit or a forced candidate.
        ([9000, 100], [50000, 50000], [7, 8], 8, 1, None, None, [(1, 0)]),
        ([9000, 100], [50000, 50000], [7, 8], 8, 1, None, [0, 1], [(0, 0)]),
        ([300, 9000], [0, 0], [7, 8], 8, 1, [False, True], [0, 1], [(0, 0)]),
        ([100, 200, 9000, 50], [0, 0], [0, 0], 8, 3, None, [0, 0, 1, 1], [(1, 0), (0, 1), (3, 0)]),
        # Requests of different groups admitted together are placed largest first:
        # best fit when the whole window is admitted, else the least-loaded rank.
        ([1000, 50000], [100000, 0], [7, 7], 8, 2, None, [0, 1], [(1, 1), (0, 0)]),
        ([1000, 50000, 3000], [100000, 0], [7, 7], 8, 2, None, [0, 1, 2], [(1, 1), (0, 0)]),
        # A round of 7 admissions on 3 ranks may fill a rank up to ceil(7 / 3) = 3.
        (
            [90] + [10] * 6,
            [0, 0, 0],
            [0, 0, 0],
            4,
            7,
            None,
            None,
            [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (6, 2)],
        ),
        ([1], [0], [0], 1, 0, None, None, []),
    ],
)
def test_plan_kv_balanced_admission(tokens, loads, counts, slots, budget, forced, groups, expected):
    forced = forced or [False] * len(tokens)
    assert (
        plan_kv_balanced_admission(tokens, forced, loads, counts, slots, budget, groups) == expected
    )


class TestDefaultADPRouterKVBalance:
    @pytest.mark.parametrize(
        "config,enabled",
        [
            (None, False),
            (AttentionDpConfig(), False),
            (AttentionDpConfig(enable_kv_balanced_admission=True), True),
        ],
    )
    def test_config_turns_it_on(self, config, enabled):
        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2), has_seq_slot_headroom=False, attention_dp_config=config
        )
        assert type(router) is DefaultADPRouter and router.kv_balanced_admission is enabled
        chosen, placement = router.pop_requests(
            _gen_queue([8000, 300, 400]), _states([20000, 21000], [8, 7]), 1, 8
        )
        assert (_ids(chosen), placement) == (([2], {2: 1}) if enabled else ([0], {}))

    def test_pop_plans_the_rank_and_ages_the_rest(self):
        router = _kv_router(2)
        queue = _gen_queue([8000, 300, 400])
        states = _states([20000, 21000], [8, 7])  # only rank 1 has a slot
        chosen, placement = router.pop_requests(queue, states, 4, max_num_active_requests=8)
        assert _ids(chosen) == [2] and placement == {2: 1} and _ids(queue) == [0, 1]
        assert router._kv_balance_skipped_rounds == {0: 1, 1: 1}
        # A round that admits nothing does not age.
        assert router.pop_requests(queue, _states([0, 0], [8, 8]), 4, 8) == ([], {})
        assert router._kv_balance_skipped_rounds == {0: 1, 1: 1}

    def test_model_planner_replaces_the_window_and_the_plan(self):
        calls = {}

        class Planner:
            def window(self, max_new_requests, free_slots):
                calls["window"] = (max_new_requests, free_slots)
                return 2

            def plan(self, **kwargs):
                calls["plan"] = kwargs
                return [(1, 0)]

        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2),
            has_seq_slot_headroom=False,
            attention_dp_config=AttentionDpConfig(enable_kv_balanced_admission=True),
            kv_balanced_admission_planner=Planner(),
        )
        queue = _gen_queue([8000, 300, 400])
        chosen, placement = router.pop_requests(queue, _states([20000, 21000], [6, 7]), 4, 8)
        assert (_ids(chosen), placement) == ([1], {1: 0})
        assert _ids(queue) == [0, 2]
        assert calls["window"] == (4, 3)
        assert calls["plan"] == dict(
            candidate_tokens=[8000, 300],
            candidate_forced=[False, False],
            rank_tokens=[20000, 21000],
            rank_num_requests=[6, 7],
            max_requests_per_rank=8,
            max_new_requests=4,
            candidate_groups=calls["plan"]["candidate_groups"],
        )
        assert len(calls["plan"]["candidate_groups"]) == 2
        assert isinstance(router, DefaultADPRouter)
        assert router._kv_balance_skipped_rounds == {0: 1}

    def test_request_passed_over_too_often_is_admitted_next(self):
        router = _kv_router(2)
        router._kv_balance_skipped_rounds = {0: KV_BALANCE_MAX_SKIPPED_ROUNDS}
        chosen, _ = router.pop_requests(
            _gen_queue([8000, 300]), _states([20000, 21300], [7, 8]), 4, 8
        )
        assert _ids(chosen) == [0]
        assert router._kv_balance_skipped_rounds == {1: 1}

    def test_only_the_head_window_is_considered(self):
        router = _kv_router(2)
        # The best fit (10 tokens) sits just behind the window.
        queue = _gen_queue([1000] * KV_BALANCE_WINDOW + [10])
        chosen, _ = router.pop_requests(
            queue, _states([0, 0], [0, 1]), 1, max_num_active_requests=1
        )
        assert _ids(chosen) == [0]

    def test_burst_is_planned_in_one_round(self):
        router = _kv_router(4)
        queue = _gen_queue([1000 * (1 + i % 7) for i in range(2 * KV_BALANCE_WINDOW)])
        chosen, placement = router.pop_requests(queue, _states([0] * 4, [0] * 4), 64, 16)
        assert len(chosen) == 2 * KV_BALANCE_WINDOW and not queue
        assert set(placement) == set(_ids(chosen))

    @pytest.mark.parametrize(
        "case", ["config_off", "kv_balance_off", "context_request", "single_rank"]
    )
    def test_fifo_fallback(self, case):
        single_rank = case == "single_rank"
        router = DefaultADPRouter(
            dist=_mock_dist(tp_size=1 if single_rank else 2),
            kv_balanced_admission=case != "config_off",
        )
        queue = _gen_queue([8000, 300, 400])
        if case == "context_request":
            context_type = RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION
            queue.add_request(_gen_item(3, 400, request_type=context_type))
        states = _states([0], [7]) if single_rank else _states([20000, 21000], [8, 7])
        chosen, placement = router.pop_requests(
            queue, states, 1, 8, kv_balance=case != "kv_balance_off"
        )
        assert _ids(chosen) == [0] and placement == {}
        assert router._kv_balance_skipped_rounds == {}

    def test_route_follows_the_plan_and_uses_the_heap_without_one(self):
        router = _kv_router(2)
        items = [_gen_item(i, n) for i, n in enumerate([9000, 3000, 3000, 3000])]
        states = _states([0, 0], [0, 0])
        assignment, expected = router.route_requests(states, items, 4)
        assert [len(assignment[r]) for r in range(2)] == [2, 2] and expected == 2
        plan = {item.id: 1 for item in items}
        assignment, expected = router.route_requests(states, items, 4, plan)
        assert assignment == {0: [], 1: items} and expected == 4

    def test_no_capacity_does_not_touch_the_queue(self):
        class _UntouchableQueue(FCFSWaitingQueue):
            def peek_requests(self, k):
                raise AssertionError("queue read without capacity")

            def __iter__(self):
                raise AssertionError("queue read without capacity")

        router = _kv_router(2)
        queue = _UntouchableQueue([_gen_item(i, 100) for i in range(4)])
        assert router.pop_requests(queue, _states([0, 0], [0, 0]), 0, 8) == ([], {})

    def test_large_priority_queue_is_not_sorted(self, monkeypatch):
        def _no_full_scan(self, *args):
            raise AssertionError("whole priority heap sorted or rebuilt")

        monkeypatch.setattr(PriorityWaitingQueue, "__iter__", _no_full_scan)
        monkeypatch.setattr(PriorityWaitingQueue, "remove_by_ids", _no_full_scan)
        queue = PriorityWaitingQueue()
        queue.add_requests(_gen_item(i, 100 + i % 50, priority=(i % 5) / 10) for i in range(2000))
        router = _kv_router(2)
        chosen, _ = router.pop_requests(queue, _states([0, 0], [0, 0]), 4, 8)
        # Only top-priority requests (ids 4, 9, 14, ...) are admitted.
        assert len(chosen) == 4 and all(item.id % 5 == 4 for item in chosen)
        assert len(queue) == 2000 - 4

    @pytest.mark.parametrize("policy", ["fcfs", "priority"])
    def test_requests_not_admitted_keep_their_queue_order(self, policy):
        items = [_gen_item(i, 8000 if i % 3 else 300, priority=(i * 3 % 4) / 10) for i in range(40)]
        queue = FCFSWaitingQueue(items) if policy == "fcfs" else PriorityWaitingQueue()
        if policy == "priority":
            queue.add_requests(items)
        order = _ids(queue)
        router = _kv_router(2)
        admitted, _ = router.pop_requests(queue, _states([20000, 21000], [7, 7]), 2, 8)
        chosen = set(_ids(admitted))
        assert len(chosen) == 2 and chosen <= set(order[:KV_BALANCE_WINDOW])
        assert [queue.pop_request().id for _ in range(len(queue))] == [
            i for i in order if i not in chosen
        ]

    def test_lower_priority_request_waits_for_a_higher_priority_one(self):
        router = _kv_router(2)
        queue = PriorityWaitingQueue()
        # By KV alone the 100-token request fits rank 0 better.
        queue.add_requests([_gen_item(0, 100, priority=0.5), _gen_item(1, 9000, priority=0.9)])
        chosen, _ = router.pop_requests(queue, _states([50000, 50000], [7, 8]), 1, 8)
        assert _ids(chosen) == [1] and _ids(queue) == [0]

    def test_priority_displacement_restarts_the_skip_count(self):
        router = _kv_router(2)
        queue = PriorityWaitingQueue()
        queue.add_requests(_gen_item(i, 100 + i) for i in range(KV_BALANCE_WINDOW))
        states = _states([0, 0], [0, 0])
        router.pop_requests(queue, states, 1, 8)
        passed_over = set(router._kv_balance_skipped_rounds)
        assert len(passed_over) == KV_BALANCE_WINDOW - 1
        # Higher-priority arrivals push the passed-over requests out of the window.
        queue.add_requests(
            _gen_item(KV_BALANCE_WINDOW + i, 100, priority=1.0) for i in range(KV_BALANCE_WINDOW)
        )
        router.pop_requests(queue, states, 1, 8)
        assert not passed_over & set(router._kv_balance_skipped_rounds)

    def test_gen_admission_order_is_kept_and_reported(self):
        router = _kv_router(2)
        queue = GenAdmissionWaitingQueue(GenAdmissionConfig(ttft_percentile=100.0))
        for i in range(KV_BALANCE_WINDOW + 8):
            item = _gen_item(i, 8000 if i % 3 else 300)
            # Original arrival runs opposite to the GEN arrival order.
            item.admit_arrival, item.admit_orig_arrival = float(i), float(-i)
            queue.add_request(item)
        order = _ids(queue.peek_requests(len(queue)))
        chosen, _ = router.pop_requests(queue, _states([20000, 21000], [7, 7]), 2, 8)
        assert set(_ids(chosen)) == set(order[:2])
        assert queue.admitted_by_tier == {TIER_OLDEST: 2}
        assert [queue.pop_request().id for _ in range(len(queue))] == order[2:]

    def test_equal_priorities_admit_like_fcfs(self):
        rng = random.Random(0)
        routers = [_kv_router(4) for _ in range(2)]
        queues = [FCFSWaitingQueue(), PriorityWaitingQueue()]
        tokens, counts = [0] * 4, [0] * 4
        next_id = 0
        for _ in range(60):
            for _ in range(rng.choice([0, 1, 3])):
                length = int(rng.lognormvariate(9.0, 1.0))
                for queue in queues:
                    queue.add_request(_gen_item(next_id, length))
                next_id += 1
            states = _states(tokens, counts)
            budget = rng.choice([0, 1, 2])
            (fcfs, fcfs_plan), (prio, prio_plan) = [
                r.pop_requests(q, states, budget, 8) for r, q in zip(routers, queues)
            ]
            assert _ids(fcfs) == _ids(prio) and fcfs_plan == prio_plan
            assert _ids(queues[0]) == _ids(queues[1])
            assignment, _ = routers[0].route_requests(states, fcfs, 8, fcfs_plan)
            for rank, assigned in assignment.items():
                counts[rank] += len(assigned)
                tokens[rank] += sum(item.request.num_input_tokens for item in assigned)
            for rank in range(4):  # requests finish now and then
                if counts[rank] and rng.random() < 0.3:
                    counts[rank] -= 1
                    tokens[rank] = tokens[rank] * counts[rank] // (counts[rank] + 1)

    def test_trickle_fill_keeps_the_largest_request_count_at_the_fair_share(self):
        """Gen-only fill without departures: no rank goes above ceil(requests / ranks)."""
        num_ranks, slots = 16, 16
        rng = random.Random(0)
        router = _kv_router(num_ranks)
        tokens, counts = [0] * num_ranks, [0] * num_ranks
        queue = FCFSWaitingQueue()
        next_id = 0
        while next_id < num_ranks * slots or queue:
            for _ in range(min(rng.choice([1, 2]), num_ranks * slots - next_id)):
                queue.add_request(_gen_item(next_id, int(rng.lognormvariate(9.5, 1.0))))
                next_id += 1
            states = _states(tokens, counts)
            chosen, placement = router.pop_requests(queue, states, len(queue), slots)
            assignment, _ = router.route_requests(states, chosen, slots, placement)
            for rank, items in assignment.items():
                counts[rank] += len(items)
                tokens[rank] += sum(item.request.num_input_tokens for item in items)
            assert max(counts) == -(-sum(counts) // num_ranks), counts
        assert counts == [slots] * num_ranks

    @pytest.mark.parametrize("router_cls", [ConversationAwareADPRouter, WorkAwareADPRouter])
    def test_affinity_routers_keep_fifo_admission(self, router_cls):
        router = router_cls(dist=_mock_dist(tp_size=2))
        queue = _gen_queue([8000, 300, 400])
        states = _states([20000, 21000], [8, 7])
        chosen, placement = router.pop_requests(queue, states, 1, 8)
        assert _ids(chosen) == [0] and placement == {}
        # Called as PyExecutor calls it, with the (empty) planned ranks by keyword.
        assignment, _ = router.route_requests(states, chosen, 8, placement=placement)
        assert [item.id for items in assignment.values() for item in items] == [0]


class TestDefaultADPRouterGraphBucket:
    """Tests for CUDA-graph batch-size bucket ordering in DefaultADPRouter."""

    def test_prefers_smaller_next_graph_bucket_over_token_load(self):
        """A rank whose next request lands in bucket 16 wins over a lower-token rank in bucket 24."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[1, 2, 4, 8, 16, 24, 32])
        # expected_num_active_requests = max(ceil((16 + 15 + 17 + 1) / 3), 17) = 17, so rank 0 and
        # rank 1 are eligible; rank 1's next bucket is 16 while rank 0's next bucket is 24.
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=15, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=17, num_active_tokens=100000),
        ]
        req = _gen_item(1, 2000)
        assignment, _ = router.route_requests(states, [req], max_num_active_requests=32)
        assert [item.id for item in assignment[0]] == []
        assert [item.id for item in assignment[1]] == [1]
        assert [item.id for item in assignment[2]] == []

    def test_disabled_bucket_key_keeps_token_first_placement(self):
        """Without cuda_graph_batch_sizes, routing preserves token-first placement."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=None)
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=15, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=17, num_active_tokens=100000),
        ]
        req = _gen_item(1, 2000)
        assignment, _ = router.route_requests(states, [req], max_num_active_requests=32)
        assert [item.id for item in assignment[0]] == [1]
        assert [item.id for item in assignment[1]] == []
        assert [item.id for item in assignment[2]] == []

    def test_same_bucket_tie_breaks_by_tokens_then_requests(self):
        """Ranks whose next request lands in the same bucket still pick the lower-token rank."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 32])
        # expected_num_active_requests = max(ceil((12 + 10 + 14 + 1) / 3), 14) = 14, so rank 0 and
        # rank 1 are both eligible and both stay inside bucket 16.
        states = [
            RankState(rank=0, num_active_requests=12, num_active_tokens=4000),
            RankState(rank=1, num_active_requests=10, num_active_tokens=9000),
            RankState(rank=2, num_active_requests=14, num_active_tokens=20000),
        ]
        req = _gen_item(7, 1000)
        assignment, _ = router.route_requests(states, [req], max_num_active_requests=32)
        assert [item.id for item in assignment[0]] == [7]
        assert [item.id for item in assignment[1]] == []
        assert [item.id for item in assignment[2]] == []

    def test_multiple_new_requests_recompute_bucket_after_each_assignment(self):
        """After rank 1 reaches bucket 16, the next request spills to the lower-token rank."""
        dist = _mock_dist(tp_size=2)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 24, 32])
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=15, num_active_tokens=50000),
        ]
        reqs = [_gen_item(10, 4000), _gen_item(11, 2000)]
        assignment, _ = router.route_requests(states, reqs, max_num_active_requests=32)
        # Largest request (id 10) fills rank 1's bucket-16 slot; id 11 then sees both ranks at
        # bucket 24 and goes to rank 0 (fewer tokens).
        assert [item.id for item in assignment[1]] == [10]
        assert [item.id for item in assignment[0]] == [11]

    def test_graph_bucket_helper_rounds_up_and_passes_through_above_max(self):
        router = DefaultADPRouter(
            dist=_mock_dist(tp_size=2), cuda_graph_batch_sizes=[8, 16, 8, -1, True]
        )
        assert router._cuda_graph_batch_sizes == (8, 16)
        assert router._graph_bucket(1) == 8
        assert router._graph_bucket(8) == 8
        assert router._graph_bucket(9) == 16
        assert router._graph_bucket(17) == 17
        assert router._graph_bucket(20) == 20

    def test_round_above_largest_captured_size_falls_back_to_token_order(self):
        """Past the largest captured graph size, decode runs eagerly so token-first applies."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16])
        states = [
            RankState(rank=0, num_active_requests=20, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=18, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=30, num_active_tokens=0),
        ]
        req = _gen_item(1, 500)
        assignment, _ = router.route_requests(states, [req], max_num_active_requests=32)
        assert [item.id for item in assignment[0]] == [1]
        assert [item.id for item in assignment[1]] == []
        assert [item.id for item in assignment[2]] == []

    def test_context_only_round_falls_back_to_token_order(self):
        """Disaggregated context-only rounds never join decode graphs, so token-first applies."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[1, 2, 4, 8, 16, 24, 32])
        states = [
            RankState(rank=0, num_active_requests=1, num_active_tokens=32000),
            RankState(rank=1, num_active_requests=2, num_active_tokens=2000),
            RankState(rank=2, num_active_requests=3, num_active_tokens=3000),
        ]
        ctx_req = _MockRequest(
            input_token_ids=[1] * 32000,
            py_scheduling_params=None,
            request_type=RequestType.REQUEST_TYPE_CONTEXT_ONLY,
        )
        item = RequestQueueItem(id=5, request=ctx_req)
        assignment, _ = router.route_requests(states, [item], max_num_active_requests=32)
        assert [it.id for it in assignment[0]] == []
        assert [it.id for it in assignment[1]] == [5]
        assert [it.id for it in assignment[2]] == []

    def test_explicit_rank_context_only_triggers_token_order_for_remaining_requests(self):
        """An explicit-rank context-only request still disables bucket ordering for the round."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 24, 32])
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=14, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=17, num_active_tokens=100000),
        ]
        ctx_req = _MockRequest(
            input_token_ids=[1] * 2000,
            py_scheduling_params=SimpleNamespace(attention_dp_rank=1, attention_dp_relax=False),
            request_type=RequestType.REQUEST_TYPE_CONTEXT_ONLY,
        )
        pinned_ctx = RequestQueueItem(id=5, request=ctx_req)
        unpinned_gen = _gen_item(6, 2000)
        assignment, _ = router.route_requests(
            states, [pinned_ctx, unpinned_gen], max_num_active_requests=32
        )
        assert [it.id for it in assignment[0]] == [6]
        assert [it.id for it in assignment[1]] == [5]
        assert [it.id for it in assignment[2]] == []

    def test_multi_return_child_requests_fall_back_to_token_order(self):
        """Multi-return requests expand 1 + len(child_req_ids) rows on one rank; keep token order."""
        dist = _mock_dist(tp_size=4)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 24, 32])
        states = [
            RankState(rank=0, num_active_requests=5, num_active_tokens=600),
            RankState(rank=1, num_active_requests=8, num_active_tokens=1200),
            RankState(rank=2, num_active_requests=9, num_active_tokens=1500),
            RankState(rank=3, num_active_requests=9, num_active_tokens=1500),
        ]

        def _multi_return_item(req_id: int, prompt_len: int, num_children: int = 3):
            req = _MockRequest(
                input_token_ids=[1] * prompt_len,
                py_scheduling_params=None,
                request_type=RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION,
            )
            return RequestQueueItem(
                id=req_id,
                request=req,
                child_req_ids=[req_id * 100 + i for i in range(num_children)],
            )

        reqs = [
            _multi_return_item(1, 800),
            _multi_return_item(2, 400),
            _multi_return_item(3, 200),
        ]
        assignment, _ = router.route_requests(states, reqs, max_num_active_requests=32)
        # Expanding each assigned item by 1 + len(child_req_ids) (= 4 rows) keeps the busiest rank
        # at 13 rows (shared bucket 16) rather than placing all 3 parents on rank 0 (17 -> bucket 24).
        decode_rows = [
            states[r].num_active_requests
            + sum(1 + len(item.child_req_ids or ()) for item in assignment[r])
            for r in range(4)
        ]
        assert decode_rows == [13, 12, 9, 9]
        assert router._graph_bucket(max(decode_rows)) == 16

    def test_explicit_rank_child_request_triggers_token_order_for_remaining_requests(self):
        """An explicit-rank multi-return request also disables bucket ordering for the round."""
        dist = _mock_dist(tp_size=3)
        router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 24, 32])
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=14, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=17, num_active_tokens=100000),
        ]
        pinned_req = _MockRequest(
            input_token_ids=[1] * 2000,
            py_scheduling_params=SimpleNamespace(attention_dp_rank=1, attention_dp_relax=False),
            request_type=RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION,
        )
        pinned_multi = RequestQueueItem(id=5, request=pinned_req, child_req_ids=[501, 502])
        unpinned_gen = _gen_item(6, 2000)
        assignment, _ = router.route_requests(
            states, [pinned_multi, unpinned_gen], max_num_active_requests=32
        )
        assert [it.id for it in assignment[0]] == [6]
        assert [it.id for it in assignment[1]] == [5]
        assert [it.id for it in assignment[2]] == []

    @pytest.mark.parametrize(
        ("config", "expected_sizes"),
        [
            (None, ()),
            (AttentionDpConfig(), ()),
            (AttentionDpConfig(enable_cuda_graph_bucket_routing=True), (8, 16, 32)),
        ],
        ids=["config_none", "default_off", "opt_in_enabled"],
    )
    def test_factory_gates_cuda_graph_batch_sizes_on_opt_in_flag(self, config, expected_sizes):
        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2),
            has_seq_slot_headroom=False,
            attention_dp_config=config,
            cuda_graph_batch_sizes=[32, 8, 16, 8],
        )
        assert isinstance(router, DefaultADPRouter)
        assert router._cuda_graph_batch_sizes == expected_sizes

    @pytest.mark.parametrize("enabled", [False, True], ids=["default_off", "opt_in_enabled"])
    def test_factory_helix_fallback_respects_cuda_graph_bucket_routing_flag(self, enabled):
        dist = _mock_dist(tp_size=2)
        dist.has_cp_helix = True
        kv_mgr = SimpleNamespace(enable_block_reuse=True)
        config = AttentionDpConfig(
            enable_kv_cache_aware_routing=True,
            enable_cuda_graph_bucket_routing=enabled,
        )
        router = ADPRouter.create(
            dist=dist,
            has_seq_slot_headroom=False,
            kv_cache_manager=kv_mgr,
            attention_dp_config=config,
            cuda_graph_batch_sizes=[32, 8, 16],
        )
        assert isinstance(router, DefaultADPRouter)
        assert router._cuda_graph_batch_sizes == ((8, 16, 32) if enabled else ())

    def test_default_factory_preserves_token_first_on_two_rank_gen_round(self):
        """With default AttentionDpConfig, padded GEN routing keeps token-first ownership."""
        dist = _mock_dist(tp_size=2)
        router = ADPRouter.create(
            dist=dist,
            has_seq_slot_headroom=False,
            attention_dp_config=AttentionDpConfig(),
            cuda_graph_batch_sizes=[8, 16, 24, 32],
        )
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=15, num_active_tokens=50000),
        ]
        reqs = [_gen_item(10, 32000), _gen_item(11, 1000)]
        assignment, _ = router.route_requests(states, reqs, max_num_active_requests=32)
        assert [item.id for item in assignment[0]] == [10]
        assert [item.id for item in assignment[1]] == [11]
        token_loads = [
            states[r].num_active_tokens + sum(it.request.num_input_tokens for it in assignment[r])
            for r in range(2)
        ]
        assert max(token_loads) == 51000
        per_rank_counts = [states[r].num_active_requests + len(assignment[r]) for r in range(2)]
        assert per_rank_counts == [17, 16]
        assert (
            DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=[8, 16, 24, 32])._graph_bucket(
                max(per_rank_counts)
            )
            == 24
        )

    def test_resolve_adp_cuda_graph_batch_sizes_gates_on_config_and_padding(self):
        from tensorrt_llm._torch.pyexecutor.py_executor import _resolve_adp_cuda_graph_batch_sizes

        active_cfg = object()
        assert _resolve_adp_cuda_graph_batch_sizes(
            SimpleNamespace(
                cuda_graph_config=active_cfg,
                cuda_graph_padding_enabled=True,
                cuda_graph_batch_sizes=[4, 8, 16],
            )
        ) == (4, 8, 16)
        assert (
            _resolve_adp_cuda_graph_batch_sizes(
                SimpleNamespace(
                    cuda_graph_config=active_cfg,
                    cuda_graph_padding_enabled=False,
                    cuda_graph_batch_sizes=[1, 2, 4, 8],
                )
            )
            is None
        )
        assert (
            _resolve_adp_cuda_graph_batch_sizes(
                SimpleNamespace(
                    cuda_graph_config=None,
                    cuda_graph_padding_enabled=True,
                    cuda_graph_batch_sizes=[1, 2, 4],
                )
            )
            is None
        )
        assert (
            _resolve_adp_cuda_graph_batch_sizes(
                SimpleNamespace(
                    cuda_graph_config=active_cfg,
                    cuda_graph_padding_enabled=True,
                    cuda_graph_batch_sizes=[],
                )
            )
            is None
        )

    @pytest.mark.parametrize(
        ("has_config", "padding_enabled", "expected_sizes"),
        [
            (True, True, (4, 8, 16)),
            (True, False, None),
            (False, True, None),
        ],
        ids=["enabled_padded", "padding_off", "config_none"],
    )
    def test_py_executor_forwards_cuda_graph_batch_sizes_to_adp_router(
        self, monkeypatch, has_config, padding_enabled, expected_sizes
    ):
        from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod

        captured: list[object] = []

        def fake_create(**kwargs):
            captured.append(kwargs.get("cuda_graph_batch_sizes"))
            return SimpleNamespace()

        monkeypatch.setattr(py_executor_mod.ADPRouter, "create", staticmethod(fake_create))

        executor_stub = SimpleNamespace(
            dist=_mock_dist(tp_size=2),
            kv_cache_manager=None,
            llm_args=SimpleNamespace(attention_dp_config=None),
            async_transfer_manager=None,
        )
        engine = SimpleNamespace(
            enable_overlap_headroom=False,
            cuda_graph_config=object() if has_config else None,
            cuda_graph_padding_enabled=padding_enabled,
            cuda_graph_batch_sizes=[4, 8, 16],
            model=SimpleNamespace(),
        )

        py_executor_mod.PyExecutor._create_adp_router(executor_stub, engine)
        assert captured == [expected_sizes]

    @pytest.mark.parametrize(
        ("config", "kv_reuse", "has_cp_helix", "batch_sizes", "expected_key"),
        [
            (
                AttentionDpConfig(enable_cuda_graph_bucket_routing=True),
                False,
                False,
                None,
                "adp_router.bucket_routing.no_padded_graphs",
            ),
            (
                AttentionDpConfig(enable_cuda_graph_bucket_routing=True),
                False,
                False,
                [],
                "adp_router.bucket_routing.no_padded_graphs",
            ),
            (
                AttentionDpConfig(
                    enable_cuda_graph_bucket_routing=True,
                    kv_cache_routing_conversation_affinity=True,
                ),
                False,
                False,
                [8, 16],
                "adp_router.bucket_routing.conversation_affinity",
            ),
            (
                AttentionDpConfig(
                    enable_cuda_graph_bucket_routing=True,
                    enable_kv_cache_aware_routing=True,
                ),
                True,
                False,
                [8, 16],
                "adp_router.bucket_routing.kv_cache_aware",
            ),
            (
                AttentionDpConfig(
                    enable_cuda_graph_bucket_routing=True,
                    enable_kv_cache_aware_routing=True,
                ),
                True,
                True,
                None,
                "adp_router.bucket_routing.no_padded_graphs",
            ),
            (
                AttentionDpConfig(enable_cuda_graph_bucket_routing=True),
                False,
                False,
                [8, 16],
                None,
            ),
            (
                AttentionDpConfig(enable_cuda_graph_bucket_routing=False),
                False,
                False,
                None,
                None,
            ),
        ],
        ids=[
            "no_padded_graphs_none",
            "no_padded_graphs_empty",
            "overridden_by_conversation_affinity",
            "overridden_by_kv_cache_aware",
            "helix_fallback_no_padded_graphs",
            "active_no_warning",
            "disabled_no_warning",
        ],
    )
    def test_factory_warns_when_bucket_routing_requested_but_inactive(
        self, monkeypatch, config, kv_reuse, has_cp_helix, batch_sizes, expected_key
    ):
        from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as adp_router_mod

        warnings: list[tuple[str, str]] = []

        def fake_warning_once(msg, *, key):
            warnings.append((msg, key))

        monkeypatch.setattr(adp_router_mod.logger, "warning_once", fake_warning_once)

        dist = _mock_dist(tp_size=2, has_cp_helix=has_cp_helix)
        kv_mgr = SimpleNamespace(enable_block_reuse=True) if kv_reuse else None
        ADPRouter.create(
            dist=dist,
            has_seq_slot_headroom=False,
            kv_cache_manager=kv_mgr,
            attention_dp_config=config,
            cuda_graph_batch_sizes=batch_sizes,
        )
        if expected_key is None:
            assert warnings == []
        else:
            assert len(warnings) == 1
            assert warnings[0][1] == expected_key
            assert "enable_cuda_graph_bucket_routing" in warnings[0][0]

    def test_factory_warns_when_work_aware_routing_overrides_bucket_routing(self, monkeypatch):
        """Work-aware routing takes precedence over bucket routing, and says so once."""
        from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as adp_router_mod

        warnings: list[tuple[str, str]] = []

        def fake_warning_once(msg, *, key):
            warnings.append((msg, key))

        monkeypatch.setattr(adp_router_mod.logger, "warning_once", fake_warning_once)

        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2),
            has_seq_slot_headroom=False,
            kv_cache_manager=None,
            attention_dp_config=AttentionDpConfig(
                enable_cuda_graph_bucket_routing=True, enable_work_aware_routing=True
            ),
            cuda_graph_batch_sizes=[8, 16],
            kv_connector_manager=SimpleNamespace(shares_prefixes_across_ranks=True),
        )

        assert isinstance(router, WorkAwareADPRouter)
        assert [key for _, key in warnings] == ["adp_router.bucket_routing.work_aware"]
        assert "enable_work_aware_routing" in warnings[0][0]

    def test_bucket_first_returns_to_smaller_shared_bucket_after_busiest_rank_completes(self):
        """Keeping a second rank below the boundary lets the group drop from bucket 24 to 16."""
        buckets = [8, 16, 24, 32]
        dist = _mock_dist(tp_size=3)
        states = [
            RankState(rank=0, num_active_requests=16, num_active_tokens=1000),
            RankState(rank=1, num_active_requests=15, num_active_tokens=50000),
            RankState(rank=2, num_active_requests=17, num_active_tokens=100000),
        ]
        req = _gen_item(1, 2000)

        bucket_router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=buckets)
        token_router = DefaultADPRouter(dist=dist, cuda_graph_batch_sizes=None)

        bucket_assign, _ = bucket_router.route_requests(states, [req], max_num_active_requests=32)
        token_assign, _ = token_router.route_requests(states, [req], max_num_active_requests=32)

        bucket_counts = [states[r].num_active_requests + len(bucket_assign[r]) for r in range(3)]
        token_counts = [states[r].num_active_requests + len(token_assign[r]) for r in range(3)]
        assert bucket_counts == [16, 16, 17]
        assert token_counts == [17, 15, 17]

        # After rank 2 finishes one request, bucket-first drops to shared bucket 16 while
        # token-first remains pinned at bucket 24 by rank 0.
        bucket_counts[2] -= 1
        token_counts[2] -= 1
        assert bucket_router._graph_bucket(max(bucket_counts)) == 16
        assert bucket_router._graph_bucket(max(token_counts)) == 24


def test_moe_snapshot_rank_state_roundtrip_and_legacy_frame():
    """Transport each rank's counters, all of ``AdaptiveRuntime.counters`` (the last decision's keys
    with a fractional gain, and their -1 sentinels before a decision), without changing messages
    that lack MoE stats."""
    for rank in range(4):
        payload = RankIterStatsPayload(has_iter_stats=1, iter_stats_iter=11)
        legacy = payload.serialize()
        assert legacy == [1, 11, 0, 0, 0, 0, 0, 0, 0]
        decided = rank % 2 == 1
        counters = dict(
            windows=rank + 1,
            installs=rank * 2,
            installedLayers=rank * 3,
            copiedBytes=rank * 4096,
            imbalance=1.25 + rank,
            enabled=1,
            decisions=rank + 3 if decided else 0,
            decisionWindow=rank + 5 if decided else -1,
            decisionReason=rank if decided else -1,
            predictedGainMs=0.375 + rank if decided else 0.0,
            movedLayers=rank + 2 if decided else 0,
            replicas=rank + 7 if decided else 0,
        )
        payload.moe_load_balancer_stats = RankMoeLoadBalancerStats.of(counters)
        state = RankState(
            rank=rank, iter_stats=payload, num_context_requests=7, num_generation_requests=5
        )
        for include_load in (False, True):
            encoded = state.serialize(include_load)
            restored = RankState.deserialize(encoded)
            assert restored == state
            moe = restored.iter_stats.moe_load_balancer_stats
            assert moe.as_dict() == counters
            assert type(moe.predicted_gain_ms) is float and type(moe.decision_window) is int
            without_release = RankState.deserialize(encoded[:-1])
            assert without_release == state
            assert without_release.num_pending_request_id_releases == 0
            stats_end = 5 + len(payload.serialize(include_load))
            truncated_stats_frame = encoded[: stats_end - 1] + encoded[stats_end:]
            with pytest.raises(ValueError):
                RankState.deserialize(truncated_stats_frame)
        payload.moe_load_balancer_stats = None
        assert payload.serialize() == legacy


def test_moe_snapshot_coexists_with_old_snapshots():
    """The MoE counters have a wire version of their own, which extends the observations layout by
    one flag: the earlier frames stay intact, and one frame carries the observations and the MoE
    counters."""
    kv = RankKvCacheStats(100, 80, 20, 16, 40, 30, 7, 5, 0.375)
    payload = RankIterStatsPayload(
        has_iter_stats=1, kv_cache_stats=kv, specdec_stats=RankSpecDecodingStats(3, 2, 1)
    )
    old = payload.serialize()
    assert old[0] == -3
    assert RankIterStatsPayload.deserialize(old) == payload
    payload.moe_load_balancer_stats = RankMoeLoadBalancerStats(0, 0, 0)
    new = payload.serialize()
    assert new[0] == -6
    assert RankIterStatsPayload.deserialize(new) == payload
    bad = new.copy()
    bad[8] = 2
    with pytest.raises(ValueError):
        RankIterStatsPayload.deserialize(bad)
    # The queued counters, the pending-work flag and the observations travel with the MoE counters.
    payload.num_queued_gen_requests = 4
    payload.has_pending_work = True
    payload.kv_transfer_outcomes = (5, 1, 0)
    assert RankIterStatsPayload.deserialize(payload.serialize()) == payload
    payload.moe_load_balancer_stats = None
    assert payload.serialize()[0] == -5
    assert RankIterStatsPayload.deserialize(payload.serialize()) == payload
    payload.kv_transfer_outcomes = None
    assert payload.serialize()[0] == -4
    payload.num_queued_gen_requests = 0
    payload.has_pending_work = False
    assert payload.serialize() == old


def test_adp_moe_rows_use_owner_snapshot_and_preserve_missing():
    """Each ADP row carries the MoE stats of the rank that owns it, every counter of the runtime
    through the rank-state gather (the decision keys and a fractional gain too): rank zero's counts
    are not copied to other owners or to idle ranks."""
    buffer = ADPIterStatsBuffer()
    stats = SimpleNamespace(
        to_json_str=lambda: json.dumps(
            dict(inflightBatchingStats={}, kvCacheStats=None, specDecodingStats=None)
        )
    )
    buffer._make_rank_iter_stats = lambda original, state: stats
    counters = [  # AdaptiveRuntime.counters of ranks 0-2; rank 1 has made no decision yet
        dict(
            windows=rank + 1,
            installs=rank * 2,
            installedLayers=rank * 3,
            copiedBytes=rank * 4096,
            imbalance=1.5 + rank,
            enabled=1,
            decisions=0 if rank == 1 else rank + 3,
            decisionWindow=-1 if rank == 1 else rank + 5,
            decisionReason=-1 if rank == 1 else rank,
            predictedGainMs=0.0 if rank == 1 else 0.125 + rank,
            movedLayers=0 if rank == 1 else rank + 2,
            replicas=0 if rank == 1 else rank + 7,
        )
        for rank in range(3)
    ]
    states = [RankState(rank=rank) for rank in range(4)]
    for state in states[:3]:
        snapshot = RankMoeLoadBalancerStats.of(counters[state.rank])
        state.iter_stats.moe_load_balancer_stats = snapshot
    states = [RankState.deserialize(state.serialize()) for state in states]
    rows = [
        json.loads(row)
        for row in buffer._rank_rows(
            SimpleNamespace(specdec_stats=None), states, None, None, {}, is_queue_snapshot=False
        )
    ]
    for rank in range(3):
        assert rows[rank]["moeLoadBalancerStats"] == counters[rank]
    assert "moeLoadBalancerStats" not in rows[3]


class TestConversationAwareHybridPrefixRouting:
    """Tests for ConversationAwareADPRouter hybrid KV-prefix probing and routing."""

    @staticmethod
    def _make_hybrid_router(
        tp_size=2,
        matches_by_rank=None,
        new_conv_placement="round_robin",
        load_balance_weight=0.0,
        match_rate_threshold=0.1,
        has_cp_helix=False,
        enable_block_reuse=True,
        cached_token_weight=0.0,
        fair_share_multiplier=2.0,
    ):
        dist = _mock_dist(tp_rank=0, tp_size=tp_size, has_cp_helix=has_cp_helix)
        matches_by_rank = matches_by_rank or {}

        def fake_allgather(local):
            req_ids = [local[i] for i in range(0, len(local), 2)]
            gathered = []
            for rank in range(tp_size):
                rank_map = matches_by_rank.get(rank, {})
                row = []
                for rid in req_ids:
                    row.extend([rid, rank_map.get(rid, 0)])
                gathered.append(row)
            return gathered

        dist.tp_allgather = Mock(side_effect=fake_allgather)
        kv_mgr = Mock()
        kv_mgr.enable_block_reuse = enable_block_reuse
        kv_mgr.probe_prefix_match_length = Mock(return_value=0)
        router = ConversationAwareADPRouter(
            dist=dist,
            has_seq_slot_headroom=True,
            fair_share_multiplier=fair_share_multiplier,
            new_conv_placement=new_conv_placement,
            cached_token_weight=cached_token_weight,
            kv_cache_manager=kv_mgr,
            load_balance_weight=load_balance_weight,
            match_rate_threshold=match_rate_threshold,
        )
        return router, dist, kv_mgr

    @staticmethod
    def _make_prompt_item(
        req_id,
        conversation_id,
        tokens,
        *,
        with_array=True,
        with_list=True,
        lora_task_id=None,
        cache_salt=None,
    ):
        arr = np.asarray(tokens, dtype=np.int32)
        tok_list = list(tokens)

        class _Req:
            def __init__(self):
                self.py_scheduling_params = None
                self.py_conversation_params = (
                    ConversationParams(conversation_id=conversation_id)
                    if conversation_id is not None
                    else None
                )
                self.lora_config = (
                    SimpleNamespace(task_id=lora_task_id) if lora_task_id is not None else None
                )
                self.cache_salt = cache_salt
                self.py_orig_prompt_len = len(tok_list)
                self.py_uncached_prefill_tokens = None
                self.py_prompt_trimmed_prefix = 0

            @property
            def num_input_tokens(self):
                return len(tok_list)

        req = _Req()
        if with_list:
            setattr(req, "input_token_ids", tok_list)
        if with_array:
            setattr(req, "get_input_token_ids_array", Mock(return_value=arr))
        return RequestQueueItem(id=req_id, request=req)

    def test_unbound_request_hits_prefix_match_and_subtracts_token_load(self) -> None:
        """Unbound request above match_rate_threshold routes to matched rank, binds it,
        and only adds uncached tokens (prompt_len - matched_len) to token_load."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 0, 2: 0}, 1: {1: 900, 2: 0}},
            new_conv_placement="least_tokens",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
        )
        assert router.reads_prompt_tokens is True

        # Req 1 (1000 tokens, 900 cached on rank 1) -> net load added on rank 1 is 100.
        # Rank 0 already has 500 active tokens; rank 1 has 0.
        # Req 2 (1000 tokens, no cache hits) falls back to least_tokens:
        #   with subtraction: rank 1 has 100 < rank 0's 500 -> req 2 lands on rank 1.
        #   without subtraction: rank 1 would have 1000 > rank 0's 500 -> req 2 would go to rank 0.
        req1 = self._make_prompt_item(1, "subagent-1", range(1000))
        req2 = self._make_prompt_item(2, "fresh-conv", range(1000))
        router.gather_prefix_matches([req1, req2])
        all_new, _ = router.route_requests(
            all_rank_states=[
                RankState(rank=0, num_active_requests=1, num_active_tokens=500),
                RankState(rank=1, num_active_requests=0, num_active_tokens=0),
            ],
            new_requests=[req1, req2],
            max_num_active_requests=8,
        )
        assert req1 in all_new[1]
        assert req2 in all_new[1]
        assert router._conv_to_rank["subagent-1"] == 1
        assert router._conv_to_rank["fresh-conv"] == 1
        # Prefix matches are cleared after route_requests to prevent stale reuse.
        assert router._all_ranks_prefix_matches == []

    def test_least_prefill_publishes_uncached_estimate_without_double_subtraction(self) -> None:
        """Under least_prefill, matched_len reduces py_uncached_prefill_tokens once
        and does not double-subtract from token_load."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 0, 2: 0}, 1: {1: 600, 2: 0}},
            new_conv_placement="least_prefill",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
        )
        # Req 1 has 1000 tokens, 600 matched on rank 1 -> uncached = 400.
        # Rank 0 starts with 200 active tokens, rank 1 with 0.
        # With single subtraction: rank 1 has 400 > rank 0's 200 -> req 2 goes to rank 0.
        # With double subtraction: rank 1 would clamp to 0 < 200 -> req 2 would go to rank 1.
        req1 = self._make_prompt_item(1, "sub-lp", range(1000))
        req2 = self._make_prompt_item(2, "other-lp", range(1000))
        router.gather_prefix_matches([req1, req2])
        all_new, _ = router.route_requests(
            all_rank_states=[
                RankState(rank=0, num_active_requests=1, num_active_tokens=200),
                RankState(rank=1, num_active_requests=0, num_active_tokens=0),
            ],
            new_requests=[req1, req2],
            max_num_active_requests=8,
        )
        assert req1 in all_new[1]
        assert req1.request.py_uncached_prefill_tokens == 400
        assert req2 in all_new[0]

    def test_keyless_request_routes_by_prefix_without_recording_conversation(self) -> None:
        """Requests with conversation_id=None still use prefix matching without polluting LRU."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 0}, 1: {1: 800}},
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
        )
        req = self._make_prompt_item(1, None, range(1000))
        router.gather_prefix_matches([req])
        all_new, _ = router.route_requests(
            all_rank_states=[RankState(rank=0), RankState(rank=1)],
            new_requests=[req],
            max_num_active_requests=8,
        )
        assert req in all_new[1]
        assert len(router._conv_to_rank) == 0

    def test_clamped_matched_len_never_makes_token_load_negative_and_breaks_ties(self) -> None:
        """Oversized match lengths clamp to req_tokens, and equal-score ties rotate
        across ranks via the round-robin cursor."""
        # Upper clamp: 1500 and 1000 on a 1000-token prompt both clamp to 1000, so with
        # equal active counts and load_balance_weight=0.0, lower-load rank 1 must win.
        clamp_router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 1500}, 1: {1: 1000}},
            new_conv_placement="least_tokens",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
        )
        req_clamp = self._make_prompt_item(1, "clamp-1", range(1000))
        clamp_router.gather_prefix_matches([req_clamp])
        all_new, _ = clamp_router.route_requests(
            all_rank_states=[
                RankState(rank=0, num_active_requests=1, num_active_tokens=100),
                RankState(rank=1, num_active_requests=1, num_active_tokens=0),
            ],
            new_requests=[req_clamp],
            max_num_active_requests=8,
        )
        assert req_clamp in all_new[1]

        # Isolated cursor rotation: successive single-request batches with equal matches and
        # identical idle rank states must alternate across ranks.
        rot_router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 600, 2: 600, 3: 600}, 1: {1: 600, 2: 600, 3: 600}},
            new_conv_placement="least_tokens",
            load_balance_weight=0.5,
            match_rate_threshold=0.1,
        )
        selected_ranks = []
        for req_id in (1, 2, 3):
            req = self._make_prompt_item(req_id, f"rot-{req_id}", range(1000))
            rot_router.gather_prefix_matches([req])
            all_new, _ = rot_router.route_requests(
                all_rank_states=[RankState(rank=0), RankState(rank=1)],
                new_requests=[req],
                max_num_active_requests=8,
            )
            selected_ranks.append(0 if req in all_new[0] else 1)
        assert selected_ranks == [0, 1, 0]

    def test_load_balance_weight_can_override_small_prefix_advantage(self) -> None:
        """When the matched rank is heavily loaded and load_balance_weight > 0,
        idle rank wins."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 200}, 1: {1: 0}},
            load_balance_weight=1.0,
            match_rate_threshold=0.1,
        )
        req = self._make_prompt_item(1, "weighted", range(1000))
        router.gather_prefix_matches([req])
        all_new, _ = router.route_requests(
            all_rank_states=[
                RankState(rank=0, num_active_requests=2, num_active_tokens=10_000),
                RankState(rank=1, num_active_requests=0, num_active_tokens=0),
            ],
            new_requests=[req],
            max_num_active_requests=8,
        )
        # Rank 0 score: (1000 - 200) + 1.0 * (10000/10000 * 1000) = 1800
        # Rank 1 score: (1000 - 0) + 0 = 1000 -> idle rank 1 wins
        assert req in all_new[1]

    def test_hybrid_round_robin_create_rank_state_uses_uncached_load(self) -> None:
        """Under round_robin with hybrid probing, create_rank_state reports uncached tokens."""
        router, dist, _ = self._make_hybrid_router(
            tp_size=2, matches_by_rank={0: {1: 15_000}, 1: {1: 0}}, load_balance_weight=1.0
        )
        r0 = SimpleNamespace(py_orig_prompt_len=200_000, cached_tokens=190_000)
        r1 = SimpleNamespace(py_orig_prompt_len=10_000, cached_tokens=0)
        dist.tp_rank = 0
        s0 = router.create_rank_state([r0], [])
        dist.tp_rank = 1
        s1 = router.create_rank_state([r1], [])
        assert (s0.num_active_tokens, s1.num_active_tokens) == (10_000, 10_000)
        req = self._make_prompt_item(1, "subagent-20k", range(20_000))
        router.gather_prefix_matches([req])
        all_new, _ = router.route_requests([s0, s1], [req], max_num_active_requests=8)
        assert req in all_new[0]

    @pytest.mark.parametrize(
        "match_len,threshold,expected_rank",
        [
            # Strictly above threshold (0.101 > 0.1) -> routes to matched rank 1.
            (101, 0.1, 1),
            # Exactly at threshold (0.1 == 0.1) -> suppressed, falls back to round_robin rank 0.
            (100, 0.1, 0),
            # threshold=0.0 honours any nonzero match (1/1000 > 0.0 -> rank 1).
            (1, 0.0, 1),
            # threshold=0.0 suppresses zero match -> falls back to round_robin rank 0 (unequal
            # loads ensure tie-breaking inside _pick_prefix_matched_rank would have picked rank 1).
            (0, 0.0, 0),
        ],
    )
    def test_match_rate_threshold_gating(
        self, match_len: int, threshold: float, expected_rank: int
    ) -> None:
        """Prefix routing activates only when max_match / req_tokens is strictly above threshold."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 0}, 1: {1: match_len}},
            new_conv_placement="round_robin",
            load_balance_weight=0.0,
            match_rate_threshold=threshold,
        )
        req = self._make_prompt_item(1, "gate-conv", range(1000))
        router.gather_prefix_matches([req])
        all_new, _ = router.route_requests(
            all_rank_states=[
                RankState(rank=0, num_active_tokens=500),
                RankState(rank=1, num_active_tokens=0),
            ],
            new_requests=[req],
            max_num_active_requests=8,
        )
        assert req in all_new[expected_rank]

    def test_bound_conversation_skips_prefix_probe_and_sticks_to_home_rank(self) -> None:
        """Already-bound conversations skip probing and allgather, sticking to their home rank."""
        router, dist, kv_mgr = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: {1: 0, 2: 0, 3: 0}, 1: {1: 0, 2: 950, 3: 900}},
            new_conv_placement="round_robin",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
        )
        # Turn 1 binds "conv-a" to rank 0 via round_robin (no matches).
        turn1 = self._make_prompt_item(1, "conv-a", range(1000))
        router.gather_prefix_matches([turn1])
        all_new, _ = router.route_requests(
            all_rank_states=[RankState(rank=0), RankState(rank=1)],
            new_requests=[turn1],
            max_num_active_requests=8,
        )
        assert turn1 in all_new[0]
        assert router._conv_to_rank["conv-a"] == 0

        # Turn 2 of already-bound "conv-a": skips both probe_prefix_match_length and tp_allgather,
        # and stays on rank 0 even though matches_by_rank would give rank 1 a 950-token hit.
        kv_mgr.probe_prefix_match_length.reset_mock()
        dist.tp_allgather.reset_mock()
        turn2 = self._make_prompt_item(2, "conv-a", range(1000))
        router.gather_prefix_matches([turn2])
        kv_mgr.probe_prefix_match_length.assert_not_called()
        dist.tp_allgather.assert_not_called()
        all_new, _ = router.route_requests(
            all_rank_states=[RankState(rank=0), RankState(rank=1)],
            new_requests=[turn2],
            max_num_active_requests=8,
        )
        assert turn2 in all_new[0]

        # Mixed batch (bound "conv-a" + unbound "conv-b"): only unbound "conv-b" is probed.
        kv_mgr.probe_prefix_match_length.reset_mock()
        dist.tp_allgather.reset_mock()
        turn3_bound = self._make_prompt_item(2, "conv-a", range(1000))
        unbound = self._make_prompt_item(3, "conv-b", range(1000))
        router.gather_prefix_matches([turn3_bound, unbound])
        assert kv_mgr.probe_prefix_match_length.call_count == 1
        assert dist.tp_allgather.call_args.args[0] == [3, 0]
        all_new, _ = router.route_requests(
            all_rank_states=[RankState(rank=0), RankState(rank=1)],
            new_requests=[turn3_bound, unbound],
            max_num_active_requests=8,
        )
        assert turn3_bound in all_new[0]
        assert unbound in all_new[1]

    @pytest.mark.parametrize(
        "has_cp_helix,enable_block_reuse",
        [
            (True, True),
            (False, False),
        ],
    )
    def test_helix_or_disabled_reuse_skips_prefix_probe_direct(
        self, has_cp_helix: bool, enable_block_reuse: bool
    ) -> None:
        """Direct ConversationAwareADPRouter disables prefix probing under helix CP or reuse off."""
        router, dist, kv_mgr = self._make_hybrid_router(
            tp_size=2,
            has_cp_helix=has_cp_helix,
            enable_block_reuse=enable_block_reuse,
        )
        assert router.reads_prompt_tokens is False
        assert router._kv_cache_manager is None

        req = self._make_prompt_item(1, "new-conv", range(1000))
        router.gather_prefix_matches([req])
        kv_mgr.probe_prefix_match_length.assert_not_called()
        dist.tp_allgather.assert_not_called()

    def test_v1_kv_cache_manager_receives_list_and_avoids_numpy_crash(self) -> None:
        """v1 KVCacheManager.probe_prefix_match_length receives list[int], not np.ndarray,
        including for 2-token prompts starting with token 0 and array-only requests."""
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        v1_mgr = KVCacheManager.__new__(KVCacheManager)
        v1_mgr.enable_block_reuse = True
        v1_mgr.tokens_per_block = 64
        v1_mgr.impl = Mock()
        v1_mgr.impl.is_variable_window = False
        mock_summary = Mock()
        mock_summary.reusable_blocks_all = 3
        v1_mgr.impl.analyze_prefix_reuse = Mock(return_value=mock_summary)

        # Case 1: Request with both get_input_token_ids_array() (ndarray) and input_token_ids (list).
        # Runs the real KVCacheManager.probe_prefix_match_length (`if not input_tokens:` + BlockKey).
        req_both = self._make_prompt_item(
            1, "v1-conv", [10, 20, 30, 40], with_array=True, with_list=True, cache_salt="salt-v1"
        )
        match_len = KVCacheAwareADPRouter._probe_request_prefix_match(v1_mgr, req_both.request)
        assert match_len == 192
        req_both.request.get_input_token_ids_array.assert_not_called()
        passed_tokens = v1_mgr.impl.analyze_prefix_reuse.call_args.args[0]
        assert [t.token_id for t in passed_tokens] == [10, 20, 30]
        dummy_req = v1_mgr.impl.analyze_prefix_reuse.call_args.args[1]
        assert dummy_req.get_tokens(0) == [10, 20, 30]
        assert dummy_req.cache_salt == "salt-v1"

        # Case 2: Request with ONLY get_input_token_ids_array() returning np.ndarray.
        v1_mgr.impl.analyze_prefix_reuse.reset_mock()
        req_arr_only = self._make_prompt_item(2, "v1-arr", [0, 1], with_array=True, with_list=False)
        # 2-token prompt [0, 1] -> probe_tokens = [0]; bool(np.array([0])) would be False,
        # but converting to list[int] makes bool([0]) True so v1 probes it properly.
        match_len = KVCacheAwareADPRouter._probe_request_prefix_match(v1_mgr, req_arr_only.request)
        assert match_len == 192
        passed_arr_tokens = v1_mgr.impl.analyze_prefix_reuse.call_args.args[0]
        assert [t.token_id for t in passed_arr_tokens] == [0]

    def test_v2_kv_cache_manager_uses_zero_copy_ndarray_fast_path(self) -> None:
        """v2 KVCacheManagerV2.probe_prefix_match_length receives a zero-copy np.ndarray slice
        from get_input_token_ids_array() without materializing input_token_ids."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        v2_mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
        v2_mgr.enable_block_reuse = True
        captured = {}

        def fake_probe_reuse(scope, tokens):
            captured["scope"] = scope
            captured["tokens"] = tokens
            return 128

        v2_mgr.impl = Mock()
        v2_mgr.impl.probe_reuse = Mock(side_effect=fake_probe_reuse)

        backing = np.arange(200, dtype=np.int32)

        class _V2Req:
            lora_config = SimpleNamespace(task_id=5)
            cache_salt = "tenant-v2"

            def get_input_token_ids_array(self):
                return backing

            @property
            def input_token_ids(self):
                raise AssertionError("V2 fast path must not materialize input_token_ids")

        match_len = KVCacheAwareADPRouter._probe_request_prefix_match(v2_mgr, _V2Req())
        assert match_len == 128
        assert isinstance(captured["tokens"], np.ndarray)
        assert captured["tokens"].dtype == np.int32
        assert len(captured["tokens"]) == 199
        assert np.shares_memory(captured["tokens"], backing)
        np.testing.assert_array_equal(captured["tokens"], backing[:-1])
        assert captured["scope"].lora_id == 5
        assert captured["scope"].salt == "tenant-v2"

        # Non-int32 ndarray falls back to list[int] instead of passing an incompatible dtype.
        captured.clear()
        int64_req = SimpleNamespace(
            get_input_token_ids_array=lambda: np.array([7, 8, 9, 10], dtype=np.int64),
            lora_config=None,
            cache_salt=None,
        )
        match_len = KVCacheAwareADPRouter._probe_request_prefix_match(v2_mgr, int64_req)
        assert match_len == 128
        assert captured["tokens"] == [7, 8, 9]
        assert isinstance(captured["tokens"], list)

    @pytest.mark.parametrize("backend", ["v1", "v2"])
    def test_zero_and_one_token_edge_cases_return_zero_safely(self, backend: str) -> None:
        """1-token, None, and trimmed prompts return 0 cleanly on both v1 and v2 backends
        without calling probe_prefix_match_length, including via KVCacheAwareADPRouter."""
        if backend == "v1":
            from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

            mgr = Mock(spec=KVCacheManager)
        else:
            from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

            mgr = Mock(spec=KVCacheManagerV2)
        mgr.enable_block_reuse = True
        mgr.probe_prefix_match_length = Mock(side_effect=AssertionError("must not be called"))

        item_both = self._make_prompt_item(1, "edge", [0], with_array=True, with_list=True)
        item_arr = self._make_prompt_item(2, "edge", [0], with_array=True, with_list=False)
        item_list = self._make_prompt_item(3, "edge", [0], with_array=False, with_list=True)

        assert KVCacheAwareADPRouter._probe_request_prefix_match(mgr, item_both.request) == 0
        assert KVCacheAwareADPRouter._probe_request_prefix_match(mgr, item_arr.request) == 0
        assert KVCacheAwareADPRouter._probe_request_prefix_match(mgr, item_list.request) == 0
        assert KVCacheAwareADPRouter._probe_request_prefix_match(mgr, None) == 0

        trimmed = self._make_prompt_item(4, "edge", [1, 2, 3, 4])
        trimmed.request.py_prompt_trimmed_prefix = 128
        assert KVCacheAwareADPRouter._probe_request_prefix_match(mgr, trimmed.request) == 0

        # Public KVCacheAwareADPRouter.gather_prefix_matches also skips probing for both.
        dist = _mock_dist(tp_size=2, tp_rank=0)
        dist.tp_allgather = Mock(side_effect=lambda data: [data, list(data)])
        kv_router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        kv_router.gather_prefix_matches([item_both, trimmed])
        mgr.probe_prefix_match_length.assert_not_called()
        assert kv_router._all_ranks_prefix_matches == [{1: 0, 4: 0}, {1: 0, 4: 0}]

    def test_factory_creates_hybrid_conversation_router_and_respects_gates(self) -> None:
        """ADPRouter.create enables hybrid prefix probing on ConversationAwareADPRouter only
        when conversation affinity, kv-cache-aware routing, block reuse are all on and helix is off."""
        cfg_hybrid = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            enable_kv_cache_aware_routing=True,
            kv_cache_routing_load_balance_weight=0.25,
            kv_cache_routing_match_rate_threshold=0.35,
            kv_cache_routing_max_sessions=32,
        )
        kv_reuse_on = Mock(enable_block_reuse=True)

        # 1) All prerequisites satisfied -> hybrid ConversationAwareADPRouter with config forwarded.
        router = ADPRouter.create(
            dist=_mock_dist(tp_size=2, has_cp_helix=False),
            has_seq_slot_headroom=True,
            kv_cache_manager=kv_reuse_on,
            attention_dp_config=cfg_hybrid,
        )
        assert type(router) is ConversationAwareADPRouter
        assert router.reads_prompt_tokens is True
        assert router._kv_cache_manager is kv_reuse_on
        assert router._load_balance_weight == pytest.approx(0.25)
        assert router._match_rate_threshold == pytest.approx(0.35)
        assert router._max_sessions == 32

        # 2) Helix CP enabled -> ConversationAwareADPRouter without prefix probing (logs warning).
        with patch.object(adp_router_module.logger, "warning") as mock_warn:
            router_helix = ADPRouter.create(
                dist=_mock_dist(tp_size=2, has_cp_helix=True),
                has_seq_slot_headroom=True,
                kv_cache_manager=kv_reuse_on,
                attention_dp_config=cfg_hybrid,
            )
        assert type(router_helix) is ConversationAwareADPRouter
        assert router_helix.reads_prompt_tokens is False
        assert router_helix._kv_cache_manager is None
        mock_warn.assert_called_once()

        # 3) kv_cache_manager is None -> ConversationAwareADPRouter without prefix probing.
        router_no_mgr = ADPRouter.create(
            dist=_mock_dist(tp_size=2, has_cp_helix=False),
            has_seq_slot_headroom=True,
            kv_cache_manager=None,
            attention_dp_config=cfg_hybrid,
        )
        assert type(router_no_mgr) is ConversationAwareADPRouter
        assert router_no_mgr.reads_prompt_tokens is False
        assert router_no_mgr._kv_cache_manager is None

        # 4) Conversation affinity only (enable_kv_cache_aware_routing=False) -> no prefix probing.
        cfg_conv_only = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            enable_kv_cache_aware_routing=False,
        )
        router_conv_only = ADPRouter.create(
            dist=_mock_dist(tp_size=2, has_cp_helix=False),
            has_seq_slot_headroom=True,
            kv_cache_manager=kv_reuse_on,
            attention_dp_config=cfg_conv_only,
        )
        assert type(router_conv_only) is ConversationAwareADPRouter
        assert router_conv_only.reads_prompt_tokens is False

        # 5) Standalone-only KV routing options warn when hybrid mode is active.
        cfg_ignored = AttentionDpConfig(
            kv_cache_routing_conversation_affinity=True,
            enable_kv_cache_aware_routing=True,
            kv_cache_routing_cold_start_warmup=True,
        )
        with patch.object(adp_router_module.logger, "warning_once") as mock_warn_once:
            ADPRouter.create(
                _mock_dist(tp_size=2), True, kv_reuse_on, attention_dp_config=cfg_ignored
            )
        mock_warn_once.assert_called_once()
        assert (
            mock_warn_once.call_args.kwargs["key"]
            == "adp_router.conversation_hybrid.ignored_kv_options"
        )

    def test_prefix_match_respects_fair_share_target(self) -> None:
        """Unbound prefix-matched placement stops at expected_num_active_requests."""
        router, _, _ = self._make_hybrid_router(
            tp_size=2,
            matches_by_rank={0: dict.fromkeys(range(1, 9), 900), 1: dict.fromkeys(range(1, 9), 0)},
            new_conv_placement="round_robin",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
            fair_share_multiplier=1.0,
        )
        batch = [
            self._make_prompt_item(rid, f"conv-{rid}", list(range(1000))) for rid in range(1, 9)
        ]
        router.gather_prefix_matches(batch)
        routed, expected = router.route_requests(
            [RankState(0), RankState(1)], batch, max_num_active_requests=8
        )
        assert expected == 4
        assert len(routed[0]) == 4
        assert len(routed[1]) == 4

    def test_prefix_match_skips_full_and_avoided_ranks_and_falls_back(self) -> None:
        """Prefix matching filters out ranks at capacity and ranks in _route_avoid,
        falling back to new_conv_placement when no eligible rank meets the threshold."""
        # Case 1: rank 0 full (longest match), rank 1 avoided (next match), rank 2 eligible.
        router, _, _ = self._make_hybrid_router(
            tp_size=3,
            matches_by_rank={0: {1: 950}, 1: {1: 800}, 2: {1: 400}},
            new_conv_placement="round_robin",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
            fair_share_multiplier=2.0,
        )
        req1 = self._make_prompt_item(1, "elig-conv", list(range(1000)))
        states = [RankState(0, 4, 4000), RankState(1), RankState(2)]
        router._route_avoid = {1: frozenset({1})}
        router.gather_prefix_matches([req1])
        routed, _ = router.route_requests(states, [req1], max_num_active_requests=4)
        assert [r.id for r in routed[2]] == [1]
        assert routed[0] == [] and routed[1] == []

        # Case 2: no eligible rank has a qualifying match -> falls back to least_tokens.
        router_fb, _, _ = self._make_hybrid_router(
            tp_size=4,
            matches_by_rank={0: {2: 950}, 1: {2: 800}, 2: {2: 50}, 3: {2: 0}},
            new_conv_placement="least_tokens",
            load_balance_weight=0.0,
            match_rate_threshold=0.1,
            fair_share_multiplier=2.0,
        )
        req2 = self._make_prompt_item(2, "fallback-conv", list(range(1000)))
        states_fb = [RankState(0, 4), RankState(1), RankState(2, 0, 500), RankState(3, 0, 100)]
        router_fb._route_avoid = {2: frozenset({1})}
        router_fb.gather_prefix_matches([req2])
        routed_fb, _ = router_fb.route_requests(states_fb, [req2], max_num_active_requests=4)
        assert [r.id for r in routed_fb[3]] == [2]
        assert routed_fb[0] == [] and routed_fb[1] == [] and routed_fb[2] == []

    def test_gather_prefix_matches_propagates_local_probe_result(self) -> None:
        """A nonzero local probe flows intact through tp_allgather into placement."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        dist.tp_allgather = Mock(side_effect=lambda local: [list(local), [local[0], 0]])
        kv_mgr = Mock(enable_block_reuse=True)
        kv_mgr.probe_prefix_match_length = Mock(return_value=800)
        router = ConversationAwareADPRouter(dist=dist, kv_cache_manager=kv_mgr)
        router._round_robin_cursor = 1
        req = self._make_prompt_item(1, "local-hit", range(1000))
        router.gather_prefix_matches([req])
        assert router._all_ranks_prefix_matches == [{1: 800}, {1: 0}]
        routed, _ = router.route_requests([RankState(0), RankState(1)], [req], 4)
        assert req in routed[0]

    @pytest.mark.parametrize(
        ("explicit", "matches", "threshold"),
        [
            (True, {0: {1: 900, 2: 800}, 1: {1: 0, 2: 500}}, 0.1),
            (False, {0: {1: 400, 2: 900}, 1: {1: 0, 2: 100}}, 0.5),
        ],
    )
    def test_non_prefix_placements_deduct_gathered_match(
        self, explicit: bool, matches: dict, threshold: float
    ) -> None:
        """Explicit and fallback placements deduct gathered matches before prefix scoring."""
        router, _, _ = self._make_hybrid_router(
            2, matches, load_balance_weight=1.0, match_rate_threshold=threshold
        )
        req1 = self._make_prompt_item(1, "first-1", range(1000))
        if explicit:
            req1.request.py_scheduling_params = SimpleNamespace(
                attention_dp_rank=0, attention_dp_relax=False
            )
        req2 = self._make_prompt_item(2, "next-2", range(1000))
        router.gather_prefix_matches([req1, req2])
        routed, _ = router.route_requests([RankState(0), RankState(1)], [req1, req2], 8)
        assert req1 in routed[0] and req2 in routed[0]
