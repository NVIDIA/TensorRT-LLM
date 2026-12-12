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
"""Tests for KV cache-aware ADP router and probe_prefix_match_length.

These tests use mock objects and do NOT require GPU.
"""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    ADPRouter,
    KVCacheAwareADPRouter,
    RankState,
)

pytestmark = pytest.mark.cpu_only


# ---- Helpers ----


def _mock_dist(tp_rank=0, tp_size=1, has_cp_helix=False, has_pp=False):
    """Create a mock Distributed object for testing."""
    dist = MagicMock()
    dist.tp_rank = tp_rank
    dist.tp_size = tp_size
    # ADP scheduling assumes ``enable_attention_dp=True``, so ``dp_size``
    # mirrors ``tp_size`` (see ``Mapping.dp_size``).
    dist.mapping.dp_size = tp_size
    dist.mapping.has_pp.return_value = has_pp
    dist.has_cp_helix = has_cp_helix
    return dist


def _make_request_item(
    req_id,
    num_tokens=10,
    target_dp_rank=None,
    attention_dp_relax=True,
    lora_task_id=None,
    cache_salt=None,
):
    """Create a mock RequestQueueItem for testing."""
    item = MagicMock()
    item.id = req_id
    item.child_req_ids = None
    item.num_input_tokens = None
    scheduling_params = MagicMock()
    scheduling_params.attention_dp_rank = target_dp_rank
    scheduling_params.attention_dp_relax = attention_dp_relax
    item.request = MagicMock()
    item.request.py_scheduling_params = scheduling_params
    item.request.input_token_ids = list(range(num_tokens))
    item.request.cache_salt = cache_salt
    if lora_task_id is not None:
        lora_config = MagicMock()
        lora_config.task_id = lora_task_id
        item.request.lora_config = lora_config
    else:
        item.request.lora_config = None
    return item


def _mock_kv_cache_manager(probe_results=None):
    """Create mock KV cache manager with configurable probe results.

    Args:
        probe_results: dict mapping (tuple(input_tokens), lora_task_id, cache_salt)
            -> match_length.
            If None, all probes return 0.
    """
    mgr = MagicMock()
    probe_results = probe_results or {}

    def mock_probe(input_tokens, lora_task_id=None, cache_salt=None):
        key = (tuple(input_tokens), lora_task_id, cache_salt)
        return probe_results.get(key, 0)

    mgr.probe_prefix_match_length = Mock(side_effect=mock_probe)
    return mgr


# ---- Tests for KVCacheAwareADPRouter ----


class TestKVCacheAwareADPRouter:
    """Tests for the KV cache-aware ADP router."""

    def test_is_adp_router(self):
        dist = _mock_dist()
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        assert isinstance(router, ADPRouter)

    def test_create_rank_state(self):
        dist = _mock_dist(tp_rank=0)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        req1 = Mock(py_orig_prompt_len=100, cached_tokens=0)
        req2 = Mock(py_orig_prompt_len=200, cached_tokens=0)
        state = router.create_rank_state([req1, req2], [])
        assert state.rank == 0
        assert state.num_active_requests == 2
        assert state.num_active_tokens == 300

    def test_gather_all_rank_states_excludes_retiring(self):
        dist = _mock_dist(tp_rank=0)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr, has_seq_slot_headroom=True)

        req1 = Mock(
            py_orig_prompt_len=100,
            cached_tokens=0,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
        )
        req2 = Mock(
            py_orig_prompt_len=200,
            cached_tokens=0,
            state=LlmRequestState.GENERATION_TO_COMPLETE,
        )
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states([req1, req2])

        assert states[0].num_active_requests == 1
        assert states[0].num_retiring_requests == 1
        assert states[0].num_active_tokens == 100

    @pytest.mark.parametrize("account_for_in_transfer", [True, False])
    def test_gather_all_rank_states_retiring_and_in_transfer(
        self, account_for_in_transfer: bool
    ) -> None:
        dist = _mock_dist(tp_rank=0)
        mgr = _mock_kv_cache_manager()
        transfer_mgr = MagicMock()
        in_transfer_req = Mock(py_orig_prompt_len=70, cached_tokens=0)
        transfer_mgr.requests_in_transfer.return_value = {1: in_transfer_req}
        router = KVCacheAwareADPRouter(
            dist=dist,
            kv_cache_manager=mgr,
            has_seq_slot_headroom=True,
            async_transfer_manager=transfer_mgr,
            account_for_in_transfer=account_for_in_transfer,
        )

        req1 = Mock(
            py_orig_prompt_len=100,
            cached_tokens=0,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
        )
        req2 = Mock(
            py_orig_prompt_len=200,
            cached_tokens=0,
            state=LlmRequestState.GENERATION_TO_COMPLETE,
        )
        dist.tp_allgather_int64.side_effect = lambda payload: np.asarray([payload])

        states = router.gather_all_rank_states([req1, req2])

        assert states[0].num_retiring_requests == 1
        if account_for_in_transfer:
            assert states[0].num_active_requests == 2  # 1 routable + 1 in transfer
            assert states[0].num_in_transfer_requests == 1
            assert states[0].num_active_tokens == 170
        else:
            # The send is still in the transfer manager but adds no routing load.
            assert states[0].num_active_requests == 1
            assert states[0].num_in_transfer_requests == 0
            assert states[0].num_active_tokens == 100

    def test_create_rank_state_cp_helix(self):
        dist = _mock_dist(tp_rank=1, has_cp_helix=True)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr, has_seq_slot_headroom=True)

        req1 = Mock(total_input_len_cp=150, cached_tokens=0)
        state = router.create_rank_state([req1], [])
        assert state.rank == 1
        assert state.num_active_tokens == 150

    # -- gather_prefix_matches tests --

    def test_gather_prefix_matches_single_rank(self):
        tokens_a = list(range(100))
        tokens_b = list(range(50))
        probe_results = {
            (tuple(tokens_a[:-1]), None, None): 64,
            (tuple(tokens_b[:-1]), None, None): 0,
        }

        dist = _mock_dist(tp_rank=0, tp_size=1)
        dist.tp_allgather = Mock(side_effect=lambda x: [x])
        mgr = _mock_kv_cache_manager(probe_results)
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        req_a = _make_request_item(1, num_tokens=100)
        req_b = _make_request_item(2, num_tokens=50)

        router.gather_prefix_matches([req_a, req_b])
        assert len(router._all_ranks_prefix_matches) == 1
        assert router._all_ranks_prefix_matches[0] == {1: 64, 2: 0}

    def test_gather_prefix_matches_two_ranks(self):
        tokens_a = list(range(100))
        probe_results = {
            (tuple(tokens_a[:-1]), None, None): 64,
        }

        dist = _mock_dist(tp_rank=0, tp_size=2)
        # Simulate allgather: rank 0 sends [1, 64, 2, 0], rank 1 sends [1, 32, 2, 0]
        dist.tp_allgather = Mock(return_value=[[1, 64, 2, 0], [1, 32, 2, 0]])
        mgr = _mock_kv_cache_manager(probe_results)
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        req_a = _make_request_item(1, num_tokens=100)
        req_b = _make_request_item(2, num_tokens=50)

        router.gather_prefix_matches([req_a, req_b])
        assert len(router._all_ranks_prefix_matches) == 2
        assert router._all_ranks_prefix_matches[0] == {1: 64, 2: 0}
        assert router._all_ranks_prefix_matches[1] == {1: 32, 2: 0}

    def test_gather_prefix_matches_with_lora(self):
        tokens_a = list(range(100))
        probe_results = {
            (tuple(tokens_a[:-1]), 42, None): 64,
        }

        dist = _mock_dist(tp_rank=0, tp_size=1)
        dist.tp_allgather = Mock(side_effect=lambda x: [x])
        mgr = _mock_kv_cache_manager(probe_results)
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        req_a = _make_request_item(1, num_tokens=100, lora_task_id=42)
        router.gather_prefix_matches([req_a])
        assert router._all_ranks_prefix_matches[0] == {1: 64}

    def test_gather_prefix_matches_with_cache_salt(self):
        tokens_a = list(range(100))
        probe_results = {
            (tuple(tokens_a[:-1]), None, "tenant-a"): 64,
        }

        dist = _mock_dist(tp_rank=0, tp_size=1)
        dist.tp_allgather = Mock(side_effect=lambda x: [x])
        mgr = _mock_kv_cache_manager(probe_results)
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        req_a = _make_request_item(1, num_tokens=100, cache_salt="tenant-a")
        router.gather_prefix_matches([req_a])
        assert router._all_ranks_prefix_matches[0] == {1: 64}
        mgr.probe_prefix_match_length.assert_called_once_with(
            tokens_a[:-1], None, cache_salt="tenant-a"
        )

    def test_gather_prefix_matches_empty(self):
        dist = _mock_dist(tp_rank=0, tp_size=1)
        dist.tp_allgather = Mock(side_effect=lambda x: [x])
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        router.gather_prefix_matches([])
        assert len(router._all_ranks_prefix_matches) == 1
        assert router._all_ranks_prefix_matches[0] == {}

    # -- route_requests tests --

    def test_route_prefers_cached_rank(self):
        """Request with cache hit on rank 0 → routed to rank 0."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        router._all_ranks_prefix_matches = [
            {1: 80},  # rank 0: 80 tokens cached
            {1: 0},  # rank 1: no cache
        ]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req = _make_request_item(1, num_tokens=100)

        result, _ = router.route_requests(states, [req], max_num_active_requests=10)
        assert len(result[0]) == 1  # routed to rank 0
        assert len(result[1]) == 0

    def test_route_degenerates_to_load_balance_no_cache(self):
        """No cache hits → routes to least loaded rank."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        router._all_ranks_prefix_matches = [{1: 0}, {1: 0}]

        states = [
            RankState(rank=0, num_active_requests=5, num_active_tokens=500),
            RankState(rank=1, num_active_requests=1, num_active_tokens=100),
        ]
        req = _make_request_item(1, num_tokens=100)

        result, _ = router.route_requests(states, [req], max_num_active_requests=10)
        assert len(result[1]) == 1  # rank 1 is less loaded
        assert len(result[0]) == 0

    def test_route_load_overcomes_cache(self):
        """Heavy load on cached rank → routes to idle rank despite no cache."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr, load_balance_weight=10.0)

        router._all_ranks_prefix_matches = [{1: 80}, {1: 0}]

        states = [
            RankState(rank=0, num_active_requests=5, num_active_tokens=5000),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req = _make_request_item(1, num_tokens=100)

        result, _ = router.route_requests(states, [req], max_num_active_requests=10)
        # total_load=5000, load_denom=max(5000, 100)=5000
        # score(rank0) = (100-80) + 10 * (5000/5000 * 100) = 20 + 1000 = 1020
        # score(rank1) = (100-0)  + 10 * (0/5000 * 100)    = 100 + 0   = 100
        assert len(result[1]) == 1
        assert len(result[0]) == 0

    def test_route_respects_explicit_dp_rank(self):
        """Non-relaxed request with explicit dp_rank → honored."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        router._all_ranks_prefix_matches = [{1: 80}, {1: 0}]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req = _make_request_item(1, num_tokens=100, target_dp_rank=1, attention_dp_relax=False)

        result, _ = router.route_requests(states, [req], max_num_active_requests=10)
        assert len(result[1]) == 1  # forced to rank 1
        assert len(result[0]) == 0

    def test_route_multiple_requests_effective_token_update(self):
        """After routing, rank load increases by effective (not full) tokens.

        Uses 4 requests so expected_num_active_requests=2, allowing 2 cached
        requests to land on rank 0 before the capacity ceiling kicks in.
        If load were updated with full tokens (100) instead of effective (20),
        the 2nd cached request would score 120 on rank 0 vs 100 on rank 1
        and go to rank 1 instead.
        """
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        # Pin fair_share_multiplier=1.0 so the cap equals fair_share (2).
        # This test isolates the effective-token bookkeeping from the
        # cap-relaxation behavior covered separately in
        # test_fair_share_multiplier_caps_per_rank.
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr, fair_share_multiplier=1.0)

        # Requests 1,2 have cache on rank 0; requests 3,4 have no cache
        router._all_ranks_prefix_matches = [
            {1: 80, 2: 80, 3: 0, 4: 0},  # rank 0
            {1: 0, 2: 0, 3: 0, 4: 0},  # rank 1
        ]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req_a = _make_request_item(1, num_tokens=100)
        req_b = _make_request_item(2, num_tokens=100)
        req_c = _make_request_item(3, num_tokens=100)
        req_d = _make_request_item(4, num_tokens=100)

        result, _ = router.route_requests(
            states, [req_a, req_b, req_c, req_d], max_num_active_requests=10
        )
        # expected_num_active_requests = max((0+4+1)//2, 0) = 2
        # req_a → rank 0: total_load=0, load_denom=max(0,100)=100
        #   score(0)=(100-80)+1.0*(0/100*100)=20, score(1)=100+0=100 → rank0
        #   active_tokens[0] += 20 → [20, 0]
        # req_b → rank 0: total_load=20, load_denom=max(20,100)=100
        #   score(0)=(100-80)+1.0*(20/100*100)=40, score(1)=100+0=100 → rank0
        #   active_tokens[0] += 20 → [40, 0]; rank0 at capacity (2), removed
        # req_c → rank 1 (only eligible): active_tokens[1] += 100
        # req_d → rank 1: active_tokens[1] += 100
        assert len(result[0]) == 2  # cached requests on rank 0
        assert result[0][0].id == 1
        assert result[0][1].id == 2
        assert len(result[1]) == 2  # uncached requests on rank 1
        assert result[1][0].id == 3
        assert result[1][1].id == 4

    def test_route_empty_requests(self):
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        router._all_ranks_prefix_matches = [{}, {}]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]

        result, expected = router.route_requests(states, [], max_num_active_requests=10)
        assert result == {0: [], 1: []}
        assert expected >= 0

    def test_route_four_ranks_balanced(self):
        """4 ranks, no cache hits → balanced distribution."""
        dist = _mock_dist(tp_rank=0, tp_size=4)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        router._all_ranks_prefix_matches = [{}, {}, {}, {}]

        states = [RankState(rank=i, num_active_requests=0, num_active_tokens=0) for i in range(4)]
        reqs = [_make_request_item(i, num_tokens=10) for i in range(8)]

        result, _ = router.route_requests(states, reqs, max_num_active_requests=10)
        total = sum(len(v) for v in result.values())
        assert total == 8
        for rank_reqs in result.values():
            assert len(rank_reqs) == 2

    def test_route_capacity_limit_respected(self):
        """Requests beyond max capacity are not assigned."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        router._all_ranks_prefix_matches = [{1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        reqs = [_make_request_item(i, num_tokens=10) for i in range(1, 4)]

        result, _ = router.route_requests(states, reqs, max_num_active_requests=2)
        total = sum(len(v) for v in result.values())
        assert total == 3  # all assigned (expected = max(ceil(3/2), 0) = 2 per rank)

    def test_route_mixed_cache_and_no_cache(self):
        """Some requests have cache hits, some don't → smart routing."""
        dist = _mock_dist(tp_rank=0, tp_size=2)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)

        # req 1 has cache on rank 0, req 2 has no cache anywhere
        router._all_ranks_prefix_matches = [
            {1: 80, 2: 0},  # rank 0
            {1: 0, 2: 0},  # rank 1
        ]

        states = [
            RankState(rank=0, num_active_requests=0, num_active_tokens=0),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        req_a = _make_request_item(1, num_tokens=100)  # cache hit on rank 0
        req_b = _make_request_item(2, num_tokens=100)  # no cache

        result, _ = router.route_requests(states, [req_a, req_b], max_num_active_requests=10)
        # req_a → rank 0 (cache hit: effective=20 vs 100)
        #   active_tokens → [20, 0]
        # req_b → rank 1 (both ranks have 0 cache; rank 0 carries 20 tokens)
        #   total_load=20, load_denom=max(20,100)=100
        #   score(rank0) = 100 + 1.0*(20/100*100) = 120
        #   score(rank1) = 100 + 1.0*(0/100*100)  = 100
        assert len(result[0]) == 1
        assert result[0][0].id == 1
        assert len(result[1]) == 1
        assert result[1][0].id == 2


# ---- Cold-start warmup tests for KVCacheAwareADPRouter ----


class TestKVCacheAwareADPRouterWarmup:
    """Cold-start round-robin warmup behaviour."""

    def _make_router(self, tp_size):
        dist = _mock_dist(tp_rank=0, tp_size=tp_size)
        mgr = _mock_kv_cache_manager()
        return KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr, cold_start_warmup=True)

    def _no_match(self, tp_size, req_ids):
        return [{rid: 0 for rid in req_ids} for _ in range(tp_size)]

    def _zero_states(self, tp_size):
        return [
            RankState(rank=r, num_active_requests=0, num_active_tokens=0) for r in range(tp_size)
        ]

    def test_pending_initialised_in_ctor(self):
        """Cold-start warmup targets all attention-DP ranks."""
        router = self._make_router(tp_size=4)
        assert router._pending_warmup_ranks == {0, 1, 2, 3}

    def test_cached_non_adp_mapping_warms_all_ranks(self) -> None:
        tp_size = 4
        dist = _mock_dist(tp_rank=0, tp_size=tp_size)
        dist.mapping.dp_size = 1
        manager = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=manager, cold_start_warmup=True)

        destinations = []
        for request_id in range(tp_size):
            router._all_ranks_prefix_matches = [
                {request_id: 80 if rank == 0 else 0} for rank in range(tp_size)
            ]
            routed, _ = router.route_requests(
                self._zero_states(tp_size),
                [_make_request_item(request_id, num_tokens=100)],
                max_num_active_requests=100,
            )
            assigned = [
                rank
                for rank, requests in routed.items()
                if any(request.id == request_id for request in requests)
            ]
            assert len(assigned) == 1
            destinations.extend(assigned)
        assert destinations == list(range(tp_size))

    def test_disabled_by_default(self):
        """Default ``cold_start_warmup=False`` leaves the pending set empty."""
        dist = _mock_dist(tp_rank=0, tp_size=4)
        mgr = _mock_kv_cache_manager()
        router = KVCacheAwareADPRouter(dist=dist, kv_cache_manager=mgr)
        assert router._pending_warmup_ranks == set()

    def test_first_batch_round_robins_across_ranks(self):
        """First tp_size relaxed requests dispatch to ranks 0..tp_size-1."""
        tp_size = 4
        router = self._make_router(tp_size=tp_size)
        router._all_ranks_prefix_matches = self._no_match(tp_size, range(tp_size))
        reqs = [_make_request_item(i, num_tokens=10) for i in range(tp_size)]
        result, _ = router.route_requests(
            self._zero_states(tp_size), reqs, max_num_active_requests=100
        )
        # Each rank gets exactly one request, in id order (smallest-first).
        for r in range(tp_size):
            assert len(result[r]) == 1
            assert result[r][0].id == r
        assert router._pending_warmup_ranks == set()

    def test_warmup_persists_across_single_request_batches(self):
        """Low-traffic sequential arrivals still cover every rank."""
        tp_size = 3
        router = self._make_router(tp_size=tp_size)
        for batch in range(tp_size):
            router._all_ranks_prefix_matches = self._no_match(tp_size, [batch])
            result, _ = router.route_requests(
                self._zero_states(tp_size),
                [_make_request_item(batch, num_tokens=10)],
                max_num_active_requests=100,
            )
            assert len(result[batch]) == 1
            assert result[batch][0].id == batch
        assert router._pending_warmup_ranks == set()

    def test_strict_request_consumes_warmup_slot(self):
        """A strict ``target_dp_rank`` discards that rank from the pending set,
        so a relaxed follow-up in the same batch skips it."""
        tp_size = 4
        router = self._make_router(tp_size=tp_size)
        router._all_ranks_prefix_matches = self._no_match(tp_size, [0, 1])
        strict = _make_request_item(
            req_id=0, num_tokens=10, target_dp_rank=2, attention_dp_relax=False
        )
        relaxed = _make_request_item(req_id=1, num_tokens=10)
        result, _ = router.route_requests(
            self._zero_states(tp_size), [strict, relaxed], max_num_active_requests=100
        )
        # Strict lands on its requested rank.
        assert [r.id for r in result[2]] == [0]
        # Relaxed picks the smallest still-pending rank (0), NOT rank 2 again.
        assert [r.id for r in result[0]] == [1]
        assert router._pending_warmup_ranks == {1, 3}

    def test_cap_saturation_keeps_rank_pending(self):
        """A saturated warmup pick stays in ``_pending_warmup_ranks`` so a
        later routing call can still seed it once load drops."""
        tp_size = 2
        router = self._make_router(tp_size=tp_size)
        router._all_ranks_prefix_matches = self._no_match(tp_size, [0])
        # Rank 0 already at the cap (max_num_active_requests=1).
        states = [
            RankState(rank=0, num_active_requests=1, num_active_tokens=10),
            RankState(rank=1, num_active_requests=0, num_active_tokens=0),
        ]
        router.route_requests(
            states, [_make_request_item(0, num_tokens=10)], max_num_active_requests=1
        )
        assert 0 in router._pending_warmup_ranks

    def test_empty_pending_disables_warmup(self):
        """Once pending is empty, routing reverts to pure scoring."""
        tp_size = 2
        router = self._make_router(tp_size=tp_size)
        # Drain the warmup set to simulate a fully warmed router.
        router._pending_warmup_ranks = set()
        # Req 1 has a cache hit only on rank 1; scoring (not warmup) should
        # send it there.
        router._all_ranks_prefix_matches = [{1: 0}, {1: 80}]
        result, _ = router.route_requests(
            self._zero_states(tp_size),
            [_make_request_item(1, num_tokens=100)],
            max_num_active_requests=100,
        )
        assert result[0] == []
        assert [r.id for r in result[1]] == [1]


# ---- Tests for V1 KVCacheManager.probe_prefix_match_length ----


class TestProbeOnV1KVCacheManager:
    """Test probe_prefix_match_length on v1 (C++) KVCacheManager using mocks."""

    def test_block_reuse_disabled_returns_zero(self):
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        mgr = Mock(spec=KVCacheManager)
        mgr.enable_block_reuse = False

        result = KVCacheManager.probe_prefix_match_length(mgr, input_tokens=[1, 2, 3])
        assert result == 0

    def test_variable_window_returns_zero(self):
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        mgr = Mock(spec=KVCacheManager)
        mgr.enable_block_reuse = True
        mgr.impl = Mock()
        mgr.impl.is_variable_window = True

        result = KVCacheManager.probe_prefix_match_length(mgr, input_tokens=[1, 2, 3])
        assert result == 0
        # analyze_prefix_reuse should NOT be called (would crash)
        mgr.impl.analyze_prefix_reuse.assert_not_called()

    def test_empty_tokens_returns_zero(self):
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        mgr = Mock(spec=KVCacheManager)
        mgr.enable_block_reuse = True
        mgr.impl = Mock()
        mgr.impl.is_variable_window = False

        result = KVCacheManager.probe_prefix_match_length(mgr, input_tokens=[])
        assert result == 0

    def test_block_to_token_conversion(self):
        """Verify num_blocks * tokens_per_block conversion.

        Also pins the expectation that probe_prefix_match_length calls
        ``analyze_prefix_reuse`` exactly once. Guards against an accidental
        regression to a separate count-path in the router.
        """
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        mgr = Mock(spec=KVCacheManager)
        mgr.enable_block_reuse = True
        mgr.impl = Mock()
        mgr.impl.is_variable_window = False
        mock_summary = Mock()
        mock_summary.reusable_blocks_all = 3
        mgr.impl.analyze_prefix_reuse = Mock(return_value=mock_summary)
        mgr.tokens_per_block = 64

        result = KVCacheManager.probe_prefix_match_length(mgr, input_tokens=list(range(200)))
        assert result == 192  # 3 blocks * 64 tokens/block
        mgr.impl.analyze_prefix_reuse.assert_called_once()

    def test_cache_salt_uses_cpp_request_cache_salt_kwarg(self):
        """Salted probes must construct the C++ request with cache_salt."""
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        mgr = Mock(spec=KVCacheManager)
        mgr.enable_block_reuse = True
        mgr.impl = Mock()
        mgr.impl.is_variable_window = False
        mock_summary = Mock()
        mock_summary.reusable_blocks_all = 1
        mgr.impl.analyze_prefix_reuse = Mock(return_value=mock_summary)
        mgr.tokens_per_block = 64

        result = KVCacheManager.probe_prefix_match_length(
            mgr, input_tokens=list(range(128)), cache_salt="tenant-a"
        )

        assert result == 64
        dummy_req = mgr.impl.analyze_prefix_reuse.call_args.args[1]
        assert dummy_req.cache_salt == "tenant-a"
