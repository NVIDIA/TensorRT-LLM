# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay of the pinned-rank tail through the real scheduler, with and without fair queueing (late binding,
TLLM_ADP_CTX_LATE_BIND=<U>).

The measured mechanism: a deep prefill runs on the one rank it was pinned to
at arrival; the per-round count cap (TLLM_ADP_NEW_REQ_CAP_PER_RANK=1) still gives that rank its share of every burst;
the started-context bound holds those multi-chunk first chunks behind the deep one, so they wait for all of it.

The replay drives 4 attention-DP ranks, each a real KVCacheV2Scheduler (F1 page budget on, started bound 1), through
the router the context server uses (KVCacheAwareADPRouter, count cap on, prompt-token load) and the shared FCFS
waiting queue, one pass at a time: arrivals, rank states, pop (at most the summed room under late binding), routing,
put-back of unplaced requests, one schedule per rank, chunks advance, finished contexts free their pages. Pass 0 brings
one deep request (30 chunks); from pass 2 a burst of 4 three-chunk requests arrives every 4 passes.

Without late binding every burst leaves one request on the deep rank, and those wait for the deep prefill (and each
other). With late binding the deep rank is never bound more than U unstarted requests, so at most U of them wait there
(2U with aged-first, whose over-the-bound start frees the slot once), 90 % start within 4 passes, total waiting falls
and the backlog drains sooner; everything completes. Mock pages here; the same
replay on real KVCacheManagerV2 pools (one per rank) below.
"""

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_scheduler_v2_page_budget import _ENVS, gpu_only_pool
from test_scheduler_v2_started_ctx_bound import GEN_IN_PROGRESS, make_ctx_request, make_scheduler

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router as ar

N_RANKS = 4
MAX_ACTIVE = 24
CHUNK = 64
DEEP = 30 * CHUNK
MEDIUM = 3 * CHUNK
DEEP_ID = 0
LATE = "TLLM_ADP_CTX_LATE_BIND"
ROUTER_ENVS = (
    LATE,
    "TLLM_ADP_NEW_REQ_CAP_PER_RANK",
    "TLLM_ADP_NEW_CLAIM_CAP_PER_RANK",
    "TLLM_ADP_ROUTE_BY_REMAINING",
    "TLLM_ADP_ROUTE_COST_K",
)


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS + ROUTER_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "1")
    monkeypatch.setenv("TLLM_ADP_NEW_REQ_CAP_PER_RANK", "1")
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # unset: off
    return monkeypatch


def _router():
    dist = MagicMock()
    dist.tp_rank = 0
    dist.rank = 0
    dist.tp_size = N_RANKS
    dist.has_cp_helix = False
    dist.mapping.dp_size = N_RANKS
    manager = MagicMock()
    manager.tokens_per_block = 32
    return ar.KVCacheAwareADPRouter(dist=dist, kv_cache_manager=manager)


def _item(rid, prompt):
    request = SimpleNamespace(
        num_input_tokens=prompt,
        input_token_ids=range(prompt),
        py_orig_prompt_len=prompt,
        py_scheduling_params=None,
    )
    return SimpleNamespace(id=rid, request=request, child_req_ids=None)


def _arrivals(passes, every=4, bursts=7):
    arrivals = {0: [_item(DEEP_ID, DEEP)]}
    rid = 1
    for k in range(bursts):
        p = 2 + every * k
        if p < passes:
            arrivals[p] = [_item(rid + i, MEDIUM) for i in range(N_RANKS)]
            rid += N_RANKS
    return arrivals


def replay(ranks, late_u, passes=120):
    """ranks: per rank (scheduler, make_request(rid, prompt), advance(req) -> finished). Returns the replay record."""
    router = _router()
    arrivals = _arrivals(passes)
    waiting, active = [], [[] for _ in range(N_RANKS)]
    arrived, first, done, rank_of = {}, {}, {}, {}
    max_unstarted_bound = 0
    for p in range(passes):
        for item in arrivals.get(p, []):
            waiting.append(item)
            arrived[item.id] = p
        # Rank states as gather_all_rank_states builds them on each rank (the allgather itself is not under test).
        states = []
        for r in range(N_RANKS):
            state = router.create_rank_state(active[r], [])
            state.rank = r
            if late_u:
                state.num_unstarted_ctx = sum(1 for q in active[r] if ar.is_unstarted_context(q))
            states.append(state)
        room = ar.late_bind_room(states, late_u) if late_u else None
        n = min(len(waiting), N_RANKS * MAX_ACTIVE - sum(s.num_active_requests for s in states))
        if room is not None:
            n = min(n, sum(room))
        popped, waiting = waiting[:n], waiting[n:]
        router._all_ranks_prefix_matches = [{} for _ in range(N_RANKS)]
        kwargs = {} if room is None else {"rank_room": room}
        assign, _ = router.route_requests(states, popped, MAX_ACTIVE, **kwargs)
        waiting = ar.unplaced_requests(popped, assign) + waiting
        for r, items in assign.items():
            for item in items:
                active[r].append(ranks[r][1](item.id, item.request.py_orig_prompt_len))
                rank_of[item.id] = r
        if late_u:
            bound = [
                sum(1 for q in active[r] if ar.is_unstarted_context(q)) for r in range(N_RANKS)
            ]
            max_unstarted_bound = max(max_unstarted_bound, *bound)
        for r in range(N_RANKS):
            if not active[r]:
                continue
            out = ranks[r][0].schedule_request(list(active[r]), set())
            for q in out.context_requests:
                first.setdefault(q.py_request_id, p)
                if ranks[r][2](q):
                    active[r].remove(q)
                    done[q.py_request_id] = p
        if not waiting and not any(active) and p > max(arrivals):
            break
    waits = {rid: first[rid] - arrived[rid] for rid in first if rid != DEEP_ID}
    return SimpleNamespace(
        waits=waits,
        done=done,
        arrived=arrived,
        rank_of=rank_of,
        waiting=waiting,
        active=active,
        max_unstarted_bound=max_unstarted_bound,
        deep_rank=rank_of.get(DEEP_ID),
    )


def _waits_over(rec, passes):
    return sorted(rid for rid, w in rec.waits.items() if w > passes)


def _check_pinned(rec):
    """Pinned at arrival: one request per burst lands on the deep rank and waits there behind the deep prefill."""
    stuck = _waits_over(rec, 4)
    assert len(rec.done) == len(rec.arrived), (len(rec.done), len(rec.arrived))
    assert len(stuck) >= 4 and all(rec.rank_of[rid] == rec.deep_rank for rid in stuck), rec.waits
    assert max(rec.waits.values()) >= 18, rec.waits
    return stuck


def _check_late(rec, u, max_stuck):
    """Late binding: the deep rank is never bound more than U unstarted requests, so only those few wait (all on the
    deep rank); 90 % start within 4 passes; everything completes and the shared queue drains."""
    stuck = _waits_over(rec, 4)
    assert len(rec.done) == len(rec.arrived) and not rec.waiting, (
        len(rec.done),
        len(rec.arrived),
        rec.waiting,
    )
    assert rec.max_unstarted_bound <= u
    assert len(stuck) <= max_stuck and all(rec.rank_of[rid] == rec.deep_rank for rid in stuck), (
        rec.waits
    )
    waits = sorted(rec.waits.values())
    assert waits[int(0.9 * (len(waits) - 1))] <= 4, waits
    return stuck


# ------------------------------------------------------------------------------------------------ mock pages


def _mock_ranks():
    ranks = []
    for _ in range(N_RANKS):
        pool = gpu_only_pool(100_000)
        sched = make_scheduler(pool.mgr, CHUNK)
        sched._DEADLOCK_STALL_ITERS = 200

        def make(rid, prompt):
            req = make_ctx_request(rid, prompt)
            req.state = LlmRequestState.CONTEXT_INIT
            req.py_orig_prompt_len = prompt
            req.cached_tokens = 0
            return req

        def advance(req, pool=pool):
            req.context_current_position += req.context_chunk_size
            req.context_remaining_length -= req.context_chunk_size
            req.is_first_context_chunk = False
            if req.context_remaining_length == 0:
                req.state_value = GEN_IN_PROGRESS
                req.state = LlmRequestState.GENERATION_IN_PROGRESS
                pool.mgr.free_resources(req)
                return True
            return False

        ranks.append((sched, make, advance))
    return ranks


@pytest.mark.cpu_only
class TestMockReplay:
    def test_pinned_at_arrival_the_bursts_wait_behind_the_deep_prefill(self, env):
        _check_pinned(replay(_mock_ranks(), late_u=0))

    @pytest.mark.parametrize("u", [1, 2])
    def test_late_binding_bounds_the_tail(self, env, u):
        pinned = replay(_mock_ranks(), late_u=0)
        env.setenv(LATE, str(u))
        late = replay(_mock_ranks(), late_u=u)
        _check_late(late, u, max_stuck=u)
        assert sum(late.waits.values()) < 0.7 * sum(pinned.waits.values()), (
            late.waits,
            pinned.waits,
        )
        assert max(late.done.values()) < max(
            pinned.done.values()
        )  # the backlog on the deep rank is gone sooner

    def test_late_binding_with_aged_first_over_the_bound(self, env):
        # Aged-first adds one aged start per rank over the bound: the pinned tail shrinks but stays.
        # Under late binding the aged start frees the deep rank's slot, so it may be bound one more: 2U at most wait.
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST", "1")
        env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", "10")
        pinned = replay(_mock_ranks(), late_u=0)
        _check_pinned(pinned)
        env.setenv(LATE, "1")
        late = replay(_mock_ranks(), late_u=1)
        _check_late(late, 1, max_stuck=2)
        assert sum(late.waits.values()) < 0.7 * sum(pinned.waits.values()), (
            late.waits,
            pinned.waits,
        )


# ------------------------------------------------------------------------------------------------ real manager


class TestRealManagerReplay:
    """The same replay on one real KVCacheManagerV2 pool per rank (full attention, 32-token pages, GPU only)."""

    @pytest.fixture
    def managers(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("allocates real KV cache pools")
        import tensorrt_llm
        import tensorrt_llm.bindings
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        from tensorrt_llm.mapping import Mapping

        torch.cuda.init()
        gc.collect()
        torch.cuda.empty_cache()
        mgrs = [
            KVCacheManagerV2(
                kv_cache_config=KvCacheConfig(
                    max_tokens=8192, enable_block_reuse=False, host_cache_size=0
                ),
                kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
                num_layers=2,
                num_kv_heads=4,
                head_dim=64,
                tokens_per_block=32,
                max_seq_len=4096,
                max_batch_size=MAX_ACTIVE,
                mapping=Mapping(world_size=1, tp_size=1, rank=0),
                dtype=tensorrt_llm.bindings.DataType.HALF,
                vocab_size=32000,
            )
            for _ in range(N_RANKS)
        ]
        yield mgrs
        for mgr in mgrs:
            mgr.shutdown()
        del mgrs
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _ranks(mgrs):
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
        from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

        ranks = []
        for mgr in mgrs:
            sched = KVCacheV2Scheduler(
                max_batch_size=MAX_ACTIVE,
                max_num_tokens=CHUNK,
                kv_cache_manager=mgr,
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
                ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 32),
                enable_recompute_pause=False,
            )
            sched._DEADLOCK_STALL_ITERS = 200
            assert sched._ctx_page_budget_on

            def make(rid, prompt):
                return LlmRequest(
                    request_id=rid,
                    max_new_tokens=4,
                    input_tokens=list(range(prompt)),
                    sampling_config=SamplingConfig(1),
                    is_streaming=False,
                )

            def advance(req, mgr=mgr):
                req.move_to_next_context_chunk()
                if req.context_remaining_length == 0:
                    mgr.free_resources(req)
                    return True
                return False

            ranks.append((sched, make, advance))
        return ranks

    def test_pinned_at_arrival_the_bursts_wait_behind_the_deep_prefill(self, managers, env):
        _check_pinned(replay(self._ranks(managers), late_u=0))

    def test_late_binding_bounds_the_tail(self, managers, env):
        env.setenv(LATE, "1")
        rec = replay(self._ranks(managers), late_u=1)
        _check_late(rec, 1, max_stuck=1)
        # the unstarted count the router saw is the real request's state: a real first chunk that ran is started
        assert all(not ar.is_unstarted_context(q) for r in rec.active for q in r)
