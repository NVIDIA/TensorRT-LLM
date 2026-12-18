# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""F1c: page-budgeted context admission (F1) and the started-context bound treat a first chunk that already holds its
cache allocation as a started context.

A connector-loaded prefix comes back from its async load as a CONTEXT_INIT first chunk that holds its pages. So does a
suspended cache with no tier below GPU. F1 used to demand its whole prompt from a free count that already excluded
those pages, and could hold it without releasing them. With an unfit aged head reserving the budget, every request was
held: a deadlock. Covered: the deadlock replay (mock here, real KVCacheManagerV2 below) and the first-use INFO line.
Identity is covered by the unchanged page_budget / started_ctx_bound / aged_first / equal_cost suites.
"""

import gc

import pytest
from test_scheduler_v2_page_budget import _ENVS, gpu_only_pool
from test_scheduler_v2_started_ctx_bound import GEN_IN_PROGRESS, make_ctx_request, make_scheduler

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # unset: off
    return monkeypatch


def _aged_bound(env, passes="1"):
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "6")
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST", "1")
    env.setenv("TRTLLM_SCHED_CTX_AGED_FIRST_PASSES", passes)


def _infos(env):
    seen = []
    env.setattr(sv2.logger, "info", lambda msg, *a, **k: seen.append(str(msg)))
    return seen


def _loaded(pool, rid, prompt, loaded):
    """A first chunk whose first `loaded` tokens already hold pages (a connector prefix back from its async load)."""
    req = make_ctx_request(rid, prompt)
    assert pool.mgr.prepare_context(req) and pool.mgr.resize_context(req, loaded)
    req.context_current_position = loaded
    req.context_remaining_length = prompt - loaded
    assert req.is_first_context_chunk
    return req


def _run(sched, pool, active, passes):
    """Closed loop without arrivals: chunks advance, finished contexts free their pages. Returns (done ids,
    deadlock)."""
    done = []
    for _ in range(passes):
        if not active:
            break
        try:
            out = sched.schedule_request(list(active), set())
        except RuntimeError as error:
            assert "V2 scheduler deadlock" in str(error)
            return done, True
        for r in out.context_requests:
            r.context_current_position += r.context_chunk_size
            r.context_remaining_length -= r.context_chunk_size
            r.is_first_context_chunk = False
            if r.context_remaining_length == 0:
                r.state_value = GEN_IN_PROGRESS
                pool.mgr.free_resources(r)
                active.remove(r)
                done.append(r.py_request_id)
    return done, False


def _replay_996484(env):
    """Three loaded first chunks hold most of a GPU-only pool; an unfit cold head is waiting (aged after one pass)."""
    _aged_bound(env)
    pool = gpu_only_pool(4_000)
    loaded = [
        _loaded(pool, 1, 1_400, 1_300),
        _loaded(pool, 2, 1_200, 1_100),
        _loaded(pool, 3, 900, 800),
    ]
    head = make_ctx_request(4, 3_000)  # never fits while the three hold their pages
    sched = make_scheduler(pool.mgr, 256)
    sched._DEADLOCK_STALL_ITERS = 50
    return pool, sched, [head] + loaded


def test_a_loaded_first_chunk_is_not_held_and_counts_as_committed(env):
    infos = _infos(env)
    pool = gpu_only_pool(1_000)
    a = _loaded(
        pool, 1, 800, 700
    )  # holds 700 pages, needs 100 more; its prompt could fit an empty pool
    sched = make_scheduler(pool.mgr, 64)
    assert sched._ctx_page_budget_on and pool.free == 300
    page_left, lone = sched._ctx_page_budget_start([a], set(), [a])
    assert page_left == 300 - sched._ctx_page_reserve - 100 and lone is False
    out = sched.schedule_request([a], set())
    assert [r.py_request_id for r in out.context_requests] == [1]
    assert sched._page_budget_stats["alloc_started"] >= 1 and sched._page_budget_stats["held"] == 0
    assert any("already holds its cache allocation" in m and "(F1c)" in m for m in infos)


def test_without_f1c_the_same_request_is_held(env):
    pool = gpu_only_pool(1_000)
    a = _loaded(pool, 1, 800, 700)
    sched = make_scheduler(pool.mgr, 64)
    env.setattr(
        sched, "_holds_ctx_allocation", lambda req: False
    )  # the accounting without this change
    out = sched.schedule_request([a], set())
    assert out.context_requests == [] and sched._page_budget_stats["held"] == 1


def test_replay_996484_completes(env):
    pool, sched, active = _replay_996484(env)
    done, deadlock = _run(sched, pool, active, 400)
    assert not deadlock and sorted(done) == [1, 2, 3, 4], (done, pool.free)


def test_replay_996484_deadlocks_without_f1c(env):
    pool, sched, active = _replay_996484(env)
    env.setattr(sched, "_holds_ctx_allocation", lambda req: False)
    done, deadlock = _run(sched, pool, active, 400)
    assert deadlock and done == []


def test_the_bound_counts_a_loaded_first_chunk_as_started_and_never_holds_it(env):
    env.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "1")
    env.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "0")  # the bound alone
    pool = gpu_only_pool(10_000)
    a = _loaded(pool, 1, 900, 800)
    b = _loaded(pool, 2, 900, 800)
    c = make_ctx_request(3, 600)
    sched = make_scheduler(pool.mgr, 256)
    out = sched.schedule_request([a, b, c], set())
    ids = [r.py_request_id for r in out.context_requests]
    assert (
        1 in ids and 2 in ids and 3 not in ids
    )  # two holders run; the new start waits behind the bound of 1


class TestRealManager:
    """Deadlock replay, real KVCacheManagerV2: one full-attention group, no tier below GPU, 64 pages of 32 tokens."""

    @pytest.fixture
    def manager(self):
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
        mgr = KVCacheManagerV2(
            kv_cache_config=KvCacheConfig(
                max_tokens=2048, enable_block_reuse=False, host_cache_size=0
            ),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=2,
            num_kv_heads=4,
            head_dim=64,
            tokens_per_block=32,
            max_seq_len=1024,
            max_batch_size=16,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.HALF,
            vocab_size=32000,
        )
        yield mgr
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _request(rid, prompt):
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig

        return LlmRequest(
            request_id=rid,
            max_new_tokens=4,
            input_tokens=list(range(prompt)),
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )

    @staticmethod
    def _scheduler(mgr):
        from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

        sched = sv2.KVCacheV2Scheduler(
            max_batch_size=16,
            max_num_tokens=64,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 32),
            enable_recompute_pause=False,
        )
        sched._DEADLOCK_STALL_ITERS = 30
        return sched

    def _setup(self, mgr, env):
        """Holders claimed and allocated in an earlier pass, never run, until the pool cannot take another prompt: each
        holder's prompt then exceeds what F1 sees free (the deadlock state). Sized from the real pool's free read."""
        _aged_bound(env)
        probe = self._scheduler(mgr)
        holders = []
        for rid in range(1, 15):
            if probe._ctx_free_prompt_tokens() < self.HOLDER:
                break
            req = self._request(rid, self.HOLDER)
            assert mgr.prepare_context(req) and mgr.resize_context(
                req, req.context_remaining_length
            )
            assert req.is_first_context_chunk and req.py_request_id in mgr.kv_cache_map
            holders.append(req)
        free = probe._ctx_free_prompt_tokens()
        assert len(holders) >= 2 and free < self.HOLDER, (len(holders), free)
        head = self._request(100, 1000)  # cannot fit while the holders hold their pages
        return holders, head

    HOLDER = 960

    def _passes(self, mgr, sched, active, passes):
        done = []
        for _ in range(passes):
            if not active:
                break
            try:
                out = sched.schedule_request(list(active), set())
            except RuntimeError as error:
                assert "V2 scheduler deadlock" in str(error)
                return done, True
            for r in out.context_requests:
                r.move_to_next_context_chunk()
                if r.context_remaining_length == 0:
                    mgr.free_resources(r)
                    active.remove(r)
                    done.append(r.py_request_id)
        return done, False

    def test_holders_run_and_everything_completes(self, manager, env):
        infos = _infos(env)
        holders, head = self._setup(manager, env)
        sched = self._scheduler(manager)
        assert sched._ctx_page_budget_on is True
        first = sched.schedule_request([head] + holders, set())
        ids = [r.py_request_id for r in first.context_requests]
        assert ids and 100 not in ids, (
            ids
        )  # a holder runs on the first pass; the unfit head is held
        assert any("already holds its cache allocation" in m and "(F1c)" in m for m in infos)
        for r in first.context_requests:
            r.move_to_next_context_chunk()
        done, deadlock = self._passes(manager, sched, [head] + holders, 600)
        assert not deadlock and 100 in done and len(done) == len(holders) + 1, done

    def test_without_f1c_every_request_is_held(self, manager, env):
        holders, head = self._setup(manager, env)
        sched = self._scheduler(manager)
        sched._DEADLOCK_STALL_ITERS = 1000
        env.setattr(
            sched, "_holds_ctx_allocation", lambda req: False
        )  # the accounting without this change
        free0 = sched._ctx_free_prompt_tokens()
        scheduled = []
        for _ in range(50):
            out = sched.schedule_request([head] + holders, set())
            scheduled.append([r.py_request_id for r in out.context_requests])
        # Every request is held every pass: the holders keep their pages, nothing runs (the deadlock state).
        assert all(ids == [] for ids in scheduled), scheduled
        assert sched._page_budget_stats["held"] >= (len(holders) + 1) * 50, dict(
            sched._page_budget_stats
        )
        assert sched._ctx_free_prompt_tokens() == free0
