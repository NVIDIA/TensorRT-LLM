# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Page-budgeted context admission next to an external KV pool that keeps pages in GPU memory between requests.

The pool (kv_hooks ``reclaimable_pages`` + ``on_kv_deficit``) holds pages for no running request and gives them back
on demand. The page budget counts them as available, so a first chunk is not held for pages the pool would give back
in milliseconds; before a pass allocates context chunks, the pages it could lack go back to the engine at once, on
the executor thread (``on_kv_deficit``). Without such hooks every decision is the same as before. No GPU required.
"""

import pytest
from test_scheduler_v2_page_budget import (  # noqa: F401 (the env fixture's variables)
    _ENVS,
    gpu_only_pool,
)
from test_scheduler_v2_started_ctx_bound import _started, make_ctx_request, make_scheduler

import tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 as sv2
from tensorrt_llm._torch.pyexecutor.kv_hooks import KvPoolHooks

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")
    monkeypatch.setenv("TRTLLM_SCHED_MAX_STARTED_CTX", "6")
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET_RESERVE", "64")
    return monkeypatch


class PoolHooks(KvPoolHooks):
    """An external pool holding `held` pages of pool group 0 outside the engine's free pages; it gives them back to
    the engine's page pool on a deficit."""

    def __init__(self, pool, held):
        self.pool = pool
        self.held = held
        self.deficits = []
        pool.free -= held

    def reclaimable_pages(self, pool_group):
        return self.held if pool_group == 0 else 0

    def on_kv_deficit(self, pool_group, pages, request):
        self.deficits.append((pool_group, pages, request.py_request_id))
        give = min(pages, self.held)
        self.held -= give
        self.pool.free += give


def _with_hooks(env, hooks):
    env.setattr(sv2, "_kv_hooks", lambda: hooks)


def _pass(env, hooks, max_num_tokens=4_096):
    """3,000 device pages; a started context needs 1,500 more; a first chunk of 1,000 (fits only with the pool's
    pages counted: 2,000 free - 64 - 1,500 < 1,000 <= 2,000 + 1,000 - 64 - 1,500)."""
    pool = gpu_only_pool(3_000)
    h = hooks(pool) if hooks is not None else None
    _with_hooks(env, h)
    sched = make_scheduler(pool.mgr, max_num_tokens)
    started = _started(0, 1_500, prompt_len=1_700)
    pool.mgr.prepare_context(started)
    if not isinstance(h, PoolHooks):
        pool.free -= 1_000  # (the same free pages as with a pool holding 1,000)
    out = sched.schedule_request([started, make_ctx_request(1, 1_000)], set())
    return [r.py_request_id for r in out.context_requests], sched, h, pool


def test_reclaimable_pages_count_as_available(env):
    ids, sched, h, _ = _pass(env, lambda pool: PoolHooks(pool, 1_000))
    assert ids == [0, 1]
    assert sched._page_budget_stats["held"] == 0


def test_without_hooks_the_first_chunk_is_held(env):
    ids, sched, _, _ = _pass(env, None)
    assert ids == [0]
    assert sched._page_budget_stats["held"] == 1


def test_hooks_that_hold_nothing_change_nothing(env):
    """The hooks' defaults (reclaimable_pages 0): the same decision as without hooks, and no deficit call."""

    class Idle(KvPoolHooks):
        def on_kv_deficit(self, pool_group, pages, request):
            raise AssertionError("no deficit without reclaimable pages")

    ids, sched, _, _ = _pass(env, lambda pool: Idle())
    assert ids == [0]
    assert sched._page_budget_stats["held"] == 1


def test_a_pass_short_of_pages_asks_the_pool_first(env):
    """The pass's token budget (256 pages here, one page per token) + one page per candidate exceeds the free pages:
    the pool gives the difference back before the chunks allocate, and the chunk runs this pass."""
    pool = gpu_only_pool(3_000)
    h = PoolHooks(pool, 2_900)  # 100 free pages
    _with_hooks(env, h)
    sched = make_scheduler(pool.mgr, 256)
    req = make_ctx_request(1, 2_000)
    out = sched.schedule_request([req], set())
    assert h.deficits == [(0, 256 + 1 - 100, 1)]
    assert [r.py_request_id for r in out.context_requests] == [1]
    assert req.context_chunk_size == 256


def test_no_deficit_while_the_pages_are_there(env):
    pool = gpu_only_pool(3_000)
    h = PoolHooks(pool, 1_000)  # 2,000 free pages, a 256-token pass
    _with_hooks(env, h)
    sched = make_scheduler(pool.mgr, 256)
    out = sched.schedule_request([make_ctx_request(1, 2_000)], set())
    assert h.deficits == [] and [r.py_request_id for r in out.context_requests] == [1]


def test_the_deficit_never_asks_beyond_what_the_pool_holds(env):
    pool = gpu_only_pool(3_000)
    h = PoolHooks(pool, 50)
    pool.free = 20  # (the engine's own requests hold the rest)
    _with_hooks(env, h)
    sched = make_scheduler(pool.mgr, 256)
    sched.schedule_request([make_ctx_request(1, 2_000)], set())
    assert h.deficits == [(0, 50, 1)]
