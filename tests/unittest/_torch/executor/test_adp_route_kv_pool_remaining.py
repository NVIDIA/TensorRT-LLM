# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context work by remaining tokens (TLLM_ADP_ROUTE_BY_REMAINING) with an external KV pool (kv_hooks): a request the
pool still prepares counts 0 and a prefix the pool landed counts as cached; without hooks nothing changes.

Covered, CPU only: no hooks (whole prompt at depth 0, the chunks run, the cached prefix); hooks with ``ctx_parked``
true (0); hooks with a landed prefix (``held_prompt_tokens``, the tail at that depth); a started request (its position
wins, the hooks are not asked); a request out of CONTEXT_INIT (0).
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import kv_hooks
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router

pytestmark = pytest.mark.cpu_only

K = 92_000


def _req(prompt, position=0, cached=0, first=True, state=LlmRequestState.CONTEXT_INIT):
    return SimpleNamespace(
        state=state,
        context_current_position=position,
        cached_tokens=cached,
        is_first_context_chunk=first,
        py_orig_prompt_len=prompt,
        py_request_id=7,
    )


class _Hooks:
    def __init__(self, parked=False, held=0):
        self.parked, self.held, self.asked = parked, held, 0

    def ctx_parked(self, request):
        self.asked += 1
        return self.parked

    def held_prompt_tokens(self, request):
        return self.held


@pytest.fixture
def hooks(monkeypatch):
    def use(h):
        monkeypatch.setattr(kv_hooks, "_active", h)
        return h

    yield use
    monkeypatch.setattr(kv_hooks, "_active", None)


def test_without_hooks_unchanged(hooks):
    hooks(None)
    w = adp_router._remaining_ctx_work
    assert w(_req(100_000), K) == int(adp_router._ctx_work(100_000, 0, K))
    assert w(_req(100_000, cached=98_000), K) == int(adp_router._ctx_work(2_000, 98_000, K))
    assert w(_req(100_000, position=8_192, first=False), K) == int(
        adp_router._ctx_work(91_808, 8_192, K)
    )


def test_parked_counts_zero(hooks):
    h = hooks(_Hooks(parked=True))
    assert adp_router._remaining_ctx_work(_req(100_000), K) == 0
    assert h.asked == 1


def test_landed_prefix_counts_as_cached(hooks):
    hooks(_Hooks(parked=False, held=98_016))
    assert adp_router._remaining_ctx_work(_req(100_000), K) == int(
        adp_router._ctx_work(1_984, 98_016, K)
    )


def test_miss_counts_whole_prompt(hooks):
    hooks(_Hooks(parked=False, held=0))
    assert adp_router._remaining_ctx_work(_req(100_000), K) == int(
        adp_router._ctx_work(100_000, 0, K)
    )


def test_started_request_does_not_ask_the_pool(hooks):
    h = hooks(_Hooks(parked=True, held=50_000))
    w = adp_router._remaining_ctx_work
    assert w(_req(100_000, position=8_192, first=False), K) == int(
        adp_router._ctx_work(91_808, 8_192, K)
    )
    assert w(_req(100_000, state=LlmRequestState.GENERATION_IN_PROGRESS), K) == 0
    assert h.asked == 0
