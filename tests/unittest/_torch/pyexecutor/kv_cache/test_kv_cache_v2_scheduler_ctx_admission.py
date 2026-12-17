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
"""KVCacheV2Scheduler context admission on a disaggregated context worker.

* A context-only request whose prepare_context fails for want of pages preempts, as a failed
  resize does (least prefill progress first), instead of waiting with every slot in prepare.
* Early connector admission: a first chunk whose prefix the KV connector loads asynchronously is
  parked as soon as its pages are allocated and takes no batch slot or token budget.
"""

from unittest.mock import Mock

import pytest
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    ids,
    make_ctx_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only

UNIT = 64
LOADING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "TLLM_V2_CTX_ONLY_PREEMPTION",
        "TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS",
        "TLLM_CTX_SRPT_STORE_AWARE",
        "TLLM_CTX_REQUEST_CHUNK_CAP",
        "TLLM_CTX_SRPT_MAX_WAIT_PASSES",
    ):
        monkeypatch.delenv(name, raising=False)


# ---- a failed context prepare preempts ----


def _ctx_only(rid, remaining, **kwargs):
    """A context-only request with no reused prefix (the preemption ranks by prefill progress past it)."""
    req = make_ctx_request(rid, remaining, **kwargs)
    req.is_context_only_request = True
    req.prepopulated_prompt_len = 0
    return req


def _started(rid, position):
    req = _ctx_only(rid, 1000, is_first_context_chunk=False)
    req.context_current_position = position
    return req


def _ctx_worker(prepare_fails_for, chunked=True):
    mgr = make_kv_cache_manager(
        prepare_context_fn=lambda req, reuse_limit=None: req.py_request_id not in prepare_fails_for,
        has_cache_tier_below_gpu=False,
    )
    sched = make_scheduler(
        mgr,
        max_num_tokens=1000,
        ctx_chunk_config=(None, UNIT) if chunked else None,
        enable_recompute_pause=False,
        enable_context_only_preemption=True,
        preempt_least_prefill_progress=True,
    )
    return mgr, sched


@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "full"])
@pytest.mark.parametrize("first_chunk", [True, False], ids=["first_chunk", "started"])
def test_prepare_failure_preempts_the_least_progressed_request(chunked, first_chunk):
    mgr, sched = _ctx_worker({0}, chunked=chunked)
    assert sched._ctx_prepare_preempt
    requester = _ctx_only(0, 100) if first_chunk else _started(0, 10)
    reqs = [requester, _started(1, 4000), _started(2, 512), _started(3, 2048)]

    out = sched.schedule_request(reqs, set())

    assert [c.args[0].py_request_id for c in mgr.preempt_request.call_args_list] == [2]
    assert ids(out.recompute_paused_requests) == [2]
    assert ids(out.context_requests) == []


def test_a_request_that_is_not_context_only_keeps_waiting():
    mgr, sched = _ctx_worker({0})
    requester = make_ctx_request(0, 100)  # is_context_only_request False
    requester.prepopulated_prompt_len = 0
    sched.schedule_request([requester, _started(1, 4000), _started(2, 512)], set())
    mgr.preempt_request.assert_not_called()


# ---- early connector admission ----


def _parking_manager(parks=(), blockers=None):
    """A manager whose connector parks the requests in ``parks`` once."""
    mgr = make_kv_cache_manager(tokens_per_block=UNIT)
    connector = Mock(spec=KvCacheConnectorManager)
    connector.has_pending_load.side_effect = lambda req: req.state_value == LOADING
    mgr.kv_connector_manager = connector
    mgr.early_connector_admission_blockers.return_value = [] if blockers is None else blockers
    to_park = set(parks)
    reported = set()

    def park(req):
        if req.py_request_id in reported:
            return False  # the allocation is reported once
        reported.add(req.py_request_id)
        if req.py_request_id not in to_park:
            return False
        req.state_value = LOADING
        return True

    mgr.park_for_async_connector_load.side_effect = park
    return mgr


def _ctx(request_id, length, **kwargs):
    req = make_ctx_request(request_id, length, **kwargs)
    req.py_kv_gpu_hold = 0
    return req


def _sched(mgr):
    return make_scheduler(mgr, max_batch_size=2, max_num_tokens=1024, ctx_chunk_config=(None, UNIT))


def test_a_parked_request_takes_no_slot_and_no_tokens():
    mgr = _parking_manager(parks={0})
    sched = _sched(mgr)
    warm, a, b = _ctx(0, 900), _ctx(1, 600), _ctx(2, 400)

    out = sched.schedule_request([warm, a, b], set())

    # Two slots, 1024 tokens: both cold prompts fit whole because the parked one is free.
    assert ids(out.context_requests) == [1, 2]
    assert (a.context_chunk_size, b.context_chunk_size) == (600, 400)
    assert warm.state_value == LOADING
    assert sched._early_admission is True
    # The parked request keeps its pages.
    assert all(c.args[0] is not warm for c in mgr.free_resources.call_args_list)


@pytest.mark.parametrize("has_connector", [True, False], ids=["unsupported", "no_connector"])
def test_a_connector_that_cannot_park_leaves_the_final_batch_path(has_connector):
    if has_connector:
        mgr = _parking_manager(parks={0}, blockers=["sync_loads"])
    else:
        mgr = make_kv_cache_manager(tokens_per_block=UNIT)
    sched = _sched(mgr)
    out = sched.schedule_request([_ctx(0, 900), _ctx(1, 600)], set())
    assert ids(out.context_requests) == [0, 1]
    assert sched._early_admission is False
    mgr.park_for_async_connector_load.assert_not_called()
    if not has_connector:
        mgr.early_connector_admission_blockers.assert_not_called()


def test_only_first_chunks_with_a_possible_store_hit_are_queried():
    mgr = _parking_manager(parks={0, 1})
    sched = _sched(mgr)
    sched._store_probes[0] = None  # the store-aware probe found nothing to load
    started = _ctx(1, 900, is_first_context_chunk=False)
    out = sched.schedule_request([_ctx(0, 400), started], set())
    assert sorted(ids(out.context_requests)) == [0, 1]
    mgr.park_for_async_connector_load.assert_not_called()
