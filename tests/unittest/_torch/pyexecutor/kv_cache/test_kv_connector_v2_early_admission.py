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
"""Early connector admission: an asynchronously loaded first chunk is parked at admission."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from test_kv_cache_v2_scheduler import ids, make_ctx_request, make_kv_cache_manager, make_scheduler
from test_kv_connector_v2_prefix import PROMPT_LEN, FakeKvCache, FakeRequest, make_manager

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,
    KvCacheConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only

CONNECTOR_MODULE = "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector"
CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value
LOADING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value
STEP = 1024
UNIT = 64


@pytest.fixture(autouse=True)
def _early_admission_switch_unset(monkeypatch):
    """Run every case with the production kill switch unset."""
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CONNECTOR_EARLY_ADMISSION", raising=False)


# ---- scheduler ----


def _scheduler(
    parks, can_park=True, max_num_tokens=STEP, ctx_chunk_config=(None, UNIT), **manager_fields
):
    """A scheduler whose manager parks the requests in ``parks`` on their first query."""
    mgr = make_kv_cache_manager(tokens_per_block=UNIT)
    for name, value in manager_fields.items():
        setattr(mgr, name, value)
    mgr.can_park_for_connector_load.return_value = can_park
    queried = set()

    def park(req):
        if req.py_request_id in queried:
            return False
        queried.add(req.py_request_id)
        if req.py_request_id not in parks:
            return False
        req.state_value = LOADING
        return True

    mgr.park_for_async_connector_load.side_effect = park
    sched = make_scheduler(
        mgr, max_batch_size=2, max_num_tokens=max_num_tokens, ctx_chunk_config=ctx_chunk_config
    )
    return mgr, sched


def test_parked_request_takes_no_slot_or_tokens_until_its_load_lands():
    mgr, sched = _scheduler(parks={0})
    warm, a, b = make_ctx_request(0, 900), make_ctx_request(1, 600), make_ctx_request(2, 400)

    # Two slots and 1024 tokens: both cold prompts fit whole beside the parked one.
    out = sched.schedule_request([warm, a, b], set())
    assert ids(out.context_requests) == [1, 2]
    assert (a.context_chunk_size, b.context_chunk_size) == (600, 400)
    assert warm.state_value == LOADING
    assert all(c.args[0] is not warm for c in mgr.free_resources.call_args_list)

    # Still loading: not schedulable. Once the load lands it is scheduled again.
    assert ids(sched.schedule_request([warm, a], set()).context_requests) == [1]
    warm.state_value = CONTEXT_INIT
    assert ids(sched.schedule_request([warm, a], set()).context_requests) == [0, 1]


def test_scheduler_never_parks_unless_the_manager_allows_it():
    mgr, sched = _scheduler(parks={0}, can_park=False)
    out = sched.schedule_request([make_ctx_request(0, 900), make_ctx_request(1, 600)], set())
    assert ids(out.context_requests) == [0, 1]
    mgr.park_for_async_connector_load.assert_not_called()


def test_parked_request_returns_its_snapshot_row():
    # One in-forward snapshot row: the parked request gives it back to the next one.
    _, sched = _scheduler(
        parks={0},
        max_num_tokens=8 * STEP,
        ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        inforward_snapshot_rows=1,
        inforward_snapshot_max_tail=512,
        inforward_snapshot_min_main=1,
    )
    parked, runs = make_ctx_request(0, 4400), make_ctx_request(1, 4400)
    for req in (parked, runs):
        req.expect_snapshot_points = [4096]
        req.py_mamba_inforward_snapshot_point = None
    out = sched.schedule_request([parked, runs], set())
    assert ids(out.context_requests) == [1]
    assert parked.py_mamba_inforward_snapshot_point is None
    assert runs.py_mamba_inforward_snapshot_point == 4096


def test_a_starved_request_is_not_parked():
    # A starved request's slot is held for it; parking it would leave the slot unused.
    mgr, sched = _scheduler(parks={0})
    # The starvation split needs shortest-first ordering; force it here.
    sched._ctx_starvation_iterations = 1
    sched._starved_ctx_tokens = STEP // 4
    split = []

    def split_starved(reqs):
        split.append(True)
        return (
            [req for req in reqs if req.py_request_id != 0],
            [req for req in reqs if req.py_request_id == 0],
        )

    sched._split_starved_ctx = split_starved
    starved, other = make_ctx_request(0, 400), make_ctx_request(1, 400)
    out = sched.schedule_request([starved, other], set())
    assert split
    assert sorted(ids(out.context_requests)) == [0, 1]
    assert all(c.args[0] is not starved for c in mgr.park_for_async_connector_load.call_args_list)


@pytest.mark.parametrize("excluded", ["cross_kv_cache_manager", "peft_cache_manager", "helix"])
def test_early_admission_stays_off_beside_an_excluded_feature(excluded):
    _, sched = _scheduler(parks={0})
    assert sched._resolve_early_admission()
    if excluded == "helix":
        sched.has_cp_helix = True
    else:
        setattr(sched, excluded, MagicMock())
    assert not sched._resolve_early_admission()


def test_early_admission_has_a_kill_switch(monkeypatch):
    monkeypatch.setenv("TRTLLM_DISABLE_KV_CONNECTOR_EARLY_ADMISSION", "1")
    _, sched = _scheduler(parks={0})
    assert not sched._resolve_early_admission()


def test_a_known_hit_waits_while_parked_loads_fill_the_slots():
    # Two slots: one parked load plus one scheduled request leave none for a third.
    mgr, sched = _scheduler(parks={0, 2})
    sched._store_probes.update({0: 256, 2: 256})
    parked, cold, held = (
        make_ctx_request(0, 400),
        make_ctx_request(1, 400),
        make_ctx_request(2, 400),
    )
    out = sched.schedule_request([parked, cold, held], set())
    assert parked.state_value == LOADING
    assert ids(out.context_requests) == [1]
    assert held.state_value == CONTEXT_INIT
    assert all(c.args[0] is not held for c in mgr.park_for_async_connector_load.call_args_list)


@pytest.mark.parametrize(("pool_blocks", "parks_second"), [(10, False), (20, True)])
def test_parked_loads_hold_at_most_their_share_of_the_pool(pool_blocks, parks_second):
    # The first load holds 4 blocks; the second would add 4 more. 0.6 x 10 = 6 blocks refuses it.
    mgr, sched = _scheduler(parks={0, 1})
    mgr.num_gpu_pool_blocks.return_value = pool_blocks
    mgr.kv_cache_map[0] = MagicMock(num_blocks=4, is_active=True)
    sched._store_probes.update({0: 4 * UNIT, 1: 4 * UNIT})
    first, second = make_ctx_request(0, 400), make_ctx_request(1, 400)
    sched.schedule_request([first, second], set())
    assert first.state_value == LOADING
    assert (second.state_value == LOADING) is parks_second


def test_a_known_store_miss_takes_the_final_batch_query():
    mgr, sched = _scheduler(parks={0})
    sched._store_probes[0] = None
    req = make_ctx_request(0, 400)
    assert ids(sched.schedule_request([req], set()).context_requests) == [0]
    mgr.park_for_async_connector_load.assert_not_called()


# ---- KV cache manager against a real connector manager ----

PROMPT = PROMPT_LEN
OFFERED = 192
CHUNK = 32


class _AdpMock(MagicMock):
    supports_attention_dp = True


def _connector(offered=OFFERED, load_async=True):
    worker = _AdpMock()
    worker.get_finished.return_value = ([], [])
    worker.take_failed_load_requests.return_value = set()
    worker.take_failed_async_load_requests.return_value = set()
    scheduler = _AdpMock()
    scheduler.get_num_new_matched_tokens.return_value = (offered, load_async and offered > 0)
    scheduler.loads_async = load_async
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        return KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)


def _admitted(connector):
    """A first chunk the scheduler has just given one chunk of pages."""
    manager = make_manager(connector)
    req = FakeRequest(request_id=0, prompt_len=PROMPT)
    # The fields a scheduled request carries beyond the chunk arithmetic.
    setattr(req, "is_dummy_request", False)
    setattr(req, "state", LlmRequestState.CONTEXT_INIT)
    req.context_chunk_size = CHUNK
    manager.kv_cache_map[0] = FakeKvCache(committed=0, capacity=CHUNK)
    return manager, req


def _forbid_collectives(*_args, **_kwargs):
    raise AssertionError("an attention-DP scheduling pass entered a collective")


def test_can_park_needs_an_async_owner_local_connector():
    with patch(f"{CONNECTOR_MODULE}.mpi_world_size", return_value=2):
        # Attention DP: every rank owns its requests.
        assert make_manager(_connector()).can_park_for_connector_load()
        leader_broadcast = _connector()
        leader_broadcast.enable_attention_dp = False
        assert not make_manager(leader_broadcast).can_park_for_connector_load()
    single_rank = _connector()
    single_rank.enable_attention_dp = False
    with patch(f"{CONNECTOR_MODULE}.mpi_world_size", return_value=1):
        assert make_manager(single_rank).can_park_for_connector_load()
    assert not make_manager(_connector(load_async=False)).can_park_for_connector_load()
    reserving = _connector()
    reserving.prefix_reservations_enabled = True
    assert not make_manager(reserving).can_park_for_connector_load()
    assert not make_manager(None).can_park_for_connector_load()


class _NoDispatch(_AdpMock):
    dispatch_async_loads = KvCacheConnectorScheduler.dispatch_async_loads


def test_loads_async_without_a_dispatch_keeps_the_final_batch_query():
    scheduler = _NoDispatch()
    scheduler.loads_async = True
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        connector = KvCacheConnectorManager(_AdpMock(), scheduler, enable_attention_dp=True)
    with patch(f"{CONNECTOR_MODULE}.logger") as logger:
        assert not connector.can_park_async_loads()
    (warning,) = [call.args[0] for call in logger.warning.call_args_list]
    assert "dispatch_async_loads" in warning


def test_park_serves_the_prefix_starts_the_load_and_queries_once():
    connector = _connector()
    manager, req = _admitted(connector)

    with (
        patch(f"{CONNECTOR_MODULE}.mpi_allgather", side_effect=_forbid_collectives),
        patch(f"{CONNECTOR_MODULE}.mpi_broadcast", side_effect=_forbid_collectives),
    ):
        assert manager.park_for_async_connector_load(req)

    assert manager.kv_cache_map[0].capacity >= OFFERED + CHUNK
    assert req.context_current_position == OFFERED
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert connector.has_pending_load(req)
    connector.scheduler.dispatch_async_loads.assert_called_once_with(manager.wait_allocation_fences)
    # No scheduler output may run this iteration to consume the matched-token adjustment.
    assert 0 not in connector.scheduler_output_manager.external_loads
    # Neither the final-batch hook nor a second park queries it again.
    manager._run_kv_connector_hooks(
        SimpleNamespace(context_requests=[req], reset_context_requests=lambda: None)
    )
    assert not manager.park_for_async_connector_load(req)
    assert connector.scheduler.get_num_new_matched_tokens.call_count == 1

    # Held while loading; once the worker reports the load done, the pages can go.
    with pytest.raises(RuntimeError, match="is loading"):
        manager.free_resources(req)
    connector.worker.get_finished.return_value = ([], [0])
    connector.get_finished()
    assert req.state == LlmRequestState.CONTEXT_INIT
    assert not connector.has_pending_load(req)
    kv_cache = manager.kv_cache_map[0]
    manager.free_resources(req)
    assert kv_cache.closed


@pytest.mark.parametrize("answer", [(0, False), (OFFERED, False)], ids=["miss", "sync_hit"])
def test_a_request_left_in_the_batch_keeps_its_reported_allocation(answer):
    connector = _connector()
    connector.scheduler.get_num_new_matched_tokens.return_value = answer
    manager, req = _admitted(connector)
    manager._reserves_completion = False
    req.py_ctx_pre_resize_cap = 0

    assert not manager.park_for_async_connector_load(req)

    assert req.state == LlmRequestState.CONTEXT_INIT
    assert req.py_connector_allocation_reported
    connector.scheduler.dispatch_async_loads.assert_not_called()
    # The executor may still drop the chunk; the connector holds its pages, so
    # a revert must not shrink them.
    capacity = manager.kv_cache_map[0].capacity
    manager.revert_unexecuted_context_chunk(req)
    assert manager.kv_cache_map[0].capacity == capacity
    # Another request's batch runs first: the dropped chunk keeps its
    # matched-token adjustment for the batch that runs it.
    output = connector.scheduler_output_manager
    before = dict(output.external_loads)
    other = SimpleNamespace(context_requests=[], generation_requests=[])
    output.build_scheduler_output(other, connector.new_async_requests, manager)
    assert output.external_loads == before
    if answer[0]:
        assert before.get(0)


def test_a_parked_load_whose_dispatch_fails_fails_the_executor():
    connector = _connector()
    connector.scheduler.dispatch_async_loads.side_effect = ValueError("store unavailable")
    manager, req = _admitted(connector)
    # The scheduling pass itself does not raise; the cause is logged.
    with patch(f"{CONNECTOR_MODULE}.logger") as logger:
        assert manager.park_for_async_connector_load(req)
    (error,) = [call.args[0] for call in logger.error.call_args_list]
    assert "request 0" in error
    assert "ValueError: store unavailable" in error
    with pytest.raises(RuntimeError, match="is loading"):
        manager.free_resources(req)

    # No worker will report a load it never received, so the next
    # `get_finished` fails the executor with the dispatch error, every time.
    connector.worker.get_finished.return_value = ([], [])
    for _ in range(2):
        with pytest.raises(RuntimeError, match="could not be dispatched") as raised:
            connector.get_finished()
        assert isinstance(raised.value.__cause__, ValueError)
    connector.worker.get_finished.assert_not_called()


def test_park_moves_a_side_stream_cache_onto_the_execution_stream(monkeypatch):
    class FakeEvent:
        def record(self, stream):
            self.stream = stream

    monkeypatch.setattr(kv_cache_manager_v2.torch.cuda, "Event", FakeEvent)
    manager, req = _admitted(_connector())
    manager._allocation_stream = SimpleNamespace(cuda_stream=7)
    manager._on_allocation_stream.add(0)

    assert manager.park_for_async_connector_load(req)

    assert 0 not in manager._on_allocation_stream
    assert manager._allocation_ready[0].stream is manager._allocation_stream
    assert manager.kv_cache_map[0].cuda_stream == manager._stream.cuda_stream
