# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import pickle
import sys
from unittest.mock import MagicMock

import cloudpickle
import mpi4py
import pytest
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm import mpi_rank
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    AsyncRequests, KvCacheConnectorManager, KvCacheConnectorScheduler,
    KvCacheConnectorSchedulerOutputManager, KvCacheConnectorWorker)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.logger import logger

pytestmark = pytest.mark.cpu_only

cloudpickle.register_pickle_by_value(sys.modules[__name__])
mpi4py.MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)


def run_across_mpi(executor, fun, num_ranks):
    return list(executor.starmap(fun, [() for i in range(num_ranks)]))


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
# TODO(jthomson04): I don't have the slightest idea why this test is leaking threads.
@pytest.mark.threadleak(enabled=False)
def test_connector_manager_get_finished_allgather(mpi_pool_executor):

    def test():
        worker = MagicMock()

        if mpi_rank() == 0:
            scheduler = MagicMock()

            scheduler.request_finished.return_value = True
        else:
            scheduler = None

        manager = KvCacheConnectorManager(worker, scheduler=scheduler)

        req = MagicMock()

        req.request_id = 42

        manager.request_finished(req, [])

        # To start, make both workers return nothing.
        worker.get_finished.return_value = ([], [])

        assert manager.get_finished() == []

        assert worker.get_finished.call_count == 1
        assert worker.get_finished.call_args[0] == ([42], [])

        worker.get_finished.reset_mock()

        # Now, only return the request id on one worker.
        if mpi_rank() == 0:
            worker.get_finished.return_value = ([42], [])
        else:
            worker.get_finished.return_value = ([], [])

        # It should still return nothing, since rank 1 is still saving.
        assert manager.get_finished() == []

        assert worker.get_finished.call_count == 1
        assert worker.get_finished.call_args[0] == ([], [])

        # Now, also return it on worker 1.
        if mpi_rank() == 0:
            worker.get_finished.return_value = ([], [])
        else:
            worker.get_finished.return_value = ([42], [])

        assert manager.get_finished() == [req]

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_connector_manager_num_matched_tokens(mpi_pool_executor):

    def test():
        worker = MagicMock()

        if mpi_rank() == 0:
            scheduler = MagicMock()
            scheduler.get_num_new_matched_tokens.return_value = (16, True)
        else:
            scheduler = None

        manager = KvCacheConnectorManager(worker, scheduler=scheduler)

        req = MagicMock()

        req.request_id = 42
        req.is_generation_only_request = False

        assert manager.get_num_new_matched_tokens(req, 32) == 16

        if mpi_rank() == 0:
            assert scheduler.get_num_new_matched_tokens.call_count == 1
            assert scheduler.get_num_new_matched_tokens.call_args[0] == (req,
                                                                         32)

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_connector_manager_take_scheduled_requests(mpi_pool_executor):

    def test():
        worker = MagicMock()

        if mpi_rank() == 0:
            scheduler = MagicMock()
        else:
            scheduler = None

        manager = KvCacheConnectorManager(worker, scheduler=scheduler)

        scheduled_requests = ScheduledRequests()

        req0 = MagicMock()
        req0.request_id = 0
        req0.is_generation_only_request = False

        req1 = MagicMock()
        req1.request_id = 1
        req1.is_generation_only_request = False

        if mpi_rank() == 0:
            scheduler.get_num_new_matched_tokens.return_value = (16, True)

        assert manager.get_num_new_matched_tokens(req0, 0) == 16
        if mpi_rank() == 0:
            assert scheduler.get_num_new_matched_tokens.call_count == 1
            assert scheduler.get_num_new_matched_tokens.call_args[0] == (req0,
                                                                         0)

            scheduler.get_num_new_matched_tokens.reset_mock()
            scheduler.get_num_new_matched_tokens.return_value = (32, False)

        assert manager.get_num_new_matched_tokens(req1, 0) == 32
        if mpi_rank() == 0:
            assert scheduler.get_num_new_matched_tokens.call_count == 1
            assert scheduler.get_num_new_matched_tokens.call_args[0] == (req1,
                                                                         0)

        scheduled_requests.context_requests_last_chunk = [req0, req1]

        manager.take_scheduled_requests_pending_load(scheduled_requests)

        assert scheduled_requests.context_requests_last_chunk == [req1]

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_connector_manager_query_is_side_effect_free(mpi_pool_executor):
    """The query and the commit are separable, and the query records nothing.

    A cache that allocates per context chunk can be offered more than the
    pages the scheduler reserved. It therefore commits the amount it
    honours rather than the amount it was offered, which is only possible if
    asking is inert: `external_loads` is what tells the connector where its
    load begins, and a request registered as loading is dropped from the batch.
    """

    def test():
        worker = MagicMock()

        if mpi_rank() == 0:
            scheduler = MagicMock()
            scheduler.get_num_new_matched_tokens.return_value = (16, True)
        else:
            scheduler = None

        manager = KvCacheConnectorManager(worker, scheduler=scheduler)

        req = MagicMock()
        req.request_id = 42
        req.is_generation_only_request = False
        req.py_num_connector_matched_tokens = 0

        assert manager.query_num_new_matched_tokens(req, 32) == (16, True)

        assert manager.new_async_requests.loading_ids == set()
        assert manager.scheduler_output_manager.external_loads == {}
        assert req.py_num_connector_matched_tokens == 0

        manager.commit_new_matched_tokens(req, 16, True)

        assert manager.new_async_requests.loading_ids == {42}
        assert manager.scheduler_output_manager.external_loads == {42: 16}
        assert req.py_num_connector_matched_tokens == 16

        if mpi_rank() == 0:
            assert scheduler.get_num_new_matched_tokens.call_count == 1

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_connector_manager_commits_only_what_is_honoured(mpi_pool_executor):
    """Committing less than the offer is legal and is what gets reported.

    The unconsumed tail is recomputed locally; the connector releases its
    ownership of the whole request at `request_finished`.
    """

    def test():
        worker = MagicMock()

        if mpi_rank() == 0:
            scheduler = MagicMock()
            scheduler.get_num_new_matched_tokens.return_value = (128, False)
        else:
            scheduler = None

        manager = KvCacheConnectorManager(worker, scheduler=scheduler)

        req = MagicMock()
        req.request_id = 7
        req.is_generation_only_request = False
        req.py_num_connector_matched_tokens = 0

        num_tokens, load_async = manager.query_num_new_matched_tokens(req, 0)
        assert num_tokens == 128
        manager.commit_new_matched_tokens(req, 32, load_async)

        assert manager.scheduler_output_manager.external_loads == {7: 32}
        assert req.py_num_connector_matched_tokens == 32

    run_across_mpi(mpi_pool_executor, test, 2)


def _order_test_scheduler():
    """A leader that offers request 1 asynchronously and request 2 nothing."""
    scheduler = MagicMock()
    scheduler.get_num_new_matched_tokens.side_effect = (
        lambda request, num_computed_tokens: (128, True)
        if request.request_id == 1 else (0, False))
    scheduler.probe_num_matched_tokens.return_value = 0
    return scheduler


def _order_test_request(request_id):
    req = MagicMock()
    req.request_id = request_id
    req.is_generation_only_request = False
    req.is_dummy_request = False
    req.py_num_connector_matched_tokens = 0
    return req


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_a_per_request_call_out_of_step_with_the_leader_fails_at_once(
        mpi_pool_executor):
    """Each leader broadcast carries its call number, call site and key.

    Without it, a follower that asks about another request than the leader
    takes the leader's answer as its own and parks a load the leader never
    started.
    """

    def test():
        scheduler = _order_test_scheduler() if mpi_rank() == 0 else None
        manager = KvCacheConnectorManager(MagicMock(), scheduler=scheduler)
        req = _order_test_request(1 if mpi_rank() == 0 else 2)
        if mpi_rank() == 0:
            assert manager.query_num_new_matched_tokens(req, 0) == (128, True)
            return
        with pytest.raises(RuntimeError) as error:
            manager.query_num_new_matched_tokens(req, 0)
        message = str(error.value)
        assert "rank 0 broadcast call #1 query for (1, 0)" in message
        assert "rank 1 made call #1 query for (2, 0)" in message
        assert manager.new_async_requests.loading_ids == set()

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_a_skipped_leader_call_is_reported_by_call_site(mpi_pool_executor):
    """A rank that skips a call pairs the next one with the wrong call site."""

    def test():
        scheduler = _order_test_scheduler() if mpi_rank() == 0 else None
        manager = KvCacheConnectorManager(MagicMock(), scheduler=scheduler)
        if mpi_rank() == 0:
            manager.probe_num_matched_tokens(_order_test_request(1), 0)
            return
        with pytest.raises(RuntimeError,
                           match="call #1 probe for .*made call #1 query for"):
            manager.query_num_new_matched_tokens(_order_test_request(1), 0)

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize("diverge", [
    None, "allocation", "committed", "new_block_ids", "order", "batch_order",
    "empty_batch"
])
def test_metadata_is_bound_only_onto_the_leader_s_page_slots(
        mpi_pool_executor, diverge):
    """The leader's metadata writes every rank's load into the page slots the
    leader allocated. A follower whose own slots differ (here request 1 got
    slot 1 instead of 0), that committed another connector token count for
    them, or that scheduled nothing, fails before it binds, so no load or save
    is started into another request's pages.
    """

    def test():
        from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
            RequestData, SchedulerOutput)

        scheduler = MagicMock() if mpi_rank() == 0 else None
        if scheduler is not None:
            scheduler.build_connector_meta.return_value = "metadata"
        worker = MagicMock()
        manager = KvCacheConnectorManager(worker, scheduler=scheduler)
        follower = mpi_rank() == 1
        slot = 1 if follower and diverge == "allocation" else 0
        req = _order_test_request(1)
        req.py_num_connector_matched_tokens = (
            128 if follower and diverge == "committed" else 64)
        if follower and diverge == "empty_batch":
            # Nothing scheduled here while the leader binds a batch: the
            # follower still enters the broadcast and fails.
            with pytest.raises(RuntimeError, match="handle_metadata"):
                manager.handle_metadata()
            worker.bind_connector_meta.assert_not_called()
            return
        manager.update_state_after_alloc(req, [], [[slot]])
        block = 9 if follower and diverge == "new_block_ids" else 8
        cached = [
            RequestData(request_id=rid,
                        new_tokens=[],
                        new_block_ids=[],
                        computed_position=32,
                        num_scheduled_tokens=1) for rid in (5, 6)
        ]
        if follower and diverge == "order":
            # The same decode requests in another order: other model rows.
            cached.reverse()
        manager.set_scheduler_output(
            SchedulerOutput(new_requests=[
                RequestData(request_id=1,
                            new_tokens=[],
                            new_block_ids=[block],
                            computed_position=0,
                            num_scheduled_tokens=16)
            ],
                            cached_requests=cached))
        # The model's row order across new and continuing requests.
        manager._scheduled_order = ((5, 1, 6) if follower
                                    and diverge == "batch_order" else (1, 5, 6))

        if diverge is None or not follower:
            manager.handle_metadata()
            worker.bind_connector_meta.assert_called_once_with("metadata")
            return
        with pytest.raises(
                RuntimeError,
                match="out of step with the TP leader.*handle_metadata"):
            manager.handle_metadata()
        worker.bind_connector_meta.assert_not_called()

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_an_empty_pass_repeat_call_and_a_reset_allocation_stay_in_step(
        mpi_pool_executor):
    """An empty pass broadcasts once: its repeat metadata call enters no
    collective, so the next pass pairs with the leader. An allocation reset
    before it was bound (here only on the follower, request 7) is not
    compared."""

    def test():
        from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
            RequestData, SchedulerOutput)

        scheduler = MagicMock() if mpi_rank() == 0 else None
        if scheduler is not None:
            scheduler.build_connector_meta.return_value = "metadata"
        worker = MagicMock()
        manager = KvCacheConnectorManager(worker, scheduler=scheduler)
        manager.handle_metadata()
        assert manager._leader_bcast_seq == 1
        manager.handle_metadata(first_in_pass=False)
        assert manager._leader_bcast_seq == 1
        worker.bind_connector_meta.assert_not_called()
        if mpi_rank() == 1:
            abandoned = _order_test_request(7)
            manager.update_state_after_alloc(abandoned, [], [[3]])
            manager.reset_request_state(abandoned)
        req = _order_test_request(1)
        manager.update_state_after_alloc(req, [], [[0]])
        manager.set_scheduler_output(
            SchedulerOutput(new_requests=[
                RequestData(request_id=1,
                            new_tokens=[],
                            new_block_ids=[8],
                            computed_position=0,
                            num_scheduled_tokens=16)
            ]))
        manager.handle_metadata()
        assert manager._leader_bcast_seq == 2
        worker.bind_connector_meta.assert_called_once_with("metadata")

    run_across_mpi(mpi_pool_executor, test, 2)


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_request_finished_checks_the_save_source_pages(mpi_pool_executor):
    """A follower whose finished request holds other pages than the leader's
    fails instead of taking the leader's save decision for them."""

    def test():
        scheduler = MagicMock() if mpi_rank() == 0 else None
        if scheduler is not None:
            scheduler.request_finished.return_value = True
        manager = KvCacheConnectorManager(MagicMock(), scheduler=scheduler)
        req = _order_test_request(1)
        pages = [3] if mpi_rank() == 1 else [2]
        if mpi_rank() == 0:
            assert manager.request_finished(req, pages) is True
            return
        with pytest.raises(RuntimeError,
                           match="request_finished for \\(1, \\(3,\\)\\)"):
            manager.request_finished(req, pages)
        assert 1 not in manager.new_async_requests.saving

    run_across_mpi(mpi_pool_executor, test, 2)


def test_scheduler_output_resets_a_destroyed_allocation():
    """A replayed request must be reported as new, with its whole block list.

    `block_ids` and `tokens` are cumulative deltas, which is right while an
    allocation lives and wrong the moment one is destroyed. A destructive
    recompute pause does exactly that and the request replays -- reachable only
    where the scheduler can pause a live request. Left stale, the replay lands in
    `cached_requests` with a delta against pages that no longer exist, and a
    connector that walks only `new_requests` issues no load.
    """
    manager = KvCacheConnectorSchedulerOutputManager()
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_cache_indices.return_value = [0, 1, 2, 3]
    kv_cache_manager.commit_and_get_block_hashes.return_value = []
    kv_cache_manager.get_priority_by_block_id.return_value = 0

    req = MagicMock()
    req.request_id = 7
    req.state = LlmRequestState.CONTEXT_INIT
    req.get_tokens.return_value = list(range(64))
    req.context_current_position = 0
    req.context_remaining_length = 64
    req.context_chunk_size = 64
    req.kv_cache_retention_config = None
    req.cache_salt = None

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]

    first = manager.build_scheduler_output(batch, AsyncRequests(dict(), dict()),
                                           kv_cache_manager)
    assert len(first.new_requests) == 1
    assert first.new_requests[0].new_block_ids == [0, 1, 2, 3]

    # Without the drop this is a `cached_request` carrying an empty delta.
    manager.reset_request(req.request_id)

    replay = manager.build_scheduler_output(batch,
                                            AsyncRequests(dict(), dict()),
                                            kv_cache_manager)
    assert len(replay.cached_requests) == 0
    assert len(replay.new_requests) == 1
    assert replay.new_requests[0].new_block_ids == [0, 1, 2, 3]


def test_scheduler_output_keeps_deltas_while_the_allocation_lives():
    """The drop is scoped to a destroyed allocation, not to every re-report."""
    manager = KvCacheConnectorSchedulerOutputManager()
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_cache_indices.return_value = [0, 1, 2, 3]
    kv_cache_manager.commit_and_get_block_hashes.return_value = []
    kv_cache_manager.get_priority_by_block_id.return_value = 0

    req = MagicMock()
    req.request_id = 8
    req.state = LlmRequestState.CONTEXT_INIT
    req.get_tokens.return_value = list(range(64))
    req.context_current_position = 0
    req.context_remaining_length = 64
    req.context_chunk_size = 64
    req.kv_cache_retention_config = None
    req.cache_salt = None

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]

    manager.build_scheduler_output(batch, AsyncRequests(dict(), dict()),
                                   kv_cache_manager)
    again = manager.build_scheduler_output(batch, AsyncRequests(dict(), dict()),
                                           kv_cache_manager)

    assert len(again.new_requests) == 0
    assert len(again.cached_requests) == 1
    assert again.cached_requests[0].new_block_ids == []


def test_scheduler_output_num_scheduled_tokens_with_mtp():
    """Test that num_scheduled_tokens is correctly set for MTP (multi-token prediction)."""
    NUM_DRAFT_TOKENS = 3

    kv_cache_manager = MagicMock()
    kv_cache_manager.get_cache_indices.return_value = [0, 1, 2]
    kv_cache_manager.commit_and_get_block_hashes.return_value = []

    # Create a mock request in generation state with draft tokens
    req = MagicMock()
    req.request_id = 42
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    req.get_tokens.return_value = [1, 2, 3, 4, 5]  # 5 tokens already generated
    req.py_draft_tokens = [100, 101, 102]  # 3 MTP draft tokens

    scheduled_batch = ScheduledRequests()
    scheduled_batch.generation_requests = [req]

    manager = KvCacheConnectorSchedulerOutputManager()
    scheduler_output = manager.build_scheduler_output(scheduled_batch,
                                                      AsyncRequests({}, {}),
                                                      kv_cache_manager)

    assert len(scheduler_output.cached_requests) == 1
    request_data = scheduler_output.cached_requests[0]

    # For generation requests: num_scheduled_tokens = 1 + draft_token_length
    expected_num_scheduled_tokens = 1 + NUM_DRAFT_TOKENS
    assert request_data.num_scheduled_tokens == expected_num_scheduled_tokens, \
        f"Expected {expected_num_scheduled_tokens}, got {request_data.num_scheduled_tokens}"


def test_scheduler_output_block_hashes_read_through():
    """``RequestData.block_hashes`` reflects the chain returned by the KV cache manager.

    The connector path does not recompute hashes Python-side; each scheduler step
    is a pure pass-through of whatever ``commit_and_get_block_hashes`` returns.
    A subsequent step that observes a longer chain simply forwards the longer
    chain. The block-completion semantics (when the next hash actually appears)
    are owned by the C++ KV cache manager and exercised by the C++ unit tests
    for ``commitAndGetBlockHashesForRequest``.
    """
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_cache_indices.return_value = [0]
    # Two consecutive scheduler steps: first sees no full block yet, second sees
    # one full block whose hash has just been committed by the manager.
    kv_cache_manager.commit_and_get_block_hashes.side_effect = [[], [12345]]

    req = MagicMock()
    req.request_id = 42
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    req.py_draft_tokens = []
    req.get_tokens.return_value = [1, 2, 3]

    scheduled_batch = ScheduledRequests()
    scheduled_batch.generation_requests = [req]

    manager = KvCacheConnectorSchedulerOutputManager()

    output = manager.build_scheduler_output(scheduled_batch,
                                            AsyncRequests({}, {}),
                                            kv_cache_manager)
    assert output.cached_requests[0].block_hashes == []

    req.get_tokens.return_value = [1, 2, 3, 4]
    output = manager.build_scheduler_output(scheduled_batch,
                                            AsyncRequests({}, {}),
                                            kv_cache_manager)
    assert output.cached_requests[0].block_hashes == [12345]

    # Each scheduler step asks the manager exactly once per request; no Python
    # caching layer reshapes the request between calls.
    assert kv_cache_manager.commit_and_get_block_hashes.call_count == 2
    for call in kv_cache_manager.commit_and_get_block_hashes.call_args_list:
        assert call.args == (req, )


class _MinimalWorker(KvCacheConnectorWorker):
    """A worker satisfying the ABC and nothing more."""

    def register_kv_caches(self, kv_cache_tensor):
        pass

    def start_load_kv(self, stream):
        pass

    def wait_for_layer_load(self, layer_idx, stream):
        pass

    def save_kv_layer(self, layer_idx, stream):
        pass

    def wait_for_save(self, stream):
        pass

    def get_finished(self, finished_gen_req_ids, started_loading_req_ids):
        return [], []


class _FlatOnlyScheduler(KvCacheConnectorScheduler):
    """A connector written against the flat API."""

    def __init__(self):
        super().__init__(llm_args=None)
        self.finished = []
        self.allocs = []

    def build_connector_meta(self, scheduler_output):
        return None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def request_finished(self, request, cache_block_ids):
        self.finished.append(list(cache_block_ids))
        return False

    def update_state_after_alloc(self, request, block_ids):
        self.allocs.append(list(block_ids))


class _GroupedOnlyScheduler(KvCacheConnectorScheduler):
    """A connector written against the per-layer-group API, as VSWA requires."""

    def __init__(self):
        super().__init__(llm_args=None)
        self.finished = []
        self.allocs = []

    def build_connector_meta(self, scheduler_output):
        return None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def request_finished_by_layer_group(self, request,
                                        cache_block_ids_by_layer_group):
        self.finished.append(
            [list(group) for group in cache_block_ids_by_layer_group])
        return False

    def update_state_after_alloc_by_layer_group(self, request,
                                                block_ids_by_layer_group):
        self.allocs.append([list(group) for group in block_ids_by_layer_group])


def test_a_released_request_reaches_the_per_layer_group_callbacks():
    """Empty per-group lists route by length, so a released request still lands.

    A grouped-only connector has no flat method of its own, only the stand-in
    that raises. Routing a released request there kills the executor loop on
    the leader and strands every other rank in the broadcast that was waiting
    on its answer.
    """
    scheduler = _GroupedOnlyScheduler()
    manager = KvCacheConnectorManager(MagicMock(), scheduler)

    req = MagicMock()
    req.request_id = 4

    manager.update_state_after_alloc(req, [], [[], []])
    assert scheduler.allocs == [[[], []]]

    assert manager.request_finished(req, [], [[], []]) is False
    assert scheduler.finished == [[[], []]]


def test_an_empty_group_list_reaches_the_flat_callbacks():
    """No per-group view of the cache means the flat list is the description.

    A caller that cannot report per layer group leaves the grouped argument
    unset. Dispatching that to the per-layer-group form would reach the ABC
    default's "0 layer groups" refusal instead of the flat callback the
    connector implements.
    """
    scheduler = _FlatOnlyScheduler()
    manager = KvCacheConnectorManager(MagicMock(), scheduler)

    req = MagicMock()
    req.request_id = 3

    manager.update_state_after_alloc(req, [], [])
    assert scheduler.allocs == [[]]

    assert manager.request_finished(req, [], []) is False
    assert scheduler.finished == [[]]


def test_a_capacity_only_connector_is_asked_nothing_per_request():
    """A worker that registers no page has nothing to be asked about.

    Both queries reach the leader through a broadcast every rank takes part
    in, so the pair is per-request overhead for a connector that transfers
    nothing.
    """

    class _RecordingScheduler(_FlatOnlyScheduler):

        def __init__(self):
            super().__init__()
            self.queries = []

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            self.queries.append(num_computed_tokens)
            return 16, False

    scheduler = _RecordingScheduler()
    worker = MagicMock()
    worker.capacity_only = True
    manager = KvCacheConnectorManager(worker, scheduler)

    req = MagicMock()
    req.request_id = 7
    req.is_generation_only_request = False

    assert manager.get_num_new_matched_tokens(req, 0) == 0
    assert scheduler.queries == []

    assert manager.request_finished(req, [], [[], []]) is False
    assert scheduler.finished == []


def test_a_capacity_only_connector_serves_generation_only_requests():
    """A disaggregated generation server is what the capacity role is for.

    Every request there is generation-only, which this entry point otherwise
    refuses outright, so the capacity check has to come first.
    """
    scheduler = _FlatOnlyScheduler()
    worker = MagicMock()
    worker.capacity_only = True
    manager = KvCacheConnectorManager(worker, scheduler)

    req = MagicMock()
    req.request_id = 8
    req.is_generation_only_request = True

    assert manager.get_num_new_matched_tokens(req, 0) == 0


def test_a_capacity_only_connector_polls_no_completion():
    """Nothing was offered asynchronously, so nothing can be in flight.

    Agreeing on completion is an allgather, and it runs once per iteration --
    inter-token latency on the generation server this role is for.
    """
    worker = MagicMock()
    worker.capacity_only = True
    manager = KvCacheConnectorManager(worker, _FlatOnlyScheduler())

    assert manager.get_finished() == []
    worker.get_finished.assert_not_called()


def test_a_capacity_only_connector_keeps_no_per_request_bookkeeping():
    """Only `build_scheduler_output` consumes these, and this role skips it.

    An entry recorded here would be carried until the allocation dies, and the
    pending-load rebuild would walk the batch once per iteration.
    """
    worker = MagicMock()
    worker.capacity_only = True
    manager = KvCacheConnectorManager(worker, _FlatOnlyScheduler())

    req = MagicMock()
    req.request_id = 9

    manager.commit_new_matched_tokens(req, 16, True)
    assert manager.scheduler_output_manager.external_loads == {}
    assert manager.new_async_requests.loading == {}

    scheduled_batch = ScheduledRequests()
    scheduled_batch.context_requests_last_chunk = [req]
    manager.take_scheduled_requests_pending_load(scheduled_batch)
    assert scheduled_batch.context_requests_last_chunk == [req]


def test_a_capacity_only_connector_is_told_of_no_allocation():
    """It holds no address, so a page list is nothing it can use."""
    scheduler = _FlatOnlyScheduler()
    worker = MagicMock()
    worker.capacity_only = True
    manager = KvCacheConnectorManager(worker, scheduler)

    req = MagicMock()
    req.request_id = 12

    manager.update_state_after_alloc(req, [1, 2, 3], [[1, 2, 3]])
    assert scheduler.allocs == []


def test_prefix_reservations_stay_off_for_a_capacity_only_connector():
    """It has no prefix to reserve, and reserving is a broadcast per request.

    Leaving the protocol off also spares it the duplicated communicator the
    completion tracker holds and the poll that tracker runs each iteration.
    """

    class _ReservingScheduler(_FlatOnlyScheduler):

        def reserve_prefix(self, request, local_end, reservation_id):
            raise AssertionError("a capacity-only role must not reserve")

        def release_prefix_reservation(self, request, reservation_id, start,
                                       end):
            raise AssertionError("a capacity-only role reserves nothing")

    class _ReportingWorker(_MinimalWorker):

        capacity_only = True

        def get_finished_prefix_loads(self):
            return []

    manager = KvCacheConnectorManager(_ReportingWorker(llm_args=None),
                                      _ReservingScheduler())
    manager.configure_prefix_reservations(True)

    assert manager.prefix_reservations_enabled is False
    assert manager._prefix_completion_tracker is None
    assert manager.reserve_prefix(MagicMock(request_id=5), 0) is None
    assert manager.take_finished_prefix_loads() == []


def test_only_a_worker_that_says_so_is_capacity_only():
    """What the capacity role opts out of is too much to infer.

    A double that leaves the property unset is truthy, and taking that at its
    word would quietly lift a whole engine off the connector's per-request
    path: no lookup, no save, no per-iteration scheduler output.
    """
    manager = KvCacheConnectorManager(MagicMock(), _FlatOnlyScheduler())

    assert manager.capacity_only is False


def test_a_request_is_offered_its_save_once_until_that_save_retires():
    """`AsyncTransferManager` counts claims, and one completion comes back.

    A second accepted offer would leave two claims against that single
    completion and the request would never terminate, which is why
    `PyExecutor._start_connector_async_save` asks this before it offers.
    """
    scheduler = MagicMock()
    scheduler.request_finished.return_value = True
    worker = MagicMock()
    worker.capacity_only = False
    manager = KvCacheConnectorManager(worker, scheduler)

    req = MagicMock()
    req.request_id = 11

    assert manager.request_finished(req, []) is True
    assert manager.has_outstanding_save(11)

    # Handed to the worker, which has not finished writing it yet.
    worker.get_finished.return_value = ([], [])
    assert manager.get_finished() == []
    assert manager.has_outstanding_save(11)

    worker.get_finished.return_value = ([11], [])
    assert manager.get_finished() == [req]
    assert not manager.has_outstanding_save(11)


def test_a_per_layer_group_connector_needs_no_flat_stubs():
    """Overriding the grouped form is enough to instantiate.

    The flat methods are the abstract ones and abstractness is tracked per
    method name, so overriding `request_finished_by_layer_group` does not clear
    the flag on `request_finished`. Without the stand-in, a VSWA-only connector
    would carry three dead methods purely to construct -- which is a trap,
    because the failure is a `TypeError` at bring-up naming methods the
    connector has no reason to implement.
    """

    class VswaWorker(KvCacheConnectorWorker):

        def register_kv_cache_layout(self, layout):
            pass

        def start_load_kv(self, stream):
            pass

        def wait_for_layer_load(self, layer_idx, stream):
            pass

        def save_kv_layer(self, layer_idx, stream):
            pass

        def wait_for_save(self, stream):
            pass

        def get_finished(self, finished_gen_req_ids, started_loading_req_ids):
            return [], []

    class VswaScheduler(KvCacheConnectorScheduler):

        def build_connector_meta(self, scheduler_output):
            return None

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 0, False

        def request_finished_by_layer_group(self, request,
                                            cache_block_ids_by_layer_group):
            return False

        def update_state_after_alloc_by_layer_group(self, request,
                                                    block_ids_by_layer_group):
            pass

    worker = VswaWorker(llm_args=None)
    scheduler = VswaScheduler(llm_args=None)

    # The flat forms are still reachable, and say which form this connector
    # implements rather than reporting nothing.
    with pytest.raises(NotImplementedError, match="register_kv_cache_layout"):
        worker.register_kv_caches(None)
    with pytest.raises(NotImplementedError,
                       match="request_finished_by_layer_group"):
        scheduler.request_finished(None, [])
    with pytest.raises(NotImplementedError,
                       match="update_state_after_alloc_by_layer_group"):
        scheduler.update_state_after_alloc(None, [])


def test_a_connector_implementing_neither_form_still_fails_at_construction():
    """The stand-in only fires for a connector that implements the grouped form.

    A connector implementing neither must keep failing where it always has, at
    construction, naming the method to implement.
    """

    class NeitherScheduler(KvCacheConnectorScheduler):

        def build_connector_meta(self, scheduler_output):
            return None

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 0, False

    with pytest.raises(TypeError, match="request_finished"):
        NeitherScheduler(llm_args=None)


def _grouped_scheduler(*implemented):
    """A scheduler class overriding exactly the named per-layer-group forms."""

    body = {
        "build_connector_meta": lambda self, scheduler_output: None,
        "get_num_new_matched_tokens": lambda self, request, num_computed:
        (0, False),
        "request_finished": lambda self, request, cache_block_ids: False,
        "update_state_after_alloc": lambda self, request, block_ids: None,
    }
    body.update({
        name: lambda self, request, by_group: None
        for name in implemented
    })
    return type("PartialScheduler", (KvCacheConnectorScheduler, ), body)


@pytest.mark.parametrize("implemented", [
    (),
    ("request_finished_by_layer_group", ),
    ("update_state_after_alloc_by_layer_group", ),
])
def test_a_partial_grouped_scheduler_is_rejected_at_bring_up(implemented):
    """Mixing the two forms must fail before the model is loaded.

    The two pairs clear their abstract flags independently, so a connector
    implementing one grouped form and leaving the other flat constructs
    cleanly. Left to the base defaults it would then raise on the first
    scheduled request -- after model load, which is what this check buys back.
    """
    scheduler = _grouped_scheduler(*implemented)(llm_args=None)
    manager = KvCacheConnectorManager(MagicMock(), scheduler=scheduler)

    with pytest.raises(NotImplementedError, match="by_layer_group"):
        manager.reject_flat_only_scheduler(2)


def test_a_grouped_scheduler_and_a_single_group_cache_are_accepted():
    """The two ways to pass: both forms implemented, or only one layer group.

    The single-group arm is the compatibility promise -- every existing
    connector defines only the flat forms, and must keep starting up.
    """
    both = _grouped_scheduler("request_finished_by_layer_group",
                              "update_state_after_alloc_by_layer_group")
    KvCacheConnectorManager(
        MagicMock(),
        scheduler=both(llm_args=None)).reject_flat_only_scheduler(2)

    flat_only = _grouped_scheduler()
    KvCacheConnectorManager(
        MagicMock(),
        scheduler=flat_only(llm_args=None)).reject_flat_only_scheduler(1)


def _record_warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(logger, "warning",
                        lambda msg, *args, **kwargs: warnings.append(msg))
    return warnings


def test_a_flat_scheduler_under_a_sliding_window_warns_but_runs(monkeypatch):
    """The compatibility promise and the hazard, together.

    One window across every layer is a single layer group, so a flat-only
    connector is not refused -- refusing would stop connectors that work
    today. What such a connector does not otherwise get is a `-1` where the
    window has passed a block, so the difference is logged instead.
    """
    warnings = _record_warnings(monkeypatch)
    flat_only = _grouped_scheduler()
    manager = KvCacheConnectorManager(MagicMock(),
                                      scheduler=flat_only(llm_args=None))

    manager.reject_flat_only_scheduler(1)
    manager.warn_flat_scheduler_under_swa(4096)

    assert len(warnings) == 1
    assert "valid_page_slots" in warnings[0]


def test_nothing_is_said_where_nothing_changed(monkeypatch):
    """A window is not enough on its own, and neither is a flat scheduler."""
    warnings = _record_warnings(monkeypatch)

    flat_only = _grouped_scheduler()
    KvCacheConnectorManager(
        MagicMock(),
        scheduler=flat_only(llm_args=None)).warn_flat_scheduler_under_swa(None)

    both = _grouped_scheduler("request_finished_by_layer_group",
                              "update_state_after_alloc_by_layer_group")
    KvCacheConnectorManager(
        MagicMock(),
        scheduler=both(llm_args=None)).warn_flat_scheduler_under_swa(4096)

    assert warnings == []


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_connector_adp_disjoint_requests(
        mpi_pool_executor: MPIPoolExecutor) -> None:
    """A busy owner must finish without request callbacks on its idle peer."""

    def test() -> None:

        class AdapterMock(MagicMock):
            supports_attention_dp = True

        worker = AdapterMock()
        scheduler = AdapterMock()
        scheduler.get_num_new_matched_tokens.return_value = (4, False)
        scheduler.request_finished_by_layer_group.return_value = True
        manager = KvCacheConnectorManager(worker,
                                          scheduler,
                                          enable_attention_dp=True)
        requests = []
        # Different callback counts would deadlock the old per-request MPI
        # broadcasts; intersecting all owners' completions would never release.
        if mpi_rank() == 1:
            for request_id in (10, 20, 30):
                req = MagicMock(is_dummy_request=False,
                                is_generation_only_request=False)
                req.request_id = request_id
                assert manager.query_num_new_matched_tokens(req,
                                                            0) == (4, False)
                manager.commit_new_matched_tokens(req, 4, False)
                manager.update_state_after_alloc(req, [], [[request_id]])
                assert manager.request_finished(req, [], [[request_id]])
                requests.append(req)
        worker.get_finished.return_value = ([
            req.request_id for req in requests
        ], [])
        assert {req.request_id
                for req in manager.get_finished()
                } == {req.request_id
                      for req in requests}
        assert not manager.pending_async_requests.saving

    run_across_mpi(mpi_pool_executor, test, 2)
