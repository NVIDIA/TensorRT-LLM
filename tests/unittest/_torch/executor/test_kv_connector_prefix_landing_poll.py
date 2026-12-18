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
"""When a prefix load that lands after the iteration's tail is taken up (TRTLLM_KV_CONNECTOR_PREFIX_LANDING_POLL).

What matters: under attention DP a load is taken up when the worker reports it; today that is only at the tail
(`get_finished`), so one that lands after it is applied a whole iteration later. With the switch the completion step
that runs right before scheduling (`apply_local_prefix_load_completions`) collects it first and applies it in the same
call; a failed load is still reported failed; nothing changes without the switch.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as connector
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import LlmRequestState


class Scheduler(connector.KvCacheConnectorScheduler):
    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)

    def reserve_prefix(self, req, num_computed_tokens, reservation_id):
        return 96 - num_computed_tokens, True

    def release_prefix_reservation(self, req, reservation_id, start, end):
        pass

    def build_connector_meta(self, scheduler_output):
        return scheduler_output

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, req, block_ids):
        pass

    def request_finished(self, req, cache_block_ids):
        return False


class Worker(connector.KvCacheConnectorWorker):
    """Its loads land when the test says so."""

    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)
        self.landed, self.failed = [], []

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

    def get_finished_prefix_loads(self):
        landed, self.landed = self.landed, []
        return landed

    def get_failed_prefix_loads(self):
        failed, self.failed = self.failed, []
        return failed


@pytest.fixture
def make_manager(monkeypatch):
    monkeypatch.setattr(connector, "mpi_rank", lambda: 0)
    monkeypatch.setattr(connector, "mpi_broadcast", lambda result, root: result)
    monkeypatch.setattr(connector, "mpi_allgather", lambda result: [result])
    monkeypatch.setattr(connector, "mpi_world_size", lambda: 1)

    def build(poll: bool):
        if poll:
            monkeypatch.setenv(connector.PREFIX_LANDING_POLL_ENV, "1")
        else:
            monkeypatch.delenv(connector.PREFIX_LANDING_POLL_ENV, raising=False)
        manager = connector.KvCacheConnectorManager(Worker(), Scheduler(), enable_attention_dp=True)
        manager.configure_prefix_reservations(True)
        return manager

    return build


def dispatch_one_load(manager, request_id=7):
    """A parked request whose asynchronous prefix load has been handed to the worker, past this iteration's tail."""
    req = SimpleNamespace(
        request_id=request_id,
        state=LlmRequestState.CONTEXT_INIT,
        cache_salt=None,
        get_tokens=lambda beam: list(range(128)),
    )
    reservation = manager.reserve_prefix(req, 32)
    manager.accept_prefix_load(req, 32, 96, [[10, 11, 12]])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.build_scheduler_output(batch, None)
    manager.take_scheduled_requests_pending_load(batch)
    manager.handle_metadata()
    manager.mark_prefix_loads_dispatched()
    manager.get_finished()  # this iteration's tail: nothing landed yet
    return req, reservation.reservation_id


def test_a_load_landing_after_the_tail_waits_for_the_next_tail_without_the_switch(make_manager):
    manager = make_manager(poll=False)
    _, rid = dispatch_one_load(manager)
    manager.worker.landed.append(rid)  # lands after the tail, before the next pass schedules
    assert manager.apply_local_prefix_load_completions() == 0
    manager.get_finished()  # the next iteration's tail
    assert manager.apply_local_prefix_load_completions() == 1


def test_with_the_switch_it_is_taken_up_right_before_scheduling(make_manager):
    manager = make_manager(poll=True)
    _, rid = dispatch_one_load(manager)
    manager.worker.landed.append(rid)
    assert manager.apply_local_prefix_load_completions() == 1
    # taken up once: neither the next tail nor the next pass reports it again
    manager.get_finished()
    assert manager.apply_local_prefix_load_completions() == 0
    assert manager._landing_counts["before_schedule"] == 1 and manager._landing_counts["tail"] == 0


def test_with_the_switch_a_failed_load_is_still_reported_failed(make_manager):
    manager = make_manager(poll=True)
    req, rid = dispatch_one_load(manager)
    manager.worker.failed.append(rid)
    assert manager.apply_local_prefix_load_completions() == 1
    assert manager.take_failed_load_requests() == [req]
