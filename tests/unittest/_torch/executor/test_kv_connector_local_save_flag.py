# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The save flag without its broadcast (TRTLLM_KV_CONNECTOR_LOCAL_SAVE_FLAG: 1 shadow, 2 on; default 0).

A leader (the real Mooncake store scheduler) and a follower connector manager bind the same metadata step by step;
requests finish with and without saves, without any store state, and after a reset and a new lookup. Covered:

1. shadow (1): the broadcast decides; the follower's own flag equals the leader's for every request (no
   SAVE_FLAG_SHADOW_MISMATCH), including across a reset;
2. a mock FAIL: a follower that lost one request's saving record logs SAVE_FLAG_SHADOW_MISMATCH with its id;
3. on (2): no broadcast for the flag; leader and follower answer exactly as the broadcast did;
4. off (0) and before any metadata was bound: the broadcast, as before.
"""

import copy
import pickle
from types import SimpleNamespace

import pytest
from test_mooncake_store_connector import TOKENS_PER_BLOCK as TPB
from test_mooncake_store_connector import (  # noqa: F401
    make_request,
    make_scheduler,
    request_data,
    store_config,
)

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput

pytestmark = pytest.mark.cpu_only


class _Bcast:
    """`mpi_broadcast` stand-in: the leader's object, through pickle, to the follower; counts flag broadcasts."""

    def __init__(self):
        self.value = None
        self.flags = 0

    def __call__(self, obj, root=0):
        if kvc.mpi_rank() == 0:
            self.value = pickle.dumps(obj)
            if isinstance(obj, bool):
                self.flags += 1
            return obj
        return pickle.loads(self.value)


def _manager(scheduler):
    bound = []
    manager = SimpleNamespace(
        scheduler=scheduler,
        worker=SimpleNamespace(
            bind_allocation_fence=lambda fence: None, bind_connector_meta=bound.append
        ),
        enable_attention_dp=False,
        capacity_only=False,
        _scheduler_output=None,
        _bound_prefix_load_ids=set(),
        _no_offer_request_ids=set(),
        _reoffer_request_ids=set(),
        _allocation_fence=None,
        _execution_stream=None,
        _local_page_indices=None,
        finished_async_loading_requests={},
        _deferred_load_terminations={},
        new_async_requests=SimpleNamespace(saving={}),
        scheduler_output_manager=SimpleNamespace(reset_request=lambda request_id: None),
        has_pending_load=lambda request: False,
        release_prefix_reservation=lambda request: None,
    )
    manager._run_on_leader = (
        lambda f, follower=None, keep_root=False: kvc.KvCacheConnectorManager._run_on_leader(
            manager, f, follower, keep_root
        )
    )
    return manager


class _Pair:
    """A leader and a follower manager driven in lockstep, as two TP ranks."""

    def __init__(self, store_config, monkeypatch):  # noqa: F811
        self.monkeypatch = monkeypatch
        self.scheduler = make_scheduler(store_config, hit_blocks=0)
        self.leader, self.follower = _manager(self.scheduler), _manager(None)
        self.bcast = _Bcast()
        monkeypatch.setattr(kvc, "mpi_broadcast", self.bcast)

    def on(self, rank, fn):
        self.monkeypatch.setattr(kvc, "mpi_rank", lambda: rank)
        return fn()

    def lookup(self, request):
        self.scheduler.get_num_new_matched_tokens(request, 0)

    def step(self, output):
        for rank, manager in ((0, self.leader), (1, self.follower)):
            manager._scheduler_output = copy.copy(output)
            self.on(rank, lambda m=manager: kvc.KvCacheConnectorManager.handle_metadata(m))

    def finish(self, request):
        answers = []
        for rank, manager in ((0, self.leader), (1, self.follower)):
            req = copy.copy(request)
            answers.append(
                self.on(
                    rank,
                    lambda m=manager, r=req: kvc.KvCacheConnectorManager.request_finished(
                        m, r, [], [[]]
                    ),
                )
            )
        return tuple(answers)

    def reset(self, request):
        for rank, manager in ((0, self.leader), (1, self.follower)):
            self.on(
                rank,
                lambda m=manager: kvc.KvCacheConnectorManager.reset_request_state(
                    m, copy.copy(request)
                ),
            )


def _scenario(pair):
    """Finishes: one with saves, one without (a partial block), one with no store state, one that saved, was reset,
    looked up again and finished without saving. Returns {request id: (leader answer, follower answer)}."""
    full = list(range(2 * TPB))
    r1, r2, r3, r4 = (
        make_request(1, full),
        make_request(2, list(range(TPB - 1))),
        make_request(3, full),
        make_request(4, full),
    )
    for request in (r1, r2, r3):
        pair.lookup(request)
    pair.step(
        SchedulerOutput(
            new_requests=[
                request_data(1, full, [4, 5]),
                request_data(2, r2.get_tokens(0), [6]),
                request_data(3, full, [7, 8]),
                request_data(4, full, [9, 10]),
            ]
        )
    )
    out = {2: pair.finish(r2), 1: pair.finish(r1), 4: pair.finish(r4)}
    pair.reset(r3)
    r3_again = make_request(3, list(range(TPB - 1)))
    pair.lookup(r3_again)
    pair.step(SchedulerOutput(new_requests=[request_data(3, r3_again.get_tokens(0), [11])]))
    out[3] = pair.finish(r3_again)
    return out


def _capture(monkeypatch):
    errors = []
    monkeypatch.setattr(kvc.logger, "error", lambda msg, *a, **k: errors.append(msg))
    monkeypatch.setattr(kvc.logger, "info", lambda msg, *a, **k: None)
    return errors


def test_shadow_agrees_on_every_request_including_after_a_reset(store_config, monkeypatch):  # noqa: F811
    monkeypatch.setattr(kvc, "_LOCAL_SAVE_FLAG", 1)
    errors = _capture(monkeypatch)
    pair = _Pair(store_config, monkeypatch)
    out = _scenario(pair)
    assert out == {1: (True, True), 2: (False, False), 4: (False, False), 3: (False, False)}, out
    assert pair.bcast.flags == 4  # the broadcast still decides
    assert [line for line in errors if "SAVE_FLAG_SHADOW_MISMATCH" in line] == []
    assert pair.follower._save_flag_counts == [4, 0] and pair.leader._save_flag_counts == [4, 0]
    assert pair.follower._saving_ids == set()  # nothing kept past a finish or a reset


def test_mock_fail_a_lost_saving_record_is_logged_with_its_request(store_config, monkeypatch):  # noqa: F811
    monkeypatch.setattr(kvc, "_LOCAL_SAVE_FLAG", 1)
    errors = _capture(monkeypatch)
    pair = _Pair(store_config, monkeypatch)
    full = list(range(2 * TPB))
    r1 = make_request(1, full)
    pair.lookup(r1)
    pair.step(SchedulerOutput(new_requests=[request_data(1, full, [4, 5])]))
    pair.follower._saving_ids.discard(1)  # the follower lost the record of request 1's saves
    assert pair.finish(r1) == (True, True)  # the broadcast still decides
    mismatches = [line for line in errors if "SAVE_FLAG_SHADOW_MISMATCH" in line]
    assert len(mismatches) == 1 and "request=1 leader=1 local=0" in mismatches[0]


def test_on_answers_as_the_broadcast_did_without_broadcasting_the_flag(store_config, monkeypatch):  # noqa: F811
    monkeypatch.setattr(kvc, "_LOCAL_SAVE_FLAG", 2)
    errors = _capture(monkeypatch)
    pair = _Pair(store_config, monkeypatch)
    out = _scenario(pair)
    assert out == {1: (True, True), 2: (False, False), 4: (False, False), 3: (False, False)}, out
    assert pair.bcast.flags == 0
    assert errors == []
    assert (
        1 in pair.leader.new_async_requests.saving and 1 in pair.follower.new_async_requests.saving
    )


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_off_and_before_any_metadata_the_broadcast_decides(store_config, monkeypatch, mode):  # noqa: F811
    monkeypatch.setattr(kvc, "_LOCAL_SAVE_FLAG", mode)
    _capture(monkeypatch)
    pair = _Pair(store_config, monkeypatch)
    r1 = make_request(1, list(range(2 * TPB)))
    pair.lookup(r1)
    assert pair.finish(r1) == (False, False)  # no metadata bound yet: no saving record on any rank
    assert pair.bcast.flags == 1
    assert getattr(pair.follower, "_saving_ids", None) is None
