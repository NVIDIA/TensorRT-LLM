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
"""DisaggTransferCoordinator: the error and timeout votes folded into the attention-DP rank-state
exchange (enable_rank_state_votes), and the deferred-receive publication outside the poll."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
    DisaggTransferCoordinator,
    NoopDisaggCoordinator,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only


class _Lockstep:
    """Two ranks; each collective is a barrier rendezvous that records its kind per rank."""

    def __init__(self, timeout=5.0):
        self.barrier = threading.Barrier(2, timeout=timeout)
        self.lock = threading.Lock()
        self.sent = {}
        self.calls = {0: [], 1: []}

    def _exchange(self, rank, kind, value):
        with self.lock:
            self.calls[rank].append(kind)
            self.sent[rank] = value
        self.barrier.wait()
        with self.lock:
            got = [self.sent[0], self.sent[1]]
        self.barrier.wait()
        return got

    def for_rank(self, rank):
        return SimpleNamespace(
            rank=rank,
            tp_rank=rank,
            world_size=2,
            tp_allgather_int64=lambda values: np.asarray(
                self._exchange(rank, "int64", list(values)), dtype=np.int64
            ),
            tp_allgather=lambda obj: self._exchange(rank, "pickled", obj),
        )


def _run(fn):
    results = {}

    def target(rank):
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            results[rank] = exc

    threads = [threading.Thread(target=target, args=(r,), daemon=True) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads), "a rank is stuck in a collective"
    for r in (0, 1):
        if isinstance(results[r], BaseException):
            raise AssertionError(f"rank {r} failed: {results[r]!r}") from results[r]
    return [results[0], results[1]]


def _coordinator(dist, active, folded):
    coord = object.__new__(DisaggTransferCoordinator)
    coord._dist = dist
    coord._enable_attention_dp = True
    coord._pending_ctx_transfer_failures = set()
    coord._pending_timed_out_requests = []
    coord._retiring_gen_receives = {}
    coord._registry = SimpleNamespace(active_requests=lambda: list(active))
    coord._effects = Mock()
    coord._transceiver = Mock()
    coord.inflight_cancel_active = lambda: False
    coord._is_error_cleanup_blocked = lambda req: False
    coord._vote_id = lambda req: req.py_request_id
    if folded:
        coord.enable_rank_state_votes()
    return coord


def _req(rid, error=False):
    state = LlmRequestState.DISAGG_TRANS_ERROR if error else LlmRequestState.GENERATION_IN_PROGRESS
    return SimpleNamespace(py_request_id=rid, state=state)


def _failed(coord):
    return sorted(
        (call.args[0], sorted(r.py_request_id for r in call.args[1]))
        for call in coord._effects.fail_requests.call_args_list
    )


@pytest.mark.parametrize(
    "errors,timeouts",
    [
        ((False, False), (False, False)),
        ((True, False), (False, False)),
        ((False, False), (False, True)),
        ((False, True), (True, True)),
    ],
)
def test_folded_votes_fail_the_same_requests(errors, timeouts):
    """Stock: the timeout vote at the loop tail, the error vote at the next loop head. Folded: both
    flags ride on the rank-state exchange between them."""

    def run(folded):
        dist = _Lockstep()

        def rank_fn(rank):
            active = [_req(10 * rank + 1, error=errors[rank]), _req(10 * rank + 2)]
            coord = _coordinator(dist.for_rank(rank), active, folded)
            if timeouts[rank]:
                coord._pending_timed_out_requests.append(active[1])
            coord.handle_timeouts_synced()  # loop tail
            coord.handle_errors_synced()  # next loop head
            if folded:
                flags = coord.rank_state_vote_flags()
                rows = dist.for_rank(rank).tp_allgather_int64([7, *flags])  # the rank-state row
                coord.apply_rank_state_votes([list(r[1:]) for r in rows.tolist()])
            return _failed(coord), list(dist.calls[rank])

        return _run(rank_fn)

    stock = run(False)
    folded = run(True)
    for rank in (0, 1):
        assert folded[rank][0] == stock[rank][0]
        assert stock[rank][1] == ["int64", "pickled"]
        # Folded: only the rank-state row, plus the error vote when a rank asks for it.
        assert folded[rank][1] == ["int64"] + (["pickled"] if any(errors) else [])


@pytest.mark.parametrize("retiring", [(False, False), (False, True)], ids=["none", "one_rank"])
def test_folded_votes_keep_the_fleet_retiring_flag(retiring):
    """Stock: every error vote refreshes the fleet-wide retiring-receive flag. Folded: every
    rank-state exchange does, also when no rank has an error request."""

    def run(folded):
        dist = _Lockstep()

        def rank_fn(rank):
            coord = _coordinator(dist.for_rank(rank), [_req(10 * rank + 1)], folded)
            coord._fleet_has_retiring_gen_receives = not any(retiring)  # stale
            if retiring[rank]:
                coord._retiring_gen_receives = {10 * rank + 1: object()}
            coord.handle_errors_synced()
            if folded:
                flags = coord.rank_state_vote_flags()
                rows = dist.for_rank(rank).tp_allgather_int64([7, *flags])
                coord.apply_rank_state_votes([list(r[1:]) for r in rows.tolist()])
            return coord.has_retiring_gen_receives, list(dist.calls[rank])

        return _run(rank_fn)

    stock = run(False)
    folded = run(True)
    for rank in (0, 1):
        assert stock[rank][0] is any(retiring)
        assert folded[rank][0] is any(retiring)
        # The flag rides on the rank-state row: no pickled error vote.
        assert folded[rank][1] == ["int64"]


def test_noop_coordinator_votes_nothing():
    coord = NoopDisaggCoordinator()
    assert coord.rank_state_vote_flags() == [0, 0, 0]
    coord.apply_rank_state_votes([[1, 1, 1]])


def test_publication_moves_out_of_the_poll(monkeypatch):
    monkeypatch.setattr(coordinator_module, "uses_async_gen_transfer", lambda: True)
    coord = object.__new__(DisaggTransferCoordinator)
    coord._transceiver = Mock(can_admit_ctx_requests=True, kv_transfer_timeout_ms=None)
    coord._defer_unready_gen_receives = True
    coord.reap_gen_receives = Mock()
    coord.inflight_cancel_active = lambda: False
    coord._retire_legacy_timed_out_gen_transfers = Mock()
    ready = SimpleNamespace(query=lambda: True)
    waiting = SimpleNamespace(query=lambda: False)
    req1 = SimpleNamespace(py_request_id=1, state=LlmRequestState.DISAGG_GENERATION_INIT)
    req2 = SimpleNamespace(py_request_id=2, state=LlmRequestState.DISAGG_GENERATION_INIT)
    coord._unpublished_gen_receives = {1: (req1, ready), 2: (req2, waiting)}

    coord.set_publish_from_poll(False)
    coord.poll_gen_transfers()
    coord._transceiver.request_and_receive_async.assert_not_called()
    assert coord.has_unpublished_gen_receives()

    assert coord.publish_ready_gen_receives() == 1
    coord._transceiver.request_and_receive_async.assert_called_once_with(req1)
    assert coord.has_unpublished_gen_receives()
    assert NoopDisaggCoordinator().publish_ready_gen_receives() == 0
