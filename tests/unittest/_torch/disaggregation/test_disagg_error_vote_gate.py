# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The int64 gate of the ADP disagg error vote (``TLLM_ADP_ERROR_VOTE_GATE``).

* Unset (default): every rank runs the pickled object vote every pass, exactly as the image (the image's
  ``test_disagg_coordinator_errors.py`` pins that sequence and runs unchanged on this file).
* Set: every rank first all-gathers its local error count; with no error anywhere that is the pass's only
  collective; otherwise the object vote follows on every rank.
* Same outcome either way: over random multi-rank passes (2, 4 and 8 ranks, failed / running / user-cancelled
  requests, several rounds) every rank fails the same requests with the same messages, gate on or off.
"""

import random

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest
from fake_dist import FakeDistGroup

from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only

GATE = "TLLM_ADP_ERROR_VOTE_GATE"


def _ranks(group, **kwargs):
    return [CoordinatorHarness(dist=group.rank(r), **kwargs) for r in range(group.world_size)]


def _failed(rid):
    return TransferRequest(
        rid, is_context_only_request=False, state=LlmRequestState.DISAGG_TRANS_ERROR
    )


def _running(rid):
    return TransferRequest(
        rid, is_context_only_request=False, state=LlmRequestState.GENERATION_IN_PROGRESS
    )


def _outcome(ranks):
    return [
        [
            (msg, sorted(r.py_request_id for r in reqs), charge)
            for msg, reqs, charge in h.effects.failed
        ]
        for h in ranks
    ]


def _play(monkeypatch, gate, size, seed, rounds=4):
    if gate:
        monkeypatch.setenv(GATE, "1")
    else:
        monkeypatch.delenv(GATE, raising=False)
    rng = random.Random(seed)
    group = FakeDistGroup(world_size=size, tp_size=size)
    ranks = _ranks(group, enable_attention_dp=True)
    for _ in range(rounds):
        for h in ranks:
            h.active.clear()
            h.registry.canceled = []
            for rid in rng.sample(range(1, 12), rng.randint(0, 4)):
                h.active.append(_failed(rid) if rng.random() < 0.15 else _running(rid))
            if h.active and rng.random() < 0.2:
                h.registry.canceled = [rng.choice(h.active).py_request_id]
        group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
    return ranks


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("seed", range(6))
def test_the_gate_changes_no_outcome(monkeypatch, size, seed):
    off = _play(monkeypatch, False, size, seed)
    on = _play(monkeypatch, True, size, seed)
    assert _outcome(on) == _outcome(off)
    for h_on, h_off in zip(on, off):
        off_calls = [name for name, _ in h_off.dist.calls]
        on_calls = [name for name, _ in h_on.dist.calls]
        assert off_calls.count("tp_allgather_int64") == 0
        assert on_calls.count("tp_allgather_int64") == len(off_calls)  # one gate per pass
        assert on_calls.count("tp_allgather") <= off_calls.count("tp_allgather")


def test_no_error_anywhere_is_one_int64_gather_per_rank(monkeypatch):
    monkeypatch.setenv(GATE, "1")
    group = FakeDistGroup(world_size=4, tp_size=4)
    ranks = _ranks(group, enable_attention_dp=True)
    for h in ranks:
        h.active.append(_running(1))
    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
    assert [h.dist.calls for h in ranks] == [[("tp_allgather_int64", [0])]] * 4
    assert [h.effects.failed for h in ranks] == [[], [], [], []]


def test_an_error_on_one_rank_runs_the_object_vote_on_every_rank(monkeypatch):
    monkeypatch.setenv(GATE, "1")
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    replica, failed = _running(7), _failed(7)
    ranks[0].active.append(replica)
    ranks[1].active.append(failed)
    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
    assert [name for name, _ in ranks[0].dist.calls] == ["tp_allgather_int64", "tp_allgather"]
    assert ranks[0].dist.calls[0] == ("tp_allgather_int64", [0])
    assert ranks[1].dist.calls[0] == ("tp_allgather_int64", [1])
    assert [r.py_request_id for _, reqs, _ in ranks[0].effects.failed for r in reqs] == [7]
    assert [r.py_request_id for _, reqs, _ in ranks[1].effects.failed for r in reqs] == [7]


def test_unset_or_other_values_keep_the_image_sequence(monkeypatch):
    for value in (None, "0", "true"):
        if value is None:
            monkeypatch.delenv(GATE, raising=False)
        else:
            monkeypatch.setenv(GATE, value)
        group = FakeDistGroup(world_size=2, tp_size=2)
        ranks = _ranks(group, enable_attention_dp=True)
        group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
        assert [name for name, _ in ranks[0].dist.calls] == ["tp_allgather"]
