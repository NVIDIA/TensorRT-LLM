# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor._guard_kv_step (TLLM_KV_STEP_GUARD=1): before the can_queue allgather, a generation row whose KV
allocation does not cover its step leaves the batch.

A generation row writes ``1 + D`` tokens from position ``N - 1``, so its cache must hold ``N + D`` tokens, read from
the KV cache manager's host capacity -- the same verdict whichever way the device table encodes an unallocated page.
A short real row stays queued with its capacity growth reverted (``kv_step_short_rows``); a short padding row -- the
empty-batch dummy or a pad reserve use -- is rolled back as a vetoed pad is (``adp_pad_short``), and a batch left
empty goes to the empty-batch veto. No GPU required.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only

DRAFT = 7


def _req(rid, num_tokens, *, pad=False, reserve=False):
    return SimpleNamespace(
        py_request_id=rid,
        max_beam_num_tokens=num_tokens,
        py_draft_tokens=[0] * DRAFT,
        is_attention_dp_dummy=pad or reserve,
        py_from_adp_pad_reserve=reserve,
        py_seq_slot=None,
        state=None,
    )


def _executor(capacity_by_id, *, joint=False, **manager_attrs):
    ex = object.__new__(PyExecutor)
    ex._kv_step_guard = True
    ex._is_kv_manager_v2 = True
    ex.enable_joint_kv_cache_reuse = joint
    ex.kv_cache_manager = Mock()
    ex.kv_cache_manager.kv_cache_map = {
        rid: SimpleNamespace(capacity=c) for rid, c in capacity_by_id.items()
    }
    ex.kv_cache_manager._has_cp_helix = False
    ex.kv_cache_manager.kv_compression_manages_history = False
    for name, value in manager_attrs.items():
        setattr(ex.kv_cache_manager, name, value)
    ex.draft_kv_cache_manager = Mock()
    ex.spec_manager = Mock()
    ex.resource_manager = Mock()
    ex.resource_manager.get_resource_manager.return_value = ex.spec_manager
    ex._pending_adp_dummy_request = None
    ex.active_requests = []
    return ex


def _fits(req):
    return req.max_beam_num_tokens + DRAFT


def test_off_by_default_nothing_is_read(monkeypatch):
    monkeypatch.delenv("TLLM_KV_STEP_GUARD", raising=False)
    ex = _executor({})
    ex._kv_step_guard = False
    batch = SimpleNamespace(generation_requests=[_req(1, 100)])  # no cache at all

    PyExecutor._guard_kv_step(ex, batch)

    assert [r.py_request_id for r in batch.generation_requests] == [1]


def test_rows_that_fit_are_left_alone():
    reqs = [_req(1, 100), _req(2, 40)]
    ex = _executor({1: _fits(reqs[0]), 2: _fits(reqs[1]) + 8})
    batch = SimpleNamespace(generation_requests=list(reqs))

    PyExecutor._guard_kv_step(ex, batch)

    assert batch.generation_requests == reqs
    ex.kv_cache_manager.revert_allocate_generation.assert_not_called()
    assert getattr(ex, "_kv_step_short_rows", 0) == 0 and getattr(ex, "_adp_pad_short", 0) == 0


@pytest.mark.parametrize("joint", [False, True], ids=["target", "target+draft"])
def test_a_short_real_row_stays_queued_with_its_growth_reverted(joint):
    reqs = [_req(1, 100), _req(2, 40), _req(3, 70)]
    ex = _executor({1: _fits(reqs[0]), 2: _fits(reqs[1]) - 1, 3: _fits(reqs[2])}, joint=joint)
    ex.active_requests = list(reqs)
    batch = SimpleNamespace(generation_requests=list(reqs))

    PyExecutor._guard_kv_step(ex, batch)

    assert [r.py_request_id for r in batch.generation_requests] == [1, 3]
    ex.kv_cache_manager.revert_allocate_generation.assert_called_once_with(reqs[1])
    if joint:
        ex.draft_kv_cache_manager.revert_allocate_generation.assert_called_once_with(reqs[1])
    assert ex.active_requests == reqs  # still queued
    assert ex._kv_step_short_rows == 1 and ex._adp_pad_short == 0


def test_a_short_padding_dummy_is_rolled_back_and_the_batch_left_empty():
    pad = _req(0, 1 + DRAFT, pad=True)
    ex = _executor({0: _fits(pad) - 1})
    ex.active_requests = [pad]
    ex._pending_adp_dummy_request = pad
    batch = SimpleNamespace(generation_requests=[pad])

    PyExecutor._guard_kv_step(ex, batch)

    assert batch.generation_requests == []  # _can_queue's allgather sees 0: the fleet-wide veto
    assert ex._pending_adp_dummy_request is None
    assert ex.active_requests == []
    ex.spec_manager.free_resources.assert_called_once_with(pad)
    ex.kv_cache_manager.free_resources.assert_called_once_with(pad)
    ex.kv_cache_manager.revert_allocate_generation.assert_not_called()
    assert ex._adp_pad_short == 1 and ex._kv_step_short_rows == 0


def test_a_short_pad_reserve_use_gives_back_only_the_use(monkeypatch):
    use = _req((1 << 64) - 1 - (1 << 21), 1 + DRAFT, reserve=True)
    ex = _executor({use.py_request_id: _fits(use) - 8})
    ex.active_requests = [use]
    ex._pending_adp_dummy_request = use
    released = []
    monkeypatch.setattr(
        PyExecutor, "_release_adp_pad_reserve_use", lambda self, r: released.append(r)
    )
    batch = SimpleNamespace(generation_requests=[use])

    PyExecutor._guard_kv_step(ex, batch)

    assert batch.generation_requests == [] and ex.active_requests == []
    assert released == [use]
    ex.kv_cache_manager.free_resources.assert_not_called()  # the reserve keeps its KV cache
    assert ex._adp_pad_short == 1


def test_the_counts_add_up_across_steps():
    reqs = [_req(1, 100), _req(2, 40)]
    ex = _executor({1: 0, 2: 0})
    for _ in range(3):
        PyExecutor._guard_kv_step(ex, SimpleNamespace(generation_requests=list(reqs)))

    assert ex._kv_step_short_rows == 6


def test_a_row_without_a_cache_here_is_not_judged():
    reqs = [_req(1, 100)]
    ex = _executor({})
    batch = SimpleNamespace(generation_requests=list(reqs))

    PyExecutor._guard_kv_step(ex, batch)

    assert batch.generation_requests == reqs


@pytest.mark.parametrize(
    "attrs",
    [{"_has_cp_helix": True}, {"kv_compression_manages_history": True}],
    ids=["helix", "kv-compression"],
)
def test_managers_whose_capacity_is_not_the_token_count_are_skipped(attrs):
    reqs = [_req(1, 100)]
    ex = _executor({1: 0}, **attrs)
    batch = SimpleNamespace(generation_requests=list(reqs))

    PyExecutor._guard_kv_step(ex, batch)

    assert batch.generation_requests == reqs
