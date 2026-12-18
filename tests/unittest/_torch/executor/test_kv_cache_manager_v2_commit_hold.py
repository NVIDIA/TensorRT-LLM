# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheManagerV2's held commits, against a real cache manager.

``update_context_resources`` commits a context request's blocks into the reuse tree; ``commit_held`` holds that back
while the request's in-pass prefix load has not settled (``py_landing_ticket``) or a holder named in
``py_commit_holds`` has not let go (the unified pool's read-back verdict), and ``commit_held_context`` commits once the
last holder let go. Without either attribute nothing changes. The reuse tree is read with
``probe_prefix_match_length``: what another request with the same prompt would find.

These tests allocate device memory pools.
"""

import gc

import pytest
import torch
from test_kv_connector_v2_prefix_real_manager import (
    FakeConnectorManager,
    make_manager,
    make_request,
    run,
    schedule,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

PROMPT_LEN = 96


@pytest.fixture
def manager():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = make_manager(FakeConnectorManager(num_matched=0))
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def _computed(manager, request_id, **holds):
    """One request's whole prompt computed in one pass, with ``holds`` set on it before the pass's update."""
    request = make_request(request_id=request_id, prompt_len=PROMPT_LEN)
    for name, value in holds.items():
        setattr(request, name, value)
    assert schedule(manager, request)
    batch = run(manager, request)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    return request


def _reusable(manager):
    return manager.probe_prefix_match_length(list(range(PROMPT_LEN)))


def test_without_a_hold_the_pass_commits(manager):
    _computed(manager, 1)
    assert _reusable(manager) > 0


def test_a_named_hold_keeps_the_blocks_out_until_it_is_lifted(manager):
    request = _computed(manager, 1, py_commit_holds={"verdict"})
    assert manager.commit_held(request)
    assert _reusable(manager) == 0
    manager.commit_held_context(request)  # still held: nothing
    assert _reusable(manager) == 0
    request.py_commit_holds.discard("verdict")
    manager.commit_held_context(request)
    assert _reusable(manager) > 0


def test_an_unsettled_landing_holds_as_before(manager):
    request = _computed(manager, 1, py_landing_ticket=object())
    assert _reusable(manager) == 0
    request.py_landing_ticket = None
    manager.commit_held_context(request)
    assert _reusable(manager) > 0


def test_every_holder_must_let_go(manager):
    request = _computed(manager, 1, py_landing_ticket=object(), py_commit_holds={"verdict"})
    request.py_landing_ticket = None
    manager.commit_held_context(request)
    assert _reusable(manager) == 0
    request.py_commit_holds.clear()
    manager.commit_held_context(request)
    assert _reusable(manager) > 0


def test_a_hold_never_lifted_never_commits(manager):
    request = _computed(manager, 1, py_commit_holds={"verdict"})
    manager.free_resources(request)
    manager.commit_held_context(request)  # its cache is gone: nothing
    assert _reusable(manager) == 0


def test_the_held_commit_is_the_one_the_pass_would_have_made(manager):
    """The same prompt's blocks, committed late, are what an unheld pass commits."""
    held = _computed(manager, 1, py_commit_holds={"verdict"})
    held.py_commit_holds.clear()
    manager.commit_held_context(held)
    late = _reusable(manager)
    manager.free_resources(held)
    other = make_manager(FakeConnectorManager(num_matched=0))
    try:
        _computed(other, 2)
        assert late == _reusable(other) > 0
    finally:
        other.shutdown()
