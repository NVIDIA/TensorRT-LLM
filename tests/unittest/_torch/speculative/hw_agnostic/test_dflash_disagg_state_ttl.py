# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash drafter-state unbound TTL never reclaims a capture before the KV transfer timeout (+60 s).

A capture is filed when the request's last context forward runs and bound when its last KV slice is published. If
that publication is late (a send held for minutes), the old 300 s TTL freed the capture of a live request: the send
then carried no drafter state and the generation side drafted from an empty arena. The TTL is now
max(300 s, kv_transfer_timeout_ms / 1000 + 60 s); the pool-exhaustion fallback (oldest capture over 30 s) is unchanged;
a reclaim that a later bind runs into is counted as ctx_reclaimed_then_bound.
"""

import pytest

from tensorrt_llm._torch.speculative import dflash as dflash_module


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr(
        dflash_module,
        "_DISAGG_STATE_UNBOUND_TTL_EFFECTIVE_S",
        dflash_module._DISAGG_STATE_UNBOUND_TTL_S,
    )
    return dflash_module.DFlashDisaggState()


def _capture(state, rid, slot, t):
    state._ctx_by_req[rid] = (slot, t)


def test_ttl_follows_the_transfer_timeout(state):
    assert dflash_module.set_disagg_state_transfer_timeout(None) == 300.0
    assert (
        dflash_module.set_disagg_state_transfer_timeout(60_000) == 300.0
    )  # shorter timeouts keep 300 s
    assert dflash_module.set_disagg_state_transfer_timeout(600_000) == 660.0


def test_a_slow_send_keeps_its_capture(state):
    dflash_module.set_disagg_state_transfer_timeout(600_000)
    _capture(state, 7, 3, t=1000.0)
    with state._lock:
        state._reclaim_unbound_locked(1000.0 + 400.0)  # past the old 300 s, within 660 s
    assert 7 in state._ctx_by_req
    state.bind(7, 7)
    assert state.counters["ctx_bound"] == 1 and state.counters["ctx_bound_without_capture"] == 0
    assert state._ctx_by_key[7] == 3


def test_a_capture_past_the_ttl_is_reclaimed_and_a_late_bind_is_counted(state):
    dflash_module.set_disagg_state_transfer_timeout(600_000)
    _capture(state, 8, 4, t=1000.0)
    with state._lock:
        state._reclaim_unbound_locked(1000.0 + 700.0)
    assert 8 not in state._ctx_by_req and 4 in state._free
    assert state.counters["ctx_unbound_reclaimed"] == 1
    state.bind(8, 8)
    assert state.counters["ctx_bound_without_capture"] == 1
    assert state.counters["ctx_reclaimed_then_bound"] == 1


def test_default_ttl_is_still_300s_without_a_timeout(state):
    _capture(state, 9, 5, t=1000.0)
    with state._lock:
        state._reclaim_unbound_locked(1000.0 + 299.0)
    assert 9 in state._ctx_by_req
    with state._lock:
        state._reclaim_unbound_locked(1000.0 + 301.0)
    assert 9 not in state._ctx_by_req


def test_pool_exhaustion_fallback_is_unchanged(state):
    dflash_module.set_disagg_state_transfer_timeout(600_000)
    _capture(state, 10, 6, t=1000.0)
    _capture(state, 11, 7, t=1010.0)
    with state._lock:
        state._reclaim_unbound_locked(1000.0 + 45.0, ttl=30.0, oldest_only=True)
    assert 10 not in state._ctx_by_req and 11 in state._ctx_by_req
