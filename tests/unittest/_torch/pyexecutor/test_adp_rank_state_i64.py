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
"""The attention-DP rank-state exchange as one int64 all-gather.

On a communicator with native int64 collectives, once every rank turned it on, the exchange is one
int64 all-gather (iteration-stats payloads ride a typed int64 row) and returns exactly the states
the pickled exchange returns.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import adp_router
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import (
    RankIterStatsPayload,
    RankKvCacheStats,
    RankSchedulingCounters,
)

pytestmark = pytest.mark.cpu_only


class _FakeDist:
    """Two-rank exchange where the peer's payload is this rank's with its rank id and request
    count changed; records which collective ran."""

    native_int64_collectives = True

    def __init__(self, tp_rank=0, mirror=False):
        self.tp_rank = tp_rank
        self.tp_size = 2
        self.rank = tp_rank
        self.has_cp_helix = False
        self.mirror = mirror
        self.calls = []

    def _rows(self, payload):
        peer = list(payload)
        if not self.mirror:
            peer[0] = 1 - self.tp_rank
            peer[1] = payload[1] + 5
        rows = [None, None]
        rows[self.tp_rank] = list(payload)
        rows[1 - self.tp_rank] = peer
        return rows

    def tp_allgather(self, obj, *, small_payload=False):
        self.calls.append(("pickled", list(obj)))
        return self._rows(obj)

    def tp_allgather_int64(self, values):
        assert all(type(v) is int for v in values), values
        self.calls.append(("int64", list(values)))
        return np.asarray(self._rows(values), dtype=np.int64)


class _PickledOnlyDist(_FakeDist):
    native_int64_collectives = False


def _int64_router(dist):
    router = DefaultADPRouter(dist=dist)
    router.set_int64_rank_state_exchange(router.wants_int64_rank_state_exchange())
    return router


def _active(n, prompt_len=100):
    return [
        Mock(py_orig_prompt_len=prompt_len, state=LlmRequestState.GENERATION_IN_PROGRESS)
        for _ in range(n)
    ]


@pytest.mark.parametrize("include_kv_cache_load", [False, True])
def test_int64_exchange_returns_the_pickled_states(include_kv_cache_load):
    kwargs = dict(
        num_connector_transfers=2,
        connector_poll_failed=True,
        include_kv_cache_load=include_kv_cache_load,
    )
    native, pickled = _FakeDist(), _PickledOnlyDist()
    states_native = _int64_router(native).gather_all_rank_states(_active(3), **kwargs)
    states_pickled = _int64_router(pickled).gather_all_rank_states(_active(3), **kwargs)

    assert [kind for kind, _ in native.calls] == ["int64"]
    # Without the agreed form, main's int64 exchange: the bare payload.
    assert [kind for kind, _ in pickled.calls] == ["int64"]
    # The agreed int64 form appends the payload-valid flag.
    assert native.calls[0][1] == [*pickled.calls[0][1], 1]
    assert states_native == states_pickled
    assert [s.num_active_requests for s in states_native] == [3, 8]


def test_the_exchange_keeps_mains_int64_form_until_turned_on():
    dist = _FakeDist()
    router = DefaultADPRouter(dist=dist)
    assert router.wants_int64_rank_state_exchange()
    router.gather_all_rank_states(_active(1))
    router.set_int64_rank_state_exchange(True)
    router.gather_all_rank_states(_active(1))
    assert [kind for kind, _ in dist.calls] == ["int64", "int64"]
    # Only the agreed form carries the payload-valid flag.
    assert dist.calls[1][1] == [*dist.calls[0][1], 1]
    assert not _int64_router(_PickledOnlyDist()).uses_int64_rank_state_exchange()


def test_payload_width_and_extra_flags():
    dist = _FakeDist(tp_rank=1)
    router = _int64_router(dist)
    router.decode_defer = Mock()
    router.decode_defer.prepare.return_value = (1, 100)
    states, extra_rows = router.gather_all_rank_states(_active(2), extra_flags=[1, 0])
    sent = dist.calls[0][1]
    # The int64 form appends the payload-valid flag after the extra flags.
    assert len(sent) == router.rank_state_payload_width(False, num_extra=2) + 1
    assert sent[-3:] == [1, 0, 1]
    assert extra_rows == [[1, 0], [1, 0]]
    assert states[1].num_decode_requests == 2


def _snapshot_payload():
    return RankIterStatsPayload(
        has_iter_stats=1,
        iter_stats_iter=41,
        num_gen_requests=3,
        num_gen_kv_tokens=987654,
        kv_cache_stats=RankKvCacheStats(10, 2, 8, 128, 5, 1, 3, 2, 0.1 + 0.2),
        scheduling_counters=RankSchedulingCounters(gen_receive_ready_wait_ms=1e-9),
        has_pending_work=True,
    )


def test_iteration_stats_take_one_typed_int64_exchange():
    kwargs = dict(iter_stats_payload=_snapshot_payload(), iter_stats_enabled=True)
    native = _FakeDist(mirror=True)
    pickled = _PickledOnlyDist(mirror=True)
    got = _int64_router(native).gather_all_rank_states(_active(3), **kwargs)
    want = _int64_router(pickled).gather_all_rank_states(_active(3), **kwargs)
    assert [kind for kind, _ in native.calls] == ["int64"]
    assert got == want
    # Floats arrive bit-identical, ints as ints.
    kv = got[0].iter_stats.kv_cache_stats
    assert kv.cache_hit_rate == 0.1 + 0.2 and type(kv.cache_hit_rate) is float
    assert got[0].iter_stats.scheduling_counters.gen_receive_ready_wait_ms == 1e-9


def test_a_payload_wider_than_the_row_sends_every_rank_to_the_pickled_exchange():
    dist = _FakeDist(mirror=True)
    payload = list(range(500))
    rows = _int64_router(dist)._allgather_typed_rank_payloads(payload, width=64)
    assert [kind for kind, _ in dist.calls] == ["int64", "pickled"]
    assert dist.calls[0][1][-1] == 0
    assert rows == [payload, payload]


def test_typed_row_round_trips_ints_and_float_bits():
    width = adp_router._max_rank_state_width(True, True)
    values = [0, -1, (1 << 63) - 1, -(1 << 63), 0.1, -0.0, float("inf"), 5e-324, 7]
    row, ok = adp_router._typed_int64_row(values, width)
    assert ok and len(row) == 1 + -(-width // 62) + width
    back = adp_router._typed_int64_values(row, width)
    assert [(type(v), repr(v)) for v in back] == [(type(v), repr(v)) for v in values]
    assert adp_router._typed_int64_row([1 << 64], width)[1] is False
    assert adp_router._typed_int64_row(["x"], width)[1] is False
