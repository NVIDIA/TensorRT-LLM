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
"""Resident decode seats (scheduler/resident_decode.py): gating, seat order and the pause bound."""

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler import resident_decode as rd

pytestmark = pytest.mark.cpu_only


class _Req:
    def __init__(self, rid, tokens=1):
        self.py_request_id = rid
        self.tokens = tokens


def _policy(S=1, R=3, T=100, P=5):
    return rd.ResidentDecodePolicy(
        S, R, demote_tokens=T, max_pause_iters=P, rank=0, tokens_of=lambda r: r.tokens
    )


def _step(policy, reqs, tokens_per_step=10):
    """One pass: order, run the first forward_cap, advance them; returns the ids that ran."""
    ordered = policy.order(reqs, [r.py_request_id for r in reqs])
    ran = ordered[: policy.forward_cap]
    for r in ran:
        r.tokens += tokens_per_step
    policy.finish_pass(ordered, {r.py_request_id for r in ran})
    return [r.py_request_id for r in ran]


_ON = dict(
    armed=True,
    is_disagg=True,
    enable_attention_dp=False,
    has_pp=False,
    kv_cache_manager_is_v2=True,
    max_batch_size=4,
    max_cuda_graph_batch_size=2,
)


def test_forward_cap_defaults_to_the_largest_decode_graph():
    assert rd.resolve_forward_cap(**_ON, environ={}) == 2


@pytest.mark.parametrize(
    "change",
    [
        dict(armed=False),
        dict(is_disagg=False),
        dict(enable_attention_dp=True),
        dict(has_pp=True),
        dict(kv_cache_manager_is_v2=False),
        dict(max_batch_size=2),  # cap == max_batch_size: nothing is resident
    ],
)
def test_forward_cap_is_off_outside_its_scope(change):
    assert rd.resolve_forward_cap(**{**_ON, **change}, environ={}, warn=False) == 0


def test_newcomer_goes_ahead_of_a_demoted_request_which_resumes_later():
    p = _policy(S=1, T=100, P=0)
    long = _Req(1)
    for _ in range(10):
        assert _step(p, [long]) == [1]
    short = _Req(2)
    assert _step(p, [long, short]) == [2]
    # The short request finished and left: the demoted one resumes.
    assert _step(p, [long]) == [1]


def test_holder_keeps_its_seat_and_zero_threshold_is_first_come():
    p = _policy(S=1, T=0, P=0)
    first, second = _Req(1, tokens=10**6), _Req(2)
    assert _step(p, [first]) == [1]
    for _ in range(5):
        assert _step(p, [second, first]) == [1]


def test_forgotten_requests_are_dropped():
    p = _policy(S=1)
    a, b = _Req(1), _Req(2)
    _step(p, [a, b])
    p.order([b], [2])
    assert set(p._seats) == {2}


@pytest.mark.parametrize("S,R,P", [(1, 3, 1), (2, 3, 5), (2, 4, 7)])
def test_max_pause_is_a_bound_under_adversarial_load(S, R, P):
    """R - 1 long requests that never finish plus a newcomer every few passes: every started
    request waits at most P passes plus one pass per S other requests boosted at the same time."""
    p = _policy(S=S, R=R, T=50, P=P)
    longs = [_Req(i) for i in range(R - 1)]
    paused = {r.py_request_id: 0 for r in longs}
    started = set()
    nxt = 1000
    short = None
    for _ in range(2000):
        if short is None or short.tokens >= 40:
            short = _Req(nxt)
            nxt += 1
        ran = set(_step(p, longs + [short]))
        for r in longs:
            rid = r.py_request_id
            if rid in ran:
                started.add(rid)
                paused[rid] = 0
            elif rid in started:
                paused[rid] += 1
                assert paused[rid] <= P + (R - 1 + S - 1) // S, (rid, paused[rid])
    assert started == {r.py_request_id for r in longs}
