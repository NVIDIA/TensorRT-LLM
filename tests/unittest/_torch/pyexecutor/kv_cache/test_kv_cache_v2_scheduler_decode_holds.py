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
"""KVCacheV2Scheduler holding generation requests out of a step.

Resident decode seats (scheduler/resident_decode.py) cap the forward batch at the policy's
forward_cap; the attention-DP decode deferral (scheduler/adp_decode_defer.py) holds the rank's
planned count. A held request keeps its place in the request list and resumes from its host
tokens.
"""

import pytest
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    ids,
    make_ctx_request,
    make_disagg_request,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.scheduler import adp_decode_defer
from tensorrt_llm._torch.pyexecutor.scheduler.adp_decode_defer import (
    DecodeDeferPolicy,
    DecodeStepCostModel,
)
from tensorrt_llm._torch.pyexecutor.scheduler.resident_decode import ResidentDecodePolicy

pytestmark = pytest.mark.cpu_only

PROMPT = 100


@pytest.fixture(autouse=True)
def _no_active_defer_policy():
    adp_decode_defer.set_active_policy(None)
    yield
    adp_decode_defer.set_active_policy(None)


def _gen(rid, out_tokens=1, prompt=PROMPT):
    req = make_gen_request(rid)
    req.py_prompt_len = prompt
    req.py_orig_prompt_len = prompt
    req.get_num_tokens.return_value = prompt + out_tokens
    req.py_batch_idx = 0
    return req


def _resident_scheduler(S, R, T=100, P=4):
    sched = make_scheduler(make_kv_cache_manager(), max_batch_size=R, max_num_tokens=120)
    sched.set_resident_decode_policy(ResidentDecodePolicy(S, R, T, P, rank=0))
    return sched


@pytest.mark.parametrize("S,R", [(1, 3), (2, 4)])
def test_resident_forward_batch_is_capped_at_the_forward_cap(S, R):
    sched = _resident_scheduler(S, R)
    out = sched.schedule_request([_gen(i) for i in range(R)], set())
    assert ids(out.generation_requests) == list(range(S))
    # The requests beyond the cap are reported as held, so their drafter keeps its slot.
    assert sched.held_generation_ids == frozenset(range(S, R))


def test_demoted_request_yields_to_a_newcomer_and_resumes_from_host_tokens():
    sched = _resident_scheduler(1, 3, T=100)
    long = _gen(1, out_tokens=150)
    assert ids(sched.schedule_request([long], set()).generation_requests) == [1]
    new = _gen(2)
    out = sched.schedule_request([long, new], set())
    assert ids(out.generation_requests) == [2]
    # The paused request's overlap state is dropped: it restarts from host tokens.
    assert long.py_batch_idx is None


def test_resident_seats_leave_context_and_disagg_requests_alone():
    sched = _resident_scheduler(1, 3)
    disagg = make_disagg_request(10)
    ctx = make_ctx_request(7, 50)
    out = sched.schedule_request([_gen(1, out_tokens=500), disagg, _gen(2), ctx], set())
    assert len(out.generation_requests) == 1
    assert ids(out.fitting_disagg_gen_init_requests) == [10]
    assert ids(out.context_requests) == [7]


def _defer_policy():
    policy = DecodeDeferPolicy(rank=0, world=32, model=DecodeStepCostModel(), min_gap_iters=0)
    adp_decode_defer.set_active_policy(policy)
    return policy


def _plan(policy, decoding, count):
    """What the router does at the rank-state exchange: prepare the holds, then the plan's count."""
    policy.prepare(decoding)
    policy._pending = count


def _defer_scheduler():
    return make_scheduler(make_kv_cache_manager(), max_batch_size=16, max_num_tokens=200)


def test_planned_request_is_held_once_and_the_holds_rotate():
    policy = _defer_policy()
    sched = _defer_scheduler()
    reqs = [_gen(i, prompt=1000 + i) for i in range(4)]
    _plan(policy, reqs, 1)
    out = sched.schedule_request(reqs, set())
    # The longest never-held prompt sits out; its overlap state is dropped.
    assert ids(out.generation_requests) == [0, 1, 2]
    assert reqs[3].py_batch_idx is None
    assert sched.held_generation_ids == frozenset({3})
    # Without a new plan everyone steps.
    assert ids(sched.schedule_request(reqs, set()).generation_requests) == [0, 1, 2, 3]
    assert sched.held_generation_ids == frozenset()
    _plan(policy, reqs, 1)
    assert ids(sched.schedule_request(reqs, set()).generation_requests) == [0, 1, 3]


def test_attention_dp_dummy_and_a_lone_request_always_step():
    policy = _defer_policy()
    dummy = _gen(0, prompt=10**9)
    dummy.is_attention_dp_dummy = True
    real = _gen(1)
    _plan(policy, [dummy, real], 1)
    assert ids(_defer_scheduler().schedule_request([dummy, real], set()).generation_requests) == [
        0,
        1,
    ]
