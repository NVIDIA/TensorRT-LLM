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
"""``TRTLLM_PP_STAGE_KV_BALANCE``: the non-first pipeline stages keep their device quota.

The cross-rank sync converts the smallest stage's token capacity back to a quota on
every rank. With the knob and the leader-batch adoption on, a non-first stage keeps its
own quota when it is larger; the first stage is always clamped. Knob off, every rank
gets ``min(quota, synced_quota)`` exactly as without the knob.
"""

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_v2_module
from tensorrt_llm._torch.pyexecutor.kv_cache import pp_stage_host_balance

GIB = 1 << 30
KNOB = kv_v2_module.PP_STAGE_KV_BALANCE_ENV
ADOPT = {"TLLM_PP_ADOPT_LEADER_SCHEDULE": "1"}
AGREE = {"TLLM_PP_STAGE_AGREE": "1"}


@pytest.mark.parametrize(
    "pp_size, pp_rank, environ, keeps",
    [
        (4, 1, {}, False),  # knob unset
        (4, 1, {KNOB: "0"}, False),
        (4, 1, {KNOB: "yes"}, False),  # only "1" turns it on
        (4, 1, {KNOB: "1"}, False),  # no leader-batch adoption
        (4, 0, {KNOB: "1", **ADOPT}, False),  # the first stage is always clamped
        (1, 0, {KNOB: "1", **ADOPT}, False),  # no pipeline
        (4, 1, {KNOB: "1", **ADOPT}, True),
        (4, 3, {KNOB: " 1 ", **ADOPT}, True),
        (2, 1, {KNOB: "1", **AGREE}, True),  # stage agreement implies the adoption
    ],
)
def test_follower_keeps_only_when_opted_in_with_adoption(pp_size, pp_rank, environ, keeps):
    assert kv_v2_module._pp_follower_keeps_device_quota(pp_size, pp_rank, environ) is keeps


@pytest.mark.parametrize("pp_rank", [0, 1, 2, 3])
@pytest.mark.parametrize("environ", [{}, ADOPT, {KNOB: "0", **ADOPT}, {KNOB: "1"}])
@pytest.mark.parametrize(
    "quota, synced", [(138 * GIB, 120 * GIB), (120 * GIB, 120 * GIB), (120 * GIB, 125 * GIB)]
)
def test_knob_off_is_the_plain_clamp(pp_rank, environ, quota, synced):
    assert kv_v2_module._pp_stage_device_quota(quota, synced, 4, pp_rank, environ) == min(
        quota, synced
    )


def test_knob_on_keeps_followers_and_clamps_the_first_stage():
    env = {KNOB: "1", **ADOPT}
    quota, synced = 138 * GIB + 7, 120 * GIB + 3
    assert kv_v2_module._pp_stage_device_quota(quota, synced, 4, 0, env) == synced
    for rank in (1, 2, 3):
        assert kv_v2_module._pp_stage_device_quota(quota, synced, 4, rank, env) == quota
    # The quota never grows: a stage below the synced quota keeps its own.
    for rank in (0, 1, 3):
        assert kv_v2_module._pp_stage_device_quota(synced, quota, 4, rank, env) == synced


def test_kept_device_bytes_raise_every_stage_through_the_host_balance():
    """A PP4 context server: the host balance turns the kept bytes into tokens on all stages.

    Synthetic shapes: every stage's device quota is clamped to 120 GiB, while stages 1 and 2
    could hold 140 GiB; the last stage's tiers cost more per token (it also holds the
    drafter). Every rank has a 100 GiB store level and a 200 GiB configured host tier.
    """
    cost = [10000.0, 10000.0, 10000.0, 11000.0]
    store = 100 * GIB
    host = 200 * GIB

    def plan(device_gib):
        shapes = [
            pp_stage_host_balance.StageTierShape("n0", c, host, int(d * GIB) + store)
            for c, d in zip(cost, device_gib)
        ]
        result, reason = pp_stage_host_balance.plan_stage_host_tiers(shapes)
        assert result is not None, reason
        return result

    clamped = plan([120, 120, 120, 120])
    kept = plan([120, 140, 140, 120])
    # Every stage gains the kept bytes' share of all the tiers' bytes: 40 of 1680 GiB.
    gain = kept.full_tokens / clamped.full_tokens - 1.0
    assert gain == pytest.approx(40 / 1680)
    # The host total is unchanged, and the extra device bytes of stages 1 and 2 move host
    # bytes to stages 0 and 3 (stages 1 + 2 share one socket half each with 0 + 3).
    assert sum(kept.host_bytes) <= 4 * host
    assert kept.host_bytes[1] < clamped.host_bytes[1]
    assert kept.host_bytes[3] > clamped.host_bytes[3]
    socket1_delta = (kept.host_bytes[2] + kept.host_bytes[3]) - (
        clamped.host_bytes[2] + clamped.host_bytes[3]
    )
    assert abs(socket1_delta) < 1 * GIB
