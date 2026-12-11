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
"""``TRTLLM_SCHED_SPF_ORDER=v53_store_aged`` of ``KVCacheV2Scheduler``, on the host only.

The real ``scheduler_v2.py`` runs in a child process (``_spf_v53_order_fixture.py``) with the stub
modules of ``_prepare_ahead_sim.py``. The tests pin that:

* with the variable unset the scheduler selects the orders it selects without it (none, the
  aging-factor order, the pass-aged order), and the variable alone selects nothing;
* with it set (and shortest-prefill-first on) the scheduler selects the store-aware pass-aged order,
  reads its settings as v5.3 did, and refuses values it does not know and settings that select
  another order or need the aging-factor order;
* that order ranks a fixed multi-pass workload with a store connector, loaded-ahead first chunks and
  prioritized requests exactly as v5.3's ``ShortestPrefillFirstOrder`` did (per-pass orders, the
  logged settings, the prefix and store probes), for three settings, with and without
  ``TRTLLM_MCB_LOAD_AHEAD``.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[5]
SCHEDULER = _ROOT / "tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py"
FIXTURE = Path(__file__).with_name("_spf_v53_order_fixture.py")
V53 = "V53StoreAgedShortestPrefillFirstOrder"
SPF = {"TRTLLM_SCHED_SHORTEST_PREFILL_FIRST": "1"}
ORDER = {"TRTLLM_SCHED_SPF_ORDER": "v53_store_aged"}

#: sha256 (first 16 hex) of the fixture's JSON line for v5.3's ShortestPrefillFirstOrder
#: (the v5.3 scheduler_v2.py) under each setting.
V53_TRACES = {
    ("0", '{"max_wait_passes": 6}'): "9438af06f1029cc1",
    ("0", '{"max_wait_passes": 6, "store_aware": false}'): "bc0d8f2e529cf767",
    (
        "0",
        '{"max_wait_passes": 4, "max_age_passes": 9, "aged_lead_every": 2, '
        '"first_chunk_max_wait_passes": 3, "first_chunk_max_tokens": 8192}',
    ): "c86b112375cfcdd0",
    ("1", '{"max_wait_passes": 6}'): "650253c4701bdf07",
    ("1", '{"max_wait_passes": 6, "store_aware": false}'): "d13ce92d3ae7f562",
    (
        "1",
        '{"max_wait_passes": 4, "max_age_passes": 9, "aged_lead_every": 2, '
        '"first_chunk_max_wait_passes": 3, "first_chunk_max_tokens": 8192}',
    ): "e1279a4e7bceaae9",
}


def _child(args, extra_env=None):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("TRTLLM_SCHED_", "TLLM_CTX_SRPT", "TRTLLM_MCB"))
    }
    env.update(extra_env or {})
    run = subprocess.run(
        [sys.executable, str(FIXTURE), str(SCHEDULER), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    return run.stdout


def _select(env):
    return json.loads(_child(["select", *(f"{k}={v}" for k, v in env.items())]))


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, None),
        (SPF, "ShortestPrefillFirstOrder"),
        ({**SPF, "TRTLLM_SCHED_SHORTEST_PREFILL_AGING_FACTOR": "16"}, "ShortestPrefillFirstOrder"),
        ({**SPF, "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES": "128"}, "PassAgedShortestPrefillFirstOrder"),
        (ORDER, None),
    ],
)
def test_without_the_variable_the_orders_are_unchanged(env, expected):
    assert _select(env)["class"] == expected


def test_the_variable_selects_the_v53_order_with_v53_settings():
    got = _select({**SPF, **ORDER})
    assert got["class"] == V53
    assert (
        got["describe"]
        == "max_wait_passes=128, store_aware=True, max_age_passes=0, aged_lead_every=1"
    )
    got = _select(
        {
            **SPF,
            **ORDER,
            "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES": "64",
            "TRTLLM_SCHED_SPF_MAX_AGE_PASSES": "40",
            "TRTLLM_SCHED_SPF_AGED_LEAD_EVERY": "3",
            "TLLM_CTX_SRPT_STORE_AWARE": "0",
        }
    )
    assert got["class"] == V53
    assert (
        got["describe"]
        == "max_wait_passes=64, store_aware=False, max_age_passes=40, aged_lead_every=3"
    )


@pytest.mark.parametrize(
    "env, message",
    [
        ({**SPF, "TRTLLM_SCHED_SPF_ORDER": "v53"}, "must be unset or v53_store_aged"),
        (
            {**SPF, **ORDER, "TRTLLM_SCHED_SHORTEST_PREFILL_AGING_FACTOR": "16"},
            "select two different",
        ),
        (
            {
                **SPF,
                **ORDER,
                "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL": "8",
                "TRTLLM_SCHED_PREPARE_AHEAD_PASSES": "8",
            },
            "TRTLLM_SCHED_PREPARE_AHEAD_PASSES need",
        ),
    ],
)
def test_the_variable_refuses_what_it_cannot_serve(env, message):
    assert message in _select(env).get("error", "")


@pytest.mark.parametrize("load_ahead, kwargs", sorted(V53_TRACES))
def test_the_v53_order_ranks_as_v53_did(load_ahead, kwargs):
    out = _child(["order", V53, f"TRTLLM_MCB_LOAD_AHEAD={load_ahead}"], {"FIXTURE_KWARGS": kwargs})
    assert hashlib.sha256(out.encode()).hexdigest()[:16] == V53_TRACES[(load_ahead, kwargs)]
