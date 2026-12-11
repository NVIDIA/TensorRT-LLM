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
"""Child process of ``test_kv_cache_v2_scheduler_spf_v53_order.py``.

The given ``scheduler_v2.py`` is staged with ``_prepare_ahead_sim.py``'s stub modules (host only).

    python3 _spf_v53_order_fixture.py SCHEDULER_V2_PY order CLASS_NAME [ENV=VALUE ...]
        drives the order class CLASS_NAME through a fixed multi-pass workload with a store connector
        and prints the per-pass orders (JSON)
    python3 _spf_v53_order_fixture.py SCHEDULER_V2_PY select [ENV=VALUE ...]
        prints the order class KVCacheV2Scheduler selects from the environment, or the error
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _prepare_ahead_sim as sim  # noqa: E402

TPB = sim.TPB


class _Req:
    """The surface the shortest-prefill-first orders read."""

    def __init__(self, rid, prompt_len, state_value, loaded=0):
        self.py_request_id = self.request_id = rid
        self.prompt_len = prompt_len
        # A prefix loaded ahead of admission (the Mooncake load-ahead path) moves the cursor
        # while the request is still on its first context chunk.
        self.context_current_position = loaded
        self.is_first_context_chunk = True
        self.state_value = state_value
        self.py_connector_allocation_reported = False

    @property
    def context_remaining_length(self):
        return self.prompt_len - self.context_current_position


class _Connector:
    def __init__(self, offers):
        self.offers = offers
        self.calls = []

    def probe_num_matched_tokens(self, req, local_end):
        self.calls.append((req.py_request_id, local_end))
        return self.offers.get(req.py_request_id, 0)


class _Manager:
    """Local reusable depth per request, and a store connector offering more for some."""

    def __init__(self, reusable, offers, serve):
        self.reusable = reusable
        self.kv_connector_manager = _Connector(offers)
        self._serve = serve
        self.probes = 0

    def probe_context_reuse(self, req, include_claimed=False):
        self.probes += 1
        return self.reusable.get(req.py_request_id)

    def _connector_may_serve(self, req):
        return req.py_request_id in self._serve


def order_trace(cls, ctx_state, other_state, kwargs):
    """Per pass: the ids the order returns; the scheduler admits a budget of tokens from the front."""
    rng = random.Random(1234)
    reqs, next_id, out = [], 1, []
    reusable, offers, serve = {}, {}, set()
    mgr = _Manager(reusable, offers, serve)
    order = cls(**kwargs)
    for p in range(60):
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            prompt_len = rng.choice([64, 300, 1200, 5000, 20000, 60000])
            loaded = rng.randrange(0, prompt_len) if rng.random() < 0.25 else 0
            r = _Req(next_id, prompt_len, ctx_state, loaded)
            if rng.random() < 0.5:
                reusable[next_id] = rng.randrange(0, r.prompt_len)
            if rng.random() < 0.5:
                serve.add(next_id)
                offers[next_id] = rng.randrange(0, r.prompt_len)
            reqs.append(r)
            next_id += 1
        if p % 7 == 3:  # a request in another state keeps its place ahead
            reqs.append(_Req(next_id, 100, other_state))
            next_id += 1
        pending = list(reqs)
        reorder = p % 5 != 4
        ordered = order.order(pending, list(reqs), ctx_state, mgr, reorder=reorder)
        out.append([r.py_request_id for r in ordered])
        budget, scheduled = 8192, []
        for r in ordered:
            if r.state_value != ctx_state or budget <= 0:
                continue
            chunk = min(budget, r.context_remaining_length)
            budget -= chunk
            r.context_current_position += chunk
            r.is_first_context_chunk = False
            scheduled.append(r)
        if hasattr(order, "record_admitted"):
            order.record_admitted(scheduled)
        if p % 11 == 5 and len(reqs) > 3 and hasattr(order, "prioritize"):
            order.prioritize(reqs[-1].py_request_id)
        reqs = [r for r in reqs if r.context_remaining_length > 0 and r.state_value == ctx_state]
    return {
        "orders": out,
        "describe": order.describe(),
        "probes": mgr.probes,
        "store_calls": mgr.kv_connector_manager.calls,
    }


def main():
    sched, mode = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    if mode == "order":
        cls_name, env = rest[0], dict(a.split("=", 1) for a in rest[1:])
    else:
        cls_name, env = None, dict(a.split("=", 1) for a in rest)
    for k in [
        k for k in os.environ if k.startswith(("TRTLLM_SCHED_", "TLLM_CTX_SRPT", "TRTLLM_MCB"))
    ]:
        del os.environ[k]
    os.environ.update(env)  # before the import: _MCB_LOAD_AHEAD is read at import
    sim.build(sched)
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2

    ctx_state = LlmRequestState.CONTEXT_INIT.value
    other_state = LlmRequestState.ENCODER_INIT.value
    if mode == "order":
        kwargs = json.loads(os.environ.get("FIXTURE_KWARGS", '{"max_wait_passes": 6}'))
        print(
            json.dumps(order_trace(getattr(scheduler_v2, cls_name), ctx_state, other_state, kwargs))
        )
        return
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm_mod
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    sim.Req.state_cls = LlmRequestState

    class Manager(sim.FakeKvManager, kvm_mod.KVCacheManagerV2):
        block_reuse_policy = kvm_mod.BlockReusePolicy.ALL_REUSABLE

    try:
        s = scheduler_v2.KVCacheV2Scheduler(
            max_batch_size=8,
            max_num_tokens=256,
            kv_cache_manager=Manager(total_pages=1000, tail=32),
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, TPB),
        )
    except ValueError as e:
        print(json.dumps({"error": str(e)}))
        return
    o = s._shortest_prefill_first
    print(
        json.dumps(
            {
                "class": type(o).__name__ if o is not None else None,
                "describe": o.describe() if o is not None else None,
            }
        )
    )


if __name__ == "__main__":
    main()
