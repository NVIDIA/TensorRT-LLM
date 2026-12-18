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
"""The executor's settle of in-pass prefix loads, and the KV cache manager's held-back commit (store safety).

What matters, for a pass that computed over in-flight loads, once it completed: a request whose load failed reaches
none of the gen hand-off (the transceiver's send of a finished context), the Mooncake store (the prompt-end save
`request_finished` would list; the pass's own saves are the worker's test) or the radix tree (its blocks are never
committed: `update_context_resources` held them back while the load was unsettled, and the settle does not commit
them); the sampler gives it no token (it is skipped, the other requests keep their positions); and it restarts --
resources freed, back to its first chunk with nothing generated, no connector offer. A landed request in the same pass
gets its held-back commit and goes on to the hand-off. Without in-pass loads the update is the plain one.
"""

from types import MethodType, SimpleNamespace

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests


class Request:
    """What the settle, the restart and the hand-off read of a context-only request."""

    def __init__(self, request_id, prompt_len=96, ticket=None):
        self.request_id = self.py_request_id = request_id
        self.prompt_len = prompt_len
        self.state = LlmRequestState.GENERATION_IN_PROGRESS  # its last chunk computed in the pass
        self.py_landing_ticket = ticket
        self.context_current_position = prompt_len
        self.context_chunk_size = 0
        self.context_remaining_length = 0
        self.estimated_reusable_tokens = 64
        self.py_ctx_pre_resize_cap = None
        self.py_bind_prefetch = False
        self.py_num_connector_matched_tokens = 64
        self.is_dummy_request = False
        self.resets = []
        self.prepopulated = []

    def reset_for_recompute(self, max_input_len):
        self.resets.append(max_input_len)
        self.state = LlmRequestState.CONTEXT_INIT

    def set_prepopulated_prompt_len(self, length, tokens_per_block):
        self.prepopulated.append(length)


class Connector:
    def __init__(self, outcomes):
        self.outcomes = outcomes  # request id -> True (landed) / False (failed)
        self.settled = []
        self.no_offer = []
        self.offered_again = []

    def settle_landings(self, requests):
        self.settled.extend(r.py_request_id for r in requests)
        for r in requests:
            r.py_landing_ticket = None
        return (
            [r for r in requests if self.outcomes[r.py_request_id] is True],
            [r for r in requests if self.outcomes[r.py_request_id] is False],
            [r for r in requests if self.outcomes[r.py_request_id] == "cancelled"],
        )

    def mark_no_offer(self, request):
        self.no_offer.append(request.py_request_id)

    def offer_once_more(self, request):
        self.offered_again.append(request.py_request_id)


def executor(outcomes, gate=True):
    ex = SimpleNamespace(
        _in_pass_gate=object() if gate else None,
        kv_connector_manager=Connector(outcomes),
        kv_cache_manager=SimpleNamespace(tokens_per_block=32, committed=[]),
        updates=[],
        freed=[],
        sent=[],
        saved=[],
    )
    ex.kv_cache_manager.commit_held_context = lambda r: ex.kv_cache_manager.committed.append(
        r.py_request_id
    )
    ex._update_requests = lambda sample_state, resource_manager=None: ex.updates.append(
        [(r.py_request_id, r.state) for r in sample_state.requests]
    )
    ex._free_request_resources = lambda r: ex.freed.append(r.py_request_id)
    ex.disagg = SimpleNamespace(
        send_completed_context=lambda requests: ex.sent.extend(r.py_request_id for r in requests),
        reap_context_sends=lambda at_least: None,
    )
    ex._save_kv_to_connector_async = lambda requests: ex.saved.extend(
        r.py_request_id for r in requests
    )
    for name in (
        "_settle_landing_requests",
        "_restart_failed_landings",
        "_update_requests_settling_landings",
        "_send_kv_async",
    ):
        setattr(ex, name, MethodType(getattr(PyExecutor, name), ex))
    return ex


class Event:
    def __init__(self):
        self.synchronized = False

    def synchronize(self):
        self.synchronized = True


def one_pass(*requests):
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = list(requests)
    return batch, SimpleNamespace(requests=list(requests), sampler_event=Event())


def test_a_failed_in_pass_load_reaches_neither_the_hand_off_nor_the_store_and_restarts():
    landed, failed, plain = Request(1, ticket="t1"), Request(2, ticket="t2"), Request(3)
    ex = executor({1: True, 2: False})
    batch, sample = one_pass(landed, failed, plain)
    ex._update_requests_settling_landings(batch, sample)
    assert sample.sampler_event.synchronized  # the pass completed before any outcome was read
    assert ex.kv_connector_manager.settled == [
        1,
        2,
    ]  # only the requests that computed over in-flight loads
    # The sampler skipped it (complete for the update), the others kept their positions.
    assert ex.updates == [
        [
            (1, LlmRequestState.GENERATION_IN_PROGRESS),
            (2, LlmRequestState.GENERATION_COMPLETE),
            (3, LlmRequestState.GENERATION_IN_PROGRESS),
        ]
    ]
    assert batch.context_requests_last_chunk == [landed, plain]
    # Restarted after the update: resources freed, back to its first chunk with nothing generated, no offer.
    assert (
        ex.freed == [2] and failed.resets == [96] and failed.state == LlmRequestState.CONTEXT_INIT
    )
    assert (
        failed.prepopulated == [0]
        and failed.context_current_position == 0
        and failed.context_chunk_size == 96
    )
    assert failed.py_num_connector_matched_tokens == 0 and ex.kv_connector_manager.no_offer == [2]
    # Radix: only the landed request gets the commit held back for it.
    assert ex.kv_cache_manager.committed == [1]
    # What the iteration does next with the pass: the hand-off and the prompt-end save see only the others.
    ex._send_kv_async(batch.all_requests())
    assert ex.sent == [1, 3] and ex.saved == [1, 3]


def test_without_in_pass_loads_the_update_is_the_plain_one():
    a = Request(1, ticket="t1")
    ex = executor({1: False}, gate=False)
    batch, sample = one_pass(a)
    ex._update_requests_settling_landings(batch, sample)
    assert (
        ex.kv_connector_manager.settled == []
        and ex.freed == []
        and not sample.sampler_event.synchronized
    )
    assert ex.updates == [[(1, LlmRequestState.GENERATION_IN_PROGRESS)]]


def manager_v2(policy=BlockReusePolicy.ALL_REUSABLE):
    """What update_context_resources / commit_held_context read of KVCacheManagerV2."""
    m = SimpleNamespace(
        kv_cache_map={},
        enable_block_reuse=True,
        _can_publish_block_reuse=True,
        block_reuse_policy=policy,
        conversation_manager=None,
        commits=[],
    )
    m.try_commit_blocks = lambda r: m.commits.append(r.py_request_id)
    m._resize_context_history = lambda r, cache, length: None
    m.commit_held = KVCacheManagerV2.commit_held
    for name in ("update_context_resources", "commit_held_context"):
        setattr(m, name, MethodType(getattr(KVCacheManagerV2, name), m))
    return m


def test_the_radix_commit_waits_for_the_landing_and_never_comes_for_a_failed_load():
    m = manager_v2()
    unsettled, plain = Request(1, ticket="t1"), Request(2)
    for r in (unsettled, plain):
        m.kv_cache_map[r.py_request_id] = SimpleNamespace(
            is_active=True, enable_swa_scratch_reuse=True
        )
    batch, _ = one_pass(unsettled, plain)
    m.update_context_resources(batch)
    assert m.commits == [
        2
    ]  # the pass's blocks of the in-pass request are not offered for reuse yet
    unsettled.py_landing_ticket = None  # settled: landed
    m.commit_held_context(unsettled)
    assert m.commits == [2, 1]
    m.kv_cache_map[1].is_active = False  # (a cache that is not active is not committed)
    m.commit_held_context(unsettled)
    assert m.commits == [2, 1]


def test_a_named_hold_keeps_the_commit_until_every_holder_let_go():
    """py_commit_holds (the unified pool's read-back verdict under TRTLLM_KV_POOL_LANDED_AFTER_H2D) holds like an
    unsettled landing, alone or with one; the commit comes once the last holder let go."""
    m = manager_v2()
    verdict, both, plain = Request(1), Request(2, ticket="t2"), Request(3)
    verdict.py_commit_holds = {"verdict"}
    both.py_commit_holds = {"verdict"}
    for r in (verdict, both, plain):
        m.kv_cache_map[r.py_request_id] = SimpleNamespace(
            is_active=True, enable_swa_scratch_reuse=True
        )
    batch, _ = one_pass(verdict, both, plain)
    m.update_context_resources(batch)
    assert m.commits == [3]
    m.commit_held_context(verdict)  # still held: nothing
    verdict.py_commit_holds.discard("verdict")
    m.commit_held_context(verdict)
    assert m.commits == [3, 1]
    both.py_landing_ticket = None  # landed, the verdict still pending
    m.commit_held_context(both)
    assert m.commits == [3, 1]
    both.py_commit_holds.clear()
    m.commit_held_context(both)
    assert m.commits == [3, 1, 2]


def test_a_failed_load_whose_cancellation_waited_leaves_the_batch_and_does_not_restart():
    cancelled, plain = Request(1, ticket="t1"), Request(2)
    ex = executor({1: "cancelled"})
    batch, sample = one_pass(cancelled, plain)
    ex._update_requests_settling_landings(batch, sample)
    assert ex.updates == [
        [(1, LlmRequestState.GENERATION_COMPLETE), (2, LlmRequestState.GENERATION_IN_PROGRESS)]
    ]
    assert batch.context_requests_last_chunk == [plain]
    # Its termination ends it: no restart.
    assert ex.freed == [] and cancelled.resets == [] and ex.kv_connector_manager.no_offer == []
    ex._send_kv_async(batch.all_requests())
    assert ex.sent == [2] and ex.saved == [2] and ex.kv_cache_manager.committed == []


def test_a_forward_that_raised_hands_its_batch_and_the_dropped_previous_one_to_the_connector():
    import inspect

    dropped = []
    ex = SimpleNamespace(
        _in_pass_gate=object(),
        kv_connector_manager=SimpleNamespace(
            drop_landings=lambda rs: dropped.extend(r.py_request_id for r in rs)
        ),
    )
    batch, _ = one_pass(Request(1, ticket="t1"), Request(2))
    previous, _ = one_pass(Request(3, ticket="t3"))
    PyExecutor._drop_landings(ex, batch, SimpleNamespace(scheduled_requests=previous))
    assert dropped == [1, 2, 3]
    dropped.clear()
    ex._in_pass_gate = None
    PyExecutor._drop_landings(ex, batch, None)
    assert dropped == []
    # Both loops hand a batch whose forward raised to it (the overlap loop: with the previous batch it drops too).
    assert "self._drop_landings(scheduled_batch, self.previous_batch)" in inspect.getsource(
        PyExecutor._executor_loop_overlap
    )
    assert "self._drop_landings(scheduled_batch, None)" in inspect.getsource(
        PyExecutor._executor_loop
    )


def test_with_the_switch_a_failed_in_pass_load_restarts_with_the_pool(monkeypatch):
    """The executor's part of TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL=1. The failed request's
    resources are freed as a restart -- `py_pool_restart` set while they go, so the pool's release keeps its id (no
    `lost`, no tombstone: a fresh lookup is answered, not "gone") -- and the connector offers it a prefix again instead
    of keeping it off; at most INPASS_RESTART_REUSE_MAX times, then it recomputes as before. A bad verdict's restart
    is unchanged."""
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    monkeypatch.setenv(pe.INPASS_RESTART_KEEPS_POOL_ENV, "1")
    failed = Request(2, ticket="t2")
    ex = executor({2: False})
    seen = []
    ex._free_request_resources = lambda r: seen.append((r.py_request_id, r.py_pool_restart))
    for _ in range(pe.INPASS_RESTART_REUSE_MAX):
        ex._restart_failed_landings([failed])
    assert seen == [(2, True)] * pe.INPASS_RESTART_REUSE_MAX and failed.py_pool_restart is False
    assert ex.kv_connector_manager.offered_again == [2] * pe.INPASS_RESTART_REUSE_MAX
    assert (
        ex.kv_connector_manager.no_offer == []
        and failed.py_pool_restarts == pe.INPASS_RESTART_REUSE_MAX
    )
    assert (
        failed.state == LlmRequestState.CONTEXT_INIT and failed.py_num_connector_matched_tokens == 0
    )
    ex._restart_failed_landings([failed])  # past the bound: recomputes, as without the switch
    assert seen[-1] == (2, False) and ex.kv_connector_manager.no_offer == [2]
    verdict = Request(3)
    ex._restart_failed_landings([verdict], "its pool load's read-back verdict was bad")
    assert seen[-1] == (3, False) and ex.kv_connector_manager.no_offer == [2, 3]


def test_t15_an_in_pass_load_that_failed_at_a_cut_keeps_the_pool_past_the_restart_bound(
    monkeypatch,
):
    """Invariant 2 by cost (the pool's CUT_BY_COST_ENV): a request whose in-pass load failed at a cut --
    `restart_makes_progress`: its restart resumes below the block it could not use, every later cut lower still --
    keeps the pool past INPASS_RESTART_REUSE_MAX instead of recomputing its whole prompt; one whose failure was no
    cut recomputes past the bound as before. The reverse run (code with neither the switch nor the question; the
    names here by their literal value) recomputes."""
    from tensorrt_llm._torch.pyexecutor import py_executor as pe
    from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side

    monkeypatch.setenv("TRTLLM_KV_POOL_INPASS_RESTART_KEEPS_POOL", "1")
    reuse_max = getattr(pe, "INPASS_RESTART_REUSE_MAX", 2)
    cuts = {2: True, 3: False}
    monkeypatch.setattr(
        ctx_side,
        "active",
        lambda: SimpleNamespace(restart_makes_progress=lambda rid: cuts.get(rid, False)),
    )
    ex = executor({2: False, 3: False})
    seen = []
    ex._free_request_resources = lambda r: seen.append(
        (r.py_request_id, getattr(r, "py_pool_restart", None))
    )
    cut, plain = Request(2, ticket="t2"), Request(3, ticket="t3")
    for _ in range(reuse_max + 2):
        ex._restart_failed_landings([cut])
        ex._restart_failed_landings([plain])
    assert [k for r, k in seen if r == 2] == [True] * (reuse_max + 2)
    assert 2 not in ex.kv_connector_manager.no_offer
    assert [k for r, k in seen if r == 3] == [True] * reuse_max + [False, False]
    assert 3 in ex.kv_connector_manager.no_offer


def test_t16_a_restart_tells_the_connectors_ledger_why_its_run_is_thrown_away():
    """`py_reset_cause` while the resources go (the connector's request_reset reads it): in_pass for an in-pass
    load's failure, verdict for a bad read-back verdict; cleared after."""
    ex = executor({2: False, 3: False})
    seen = []
    ex._free_request_resources = lambda r: seen.append(
        (r.py_request_id, getattr(r, "py_reset_cause", None))
    )
    inpass, verdict = Request(2, ticket="t2"), Request(3)
    ex._restart_failed_landings([inpass])
    ex._restart_failed_landings([verdict], "its pool load's read-back verdict was bad")
    assert seen == [(2, "in_pass"), (3, "verdict")]
    assert inpass.py_reset_cause is None and verdict.py_reset_cause is None


def test_without_the_switch_a_failed_in_pass_load_still_recomputes(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    monkeypatch.delenv(pe.INPASS_RESTART_KEEPS_POOL_ENV, raising=False)
    failed = Request(2, ticket="t2")
    ex = executor({2: False})
    seen = []
    ex._free_request_resources = lambda r: seen.append(getattr(r, "py_pool_restart", None))
    ex._restart_failed_landings([failed])
    assert (
        seen == [False]
        and ex.kv_connector_manager.no_offer == [2]
        and ex.kv_connector_manager.offered_again == []
    )


def test_the_pool_release_reads_a_restart_with_the_pool_as_a_restart_whatever_the_state():
    """The pool's page-freeing reason (mooncake_store.scheduler._end_reason): an in-pass failure frees the request
    after the sampler left it GENERATION_COMPLETE -- "freed" (a full release, its id tombstoned) unless the executor
    marked it a restart with the pool; a cancellation or a transfer timeout stays what it is."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import _end_reason

    req = SimpleNamespace(state=LlmRequestState.GENERATION_COMPLETE)
    assert _end_reason(req) == "freed"
    req.py_pool_restart = True
    assert _end_reason(req) == "restart"
    req.py_kv_transfer_timed_out = True
    assert _end_reason(req) == "timeout"
    assert _end_reason(SimpleNamespace(state=LlmRequestState.CONTEXT_INIT)) == "restart"
