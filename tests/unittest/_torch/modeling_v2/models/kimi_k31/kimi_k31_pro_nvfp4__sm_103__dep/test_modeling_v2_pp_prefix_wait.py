# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix-wait owner selection and PP4 commit visibility."""

from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    pp_runtime,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.scheduler.prefix_wait_planner import PrefixWaitPlanner
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

from .._k31_utils import isolate_pp_hooks  # noqa: F401


@pytest.mark.cpu_only
def test_pp_prefix_wait_search_preserves_owner_choice_and_depth():
    req = SimpleNamespace(py_request_id=100)
    owners = {i: SimpleNamespace(py_request_id=i) for i in (0, 1, 2)}
    calls = []
    manager = SimpleNamespace(
        tokens_per_block=64,
        probe_context_reuse=lambda req, max_depth=None: 0,
        context_reuse_claim_limit=lambda req: None,
        request_prefix_snapshot=lambda owner, depth: calls.append((owner, depth)) or True,
    )
    original = PrefixWaitPlanner(manager)
    bounded = PrefixWaitPlanner(manager)
    pp_runtime._bound_pp_prefix_search(bounded)
    digests = list(range(256))
    for live, pending in ((0, 0), (0, 8), (11, 8), (19, 19), (200, 201), (256, 128)):
        pass_owners = dict.fromkeys(digests[:pending], owners[2])
        for planner in (original, bounded):
            planner._owners = owners
            planner._owners_by_digest = {key: {0, 1} for key in digests[:live]}
        for length in (0, 1, 8, 19, 201, 256):
            calls.clear()
            expected = original._owner_to_wait_for(req, digests[:length], pass_owners)
            snapshots = calls.copy()
            calls.clear()
            assert bounded._owner_to_wait_for(req, digests[:length], pass_owners) is expected
            assert calls == snapshots


@pytest.mark.cpu_only
def test_pp_prefix_wait_planner_holds_owner_until_commit_and_skips_short_uncached(monkeypatch):
    # "capped": what a walk capped at the shared depth reuses, when it stops short of the full walk.
    probe_state = {"depth": 0, "capped": None, "calls": []}

    def probe_reuse(req, max_depth=None):
        probe_state["calls"].append((req.py_request_id, max_depth))
        if max_depth is not None and probe_state["capped"] is not None:
            return probe_state["capped"]
        return probe_state["depth"]

    kv_owner = SimpleNamespace(
        tokens_per_block=64,
        num_committed_tokens=16384,
        history_length=16384,
        capacity=24576,
        is_active=True,
    )

    class _FakeMgr:
        tokens_per_block = 64
        _ledger_tokens_per_block = tokens_per_block
        _kv_alloc_extra_tokens = 0
        _record_branch_snapshots = True
        _kda_prefill_reuse_alignment = 16
        _inflight_prefix_points_requested_total = 0

        def __init__(self):
            self.kv_cache_map = {1: kv_owner}
            self._waiter_snapshot_points = {}

        probe_context_reuse = staticmethod(probe_reuse)
        context_reuse_claim_limit = staticmethod(lambda req: None)
        _add_waiter_snapshot_point = KVCacheManagerV2._add_waiter_snapshot_point
        _merge_waiter_snapshot_points = KVCacheManagerV2._merge_waiter_snapshot_points
        request_prefix_snapshot = KVCacheManagerV2.request_prefix_snapshot

    mgr = _FakeMgr()
    planner = PrefixWaitPlanner(mgr)
    tokens = np.arange(24576, dtype=np.int32)
    ref_req = SimpleNamespace(
        py_request_id=99,
        is_dummy_request=False,
        py_conversation_params=None,
        lora_task_id=None,
        cache_salt=None,
        get_tokens_view=lambda beam: tokens,
    )
    expected_fps = planner._fingerprints_of(ref_req)
    planner._fingerprints.clear()

    scheduler = SimpleNamespace(_reuse_probes={})
    pp_runtime._bound_pp_prefix_search(planner, scheduler)

    # 1. memoryview-backed _fingerprints_of is byte-identical to native PrefixWaitPlanner.
    assert planner._fingerprints_of(ref_req) == expected_fps
    planner._fingerprints.clear()

    def make_req(rid, rem, prompt_len=24576, is_finished=False, snaps=()):
        return SimpleNamespace(
            py_request_id=rid,
            is_first_context_chunk=True,
            is_dummy_request=False,
            py_conversation_params=None,
            multimodal_hashes=None,
            py_prompt_embeds=None,
            lora_task_id=None,
            cache_salt=None,
            prompt_len=prompt_len,
            context_current_position=prompt_len - rem,
            context_remaining_length=rem,
            expect_snapshot_points=list(snaps),
            py_kda_internal_points=None,
            is_finished=is_finished,
            get_tokens_view=lambda beam: tokens[:prompt_len],
        )

    # Owner scheduled last chunk (rem=0, allocated_end=24576 >= shared), so real
    # KVCacheManagerV2._add_waiter_snapshot_point returns False; planned uncommitted
    # snapshot 23552 (23552 - 16384 = 7168 >= 4096) keeps the sibling waiting!
    owner = make_req(1, rem=0, snaps=[16384, 23552, 24576])
    planner._fingerprints_of(owner)
    planner.add_owner(owner)

    sibling = make_req(2, rem=24576)
    # Even if scheduler._reuse_probes holds a stale value, _owner_to_wait_for MUST probe fresh.
    scheduler._reuse_probes[2] = 0
    probe_state["depth"] = 16384
    waits = planner.plan([sibling])
    assert 2 in waits and waits[2] is None
    # The walk capped at the shared depth (47 full 512-token units), then the full walk that confirms the wait.
    shared = 47 * planner._unit_tokens
    assert probe_state["calls"] == [(2, shared), (2, None)]

    # The owner's snapshot check takes the full walk's reuse: past 19712 tokens no planned point is a full gain
    # deeper, although one is past the capped walk's 8192.
    probe_state.update(depth=19712, capped=8192, calls=[])
    assert 2 not in planner.plan([sibling])
    assert probe_state["calls"] == [(2, shared), (2, None)]
    probe_state["capped"] = None

    # When owner has NO uncommitted planned snapshot <= shared offering >= min_gain, do NOT wait.
    short_sib = make_req(4, rem=12288, prompt_len=12288)
    probe_state["depth"] = 0
    assert 4 not in planner.plan([short_sib])

    # Warm short-uncached returning request (reusable > 0, uncached < 4096) skips fingerprinting;
    # cold request (reusable == 0) is NEVER skipped by _is_candidate.
    short_ret = make_req(3, rem=24576)
    scheduler._reuse_probes[3] = 24000
    assert planner._is_candidate(short_ret) is False
    cold_short = make_req(5, rem=6000, prompt_len=6000)
    scheduler._reuse_probes[5] = 0
    assert planner._is_candidate(cold_short) is True

    # VIRTUAL_STOP: advancing history_length >= prompt_len retires owner even when
    # num_committed_tokens < floor_len so waiters never stall.
    kv_owner.history_length = 24576
    waits_after = planner.plan([sibling])
    assert 2 not in waits_after
    assert 1 not in planner._owners

    # _k31_uncached_tokens TTL: cold (reusable==0) and active waiters MUST NOT bypass TTL!
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PROBE_CACHE_ITERS", "4")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    ttl_probes = []

    def ttl_probe(r):
        ttl_probes.append((sched._sched_iter, r.py_request_id))
        return 0 if r.py_request_id == 10 else 20000

    sched = object.__new__(KVCacheV2Scheduler)
    sched.kv_cache_manager = SimpleNamespace(
        mapping=SimpleNamespace(pp_size=4),
        probe_context_reuse=ttl_probe,
        context_reuse_claim_limit=lambda r: None,
    )
    sched.max_num_tokens = 8192
    sched._sched_iter = 0
    sched._ctx_store_aware = False
    sched._reuse_probes = {}
    sched._prefix_wait_planner = SimpleNamespace(_min_gain_tokens=4096, _wait_passes={})
    cold_req = make_req(10, rem=6000, prompt_len=6000)
    warm_req = make_req(11, rem=20500, prompt_len=20500)
    assert sched._uncached_tokens(cold_req) == 6000
    assert sched._uncached_tokens(warm_req) == 500
    assert ttl_probes == [(0, 10), (0, 11)]
    # Past TTL (iter=5): cold_req (reusable==0) MUST re-probe, warm_req (< min_gain) stays cached!
    sched._sched_iter = 5
    sched._reuse_probes.clear()
    assert sched._uncached_tokens(cold_req) == 6000
    assert sched._uncached_tokens(warm_req) == 500
    assert ttl_probes == [(0, 10), (0, 11), (5, 10)]
    # Active waiter MUST always probe fresh even within TTL!
    sched._prefix_wait_planner._wait_passes[10] = 1
    sched._sched_iter = 6
    sched._reuse_probes.clear()
    assert sched._uncached_tokens(cold_req) == 6000
    assert ttl_probes == [(0, 10), (0, 11), (5, 10), (6, 10)]
