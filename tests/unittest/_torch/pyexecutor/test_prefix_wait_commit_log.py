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
"""CPU unit tests for PrefixWaitPlanner commit-log probe caching and binary search."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.prefix_wait_planner import (
    MIN_GAIN_BLOCKS,
    PREFIX_UNIT_BLOCKS,
    PrefixWaitPlanner,
)

pytestmark = pytest.mark.cpu_only


def _make_request(
    req_id: int,
    tokens: list[int],
    *,
    is_first: bool = True,
    remaining: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=req_id,
        is_first_context_chunk=is_first,
        is_dummy_request=False,
        is_context_only_request=False,
        multimodal_hashes=None,
        py_prompt_embeds=None,
        lora_task_id=None,
        cache_salt=None,
        context_remaining_length=len(tokens) if remaining is None else remaining,
        prompt_len=len(tokens),
        context_current_position=0,
        max_beam_num_tokens=len(tokens),
        state=LlmRequestState.GENERATION_COMPLETE,
        expect_snapshot_points=[],
        get_tokens_view=lambda _beam: tokens,
    )


class _FakeKVCacheManager:
    def __init__(self, tokens_per_block: int = 32) -> None:
        self.tokens_per_block = tokens_per_block
        self.kv_cache_map: dict[int, object] = {}
        self._prefix_commit_seq: int = 0
        self._prefix_commit_log: list[tuple[int, int, int]] = []
        self.reusable_by_id: dict[int, int] = {}
        self.probe_calls: int = 0

    def record_commit(self, request_id: int, commit_end: int) -> None:
        KVCacheManagerV2._record_prefix_commit(self, request_id, commit_end)

    def context_reuse_claim_limit(self, _req) -> None:
        return None

    def probe_context_reuse(self, req) -> int:
        self.probe_calls += 1
        return self.reusable_by_id.get(req.py_request_id, 0)

    def request_prefix_snapshot(self, _owner, _shared: int) -> bool:
        return True


def test_prefix_wait_planner_skips_redundant_probes_and_handles_log_wrap() -> None:
    mgr = _FakeKVCacheManager(tokens_per_block=32)
    planner = PrefixWaitPlanner(mgr)
    unit_tokens = PREFIX_UNIT_BLOCKS * 32
    shared_tokens = (MIN_GAIN_BLOCKS // PREFIX_UNIT_BLOCKS + 4) * unit_tokens
    shared_prefix = list(range(1, shared_tokens + 1))

    owner = _make_request(1, shared_prefix + [900_001, 900_002])
    waiter = _make_request(2, shared_prefix + [900_003, 900_004])
    unrelated = _make_request(3, [800_000 + i for i in range(shared_tokens + 2)])

    waiting = planner.plan([owner, waiter, unrelated])
    assert waiting == {2: 1}
    assert mgr.probe_calls == 1

    planner.add_owner(owner)
    planner.add_owner(unrelated)
    mgr.kv_cache_map[1] = object()
    mgr.kv_cache_map[3] = object()

    # No commits -> cached probe reused.
    assert planner.plan([waiter]) == {2: None}
    assert mgr.probe_calls == 1

    # Unrelated commit with differing fingerprint -> still skips radix probe.
    mgr.record_commit(3, shared_tokens)
    assert planner.plan([waiter]) == {2: None}
    assert mgr.probe_calls == 1

    # Log truncation past 512 entries falls back cleanly to exact probe.
    for step in range(600):
        mgr.record_commit(3, 64 + (step % 32))
    assert len(mgr._prefix_commit_log) <= 512
    assert planner.plan([waiter]) == {2: None}
    assert mgr.probe_calls == 2

    # Matching commit past threshold invalidates cache and releases waiter.
    mgr.reusable_by_id[2] = shared_tokens
    mgr.record_commit(1, shared_tokens)
    assert planner.plan([waiter]) == {}
    assert mgr.probe_calls == 3


def test_prefix_wait_planner_shrinking_shared_reprobes_after_skipped_commit() -> None:
    """Regression test: skipping a mid-depth commit updates the cached upper bound so a
    subsequent shallower owner triggers a fresh probe instead of false waiting."""
    mgr = _FakeKVCacheManager(tokens_per_block=32)
    planner = PrefixWaitPlanner(mgr)
    unit_tokens = PREFIX_UNIT_BLOCKS * 32
    min_gain = MIN_GAIN_BLOCKS * 32
    deep_tokens = (MIN_GAIN_BLOCKS // PREFIX_UNIT_BLOCKS + 12) * unit_tokens
    mid_tokens = (MIN_GAIN_BLOCKS // PREFIX_UNIT_BLOCKS + 4) * unit_tokens
    assert deep_tokens - mid_tokens >= min_gain

    base = list(range(1, deep_tokens + 10))
    deep_owner = _make_request(10, base[:deep_tokens] + [700_001, 700_002])
    shallow_owner = _make_request(11, base[:mid_tokens] + [700_003, 700_004])
    waiter = _make_request(12, base[:deep_tokens] + [700_005, 700_006])

    planner._fingerprints_of(deep_owner)
    planner._fingerprints_of(shallow_owner)
    planner.add_owner(deep_owner)
    planner.add_owner(shallow_owner)
    mgr.kv_cache_map[10] = object()
    mgr.kv_cache_map[11] = object()

    # Initial probe sees 0 reusable tokens and waits on deep_owner.
    assert planner.plan([waiter]) == {12: None}
    assert mgr.probe_calls == 1

    # Commit reaches mid_tokens (< deep_tokens - min_gain + 1): skipped without probing,
    # while true reusable prefix is now mid_tokens.
    mgr.reusable_by_id[12] = mid_tokens
    mgr.record_commit(11, mid_tokens)
    assert planner.plan([waiter]) == {12: None}
    assert mgr.probe_calls == 1

    # Deep owner is cancelled; remaining shallow_owner shares only mid_tokens, so gain is 0.
    del mgr.kv_cache_map[10]
    assert planner.plan([waiter]) == {}
    assert mgr.probe_calls == 2


def test_prefix_wait_planner_evicts_probe_cache_and_ties_lowest_id() -> None:
    mgr = _FakeKVCacheManager(tokens_per_block=32)
    planner = PrefixWaitPlanner(mgr)
    unit_tokens = PREFIX_UNIT_BLOCKS * 32
    shared_tokens = (MIN_GAIN_BLOCKS // PREFIX_UNIT_BLOCKS + 6) * unit_tokens
    base = list(range(1, shared_tokens + 10))

    owner_hi = _make_request(25, base[:shared_tokens] + [600_001, 600_002])
    owner_lo = _make_request(15, base[:shared_tokens] + [600_003, 600_004])
    cand = _make_request(30, base[:shared_tokens] + [600_005, 600_006])

    for r in (owner_hi, owner_lo):
        planner._fingerprints_of(r)
        planner.add_owner(r)
        mgr.kv_cache_map[r.py_request_id] = object()

    # Equal depth tie-break selects lowest request_id (15).
    picked, depth = planner._deepest_owner(planner._fingerprints_of(cand))
    assert picked is owner_lo and depth == shared_tokens // unit_tokens

    assert planner.plan([cand]) == {30: None}
    assert 30 in planner._reuse_probe_cache

    # Admitting cand via add_owner must evict its probe cache entry, and dropping finished
    # owners must keep _reuse_probe_cache empty (no unbounded leak or stale preemption cache).
    planner.add_owner(cand)
    assert 30 not in planner._reuse_probe_cache
    mgr.kv_cache_map.clear()
    planner._drop_finished_owners()
    assert planner._reuse_probe_cache == {}


def test_real_kv_and_mamba_cache_managers_record_prefix_commits() -> None:
    """Verify both KVCacheManagerV2.try_commit_generation_blocks(is_end) and
    MambaHybridCacheManagerV2.try_commit_blocks record into _prefix_commit_log."""
    # 1. MambaHybridCacheManagerV2.try_commit_blocks
    mamba_mgr = MagicMock()
    mamba_mgr.enable_block_reuse = True
    mamba_mgr.is_draft = False
    mamba_mgr.local_num_mamba_layers = 0
    mamba_mgr._prefix_commit_seq = 0
    mamba_mgr._prefix_commit_log = []
    kv_stub = SimpleNamespace(
        num_committed_tokens=0,
        history_length=0,
        commit=MagicMock(),
        stop_committing=MagicMock(),
    )
    mamba_mgr.kv_cache_map = {7: kv_stub}
    mamba_mgr._reuse_token_source = lambda req: [1] * req.prompt_len
    mamba_mgr._augment_tokens_for_block_reuse = lambda toks, _req, start, end: toks[start:end]
    mamba_mgr._record_prefix_commit = lambda rid, end: KVCacheManagerV2._record_prefix_commit(
        mamba_mgr, rid, end
    )

    req_m = _make_request(7, list(range(128)), remaining=0)
    req_m.context_current_position = 128
    req_m.expect_snapshot_points = [128]
    MambaHybridCacheManagerV2.try_commit_blocks(mamba_mgr, req_m)
    assert mamba_mgr._prefix_commit_seq == 1
    assert mamba_mgr._prefix_commit_log == [(1, 7, 128)]

    # 2. KVCacheManagerV2.try_commit_generation_blocks elif is_end branch
    kv_mgr = MagicMock()
    kv_mgr._can_commit_generation_blocks = lambda _req: True
    kv_mgr._prefix_commit_seq = 0
    kv_mgr._prefix_commit_log = []
    kv_gen_stub = SimpleNamespace(num_committed_tokens=96, commit=MagicMock())
    kv_mgr.kv_cache_map = {9: kv_gen_stub}
    kv_mgr._record_prefix_commit = lambda rid, end: KVCacheManagerV2._record_prefix_commit(
        kv_mgr, rid, end
    )
    req_g = _make_request(9, list(range(97)))
    req_g.max_beam_num_tokens = 97  # stable_token_count = 96 == num_committed_tokens, is_end = True
    req_g.state = LlmRequestState.GENERATION_COMPLETE
    KVCacheManagerV2.try_commit_generation_blocks(kv_mgr, req_g)
    assert kv_mgr._prefix_commit_seq == 1
    assert kv_mgr._prefix_commit_log == [(1, 9, 96)]
