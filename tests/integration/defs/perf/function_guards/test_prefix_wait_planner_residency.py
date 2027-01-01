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
"""Host guards for fingerprint residency and retirement in prefix admission."""

import hashlib
from itertools import combinations
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler import prefix_wait_planner as subject

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.function_guard(
        card="prefix-wait-planner-fingerprint-reuse",
        revision=1,
    ),
]

# Minimal host fixture in test_kv_cache_v2_inflight_prefix.py and the
# TorchLlmArgs.tokens_per_block default, respectively.
HOST_BLOCK_SIZE = 4
DEFAULT_BLOCK_SIZE = 32


def _request(request_id, prefix):
    tokens = tuple(prefix) + (-request_id, 0)
    req = SimpleNamespace(
        py_request_id=request_id,
        tokens=tokens,
        token_reads=0,
        prompt_len=len(tokens),
        context_remaining_length=len(tokens),
        is_first_context_chunk=True,
        is_dummy_request=False,
        py_conversation_params=None,
        lora_task_id=None,
        cache_salt=None,
        multimodal_hashes=None,
        py_prompt_embeds=None,
    )

    def get_tokens_view(beam):
        assert beam == 0
        req.token_reads += 1
        return req.tokens

    req.get_tokens_view = get_tokens_view
    return req


class _CacheManager:
    """Only the planner's host protocol; no native cache implementation."""

    def __init__(self, block_size):
        self.tokens_per_block = block_size
        self.kv_cache_map = {}
        self.reusable = {}
        self.limits = {}
        self.snapshot_ok = True
        self.requested = []

    def probe_context_reuse(self, req, max_depth=None):
        reusable = self.reusable.get(req.py_request_id)
        if reusable is None or max_depth is None:
            return reusable
        return min(reusable, max_depth)

    def context_reuse_claim_limit(self, req):
        return self.limits.get(req.py_request_id)

    def request_prefix_snapshot(self, owner, num_tokens):
        self.requested.append((owner.py_request_id, num_tokens))
        return self.snapshot_ok


def _shared_tokens(left, right, unit):
    """Raw token comparison, without target fingerprints or hashing."""
    if (left.lora_task_id, left.cache_salt) != (right.lora_task_id, right.cache_salt):
        return 0
    bound = min(len(left.tokens), len(right.tokens)) - 1
    matched = 0
    for a, b in zip(left.tokens[:bound], right.tokens[:bound]):
        if a != b:
            break
        matched += 1
    return matched // unit * unit


class _Reference:
    """Independent pass model using raw prefixes and explicitly admitted owners."""

    def __init__(self, manager):
        self.manager = manager
        self.unit = subject.PREFIX_UNIT_BLOCKS * manager.tokens_per_block
        self.gain = subject.MIN_GAIN_BLOCKS * manager.tokens_per_block
        self.owners = {}
        self.budgets = {}
        self.candidates = {}

    def plan(self, requests):
        manager = self.manager
        self.owners = {
            rid: req
            for rid, req in self.owners.items()
            if req.context_remaining_length > 0 and rid in manager.kv_cache_map
        }
        self.candidates = {
            req.py_request_id: req
            for req in requests
            if req.is_first_context_chunk
            and req.py_request_id not in manager.kv_cache_map
            and not req.is_dummy_request
            and req.multimodal_hashes is None
            and req.py_prompt_embeds is None
        }
        waiting, budgets, snapshots = {}, {}, []
        admitted = []
        for rid, req in self.candidates.items():
            waited = self.budgets.get(rid, 0)
            budgets[rid] = waited
            choices = []
            for owner_id, owner in self.owners.items():
                choices.append((_shared_tokens(req, owner, self.unit), 1, -owner_id, owner))
            for order, owner in enumerate(admitted):
                choices.append((_shared_tokens(req, owner, self.unit), 0, -order, owner))
            best = max(choices, key=lambda item: item[:3]) if choices else None
            should_wait = False
            if waited < subject.MAX_WAIT_PASSES and best is not None and best[0] > 0:
                shared, _, _, owner = best
                reusable = manager.reusable.get(rid) or 0
                cap = manager.limits.get(rid)
                if cap is not None:
                    shared, reusable = min(shared, cap), min(reusable, cap)
                if shared - reusable >= self.gain:
                    snapshots.append((owner.py_request_id, shared))
                    should_wait = manager.snapshot_ok
            if should_wait:
                budgets[rid] += 1
                owner_id = best[3].py_request_id
                waiting[rid] = None if owner_id in self.owners else owner_id
            else:
                admitted.append(req)
        self.budgets = budgets
        return waiting, snapshots


def assert_no_fingerprint_work(before, after):
    assert after == before, "fingerprint-reuse: resident request recomputed fingerprints"


def assert_resident_state(planner, reference):
    residents = reference.candidates | reference.owners
    assert set(planner._owners) == set(reference.owners), "prefix-state: wrong owner set"
    assert all(planner._owners[rid] is req for rid, req in reference.owners.items()), (
        "prefix-state: owner identity changed"
    )
    assert planner._wait_passes == reference.budgets, "prefix-state: stale or wrong wait budgets"
    assert set(planner._fingerprints) == set(residents), "prefix-state: wrong fingerprint residents"

    expected_index = {}
    for rid in reference.owners:
        for digest in planner._fingerprints[rid]:
            expected_index.setdefault(digest, set()).add(rid)
    assert dict(planner._owners_by_digest) == expected_index, (
        "prefix-state: wrong digest memberships"
    )

    for rid, req in residents.items():
        expected_units = (len(req.tokens) - 1) // reference.unit
        assert len(planner._fingerprints[rid]) == expected_units, (
            "prefix-state: wrong prefix extent"
        )
    for (left_id, left), (right_id, right) in combinations(residents.items(), 2):
        shared = _shared_tokens(left, right, reference.unit)
        for depth, (a, b) in enumerate(
            zip(planner._fingerprints[left_id], planner._fingerprints[right_id]), start=1
        ):
            assert (a == b) == (depth * reference.unit <= shared), (
                "prefix-state: digest equivalence differs from raw prefix"
            )


def _fingerprint_snapshot(planner: subject.PrefixWaitPlanner) -> dict[int, list[bytes]]:
    return {rid: list(digests) for rid, digests in planner._fingerprints.items()}


class _Run:
    def __init__(self, monkeypatch, block_size):
        self.manager = _CacheManager(block_size)
        self.planner = subject.PrefixWaitPlanner(self.manager)
        self.reference = _Reference(self.manager)
        self.digest_calls = 0

        def blake2b(*args, **kwargs):
            self.digest_calls += 1
            return hashlib.blake2b(*args, **kwargs)

        monkeypatch.setattr(subject, "hashlib", SimpleNamespace(blake2b=blake2b))

    @property
    def threshold(self):
        unit, gain = self.reference.unit, self.reference.gain
        return (gain + unit - 1) // unit * unit

    def plan(self, requests, *, fresh=False):
        expected, snapshots = self.reference.plan(requests)
        before = self.digest_calls
        reads = [(req, req.token_reads) for req in requests]
        self.manager.requested.clear()
        actual = self.planner.plan(requests)
        # Work and state are distinct from decision correctness.
        if fresh:
            assert self.digest_calls > before, "fresh candidates must exercise the digest observer"
        else:
            assert_no_fingerprint_work(before, self.digest_calls)
            assert all(req.token_reads == count for req, count in reads)
        assert_resident_state(self.planner, self.reference)
        assert actual == expected
        assert self.manager.requested == snapshots
        return actual

    def promote(self, req):
        rid = req.py_request_id
        assert rid in self.reference.candidates
        self.manager.kv_cache_map[rid] = object()
        before = self.digest_calls
        reads = req.token_reads
        fingerprints_before = _fingerprint_snapshot(self.planner)
        self.planner.add_owner(req)
        fingerprints_after = _fingerprint_snapshot(self.planner)
        self.reference.owners[rid] = req
        # Registration and value preservation are checked before the work oracle.
        assert fingerprints_after == fingerprints_before
        assert_resident_state(self.planner, self.reference)
        assert_no_fingerprint_work(before, self.digest_calls)
        assert req.token_reads == reads
        req.is_first_context_chunk = False


@pytest.mark.parametrize(
    "block_size,width",
    [(HOST_BLOCK_SIZE, 1), (HOST_BLOCK_SIZE, 2), (DEFAULT_BLOCK_SIZE, 3)],
)
def test_fingerprints_reused_across_passes_and_promotion(monkeypatch, block_size, width):
    run = _Run(monkeypatch, block_size)
    requests = [_request(i + 1, range(run.threshold)) for i in range(width)]
    short = _request(width + 1, ())
    exact_unit = _request(width + 2, range(run.threshold - 2))
    pending = requests + [short, exact_unit]
    run.plan(pending, fresh=True)
    run.plan(pending)
    run.promote(requests[0])
    run.promote(requests[0])  # Duplicate promotion is also work-free.
    run.promote(short)  # Empty cached fingerprint lists are still cache hits.
    pending = requests[1:]
    for _ in range(subject.MAX_WAIT_PASSES + 1):
        run.plan(pending)
    assert run.plan(pending) == {}
    for req in pending:
        assert run.reference.budgets[req.py_request_id] == subject.MAX_WAIT_PASSES
    for req in [requests[0], short]:
        req.context_remaining_length = 0
    run.plan([])
    # A removed request may compute again and receives a fresh wait budget.
    if pending:
        run.plan([pending[0]], fresh=True)
        assert run.reference.budgets[pending[0].py_request_id] == 0
        run.plan([])


@pytest.mark.parametrize(
    "first_retired,finish_after_passes",
    [(0, 0), (1, 2)],
)
def test_retirement_preserves_live_shared_owners(monkeypatch, first_retired, finish_after_passes):
    run = _Run(monkeypatch, HOST_BLOCK_SIZE)
    owners = [_request(i + 1, range(run.threshold)) for i in range(2)]
    run.plan([owners[0]], fresh=True)
    run.promote(owners[0])
    # Both requests can be admitted legally when a snapshot is unavailable.
    run.manager.snapshot_ok = False
    run.plan([owners[1]], fresh=True)
    run.promote(owners[1])
    run.manager.snapshot_ok = True
    waiter = _request(3, range(run.threshold))
    run.plan([waiter], fresh=True)
    for _ in range(finish_after_passes):
        run.plan([waiter])
    owners[first_retired].context_remaining_length = 0
    assert run.plan([waiter]) == {waiter.py_request_id: None}
    survivor = owners[1 - first_retired]
    assert run.manager.requested == [(survivor.py_request_id, run.threshold)]
    run.plan([])  # Departed waiter is removed while the surviving owner remains.
    run.plan([waiter], fresh=True)
    assert run.reference.budgets[waiter.py_request_id] == 1
    assert survivor.context_remaining_length > 0
    del run.manager.kv_cache_map[survivor.py_request_id]
    assert run.plan([waiter]) == {}
    run.plan([])


@pytest.mark.parametrize(
    "case",
    [
        "below",
        "threshold",
        "above",
        "cap-zero",
        "cap-below",
        "cap-threshold",
        "reuse-at",
        "reuse-above",
        "reuse-progress",
        "snapshot-unavailable",
        "salt",
        "lora",
        "empty-prefix",
    ],
)
def test_reuse_preserves_raw_prefix_decisions(monkeypatch, case):
    run = _Run(monkeypatch, HOST_BLOCK_SIZE)
    unit, gain = run.reference.unit, run.reference.gain
    depth = run.threshold + unit
    if case == "below":
        depth = run.threshold - unit
    elif case == "threshold":
        depth = run.threshold
    elif case == "empty-prefix":
        depth = 0
    owner, waiter = [_request(i + 1, range(depth)) for i in range(2)]
    if case == "salt":
        waiter.cache_salt = "different-scope"
    elif case == "lora":
        waiter.lora_task_id = 1
    caps = {"cap-zero": 0, "cap-below": gain - HOST_BLOCK_SIZE, "cap-threshold": gain}
    if case in caps:
        run.manager.limits[waiter.py_request_id] = caps[case]
    if case in ("reuse-at", "reuse-above"):
        run.manager.reusable[waiter.py_request_id] = depth - gain
        if case == "reuse-above":
            run.manager.reusable[waiter.py_request_id] += HOST_BLOCK_SIZE
    run.plan([owner], fresh=True)
    run.promote(owner)
    if case == "snapshot-unavailable":
        run.manager.snapshot_ok = False
    run.plan([waiter], fresh=True)
    run.plan([waiter])
    if case == "reuse-progress":
        run.manager.reusable[waiter.py_request_id] = depth
        assert run.plan([waiter]) == {}
    owner.context_remaining_length = 0
    run.plan([])


@pytest.mark.parametrize("exclusion", ["later-chunk", "claim", "dummy", "multimodal", "embeddings"])
def test_excluded_requests_do_not_acquire_fingerprint_state(monkeypatch, exclusion):
    run = _Run(monkeypatch, HOST_BLOCK_SIZE)
    req = _request(1, range(run.threshold))
    if exclusion == "later-chunk":
        req.is_first_context_chunk = False
    elif exclusion == "claim":
        run.manager.kv_cache_map[req.py_request_id] = object()
    elif exclusion == "dummy":
        req.is_dummy_request = True
    elif exclusion == "multimodal":
        req.multimodal_hashes = ()
    else:
        req.py_prompt_embeds = object()
    run.plan([req])
    run.plan([req])
    run.plan([])
