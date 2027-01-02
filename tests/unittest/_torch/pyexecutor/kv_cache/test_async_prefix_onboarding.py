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
"""Async prefix onboarding: holds, chunks, releases and rank agreement on stand-in objects."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import tensorrt_llm._torch.pyexecutor.kv_cache.async_prefix_onboarding as apo

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 32
# 1 MiB of KV per token, so the 256 MiB first chunk holds 256 tokens.
BYTES_PER_TOKEN = 1 << 20
SIDE_STREAM = 7
CACHE_TIERS = [apo.CacheTier.GPU_MEM, apo.CacheTier.HOST_MEM]


class _Event:
    """A copy end marker: done after `ready_after` queries, with a fixed elapsed time."""

    ready_after = 0
    elapsed_ms = 4.0

    def __init__(self, enable_timing=False):
        self.queries = 0

    def record(self, stream):
        pass

    def query(self):
        self.queries += 1
        return self.queries > _Event.ready_after

    def elapsed_time(self, other):
        return _Event.elapsed_ms


class _Cache:
    def __init__(self, store, tokens):
        self.store = store
        self.tokens = list(tokens)
        self.cuda_stream = None
        self.resumed_on = None
        self.stats_discarded = False
        self.closed = False

    @property
    def cached_tokens_by_level(self):
        # One count per level of CACHE_TIERS: GPU memory, then host memory.
        on_gpu = sum(1 for token in self.tokens if token in self.store.on_gpu)
        return [on_gpu, len(self.tokens) - on_gpu]

    def resume(self, cuda_stream=None):
        self.resumed_on = cuda_stream
        if not self.store.resume_ok:
            return False
        self.store.on_gpu.update(self.tokens)
        return True

    def discard_pending_stats(self):
        assert not self.closed
        self.stats_discarded = True

    def close(self):
        self.closed = True


class _Store:
    def __init__(self):
        self.on_gpu = set()
        self.caches = []
        self.resume_ok = True

    def create_kv_cache(self, scope, tokens):
        cache = _Cache(self, tokens)
        self.caches.append(cache)
        return cache


def _manager(store, **overrides):
    fields = dict(
        tokens_per_block=TOKENS_PER_BLOCK,
        enable_block_reuse=True,
        is_estimating_kv_cache=False,
        has_cache_tier_below_gpu=True,
        has_remote_cache_level=False,
        num_locality_domains=1,
        enable_kv_pool_rebalance=False,
        kv_cache_map={},
        impl=SimpleNamespace(create_kv_cache=store.create_kv_cache, cache_tier_list=CACHE_TIERS),
        get_cache_bytes_per_token=lambda: BYTES_PER_TOKEN,
        context_reuse_lookup=lambda request: ("scope", request.tokens),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _request(request_id, num_tokens, *, generating=False):
    first = request_id * 100_000
    return SimpleNamespace(
        py_request_id=request_id,
        tokens=list(range(first, first + num_tokens)),
        is_dummy=False,
        is_context_init_state=not generating,
        is_first_context_chunk=not generating,
        is_generation_in_progress_state=generating,
        is_generation_to_complete_state=False,
    )


def _dist(peers=()):
    def tp_allgather(payload, small_payload=False):
        return [payload] + [peer(payload) for peer in peers]

    return SimpleNamespace(
        rank=0,
        tp_size=1 + len(peers),
        pp_size=1,
        cp_size=1,
        tp_allgather=mock.Mock(side_effect=tp_allgather),
    )


def _onboarder(manager, dist=None):
    onboarder = apo.create_async_prefix_onboarder(
        manager, dist or _dist(), enable_attention_dp=False
    )
    assert isinstance(onboarder, apo.AsyncPrefixOnboarder)
    return onboarder


def _is_held(request):
    return getattr(request, apo.HOLD_ATTRIBUTE, False)


@pytest.fixture(autouse=True)
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=SIDE_STREAM))
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(_Event, "ready_after", 0)
    monkeypatch.setattr(_Event, "elapsed_ms", 4.0)


def _step(onboarder, active_requests):
    """One executor iteration: the scheduling pass, then the sampling hook."""
    onboarder.before_schedule(active_requests)
    onboarder.after_sample()


@pytest.mark.parametrize(
    "overrides, kwargs, reason",
    [
        ({"enable_block_reuse": False}, {}, "block reuse is off"),
        ({"has_cache_tier_below_gpu": False}, {}, "no host or disk tier"),
        ({"has_remote_cache_level": True}, {}, "remote cache level"),
        ({"num_locality_domains": 2}, {}, "locality domains"),
        ({"enable_kv_pool_rebalance": True}, {}, "KV pool rebalance"),
        ({}, {"enable_attention_dp": True}, "attention data parallelism"),
        ({}, {"pp_size": 2}, "pipeline or context parallelism"),
        ({}, {"cp_size": 2}, "pipeline or context parallelism"),
    ],
)
def test_unsupported_setups_get_no_onboarder(overrides, kwargs, reason):
    dist = _dist()
    dist.pp_size = kwargs.get("pp_size", 1)
    dist.cp_size = kwargs.get("cp_size", 1)
    with mock.patch.object(apo.logger, "warning") as warning:
        onboarder = apo.create_async_prefix_onboarder(
            _manager(_Store(), **overrides),
            dist,
            enable_attention_dp=kwargs.get("enable_attention_dp", False),
        )
    assert onboarder is None
    assert reason in warning.call_args.args[0]


def test_estimation_run_gets_no_onboarder_and_no_warning():
    with mock.patch.object(apo.logger, "warning") as warning:
        onboarder = apo.create_async_prefix_onboarder(
            _manager(_Store(), is_estimating_kv_cache=True), _dist(), enable_attention_dp=False
        )
    assert onboarder is None
    warning.assert_not_called()


def test_only_levels_outside_gpu_memory_count_as_below_the_gpu():
    tiers = [apo.CacheTier.GPU_MEM, apo.CacheTier.GPU_MEM, apo.CacheTier.HOST_MEM]
    store = _Store()
    manager = _manager(store, impl=SimpleNamespace(create_kv_cache=None, cache_tier_list=tiers))
    onboarder = _onboarder(manager)
    assert onboarder._tokens_below_gpu(SimpleNamespace(cached_tokens_by_level=[5, 7, 11])) == 11


def test_held_request_is_staged_in_growing_chunks_then_released():
    store = _Store()
    generating, waiting = _request(1, 64, generating=True), _request(2, 1000)
    onboarder = _onboarder(_manager(store))
    active = [generating, waiting]

    onboarder.before_schedule(active)
    assert _is_held(waiting) and onboarder.held_request_ids == [2]
    staging = onboarder._held[2]
    assert staging.chunk_tokens == 256  # FIRST_CHUNK_BYTES / BYTES_PER_TOKEN, whole blocks

    staged = []
    for _ in range(20):
        onboarder.after_sample()
        if staging.cache is not None:
            staged.append(len(staging.cache.tokens))
        onboarder.before_schedule(active)
        if not onboarder.held_request_ids:
            break
    assert not onboarder.held_request_ids and not _is_held(waiting)
    assert onboarder.stats["released_copied"] == 1
    # Each chunk covers the previous one and more, on block boundaries, up to the whole prefix.
    assert staged == sorted(staged) and staged[-1] == 1000
    assert all(length % TOKENS_PER_BLOCK == 0 for length in staged[:-1])
    # Staging caches resume on the side stream only, drop their stats, and are all closed.
    resumed = [cache for cache in store.caches if cache.resumed_on is not None]
    assert resumed and all(cache.resumed_on == SIDE_STREAM for cache in resumed)
    assert all(cache.cuda_stream == SIDE_STREAM for cache in resumed)
    assert all(cache.closed and cache.stats_discarded for cache in store.caches)
    assert store.on_gpu.issuperset(waiting.tokens)


def test_next_chunk_waits_for_the_previous_copy(monkeypatch):
    monkeypatch.setattr(_Event, "ready_after", 3)  # each copy ends on the 4th query
    active = [_request(1, 64, generating=True), _request(2, 1000)]
    onboarder = _onboarder(_manager(_Store()))
    _step(onboarder, active)
    staging = onboarder._held[2]
    assert staging.chunks == 1
    for _ in range(3):
        _step(onboarder, active)
        assert staging.chunks == 1  # the copy is not done: no second chunk
    _step(onboarder, active)
    assert staging.chunks == 2


def test_chunk_size_follows_the_measured_copy_time(monkeypatch):
    monkeypatch.setattr(_Event, "elapsed_ms", 32.0)  # 4x the 8 ms target: 4x smaller chunks
    active = [_request(1, 64, generating=True), _request(2, 4000)]
    onboarder = _onboarder(_manager(_Store()))
    _step(onboarder, active)
    onboarder.before_schedule(active)
    staging = onboarder._held[2]
    assert staging.last_copy_ms == 32.0
    assert staging.chunk_tokens == 64


def test_without_the_sampling_hook_the_next_pass_starts_the_chunk():
    # The executor loops without the overlap scheduler call only before_schedule.
    active = [_request(1, 64, generating=True), _request(2, 1000)]
    onboarder = _onboarder(_manager(_Store()))
    onboarder.before_schedule(active)
    assert onboarder._held[2].chunks == 0
    onboarder.before_schedule(active)
    assert onboarder._held[2].chunks == 1


def test_no_hold_below_the_minimum_or_without_generation():
    small = _request(2, 100)  # 100 MiB below the GPU tier
    onboarder = _onboarder(_manager(_Store()))
    onboarder.before_schedule([_request(1, 64, generating=True), small])
    assert not onboarder.held_request_ids and not _is_held(small)

    alone = _request(3, 1000)  # nothing generates: the request is admitted at once
    onboarder = _onboarder(_manager(_Store()))
    onboarder.before_schedule([alone])
    assert not onboarder.held_request_ids and onboarder.stats["probed_no_hold"] == 1


def test_prefix_already_on_the_gpu_is_not_held():
    store = _Store()
    waiting = _request(2, 1000)
    store.on_gpu.update(waiting.tokens)
    onboarder = _onboarder(_manager(store))
    onboarder.before_schedule([_request(1, 64, generating=True), waiting])
    assert not onboarder.held_request_ids
    assert all(cache.resumed_on is None and cache.closed for cache in store.caches)


def test_request_without_a_lookup_is_not_held():
    manager = _manager(_Store(), context_reuse_lookup=lambda request: None)
    onboarder = _onboarder(manager)
    onboarder.before_schedule([_request(1, 64, generating=True), _request(2, 1000)])
    assert not onboarder.held_request_ids


def test_release_paths(monkeypatch):
    generating = _request(1, 64, generating=True)

    # A held request that leaves the active set is dropped and its staging cache closed.
    waiting = _request(2, 1000)
    onboarder = _onboarder(_manager(_Store()))
    _step(onboarder, [generating, waiting])
    staging_cache = onboarder._held[2].cache
    onboarder.before_schedule([generating])
    assert not onboarder.held_request_ids and staging_cache.closed
    assert onboarder.stats["released_left"] == 1

    # When generation ends, the hold ends.
    waiting = _request(3, 1000)
    onboarder = _onboarder(_manager(_Store()))
    _step(onboarder, [generating, waiting])
    onboarder.before_schedule([waiting])
    assert onboarder.stats["released_no_generation"] == 1 and not _is_held(waiting)

    # The hold is bounded.
    monkeypatch.setattr(apo, "MAX_HOLD_PASSES", 2)
    monkeypatch.setattr(_Event, "ready_after", 10**6)  # the copies never end
    waiting = _request(4, 1000)
    onboarder = _onboarder(_manager(_Store()))
    for _ in range(3):
        _step(onboarder, [generating, waiting])
    assert onboarder.stats["released_max_hold"] == 1 and not _is_held(waiting)

    # A refused resume hands the request to the normal admission.
    monkeypatch.setattr(_Event, "ready_after", 0)
    store = _Store()
    store.resume_ok = False
    waiting = _request(5, 1000)
    onboarder = _onboarder(_manager(store))
    _step(onboarder, [generating, waiting])
    onboarder.before_schedule([generating, waiting])
    assert onboarder.stats["resume_refused"] == 1
    assert onboarder.stats["released_not_staged"] == 1 and not _is_held(waiting)
    assert all(cache.closed for cache in store.caches)


def test_close_releases_every_hold():
    store = _Store()
    waiting = _request(2, 1000)
    onboarder = _onboarder(_manager(store))
    _step(onboarder, [_request(1, 64, generating=True), waiting])
    onboarder.close()
    assert not onboarder.held_request_ids and not _is_held(waiting)
    assert onboarder.stats["released_closed"] == 1
    assert all(cache.closed for cache in store.caches)


def test_ranks_agree_on_hold_and_progress():
    # The peer wants a hold that this rank does not (only there is the prefix below the
    # GPU), and its copies end later. This rank holds as well, starts no further chunk
    # while the peer copies, and releases together with the peer.
    peer_done = {"value": 0}

    def peer(payload):
        want, progress = payload
        return [[1] * len(want), [[peer_done["value"], 0, 1, 8.0] for _ in progress]]

    store = _Store()
    waiting = _request(2, 1000)
    store.on_gpu.update(waiting.tokens)  # nothing to stage on this rank
    active = [_request(1, 64, generating=True), waiting]
    onboarder = _onboarder(_manager(store), _dist(peers=[peer]))
    onboarder.before_schedule(active)
    assert _is_held(waiting) and onboarder.held_request_ids == [2]
    for _ in range(10):
        _step(onboarder, active)
    assert onboarder.held_request_ids == [2]  # the peer is still copying
    assert onboarder._held[2].chunks == 1  # and no further chunk starts meanwhile
    peer_done["value"] = 1
    for _ in range(10):
        _step(onboarder, active)
        if not onboarder.held_request_ids:
            break
    assert not onboarder.held_request_ids and not _is_held(waiting)
    assert onboarder.stats["released_copied"] == 1
    # This rank found its prefix on the GPU and resumed nothing.
    assert onboarder.stats["chunks_issued"] == 0
    assert all(cache.resumed_on is None for cache in store.caches)


def test_a_failure_on_any_rank_releases_on_every_rank():
    def peer(payload):
        want, progress = payload
        # The peer refused its resume; it is done and has nothing left to stage.
        return [want, [[1, 1, 1, 0.0] for _ in progress]]

    waiting = _request(2, 1000)
    active = [_request(1, 64, generating=True), waiting]
    onboarder = _onboarder(_manager(_Store()), _dist(peers=[peer]))
    _step(onboarder, active)
    onboarder.before_schedule(active)
    assert onboarder.stats["released_not_staged"] == 1 and not _is_held(waiting)


def test_rank_without_a_prefix_waits_for_the_others():
    # Only the peer has a prefix to stage; this rank holds with nothing to copy and
    # releases only when the peer has staged its whole prefix.
    peer_complete = {"value": 0}

    def peer(payload):
        want, progress = payload
        return [[1] * len(want), [[1, 0, peer_complete["value"], 8.0] for _ in progress]]

    manager = _manager(_Store(), context_reuse_lookup=lambda request: None)
    waiting = _request(2, 1000)
    active = [_request(1, 64, generating=True), waiting]
    onboarder = _onboarder(manager, _dist(peers=[peer]))
    for _ in range(5):
        _step(onboarder, active)
    assert onboarder.held_request_ids == [2] and onboarder._held[2].chunks >= 2
    peer_complete["value"] = 1
    _step(onboarder, active)
    assert not onboarder.held_request_ids and onboarder.stats["released_copied"] == 1


def test_manager_lookup_matches_the_admission_claim(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    manager = KVCacheManagerV2.__new__(KVCacheManagerV2)
    manager.enable_block_reuse = True
    manager.kv_cache_map = {}
    manager.kv_connector_manager = None
    manager.is_draft = False
    manager.tokens_per_block = TOKENS_PER_BLOCK
    claims = []

    def context_reuse_tokens(request, reuse_limit=None):
        claims.append(reuse_limit)
        return request.tokens

    monkeypatch.setattr(manager, "_context_reuse_tokens", context_reuse_tokens)
    request = SimpleNamespace(
        py_request_id=2,
        tokens=list(range(100)),
        lora_task_id=None,
        cache_salt="salt",
        is_dummy=False,
        py_prompt_logprobs=None,
    )
    scope, tokens = manager.context_reuse_lookup(request)
    assert tokens == request.tokens and claims == [None]
    assert scope.salt == "salt"

    request.tokens = list(range(TOKENS_PER_BLOCK - 1))  # shorter than one block
    assert manager.context_reuse_lookup(request) is None
    request.tokens = list(range(100))
    manager.kv_cache_map = {2: object()}  # already holds a cache
    assert manager.context_reuse_lookup(request) is None
    manager.kv_cache_map = {}
    manager.enable_block_reuse = False
    assert manager.context_reuse_lookup(request) is None
