# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheManagerV2 draft-manager opt-ins and guards.

- ``try_allocate_draft_context`` resizes a hinted windowed draft mirror in two steps (history, then growth).
- ``skip_unchanged_draft_block_offsets`` skips an unchanged block-table upload; guarded copies
  leave the destination equal to always copying.
- A terminated attention-DP dummy never resizes a newer dummy's draft mirror (same request id).
"""

import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.bindings.internal.batch_manager import CacheType


class _Cache:
    def __init__(self, capacity, history_length):
        self.capacity = capacity
        self.history_length = history_length
        self.calls = []

    def resize(self, capacity, history_length=None):
        self.calls.append((capacity, history_length))
        self.capacity = capacity
        if history_length is not None:
            self.history_length = history_length
        return True


class _Req:
    py_request_id = 3
    context_current_position = 64
    context_chunk_size = 32
    is_last_context_chunk = False
    is_disagg_generation_init_state = False
    is_dummy_request = False
    py_draft_tokens = None
    py_draft_ctx_pre_resize_cap = None
    use_draft_model = False

    def set_use_draft_model(self, value: bool) -> None:
        self.use_draft_model = value


def _draft_manager(draft_pool_fixes, cache, *, is_dflash_draft: bool = True, windowed: bool = True):
    manager = object.__new__(kvm.KVCacheManagerV2)
    manager.is_draft = True
    manager.kv_cache_map = {_Req.py_request_id: cache}
    manager._resume_and_restore = lambda request_id, kv_cache: True
    manager._mirror_draft_kv_cache = lambda req: manager.kv_cache_map.get(req.py_request_id)
    manager.num_extra_kv_tokens = 0
    manager._draft_pool_fixes = draft_pool_fixes
    manager._mirror_uses_draft_view = False
    manager._is_dflash_draft = is_dflash_draft
    manager._has_windowed_layer_groups = windowed
    manager._allocated_draft_lens = {}
    return manager


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_pool_fixes", [False, True])
def test_draft_context_resize_follows_the_manager_opt_in(draft_pool_fixes):
    cache = _Cache(capacity=64, history_length=0)
    manager = _draft_manager(draft_pool_fixes, cache)
    assert manager.try_allocate_draft_context(_Req(), 32)
    # Windowed admission commits history first, then grows, so peak matches idle-pool checks.
    assert cache.calls == [(64, 64), (96, 64)]

    # Full-attention mirrors have no stale window pages and take a single resize.
    full_cache = _Cache(capacity=64, history_length=0)
    full_manager = _draft_manager(draft_pool_fixes, full_cache, windowed=False)
    assert full_manager.try_allocate_draft_context(_Req(), 32)
    assert full_cache.calls == [(96, 64)]


@pytest.mark.cpu_only
def test_draft_context_resize_omits_history_hint_for_non_dflash_first_seen_past_zero() -> None:
    cache = _Cache(capacity=0, history_length=0)
    manager = _draft_manager(False, cache, is_dflash_draft=False)
    req = _Req()
    assert manager.try_allocate_draft_context(req, 32)
    assert cache.calls == [(96, None)]
    assert req.py_draft_ctx_pre_resize_cap == 0

    # Preparation after scheduler growth must consult py_draft_ctx_pre_resize_cap
    # so the mirror keeps history_length=0 instead of advancing it to 64.
    batch = SimpleNamespace(
        context_requests=[req],
        generation_requests=[],
        all_requests=lambda: [req],
    )
    manager._prepare_draft_resources(batch)
    assert cache.capacity == 96
    assert cache.history_length == 0


DUMMY_ID = 2**64 - 2
MAX_DRAFT = 7


class _KvCache:
    """Records resizes; the guard must not issue any."""

    def __init__(self) -> None:
        self.capacity = 0
        self.history_length = 0
        self.is_active = True
        self.resizes = []

    def resize(self, capacity=None, history_length=None) -> bool:
        self.resizes.append((capacity, history_length))
        return True


@pytest.mark.cpu_only
def test_terminated_adp_dummy_never_resizes_a_newer_dummys_cache():
    draft = KVCacheManagerV2.__new__(KVCacheManagerV2)
    draft.kv_cache_type = CacheType.SELF
    draft.is_draft = True
    mirror = _KvCache()
    draft.kv_cache_map = {DUMMY_ID: mirror}
    draft._inflight_draft_lens = {DUMMY_ID: [MAX_DRAFT]}
    draft._allocated_draft_lens = {DUMMY_ID: MAX_DRAFT}

    terminated = SimpleNamespace(
        py_request_id=DUMMY_ID,
        is_attention_dp_dummy=True,
        state=LlmRequestState.GENERATION_COMPLETE,
    )
    draft.update_resources(SimpleNamespace(generation_requests=[terminated], context_requests=[]))

    assert mirror.resizes == []
    # The newer dummy's own step bookkeeping is left for its own update.
    assert draft._inflight_draft_lens == {DUMMY_ID: [MAX_DRAFT]}
    assert draft._allocated_draft_lens == {DUMMY_ID: MAX_DRAFT}


POOLS, CAPACITY, WIDTH = 2, 6, 16


def _manager(pin: bool = False) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.host_kv_cache_block_offsets = torch.zeros(
        POOLS, CAPACITY, 2, WIDTH, dtype=torch.int32, pin_memory=pin
    )
    manager.host_kv_cache_block_offsets[:, :, 0, :] = torch.arange(
        CAPACITY * WIDTH, dtype=torch.int32
    ).view(CAPACITY, WIDTH)
    manager.skip_unchanged_draft_block_offsets = True
    return manager


def _rows(*rows: int) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the in-tree block-offset copy op")
@pytest.mark.parametrize("patch", [False, True])
@pytest.mark.parametrize("seed", [0])
def test_guarded_copies_leave_the_bytes_of_always_copying(seed, patch):
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    rng = random.Random(seed)
    manager = _manager(pin=True)
    host = manager.host_kv_cache_block_offsets
    scales = torch.tensor([2, 3], dtype=torch.int32, pin_memory=True)
    offsets = torch.tensor([1, 5], dtype=torch.int32, pin_memory=True)
    manager.patch_unchanged_draft_block_offsets = patch
    manager.index_scales = scales
    manager.kv_offset = offsets
    manager._stream = torch.cuda.current_stream()
    guarded = torch.full((POOLS, CAPACITY, 2, WIDTH), -1, dtype=torch.int32, device="cuda")
    reference = guarded.clone()
    stream = torch.cuda.current_stream().cuda_stream
    rows = [1, 3]
    skips = 0
    for step in range(400 if patch else 200):
        event = rng.random()
        if event < 0.15:
            # Both valid -> BAD_PAGE_INDEX (-1) and BAD_PAGE_INDEX -> valid transitions occur.
            host[rng.randrange(POOLS), rng.choice(rows), 0, rng.randrange(WIDTH)] = rng.choice(
                [-1, rng.randrange(1000)]
            )
        elif event < 0.25:
            host[rng.randrange(POOLS), rng.randrange(CAPACITY), 1, rng.randrange(WIDTH)] = (
                rng.randrange(1000)
            )
        elif event < 0.30:
            rows = rng.sample(range(CAPACITY), rng.randint(1, 3))
        num_contexts = 1 if rng.random() < 0.05 else 0
        copy_idx = torch.tensor(rows, dtype=torch.int32, pin_memory=True)
        copy_batch_block_offsets_to_device(host, reference, copy_idx, scales, offsets, stream)
        if manager._block_offsets_unchanged(guarded, copy_idx, num_contexts):
            skips += 1
        else:
            copy_batch_block_offsets_to_device(host, guarded, copy_idx, scales, offsets, stream)
        torch.cuda.synchronize()
        assert torch.equal(guarded, reference), f"seed {seed} step {step}"
    assert skips > 50
    if patch:
        # The pinned staging ring wrapped around.
        assert manager.block_offset_patches > manager.BLOCK_OFFSET_PATCH_SLOTS
