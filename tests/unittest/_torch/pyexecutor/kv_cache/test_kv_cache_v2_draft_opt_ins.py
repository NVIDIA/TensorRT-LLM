# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KVCacheManagerV2 draft-manager opt-ins and guards.

- ``draft_pool_fixes`` resizes a windowed draft mirror in two steps (history, then growth).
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


def _draft_manager(draft_pool_fixes, cache):
    manager = object.__new__(kvm.KVCacheManagerV2)
    manager.is_draft = True
    manager.kv_cache_map = {_Req.py_request_id: cache}
    manager._resume_and_restore = lambda request_id, kv_cache: True
    manager.num_extra_kv_tokens = 0
    manager._draft_pool_fixes = draft_pool_fixes
    return manager


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_pool_fixes", [False, True])
def test_draft_context_resize_follows_the_manager_opt_in(draft_pool_fixes):
    cache = _Cache(capacity=64, history_length=0)
    manager = _draft_manager(draft_pool_fixes, cache)
    assert manager.try_allocate_draft_context(_Req(), 32)
    if draft_pool_fixes:
        # History committed first, then the growth.
        assert cache.calls == [(64, 64), (96, 64)]
    else:
        # The previous single resize, no history hint.
        assert cache.calls == [(96, None)]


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


@pytest.mark.cpu_only
@pytest.mark.parametrize("same_stream", [False, True])
def test_patch_block_offsets_synchronizes_distinct_streams(monkeypatch, same_stream):
    import numpy as np

    events = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: "_FakeStream") -> None:
            events.append((f"{self.name}.wait_stream", other.name))

    class _FakeEvent:
        def record(self, stream: _FakeStream) -> None:
            events.append(("event.record", stream.name))

        def synchronize(self) -> None:
            events.append(("event.synchronize",))

    class _StreamCtx:
        def __init__(self, stream: _FakeStream) -> None:
            self.stream = stream

        def __enter__(self) -> None:
            events.append(("enter_stream", self.stream.name))

        def __exit__(self, exc_type, exc, tb) -> None:
            events.append(("exit_stream", self.stream.name))

    manager_stream = _FakeStream("manager")
    current_stream = manager_stream if same_stream else _FakeStream("current")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _StreamCtx(s))
    monkeypatch.setattr(kvm, "prefer_pinned", lambda: False)
    monkeypatch.setattr(kvm, "host_completion_event", lambda _kind: _FakeEvent())

    manager = object.__new__(KVCacheManagerV2)
    manager._stream = manager_stream
    manager.index_scales = torch.tensor([2], dtype=torch.int32)
    manager.kv_offset = torch.tensor([1], dtype=torch.int32)
    manager._block_offset_images = None
    manager._block_offset_patch_ring = None
    manager.block_offset_patches = 0

    dst = torch.zeros((1, 2, 2, 4), dtype=torch.int32)
    orig_copy_ = torch.Tensor.copy_

    def _tracked_copy_(self, src, non_blocking=False):
        events.append(("copy_", non_blocking))
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", _tracked_copy_)

    previous = np.array([[[0, 1, 2, 3], [4, 5, 6, 7]]], dtype=np.int32)
    current = np.array([[[0, 9, 2, 3], [4, 5, 6, 7]]], dtype=np.int32)
    changed = previous != current

    assert manager._patch_block_offsets(
        dst, storage=123, previous=previous, current=current, changed=changed
    )

    if same_stream:
        assert events == [
            ("copy_", True),
            ("event.record", "manager"),
        ]
    else:
        assert events == [
            ("manager.wait_stream", "current"),
            ("enter_stream", "manager"),
            ("copy_", True),
            ("exit_stream", "manager"),
            ("current.wait_stream", "manager"),
            ("event.record", "manager"),
        ]
