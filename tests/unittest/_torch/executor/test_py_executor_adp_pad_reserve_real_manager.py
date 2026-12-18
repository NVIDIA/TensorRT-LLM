# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP padding reserve against a *real* KVCacheManagerV2 (every liveness fix shows it
ENGAGES as the pool fills; the reserve is permanent).

The test_py_executor stub executor, with a real sliding-window + full-attention manager (host_cache_size 0, small pool),
a real SeqSlotManager and the real ResourceManager around them. The rank's empty batch is padded:

* pool full: with the reserve, the real dummy allocation fails and the pad uses the reserve, so ``_can_queue`` would not
  veto the fleet; without it the batch stays empty -- the fleet-wide veto;
* pool full AND the IndexMapper saturated: six consecutive pads, alternately committed (sequence slot prepared,
  ``_update_request_states_tp`` terminates the dummy, ``update_resources`` runs on the batch as the overlap loop does)
  and rolled back (``_finalize_adp_dummy_allocation(False)``), each carry the reserve; its KV cache object, capacity,
  free pages and free IndexMapper slots never change and every use gives its sequence slot back. Without the reserve,
  every one of those pads is empty.

It also shows that the capacity pre-check reads total capacity, not free pages (it passes on the full pool), so the
failure surfaces only at the real allocation. Allocates real KV cache pools.
"""

import gc
import importlib.util
import types
from collections import OrderedDict
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import GPU_LEVEL, KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType
MAX_SEQ = 512
PROMPT = 480
SMALL_PROMPT = 16
DRAFT = 7  # the served DFlash max_draft_len
RESERVE = pe.ADP_PAD_RESERVE_REQUEST_ID
DUMMY = pe.ATTENTION_DP_DUMMY_REQUEST_ID

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

_spec = importlib.util.spec_from_file_location(
    "_tpe_stub_rm", Path(__file__).with_name("test_py_executor.py")
)
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "1")  # the reserve on (unset: off)


def _make_manager(max_batch_size):
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    return KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=2048,
            enable_block_reuse=False,
            host_cache_size=0,
            max_attention_window=[64, MAX_SEQ],
        ),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=MAX_SEQ,
        max_batch_size=max_batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF,
        vocab_size=32000,
    )


def _close(mgr):
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def manager():
    mgr = _make_manager(256)
    yield mgr
    _close(mgr)


@pytest.fixture
def small_manager():
    """Few IndexMapper slots, so the slots can be saturated while pages remain to fill."""
    mgr = _make_manager(8)
    yield mgr
    _close(mgr)


def free_pages(mgr):
    return min(stat.available for stat in mgr._get_storage_statistics(GPU_LEVEL))


def rank_with(mgr, draft=0):
    stub = _tpe._StubADPExecutor()
    stub.kv_cache_manager = mgr
    stub.max_total_draft_tokens = draft
    for helper in (
        "_count_schedulable_active_requests",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
        "_terminate_request",
    ):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    stub._is_kv_manager_v2 = True
    stub.seq_slot_manager = SeqSlotManager(16)
    stub.resource_manager = ResourceManager(
        OrderedDict(
            [
                (ResourceManagerType.SEQ_SLOT_MANAGER, stub.seq_slot_manager),
                (ResourceManagerType.KV_CACHE_MANAGER, mgr),
            ]
        )
    )
    stub.inflight_req_ids = Mock()
    stub.disable_overlap_scheduler = False
    stub.active_requests = [
        _tpe._make_adp_request(_tpe._STATE_GENERATION_IN_PROGRESS, request_id=7)
    ]
    stub.expected_num_active_requests = 1
    return stub


def _gen_init(rid, prompt):
    req = LlmRequest(
        request_id=rid,
        max_new_tokens=8,
        input_tokens=list(range(prompt)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    req.state = LlmRequestState.DISAGG_GENERATION_INIT
    return req


def _grow_until_full(mgr, held):
    """Grow the admitted requests a token at a time (``try_allocate_generation``) until fewer free pages remain than
    even a 1-token dummy needs (one per life cycle)."""
    for req in held:
        for _ in range(
            MAX_SEQ - req.prompt_len - 16
        ):  # stay below max_seq_len (the page index buffer's length)
            if free_pages(mgr) < 2 or not mgr.try_allocate_generation(req):
                break
        if free_pages(mgr) < 2:
            break


def fill(mgr):
    """Admit 480-token generation-init requests until one no longer fits (pages, well below the IndexMapper slot limit),
    then grow them until the pool is full."""
    held = []
    for rid in range(100, 400):
        req = _gen_init(rid, PROMPT)
        if not mgr.prepare_disagg_gen_init(req):
            mgr.free_resources(req)
            break
        held.append(req)
    _grow_until_full(mgr, held)
    return held


def fill_and_saturate(mgr):
    """Admit small generation-init requests until admission stops, grow them until the pool is full, then take every
    IndexMapper slot left with caches that hold a slot but no pages (a disaggregated transfer not yet resumed)."""
    held = []
    for rid in range(100, 400):
        req = _gen_init(rid, SMALL_PROMPT)
        if not mgr.prepare_disagg_gen_init(req):
            mgr.free_resources(req)
            break
        held.append(req)
    _grow_until_full(mgr, held)
    parked = []
    for rid in range(400, 700):
        if mgr.index_mapper.num_free_slots() == 0:
            break
        req = _gen_init(rid, SMALL_PROMPT)
        assert mgr._create_kv_cache(req.py_request_id, req.lora_task_id, None) is not None
        parked.append(req)
    return held, parked


def stock_dummy(mgr, draft):
    return mgr.add_dummy_requests(
        request_ids=[DUMMY],
        token_nums=None,
        is_gen=True,
        prepare_resource=True,
        max_num_draft_tokens=draft,
    )


def commit(stub, scheduled):
    """The committed pass, as the executor loop runs it (no model): resources prepared, request states updated (the
    dummy, last in active_requests, is terminated), then the batch's ``update_resources`` (overlap loop: one iteration
    later, after the termination)."""
    PyExecutor._finalize_adp_dummy_allocation(stub, True)
    stub.seq_slot_manager.prepare_resources(scheduled)
    stub.kv_cache_manager.prepare_resources(scheduled)
    use = scheduled.generation_requests[0]
    assert use.py_seq_slot is not None
    PyExecutor._update_request_states_tp(stub, scheduled)
    assert use not in stub.active_requests
    stub.kv_cache_manager.update_resources(scheduled)


def test_with_the_reserve_a_full_rank_still_pads(manager):
    stub = rank_with(manager)
    PyExecutor._acquire_adp_pad_reserve(stub)
    reserve = stub._adp_pad_reserve
    assert reserve is not None
    held = fill(manager)
    assert len(held) >= 2 and free_pages(manager) < 2  # not even a 1-token dummy fits
    assert stub._has_adp_dummy_kv_capacity(None)  # the pre-check reads capacity, not free pages
    assert not stock_dummy(manager, 0)
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert (
        scheduled.batch_size == 1 and scheduled.generation_requests[0].py_request_id == RESERVE
    )  # no veto
    PyExecutor._finalize_adp_dummy_allocation(stub, False)  # if the fleet still could not queue ...
    assert (
        stub._adp_pad_reserve is reserve and RESERVE in manager.kv_cache_map
    )  # ... the reserve stays held
    again = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(stub, again)
    assert again.batch_size == 1
    for req in held:
        manager.free_resources(req)


def test_without_the_reserve_a_full_rank_cannot_pad(manager, monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    stub = rank_with(manager)
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert getattr(stub, "_adp_pad_reserve", None) is None
    held = fill(manager)
    scheduled = ScheduledRequests()

    PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)

    assert scheduled.batch_size == 0  # the empty batch that vetoes the fleet in _can_queue
    for req in held:
        manager.free_resources(req)


def _saturated_passes(mgr, stub):
    held, parked = fill_and_saturate(mgr)
    assert len(held) >= 2 and free_pages(mgr) < 2, (len(held), free_pages(mgr))
    assert mgr.index_mapper.num_free_slots() == 0
    assert not stock_dummy(mgr, DRAFT)  # the pad's own allocation cannot succeed
    before = (free_pages(mgr), mgr.index_mapper.num_free_slots())
    for n in range(6):
        scheduled = ScheduledRequests()
        PyExecutor._pad_empty_attention_dp_batch(stub, scheduled)
        if scheduled.batch_size:
            if n % 2 == 0:
                commit(stub, scheduled)
            else:
                PyExecutor._finalize_adp_dummy_allocation(stub, False)
        yield n, scheduled, before
    for req in held + parked:
        mgr.free_resources(req)


def test_a_full_saturated_rank_pads_on_consecutive_passes_with_the_permanent_reserve(small_manager):
    stub = rank_with(small_manager, draft=DRAFT)
    PyExecutor._acquire_adp_pad_reserve(stub)
    assert stub._adp_pad_reserve is not None
    kv_cache = small_manager.kv_cache_map[RESERVE]
    capacity = kv_cache.capacity
    seen = []
    for n, scheduled, (pages, slots) in _saturated_passes(small_manager, stub):
        assert scheduled.batch_size == 1, n
        use = scheduled.generation_requests[0]
        assert use.py_request_id == RESERVE and use.py_from_adp_pad_reserve is True
        assert (
            small_manager.kv_cache_map[RESERVE] is kv_cache and kv_cache.is_active
        )  # the same cache, kept
        assert kv_cache.capacity == capacity, (n, kv_cache.capacity, capacity)
        assert (
            free_pages(small_manager) == pages
            and small_manager.index_mapper.num_free_slots() == slots == 0
        )
        assert (
            RESERVE not in stub.seq_slot_manager.slot_manager.slot_mapping
        )  # the use's slot is given back
        assert stub._adp_pad_reserve_in_use is False and use not in stub.active_requests
        seen.append(use)
    assert len(seen) == 6 and len({id(use) for use in seen}) == 6  # a fresh request per use


def test_without_the_reserve_a_full_saturated_rank_never_pads(small_manager, monkeypatch):
    monkeypatch.setenv(pe.ADP_PAD_RESERVE_ENV, "0")
    stub = rank_with(small_manager, draft=DRAFT)
    PyExecutor._acquire_adp_pad_reserve(stub)
    for n, scheduled, _ in _saturated_passes(small_manager, stub):
        assert scheduled.batch_size == 0, n
