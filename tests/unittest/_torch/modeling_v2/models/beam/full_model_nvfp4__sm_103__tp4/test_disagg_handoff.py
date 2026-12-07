# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated handoff of the Beam NVFP4 target with its DFlash 2 drafter.

CUDA checks (one device, no model files): the transfer page table of one ``KVCacheManagerV2``
holding target and draft layers (the draft layers after the target's, in their own pool group);
the V2 scheduler's generation-init admission of both together (the incoming prompt declared as
history, one readiness event, SKIP leaving no active cache when the cache refuses, admission
once capacity frees); and the DFlash worker binding an imported draft-context cursor to a fresh
slot at the first generation step, without a second seed from positions when the draft layers
share the target's cache.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest
import torch
from torch import nn

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

PROMPT = 4097
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
PAGE = 32


#: Target layers 0 (full attention) and 1 (512-token window), then five draft layers 2..6
#: (1024-token window), all FP8 with 2 KV heads of 128: one manager, three lifecycles.
TARGET_WINDOWS = (None, 512)
DRAFT_LAYERS = 5
DRAFT_WINDOW = 1024


def _unified_manager(max_tokens, max_seq_len=2048):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        KVCacheLayerOwner,
        KVCacheLayerSpec,
        KVCacheManagerV2,
        Role,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    def spec(layer_id, owner, window):
        return KVCacheLayerSpec(
            global_layer_id=layer_id,
            owner=owner,
            dtype=DataType.FP8,
            num_kv_heads=2,
            head_dim=128,
            buffer_roles=(Role.KEY, Role.VALUE),
            sliding_window_size=window,
        )

    specs = [
        spec(layer_id, KVCacheLayerOwner.TARGET, window)
        for layer_id, window in enumerate(TARGET_WINDOWS)
    ] + [
        spec(len(TARGET_WINDOWS) + i, KVCacheLayerOwner.DRAFT, DRAFT_WINDOW)
        for i in range(DRAFT_LAYERS)
    ]
    return KVCacheManagerV2(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=True, enable_partial_reuse=False),
        CacheTypeCpp.SELF,
        num_layers=len(TARGET_WINDOWS),
        num_kv_heads=2,
        head_dim=128,
        tokens_per_block=PAGE,
        max_seq_len=max_seq_len,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.FP8,
        is_disagg=True,
        layer_specs=specs,
    )


@cuda
def test_the_transfer_page_table_carries_the_draft_layers_after_the_target():
    from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
        build_page_table_from_manager,
    )

    mgr = _unified_manager(64 * PAGE)
    try:
        num_target = len(TARGET_WINDOWS)
        assert mgr.draft_layer_ids == tuple(range(num_target, num_target + DRAFT_LAYERS))
        assert mgr.get_draft_kv_cache_view() is mgr
        table = build_page_table_from_manager(mgr)
        ids = sorted(ll.global_layer_id for lg in table.layer_groups for ll in lg.local_layers)
        assert ids == list(range(num_target + DRAFT_LAYERS))
        groups = {
            ll.global_layer_id: lg.pool_group_idx
            for lg in table.layer_groups
            for ll in lg.local_layers
        }
        draft_groups = {groups[i] for i in mgr.draft_layer_ids}
        assert len(draft_groups) == 1, "the drafter's uniform window is one lifecycle"
        assert draft_groups.isdisjoint(groups[i] for i in range(num_target))
    finally:
        mgr.shutdown()


def _generation_only_request(rid, prompt_len):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm.bindings import executor as tllme
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    params = tllme.ContextPhaseParams([7], rid + 1000, None, [0] * 7, 0, "tcp://127.0.0.1:1")
    req = LlmRequest(
        request_id=rid,
        max_new_tokens=8,
        input_tokens=[(rid * 131 + j) % 1000 + 1 for j in range(prompt_len)],
        sampling_config=tllme.SamplingConfig(),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=params,
    )
    req.py_disaggregated_params = DisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=rid + 1000,
        ctx_dp_rank=0,
        first_gen_tokens=[7],
        draft_tokens=[0] * 7,
    )
    return req


@cuda
def test_a_generation_init_admits_target_and_draft_layers_together():
    """One admission sizes the request's cache for the target and draft layers, declares the
    incoming prompt once and records one readiness event; a refused request keeps no active
    cache and no event, and is admitted once capacity frees."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        KVCacheV2Scheduler,
        ScheduleAction,
    )
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

    prompt = 600
    pages = -(-prompt // PAGE)
    mgr = _unified_manager(3 * pages * PAGE + PAGE // 2)
    try:
        scheduler = KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=8192,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            enable_recompute_pause=False,
        )
        admitted, refused = [], None
        for rid in range(1, 9):
            req = _generation_only_request(rid, prompt)
            assert req.state == LlmRequestState.DISAGG_GENERATION_INIT
            action, tokens = scheduler._try_schedule_disagg_gen_init(req, None)
            assert tokens == 0
            if action is ScheduleAction.SKIP:
                refused = req
                break
            assert action is ScheduleAction.SCHEDULED
            admitted.append(req)
        assert admitted, "no admission succeeded"
        assert refused is not None, "the cache never refused"
        for req in admitted:
            assert mgr.get_history_length(req) == prompt
            assert mgr.take_disagg_receive_ready(req) is not None
            assert mgr.take_disagg_receive_ready(req) is None
            assert req.context_current_position == 0  # cold: nothing reused
        refused_cache = mgr.kv_cache_map.get(refused.py_request_id)
        assert refused_cache is None or not refused_cache.is_active
        assert mgr.take_disagg_receive_ready(refused) is None
        # Releasing one admitted request makes the refused one admissible.
        mgr.free_resources(admitted[-1])
        action, _ = scheduler._try_schedule_disagg_gen_init(refused, None)
        assert action is ScheduleAction.SCHEDULED
        assert mgr.get_history_length(refused) == prompt
        for req in admitted[:-1] + [refused]:
            mgr.free_resources(req)
    finally:
        mgr.shutdown()


# --------------------------------------------------------------------------- CUDA: DFlash


def _bare_dflash_worker(num_slots):
    from tensorrt_llm._device_copy import DeviceCopyBuffer
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker
    from tensorrt_llm._utils import prefer_pinned

    worker = DFlashWorker.__new__(DFlashWorker)
    nn.Module.__init__(worker)
    worker._ctx_buf_inited = True
    worker._ctx_len = torch.zeros(num_slots + 1, dtype=torch.long, device="cuda")
    worker._ctx_len_host = [0] * (num_slots + 1)
    worker._ctx_base_pages = torch.zeros_like(worker._ctx_len)
    worker._ctx_base_host = [0] * (num_slots + 1)
    worker._ctx_block_tables = torch.zeros((num_slots + 1, 1), dtype=torch.int32, device="cuda")
    worker._free_slots = deque(range(num_slots))
    worker._req_to_slot = {}
    worker._req_ctx_pos = {}
    worker._dummy_slot = num_slots
    worker._graph_dummy_id_floor = 1 << 62
    worker._pending_disagg_imports = {}
    worker._ctx_unified_cache = False
    worker._max_ctx = 1 << 20
    worker._batch_to_slot_buffer = DeviceCopyBuffer(
        torch.zeros(num_slots, dtype=torch.long, device="cuda"), pin_memory=prefer_pinned()
    )
    return worker


@cuda
def test_an_imported_cursor_is_bound_at_the_first_generation_step():
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    worker = _bare_dflash_worker(4)
    worker._ctx_unified_cache = True
    # A slot left over from another request must not leak its length into the import.
    worker._write_ctx_len({0: 123})
    metadata = DFlashSpecMetadata(
        max_num_requests=4,
        max_draft_len=7,
        max_total_draft_tokens=7,
        spec_dec_mode=SpeculativeDecodingMode.DFLASH,
    )
    metadata._dflash_worker = worker
    worker.import_disagg_context(21, PROMPT, PROMPT)
    worker.import_disagg_context(99, 50, 50)
    worker.release_request_state(99)  # released before its first step
    metadata.request_ids = [21, 22]
    metadata.num_generations = 2
    metadata.seq_lens = [8, 8]
    metadata.host_position_ids = torch.tensor(
        list(range(PROMPT, PROMPT + 8)) + list(range(8)), dtype=torch.int32
    )
    metadata.prepare()
    torch.cuda.synchronize()
    imported, plain = worker._req_to_slot[21], worker._req_to_slot[22]
    assert int(worker._ctx_len[imported]) == worker._ctx_len_host[imported] == PROMPT
    assert worker._req_ctx_pos[21] == PROMPT
    assert int(worker._ctx_len[plain]) == worker._ctx_len_host[plain] == 0
    assert 22 not in worker._req_ctx_pos
    assert worker._pending_disagg_imports == {}
    assert worker._batch_to_slot_buffer.tensor.tolist()[:2] == [imported, plain]
    # The context side's export reads the same cursor back.
    assert worker.export_disagg_context(21) == {"draft_ctx_len": PROMPT, "next_position": PROMPT}
    assert worker.export_disagg_context(77) is None
    np.testing.assert_array_equal(worker._ctx_len.cpu().numpy()[[imported, plain]], [PROMPT, 0])


@cuda
def test_shared_draft_cache_seeds_from_the_cursor_once():
    """Draft layers in the target's KV cache manager: a received cursor binds as before and is
    not also seeded from positions; a request without one starts at its first position."""
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    worker = _bare_dflash_worker(4)
    worker._ctx_unified_cache = True
    metadata = DFlashSpecMetadata(
        max_num_requests=4,
        max_draft_len=7,
        max_total_draft_tokens=7,
        spec_dec_mode=SpeculativeDecodingMode.DFLASH,
    )
    metadata._dflash_worker = worker
    worker.import_disagg_context(21, PROMPT, PROMPT)
    metadata.request_ids = [21, 22]
    metadata.num_generations = 2
    metadata.seq_lens = [8, 8]
    # Request 21's first position is not its cursor, so a second (position) seed would show.
    metadata.host_position_ids = torch.tensor(
        list(range(PROMPT + 5, PROMPT + 13)) + list(range(300, 308)), dtype=torch.int32
    )
    metadata.prepare()
    torch.cuda.synchronize()
    imported, plain = worker._req_to_slot[21], worker._req_to_slot[22]
    assert int(worker._ctx_len[imported]) == worker._ctx_len_host[imported] == PROMPT
    assert worker._req_ctx_pos[21] == PROMPT
    assert int(worker._ctx_len[plain]) == worker._ctx_len_host[plain] == 300
    assert worker._pending_disagg_imports == {}
