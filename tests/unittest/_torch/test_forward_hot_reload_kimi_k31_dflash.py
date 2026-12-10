# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Kimi K3.1 Pro Decode + DFlash/DFlash2 forward hot-reload support."""

from __future__ import annotations

import hashlib
import os
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch._experimental.forward_hot_reload import ForwardHotReload
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling import (
    K31DFlashWorker,
    K31TepHybridCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_sampling import (
    DFlash2ProposalStore,
    reset_dflash2_sampling_state,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KDAIntermediateState,
    KDAMtpReplayState,
    KDAReplayState,
)
from tensorrt_llm._torch.modules.kimi_kda.replay_region import KDAReplayRegion
from tensorrt_llm._torch.pyexecutor.device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.forward_hot_reload import DecoderAdapter
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig

pytestmark = pytest.mark.cpu_only


def _device_copy_buffer(tensor: torch.Tensor) -> DeviceCopyBuffer:
    return DeviceCopyBuffer(tensor, site=None, pin_memory=False)


def _make_dflash_worker(cls, *, private_ring: bool = True):
    """Build a DFlashWorker / K31DFlashWorker with CPU tensors mimicking post-warmup state."""
    worker = cls.__new__(cls)
    num_req_slots = 4
    num_slots = num_req_slots + 1
    worker._ctx_buf_inited = True
    worker._dummy_slot = num_req_slots
    worker._req_to_slot = {10: 0, 20: 1}
    worker._req_ctx_pos = {10: 128, 20: 64}
    worker._free_slots = deque([2, 3])
    worker._ctx_len = torch.tensor([128, 64, 0, 0, 5], dtype=torch.long)
    worker._ctx_len_host = [128, 64, 0, 0, 5]
    worker._ctx_base_pages = torch.tensor([2, 1, 0, 0, 3], dtype=torch.long)
    worker._ctx_base_host = [2, 1, 0, 0, 3]
    worker._ctx_len_restore_pending = True
    worker._saved_ctx_len = torch.ones(num_slots, dtype=torch.long)
    worker._saved_ctx_len_host = [1] * num_slots
    worker._saved_req_ctx_pos = {10: 100}
    worker._saved_ctx_base = torch.ones(num_slots, dtype=torch.long)
    worker._saved_ctx_base_host = [1] * num_slots
    worker._kv_rewind_pending = True
    worker._kv_rewind_amount = 3
    worker._kv_rewind_nc = 1
    worker._kv_rewind_bs = 2
    batch_buf = _device_copy_buffer(torch.tensor([0, 1, 2, 3], dtype=torch.long))
    batch_buf.record(torch.tensor([0, 1, 2, 3], dtype=torch.long))
    worker._batch_to_slot_buffer = batch_buf
    worker._ctx_block_tables = torch.full((num_slots, 4), 7, dtype=torch.int32)
    worker._ctx_block_tables_read = torch.full((num_slots, 4), 9, dtype=torch.int32)
    worker._ctx_block_counts = torch.full((num_slots,), 3, dtype=torch.long)
    worker._ctx_k_buf = torch.ones((num_slots, 2, 4), dtype=torch.float32)
    worker._ctx_v_buf = torch.ones((num_slots, 2, 4), dtype=torch.float32)
    if private_ring:
        worker._ctx_kv_buf = torch.full((2, 6, 1, 1, 4, 8), 3.0, dtype=torch.float32)
    else:
        worker._ctx_kv_buf = [
            torch.full((6, 1, 1, 4, 8), 5.0, dtype=torch.float32),
            torch.full((6, 1, 1, 4, 8), 6.0, dtype=torch.float32),
        ]

    if issubclass(cls, K31DFlashWorker):
        # UnifiedDraftCacheWorkerMixin fields
        worker._ctx_position_offset = torch.tensor([16, 32, 0, 0, 4], dtype=torch.long)
        worker._saved_ctx_position_offset = torch.ones(num_slots, dtype=torch.long)
        worker._managed_cache_bindings = {10: object(), 20: object()}
        worker._managed_request_ids = (10, 20)
        worker._managed_snapshot_slots = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        worker._ctx_block_counts_host = [3, 2]
        worker._context_histories = {10: SimpleNamespace(valid_length=128, position=128)}
        worker._context_position_offsets = {10: 16}
        # DFlash2DraftPagesWorkerMixin fields
        worker._draft_page_seeds = [10, 20]
        worker._draft_page_update = object()
        worker._draft_page_histories = {10: (128, 128)}
        # DFlash2 sampling proposal store + arrived request set
        store = DFlash2ProposalStore(num_slots, max_draft_len=4, top_k=8, device="cpu")
        store.candidate_ids.fill_(42)
        store.q.fill_(0.25)
        store.tokens.fill_(99)
        worker._dflash2_proposals = store
        worker._dflash2_proposal_requests = {10, 20}
        # K31DFlashWorker (sm_103__tep) transient side-stream tensor
        worker._k31_ctx_pending = torch.ones((2, 4))
    return worker


def _make_k31_cache_manager(*, live_kv_cache_map: dict):
    """Build a K31TepHybridCacheManager with CPU tensors mimicking post-warmup state."""
    mgr = K31TepHybridCacheManager.__new__(K31TepHybridCacheManager)
    mgr.kv_cache_map = dict(live_kv_cache_map)

    # Recurrent state buffers (SSM + conv + shared-slot KDA replay views)
    ssm_buf = torch.full((4, 2, 4, 4), 2.5, dtype=torch.float32)
    conv_buf = torch.full((4, 8, 3), 1.5, dtype=torch.float32)
    replay_count = torch.tensor([3, 2, 1, 4], dtype=torch.int32)
    replay_k = torch.full((4, 2, 4, 4), 0.75, dtype=torch.float32)
    mgr._recurrent_buffers = {
        (0, "ssm"): ssm_buf,
        (0, "conv"): conv_buf,
        (0, "kda_count"): replay_count,
        (0, "kda_k"): replay_k,
    }
    mgr._steady_state_index_key = ((10, 20), (0, 1), (False, False))
    mgr._host_state_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    state_idx_buf = _device_copy_buffer(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    state_idx_buf.record(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    mgr._state_indices_buffer = state_idx_buf
    mgr._dummy_request_mask_host = torch.tensor([True, False, True, False], dtype=torch.bool)
    dummy_mask_buf = _device_copy_buffer(torch.tensor([True, False, True, False], dtype=torch.bool))
    dummy_mask_buf.record(torch.tensor([True, False, True, False], dtype=torch.bool))
    mgr._dummy_request_mask_buffer = dummy_mask_buf
    mgr._branch_snapshot_points = {10: 64}
    mgr._context_fork_hints = {10: 128}
    mgr._request_id_to_state_index = {10: 0, 20: 1, 999: 2}
    mgr._request_id_to_is_dummy = {10: False, 20: False, 999: True}

    # Speculative KDA replay state (pool-backed, as on K3.1)
    replay_state = KDAReplayState(num_speculative_tokens=4)
    replay_state.prev_num_accepted_tokens = replay_count
    replay_state.pool_layers = [{"kda_k_cache": replay_k}]
    replay_state.seed_on_resume.add(10)
    replay_state.acceptance_pending.add(20)
    replay_state.unseeded_requests.add(10)
    mgr._speculative_state = replay_state
    mgr._kda_replay = replay_state

    # KDAReplayRegion
    region = KDAReplayRegion.__new__(KDAReplayRegion)
    region._last_index_key = ((10, 999), (0, 2))
    region._request_indices = {10: 0, 999: 2}
    region._initialized_requests = {10, 999}
    region._host_indices = torch.tensor([0, 2, 0, 0], dtype=torch.int32)
    region_buf = _device_copy_buffer(torch.tensor([0, 2, 0, 0], dtype=torch.int32))
    region_buf.record(torch.tensor([0, 2, 0, 0], dtype=torch.int32))
    region._indices = region_buf
    mgr._kda_replay_region = region

    # UnifiedDraftCacheMixin state (with overlapping shared-pool views across 2 draft layers)
    mgr._standalone_draft_layer_ids = (60, 61)
    mgr._pending_draft_history = deque([object()])
    mgr.draft_history = {10: SimpleNamespace(valid_length=64, position=64)}
    mgr._draft_dummy_request_ids = {777, 999}
    shared_draft_backing = torch.full((2, 4, 8), 4.0, dtype=torch.float32)
    draft_views = [shared_draft_backing, shared_draft_backing[1:]]
    mgr.get_draft_buffers = lambda idx, kv_layout="HND": draft_views[idx]

    # K31HybridCacheManager transient pass
    mgr._gen_init_pass = object()

    # KimiK3DSAHybridCacheManager indexer K-cache views (overlapping shared pool + separate pool)
    shared_idx_backing = torch.full((3, 16), 9, dtype=torch.uint8)
    separate_idx_backing = torch.full((2, 16), 7, dtype=torch.uint8)
    mgr.indexer_k_cache_pool_per_layer = {
        0: shared_idx_backing,
        1: shared_idx_backing[1:],
        2: separate_idx_backing,
    }
    return mgr, {
        "ssm_buf": ssm_buf,
        "conv_buf": conv_buf,
        "replay_count": replay_count,
        "replay_k": replay_k,
        "shared_draft": shared_draft_backing,
        "shared_idx": shared_idx_backing,
        "separate_idx": separate_idx_backing,
    }


def test_dflash_worker_reset_before_init_clears_transient_flags():
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._ctx_buf_inited = False
    worker._ctx_len_restore_pending = True
    worker._saved_ctx_len = torch.ones(2)
    worker._saved_ctx_len_host = [1, 2]
    worker._saved_req_ctx_pos = {1: 4}
    worker._saved_ctx_base = torch.ones(2)
    worker._saved_ctx_base_host = [1, 2]
    worker._kv_rewind_pending = True
    worker._kv_rewind_amount = 4
    worker._kv_rewind_nc = 1
    worker._kv_rewind_bs = 2

    worker.reset_forward_hot_reload_state()

    assert worker._ctx_len_restore_pending is False
    assert worker._saved_ctx_len is None
    assert worker._saved_ctx_len_host is None
    assert worker._saved_req_ctx_pos is None
    assert worker._saved_ctx_base is None
    assert worker._saved_ctx_base_host is None
    assert worker._kv_rewind_pending is False
    assert worker._kv_rewind_amount is None
    assert worker._kv_rewind_nc is None
    assert worker._kv_rewind_bs is None


def test_dflash_worker_reset_preserves_addresses_and_respects_pool_ownership():
    # Private ring/arena tensor IS zeroed in place.
    worker = _make_dflash_worker(DFlashWorker, private_ring=True)
    ptrs = {
        "ctx_len": worker._ctx_len.data_ptr(),
        "ctx_base_pages": worker._ctx_base_pages.data_ptr(),
        "batch_to_slot": worker._batch_to_slot_buffer.tensor.data_ptr(),
        "block_tables": worker._ctx_block_tables.data_ptr(),
        "block_tables_read": worker._ctx_block_tables_read.data_ptr(),
        "block_counts": worker._ctx_block_counts.data_ptr(),
        "ctx_k": worker._ctx_k_buf.data_ptr(),
        "ctx_v": worker._ctx_v_buf.data_ptr(),
        "ctx_kv": worker._ctx_kv_buf.data_ptr(),
    }

    worker.reset_forward_hot_reload_state()

    assert worker._req_to_slot == {}
    assert worker._req_ctx_pos == {}
    assert list(worker._free_slots) == [0, 1, 2, 3]
    assert torch.equal(worker._ctx_len, torch.zeros_like(worker._ctx_len))
    assert worker._ctx_len_host == [0, 0, 0, 0, 0]
    assert torch.equal(worker._ctx_base_pages, torch.zeros_like(worker._ctx_base_pages))
    assert worker._ctx_base_host == [0, 0, 0, 0, 0]
    assert torch.equal(
        worker._batch_to_slot_buffer.tensor,
        torch.full_like(worker._batch_to_slot_buffer.tensor, worker._dummy_slot),
    )
    assert not worker._batch_to_slot_buffer.matches(torch.tensor([0, 1, 2, 3], dtype=torch.long))
    assert torch.equal(worker._ctx_block_tables, torch.zeros_like(worker._ctx_block_tables))
    assert torch.equal(
        worker._ctx_block_tables_read, torch.zeros_like(worker._ctx_block_tables_read)
    )
    assert torch.equal(worker._ctx_block_counts, torch.zeros_like(worker._ctx_block_counts))
    assert torch.equal(worker._ctx_k_buf, torch.zeros_like(worker._ctx_k_buf))
    assert torch.equal(worker._ctx_v_buf, torch.zeros_like(worker._ctx_v_buf))
    assert torch.equal(worker._ctx_kv_buf, torch.zeros_like(worker._ctx_kv_buf))
    assert worker._ctx_len.data_ptr() == ptrs["ctx_len"]
    assert worker._ctx_base_pages.data_ptr() == ptrs["ctx_base_pages"]
    assert worker._batch_to_slot_buffer.tensor.data_ptr() == ptrs["batch_to_slot"]
    assert worker._ctx_block_tables.data_ptr() == ptrs["block_tables"]
    assert worker._ctx_block_tables_read.data_ptr() == ptrs["block_tables_read"]
    assert worker._ctx_block_counts.data_ptr() == ptrs["block_counts"]
    assert worker._ctx_k_buf.data_ptr() == ptrs["ctx_k"]
    assert worker._ctx_v_buf.data_ptr() == ptrs["ctx_v"]
    assert worker._ctx_kv_buf.data_ptr() == ptrs["ctx_kv"]

    # Borrowed manager pool views (list of tensors) are NOT zeroed by the worker itself.
    borrowed_worker = _make_dflash_worker(DFlashWorker, private_ring=False)
    borrowed_worker.reset_forward_hot_reload_state()
    assert torch.all(borrowed_worker._ctx_kv_buf[0] == 5.0)
    assert torch.all(borrowed_worker._ctx_kv_buf[1] == 6.0)


def test_k31_dflash_worker_full_mro_reset_in_place():
    worker = _make_dflash_worker(K31DFlashWorker, private_ring=True)
    pos_ptr = worker._ctx_position_offset.data_ptr()
    snap_ptr = worker._managed_snapshot_slots.data_ptr()
    prop_cand_ptr = worker._dflash2_proposals.candidate_ids.data_ptr()
    prop_q_ptr = worker._dflash2_proposals.q.data_ptr()
    prop_tok_ptr = worker._dflash2_proposals.tokens.data_ptr()
    ring_ptr = worker._ctx_kv_buf.data_ptr()

    worker.reset_forward_hot_reload_state()

    assert worker._k31_ctx_pending is None
    assert worker._draft_page_seeds == []
    assert worker._draft_page_update is None
    assert worker._draft_page_histories == {}
    assert worker._saved_ctx_position_offset is None
    assert worker._managed_cache_bindings == {}
    assert worker._managed_request_ids == ()
    assert worker._ctx_block_counts_host is None
    assert worker._context_histories == {}
    assert worker._context_position_offsets == {}
    assert worker._dflash2_proposal_requests == set()
    assert torch.equal(worker._ctx_position_offset, torch.zeros_like(worker._ctx_position_offset))
    assert torch.equal(
        worker._managed_snapshot_slots, torch.zeros_like(worker._managed_snapshot_slots)
    )
    assert torch.equal(
        worker._dflash2_proposals.candidate_ids,
        torch.zeros_like(worker._dflash2_proposals.candidate_ids),
    )
    assert torch.equal(worker._dflash2_proposals.q, torch.zeros_like(worker._dflash2_proposals.q))
    assert torch.all(worker._dflash2_proposals.tokens == -1)
    assert torch.equal(worker._ctx_kv_buf, torch.zeros_like(worker._ctx_kv_buf))
    # Every captured buffer address is preserved.
    assert worker._ctx_position_offset.data_ptr() == pos_ptr
    assert worker._managed_snapshot_slots.data_ptr() == snap_ptr
    assert worker._dflash2_proposals.candidate_ids.data_ptr() == prop_cand_ptr
    assert worker._dflash2_proposals.q.data_ptr() == prop_q_ptr
    assert worker._dflash2_proposals.tokens.data_ptr() == prop_tok_ptr
    assert worker._ctx_kv_buf.data_ptr() == ring_ptr

    # Helper is safe on workers without proposal state.
    reset_dflash2_sampling_state(SimpleNamespace())


def test_kda_speculative_state_variants_reset_in_place():
    # KDAIntermediateState
    inter = KDAIntermediateState()
    inter.intermediate_ssm = torch.ones((2, 4))
    inter.intermediate_conv = torch.ones((2, 4))
    inter.intermediate_indices = torch.arange(4, dtype=torch.int32)
    ssm_ptr, conv_ptr = inter.intermediate_ssm.data_ptr(), inter.intermediate_conv.data_ptr()
    inter.reset_forward_hot_reload_state()
    assert torch.equal(inter.intermediate_ssm, torch.zeros((2, 4)))
    assert torch.equal(inter.intermediate_conv, torch.zeros((2, 4)))
    assert torch.equal(inter.intermediate_indices, torch.arange(4, dtype=torch.int32))
    assert inter.intermediate_ssm.data_ptr() == ssm_ptr
    assert inter.intermediate_conv.data_ptr() == conv_ptr

    # Standalone KDAReplayState (pool_layers is None)
    standalone = KDAReplayState(num_speculative_tokens=4)
    standalone.prev_num_accepted_tokens = torch.tensor([1, 2], dtype=torch.int32)
    standalone.kda_conv_q = torch.ones((1, 2, 4))
    standalone.kda_conv_k = torch.ones((1, 2, 4))
    standalone.kda_conv_v = torch.ones((1, 2, 4))
    standalone.kda_k_cache = torch.ones((1, 2, 4))
    standalone.kda_g_cache = torch.ones((1, 2, 4))
    standalone.kda_v_cache = torch.ones((1, 2, 4))
    standalone.kda_beta_cache = torch.ones((1, 2, 4))
    standalone.seed_on_resume.add(1)
    standalone.acceptance_pending.add(2)
    standalone.unseeded_requests.add(3)
    cq_ptr = standalone.kda_conv_q.data_ptr()
    standalone.reset_forward_hot_reload_state()
    assert torch.all(standalone.prev_num_accepted_tokens == 0)
    assert torch.all(standalone.kda_conv_q == 0)
    assert torch.all(standalone.kda_beta_cache == 0)
    assert standalone.kda_conv_q.data_ptr() == cq_ptr
    assert not standalone.seed_on_resume
    assert not standalone.acceptance_pending
    assert not standalone.unseeded_requests

    # KDAMtpReplayState
    mtp = KDAMtpReplayState(num_speculative_tokens=4)
    mtp.prev_num_accepted_tokens = torch.tensor([2, 3], dtype=torch.int32)
    hist_buf = torch.ones((2, 4))
    mtp.pool_layers = [{"kda_mtp_k": hist_buf}]
    mtp.candidate_x = torch.ones((1, 2, 5, 4))
    mtp._work_items = torch.ones((2, 4), dtype=torch.int32)
    cx_ptr, wi_ptr = mtp.candidate_x.data_ptr(), mtp._work_items.data_ptr()
    mtp.reset_forward_hot_reload_state()
    assert torch.all(mtp.prev_num_accepted_tokens == 0)
    assert torch.all(hist_buf == 0)
    assert torch.all(mtp.candidate_x == 0)
    assert torch.all(mtp._work_items == 0)
    assert mtp.candidate_x.data_ptr() == cx_ptr
    assert mtp._work_items.data_ptr() == wi_ptr


def test_k31_hybrid_cache_manager_reset_before_and_after_capture():
    # Phase 1: reset_state() after retire_graphs() -> kv_cache_map is empty.
    mgr, bufs = _make_k31_cache_manager(live_kv_cache_map={})
    ptrs = {k: v.data_ptr() for k, v in bufs.items()}

    mgr.reset_forward_hot_reload_state()

    assert mgr._gen_init_pass is None
    assert mgr._steady_state_index_key is None
    assert mgr._branch_snapshot_points == {}
    assert mgr._context_fork_hints == {}
    assert mgr._request_id_to_state_index == {}
    assert mgr._request_id_to_is_dummy == {}
    assert mgr.draft_history == {}
    assert mgr._draft_dummy_request_ids == set()
    assert len(mgr._pending_draft_history) == 0
    assert mgr._kda_replay_region._last_index_key is None
    assert mgr._kda_replay_region._request_indices == {}
    assert mgr._kda_replay_region._initialized_requests == set()
    assert not mgr._state_indices_buffer.matches(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    assert not mgr._dummy_request_mask_buffer.matches(
        torch.tensor([True, False, True, False], dtype=torch.bool)
    )
    assert not mgr._kda_replay_region._indices.matches(
        torch.tensor([0, 2, 0, 0], dtype=torch.int32)
    )
    assert torch.all(mgr._state_indices_buffer.tensor == 0)
    assert torch.all(~mgr._dummy_request_mask_buffer.tensor)
    assert torch.all(mgr._kda_replay_region._indices.tensor == 0)
    for name, tensor in bufs.items():
        assert torch.all(tensor == 0), name
        assert tensor.data_ptr() == ptrs[name], name

    # Phase 2: reset_captured_state() after warmup_and_capture() -> CUDA-graph padding
    # dummy 999 remains open in kv_cache_map and stays tracked while drained IDs are pruned.
    mgr2, bufs2 = _make_k31_cache_manager(live_kv_cache_map={999: object()})
    mgr2.reset_forward_hot_reload_state()

    assert mgr2._request_id_to_state_index == {999: 2}
    assert mgr2._request_id_to_is_dummy == {999: True}
    assert mgr2._draft_dummy_request_ids == {999}
    assert mgr2.draft_history == {}
    assert mgr2._kda_replay_region._request_indices == {999: 2}
    assert mgr2._kda_replay_region._initialized_requests == {999}
    for name, tensor in bufs2.items():
        assert torch.all(tensor == 0), name


def test_unaudited_mamba_hybrid_manager_still_refused():
    """Plain MambaHybridCacheManagerV2 without Kimi K3/K3.1 reset hook stays refused."""
    assert MambaHybridCacheManagerV2.keeps_recurrent_state is True
    assert not hasattr(MambaHybridCacheManagerV2, "reset_forward_hot_reload_state")
    assert callable(getattr(K31TepHybridCacheManager, "reset_forward_hot_reload_state", None))


def test_k31_dflash2_decoder_adapter_end_to_end_install_and_restore():
    """Full DecoderAdapter + ForwardHotReload install/restore on a K3.1 + DFlash2 executor."""
    events = []
    dflash_cfg = DFlashDecodingConfig(max_draft_len=4, use_rejection_sampling=False)
    kv_manager, kv_bufs = _make_k31_cache_manager(live_kv_cache_map={})
    spec_worker = _make_dflash_worker(K31DFlashWorker, private_ring=True)

    # Keep-cache support cleanly reports recurrent-state pools on K3.1.
    kv_manager.is_draft = False
    kv_manager.mixed_precision_high_layers = ()
    kv_manager.enable_swa_scratch_reuse = False
    kv_manager._sparse_kv_offload = None
    kv_manager._sharing = None
    kv_manager._fhr_keep_cache_scope = None
    assert kv_manager.forward_hot_reload_keep_cache_support() == "recurrent-state pools"

    class FakeK31Core:
        def forward(self, x):
            return x + 1

    core = FakeK31Core()

    class FakeK31VLWrapper:
        def __init__(self):
            self.llm = SimpleNamespace(model=core, spec_worker=spec_worker)

        @property
        def model(self):
            return self.llm.model

        @property
        def spec_worker(self):
            return self.llm.spec_worker

    def fake_warmup(resources):
        events.append("warmup")
        # Simulate warmup writing into pools and worker buffers and keeping a padding dummy open.
        kv_manager.kv_cache_map[999] = object()
        kv_manager._request_id_to_state_index[999] = 2
        kv_manager._request_id_to_is_dummy[999] = True
        kv_manager._draft_dummy_request_ids.add(999)
        kv_bufs["ssm_buf"].fill_(1.0)
        spec_worker._ctx_len.fill_(7)
        spec_worker._ctx_kv_buf.fill_(2.0)

    model_engine = SimpleNamespace(
        model=FakeK31VLWrapper(),
        spec_config=dflash_cfg,
        _runner=object(),
        _release_model_owned_cuda_graphs=lambda: events.append("release-model-graphs"),
        _release_cuda_graphs=lambda: events.append("release-graphs"),
        warmup=fake_warmup,
        warmup_without_kv_cleanup=fake_warmup,
    )
    executor = SimpleNamespace(
        model_engine=model_engine,
        kv_cache_manager=kv_manager,
        llm_args=SimpleNamespace(
            prefill_cuda_graph_backend="disabled",
            speculative_config=dflash_cfg,
        ),
        dist=SimpleNamespace(world_size=1, pp_size=1, cp_size=1),
        resource_manager=SimpleNamespace(
            resource_managers={
                "KV_CACHE_MANAGER": kv_manager,
                "SEQ_SLOT_MANAGER": object(),
                "DRAFT_KV_CACHE_MANAGER": None,
            }
        ),
        kv_cache_transceiver=SimpleNamespace(is_forward_hot_reload_idle=lambda: True),
        reset_prefix_cache=lambda: events.append("reset-prefix-cache"),
        _synchronize_forward_hot_reload=lambda: events.append("sync"),
    )

    # Without STATELESS=1, K31TextModel (stateless core) is rejected.
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="no forward-state owner"):
            DecoderAdapter(executor).check_supported()

    # With STATELESS=1 (and even with KEEP_PREFIX_CACHE=1, which falls back to reset),
    # install and restore succeed and reset KDA/DSA/draft pools + K31DFlashWorker in place.
    candidate_src = (
        b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\ndef forward(self, x):\n    return x + 10\n"
    )
    candidate_sha = hashlib.sha256(candidate_src).hexdigest()
    with patch.dict(
        os.environ,
        {
            "TLLM_FORWARD_HOT_RELOAD_STATELESS": "1",
            "TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE": "1",
        },
        clear=True,
    ):
        adapter = DecoderAdapter(executor)
        adapter.check_supported()
        session = ForwardHotReload(adapter)

        session.prepare(candidate_src, candidate_sha)
        session.install()
        status = session.publish_ready()

        assert status["state"] == "READY"
        assert status["active_version"] == candidate_sha
        assert status["kv_cache"]["prefix_cache"] == "reset"
        assert "recurrent-state pools" in status["kv_cache"]["reason"]
        assert core.forward(5) == 15
        # Post-capture reset cleared warmup mutations while retaining live padding dummy 999.
        assert torch.all(kv_bufs["ssm_buf"] == 0)
        assert kv_manager._request_id_to_state_index == {999: 2}
        assert kv_manager._draft_dummy_request_ids == {999}
        assert torch.all(spec_worker._ctx_len == 0)
        assert torch.all(spec_worker._ctx_kv_buf == 0)

        # Restore returns cleanly to baseline.
        session.prepare_restore()
        session.install()
        restored = session.publish_ready()
        assert restored["state"] == "READY"
        assert restored["active_version"] == "baseline"
        assert core.forward(5) == 6
