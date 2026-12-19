# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the decision boundary, independent of the score implementation."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.token_eviction import manager
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    TokenCompaction,
    build_kv_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import TokenEvictionManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

from .conftest import (
    encode_block_offsets,
    make_fake_v2,
    make_ramp_pools,
    make_request,
    make_triattention,
    mocked_eviction_gpu,
)


class _FixedPositions(TokenEvictionManager):
    positions: torch.Tensor

    def select_tokens(self, batch):
        self.compaction.kept_positions[: len(batch)].copy_(self.positions)

    def on_request_init(self, request, **kwargs):
        self.evict([request])

    def on_request_finish(self, request, **kwargs):
        self.evict([request])


def test_direct_positions_compact_two_rounds() -> None:
    """Compact existing KV at request init and finish with the same page table and decision rows."""
    (pool,) = make_ramp_pools(1, pages=2, device="cuda")
    cache = SimpleNamespace(
        is_active=True, capacity=42, history_length=4, resize=mock.Mock(return_value=True)
    )
    target = make_fake_v2()
    target.pp_layers = [0]
    target.layer_offsets = {0: 0}
    target.layer_to_pool_mapping_dict = {0: 0}
    target.num_pools = target.max_batch_size = 1
    target.tokens_per_block = 32
    target.max_blocks_per_seq = 4
    target.num_extra_kv_tokens = 1
    target._generation_kv_capacity_headroom = 2
    target._page_table_materializer.uses_device_staging = True
    target.get_buffers = mock.Mock(return_value=pool)
    target._stream = torch.cuda.current_stream()
    target.kv_cache_map = {7: cache}
    request = make_request(7, py_prompt_len=4)
    batch = SimpleNamespace(generation_requests=[request], context_requests=[request])
    method = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    method.bind_kv_cache_managers(target)
    method.compaction = TokenCompaction(target, None, build_kv_layout(target), keep_count=3)
    table = encode_block_offsets(torch.tensor([[0, 1, 0, 0]], device="cuda", dtype=torch.int32))
    method.compaction.block_offsets.copy_(table)
    address = method.compaction.kept_positions.data_ptr()
    with mock.patch.object(target, "materialize_block_offsets_snapshot"):
        for iteration, positions in enumerate(([4, 30, 40], [4, 7, 8])):
            if iteration:
                cache.capacity = 10
            before = pool.permute(1, 2, 0, 3, 4).reshape(2, 2, -1, 64).clone()
            method.positions = torch.tensor([positions], dtype=torch.int32, device=pool.device)
            # This policy runs at init and finish. Generation alone must not trigger it.
            method.on_generation_step_end(batch)
            assert cache.resize.call_count == iteration
            if iteration:
                request.state = LlmRequestState.GENERATION_COMPLETE
                method.free_resources(request)
            else:
                request.state = LlmRequestState.CONTEXT_INIT
                request.is_first_context_chunk = True
                method.prepare_resources(batch)
            expected = before[:, :, [0, 1, 2, 3, *positions, cache.capacity - 1]]
            assert torch.equal(pool[0, :, :, :8], expected)
            assert method.compaction.kept_positions.data_ptr() == address
            assert request.py_num_compressed_tokens == (34, 36)[iteration]
    assert cache.resize.call_args_list == [mock.call(8, None)] * 2


@pytest.mark.parametrize("window", [2, 3])
def test_direct_positions_batch_compacts_sliding_layers_without_scoring(window):
    """A position-only policy can compact two requests and sliding layers in one pass."""
    dense, sliding = make_ramp_pools(2, pages=2, device="cuda")
    before, window_before = dense.clone(), sliding.clone()
    manager = make_fake_v2()
    manager.pp_layers = manager.layer_offsets = [0, 1]
    manager.layer_to_pool_mapping_dict = {0: 0, 1: 0}
    manager.num_pools, manager.max_batch_size, manager.max_blocks_per_seq = 1, 2, 4
    manager.get_buffers = lambda layer, kv_layout: (dense, sliding)[layer]
    manager._page_table_materializer.uses_device_staging = True
    manager._stream = torch.cuda.current_stream()
    requests = [make_request(i, py_prompt_len=4) for i in (0, 1)]
    manager.kv_cache_map = {
        i: SimpleNamespace(
            is_active=True, capacity=11, history_length=4, resize=mock.Mock(return_value=True)
        )
        for i in (0, 1)
    }
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(manager)
    policy.positions = torch.tensor([[4, 6, 8], [5, 7, 9]], dtype=torch.int32, device="cuda")
    layout = build_kv_layout(
        manager,
        model_config={
            "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": window,
        },
    )
    policy.compaction = TokenCompaction(manager, None, layout, keep_count=3)
    table = encode_block_offsets(
        torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]], device="cuda", dtype=torch.int32)
    )
    policy.compaction.block_offsets.copy_(table)
    with mock.patch.object(manager, "materialize_block_offsets_snapshot") as snapshot:
        policy.evict(requests, reserved_ids={0, 1})
    snapshot.assert_called_once()
    assert snapshot.call_args.args[1] == [0, 1]
    for i, req in enumerate(requests):
        assert req.py_num_compressed_tokens == 3
        manager.kv_cache_map[i].resize.assert_called_once_with(8, None)
        expected = [0, 1, 2, 3, 4 + i, 6 + i, 8 + i, 10]
        assert torch.equal(dense[i, :, :, :8], before[i, :, :, expected])
        # Include the reserved token even when the window fills the entire retained suffix.
        assert torch.equal(
            sliding[i, :, :, 7 - window : 8], window_before[i, :, :, 10 - window : 11]
        )


@pytest.mark.cpu_only
def test_explicit_eviction_skips_missing_or_short_caches() -> None:
    method = _FixedPositions(config=SimpleNamespace())
    method.kv_cache_manager = SimpleNamespace(
        num_extra_kv_tokens=1,
        kv_cache_map={
            1: SimpleNamespace(is_active=False),
            2: SimpleNamespace(is_active=True, capacity=8, history_length=4),
        },
    )
    method.compaction = SimpleNamespace(keep_count=3, shared_position_mapping=None)
    with mock.patch.object(method, "select_tokens") as execute:
        method.evict([make_request(i, py_prompt_len=4) for i in range(3)])
        execute.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("shape", [None, (1, 1, 8, 32, 64), (1, 32, 64)])
def test_compaction_rejects_layers_without_paired_kv(shape):
    pool = torch.empty(shape) if shape else None
    target = make_fake_v2()
    target.pp_layers = [0]
    target.get_buffers = mock.Mock(return_value=pool)
    with pytest.raises(ValueError, match="paired K/V"):
        build_kv_layout(target)


@pytest.mark.cpu_only
def test_shared_decision_checks_even_empty_ranks_before_scoring() -> None:
    method = make_triattention(budget=4, beta=4, eviction_mode="union")
    requests = [make_request(index, py_prompt_len=2) for index in (7, 8)]
    caches = {
        request.py_request_id: SimpleNamespace(
            is_active=True, capacity=10, history_length=2, resize=mock.Mock(return_value=True)
        )
        for request in requests
    }
    method.kv_cache_manager.kv_cache_map = caches
    method._shared_score_mapping = object()
    peer = np.array([(index, 2, 0, 10, 0, 4) for index in (7, 8)], dtype=np.int64).reshape(-1)

    def gather(values, *, prefer_cpu):
        assert prefer_cpu
        return np.stack([values, [2] if len(values) == 1 else peer])

    with (
        mock.patch.object(manager.Distributed, "get") as group,
        mocked_eviction_gpu(method) as stage,
    ):
        group.return_value.tp_allgather_int64.side_effect = gather
        for batch, active in (([], True), (requests[::-1], True), (requests, False)):
            caches[8].is_active = active
            with pytest.raises(RuntimeError, match="TP ranks disagree"):
                method.on_generation_step_end(SimpleNamespace(generation_requests=batch))
        stage.assert_not_called()
        caches[8].is_active = True
        method.on_generation_step_end(SimpleNamespace(generation_requests=requests))
        assert stage.call_count == 2
        caches[8].history_length = 11
        with pytest.raises(RuntimeError, match="finalized history"):
            method.on_generation_step_end(SimpleNamespace(generation_requests=requests))
        group.return_value.tp_allgather_int64.assert_called_with([-1], prefer_cpu=True)
        assert stage.call_count == 2
        for request in requests:
            request.py_num_compressed_tokens = 0
        group.reset_mock()
        method._shared_score_mapping = None
        method.on_generation_step_end(SimpleNamespace(generation_requests=requests[:1]))
        group.assert_not_called()
        assert stage.call_count == 3


@pytest.mark.cpu_only
def test_disaggregated_eviction_waits_for_generation():
    """The context sender and the generation import still own the original page table."""
    method = make_triattention(budget=4, beta=4)
    request = make_request(7, py_prompt_len=2, is_context_only_request=True)
    cache = SimpleNamespace(
        is_active=True, capacity=10, history_length=2, resize=mock.Mock(return_value=True)
    )
    method.kv_cache_manager.kv_cache_map = {7: cache}
    with mocked_eviction_gpu(method) as prepare:
        method.evict([request])
        request.is_context_only_request = False
        request.is_generation_only_request = True
        for state in (
            LlmRequestState.DISAGG_GENERATION_INIT,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
        ):
            request.state = state
            method.evict([request])
        prepare.assert_not_called()
        cache.resize.assert_not_called()
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        method.evict([request])
        prepare.assert_called_once()
        cache.resize.assert_called_once_with(6, None)


@pytest.mark.parametrize("index_dtype", [None, "fp8", "fp4"], ids=["mla", "dsa-fp8", "dsa-fp4"])
def test_mla_compacts_latents_and_indexer_with_one_decision(index_dtype):
    """Use real V2 slots, shared indexer layers, unequal prefixes and one pending tail."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _compute_slot_mappings
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    block = 32
    kwargs = {}
    if index_dtype:
        kwargs.update(
            sparse_attention_config=DeepSeekSparseAttentionConfig(
                index_head_dim=128, indexer_k_dtype=index_dtype
            ),
            pretrained_config=SimpleNamespace(
                num_hidden_layers=3, index_topk_pattern=["F", "S", "F"]
            ),
        )
    cls = DSACacheManagerV2 if index_dtype else KVCacheManagerV2
    cache = cls(
        KvCacheConfig(
            enable_block_reuse=False, max_tokens=384, host_cache_size=0, max_util_for_resume=1.0
        ),
        CacheType.SELFKONLY,
        num_layers=3,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=block,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1),
        dtype=DataType.BF16,
        vocab_size=128,
        **kwargs,
    )
    ids, lengths, prompts = [7, 8], [92, 90], [4, 9]
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    allocated = []
    try:
        allocated = cache.add_dummy_requests(ids, lengths)
        assert allocated is not None
        requests = [make_request(rid, py_prompt_len=p) for rid, p in zip(ids, prompts)]
        for rid, n, p in zip(ids, lengths, prompts):
            assert cache.kv_cache_map[rid].resize(n, p)
        policy.bind_kv_cache_managers(cache)
        policy.positions = torch.tensor(
            [list(range(p + 1, p + 70, 2)) for p in prompts], dtype=torch.int32, device="cuda"
        )
        policy.compaction = TokenCompaction(cache, None, build_kv_layout(cache), keep_count=35)
        if index_dtype:
            assert isinstance(cache, DSACacheManagerV2)
            assert cache.indexer_k_cache_local_layer_mask == [True, False, True]
            assert cache.indexer_k_cache_page_scale != cache.get_layer_page_index_scale(0)

        # Address the index through the actual DSA reader, independently of the mover.
        checks = []
        for layer in cache.pp_layers:
            latent = cache.get_buffers(layer).view(torch.uint8)[:, 0, :, 0]
            for row, (rid, n, p) in enumerate(zip(ids, lengths, prompts)):
                pages = torch.tensor(
                    cache.get_batch_cache_indices([rid], layer_idx=layer)[0], device="cuda"
                )
                positions = torch.arange(n, device="cuda")
                keep = [*range(p), *range(p + 1, p + 70, 2)]
                if row == 0:
                    keep.append(n - 1)
                indices = (pages[positions // block], positions % block)
                latent[indices] = torch.randint(
                    256, (n, latent.shape[-1]), device="cuda", dtype=torch.uint8
                )
                checks.append(
                    (latent, tuple(idx[: len(keep)] for idx in indices), latent[indices][keep])
                )
                if isinstance(cache, DSACacheManagerV2) and layer != 1:
                    index = cache.get_indexer_k_cache_buffers(layer).flatten()
                    table = (
                        cache.get_pool_block_indices(1, request_ids=[rid]).cuda()
                        * cache.indexer_k_cache_page_scale
                    )
                    width = 64 if index_dtype == "fp4" else 128
                    offsets = _compute_slot_mappings(
                        positions,
                        table,
                        torch.zeros_like(positions),
                        128,
                        block,
                        128,
                        data_bytes_per_token=width,
                    )
                    for starts, size in zip(offsets, (width, 4)):
                        addresses = starts[:, None] + torch.arange(size, device="cuda")
                        index[addresses] = torch.randint(
                            256, (n, size), device="cuda", dtype=torch.uint8
                        )
                        checks.append((index, addresses[: len(keep)], index[addresses][keep]))
        policy.evict(requests, reserved_ids={7})
        for pool, indices, expected in checks:
            assert torch.equal(pool[indices], expected)
        for i, request in enumerate(requests):
            assert cache.kv_cache_map[request.py_request_id].capacity == prompts[i] + 35 + (i == 0)
            assert request.py_num_compressed_tokens == lengths[i] - prompts[i] - 35 - (i == 0)
    finally:
        policy.shutdown()
        for req in allocated or ():
            cache.free_resources(req)
        cache.shutdown()
