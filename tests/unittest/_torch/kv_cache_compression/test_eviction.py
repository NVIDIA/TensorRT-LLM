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

    def select_tokens(self, batch, buffer):
        assert buffer is None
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
    selected = torch.empty((1, 3), dtype=torch.int32, device=pool.device)
    method.compaction = TokenCompaction(target, None, build_kv_layout(target), selected)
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


def test_direct_positions_batch_compacts_sliding_layers_without_scoring():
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
    layout = build_kv_layout(manager, [0], [1], swa_window=2)
    policy.compaction = TokenCompaction(manager, None, layout, torch.empty_like(policy.positions))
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
        assert torch.equal(sliding[i, :, :, 5:8], window_before[i, :, :, 8:11])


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
    method.compaction = SimpleNamespace(keep_count=3)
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
