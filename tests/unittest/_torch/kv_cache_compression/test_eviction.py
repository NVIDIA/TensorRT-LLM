# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token eviction contracts independent of TriAttention scoring."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.kv_cache_compression.buffers import use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    DenseKVCompaction,
    build_dense_kv_layout,
    update_cache_lengths,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_ramp_pools, make_request, make_triattention


class _Positions(TokenEvictionManager):
    capabilities = EvictionCapabilities(
        kv_layouts=("dense_kv",), parallelism=("tp", "pp", "attention_dp")
    )

    def should_evict(self, request, source_length):
        return source_length > 4


@pytest.mark.parametrize("device_staging", [False, True])
def test_direct_positions_use_prompt_page_snapshot(device_staging):
    if not device_staging and not prefer_pinned():
        pytest.skip("host source tensors are not GPU-addressable")

    pools = make_ramp_pools(3, pages=4, device="cuda")
    cache = make_fake_v2(num_layers=3)
    cache.layer_to_pool_mapping_dict = {i: 0 for i in cache.pp_layers}
    cache.max_attention_window_vec = [None, 2, 3]
    cache.num_pools = 1
    cache.tokens_per_block = cache._ledger_tokens_per_block = 32
    cache.max_blocks_per_seq, cache.max_batch_size = 4, 2
    cache._page_table_materializer.uses_device_staging = device_staging
    cache.get_buffers = lambda layer, kv_layout: pools[layer]
    cache.kv_cache_map = {
        i: SimpleNamespace(
            is_active=True, capacity=11, history_length=4, resize=mock.Mock(return_value=True)
        )
        for i in (0, 1)
    }
    policy = _Positions(SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(cache)
    requests = [make_request(i, py_prompt_len=4) for i in (0, 1)]
    batch = policy.collect_eviction_requests(requests, reserved_ids={0, 1})
    positions = torch.tensor([[4, 6, 8], [5, 7, -1]], dtype=torch.int32, device="cuda")
    moves = DenseKVCompaction(cache, None, build_dense_kv_layout(cache), kept_positions=positions)
    assert moves.page_tables[0].base_rows.is_cuda is device_staging
    destinations = [range(4, 7), range(4, 6)]
    before = [pool.clone() for pool in pools]

    def gather(live, snapshot, ids, width):
        snapshot[0, :, 0].copy_(live[0, ids, 0, :width])

    cache.index_mapper.gather_k_block_offsets.side_effect = gather
    cache.host_kv_cache_block_offsets[0, :2, 0, 0] = torch.tensor([1, 2])
    with use_buffers(moves.last_use) as stream:
        # Request 1's 3-token window starts at 3, inside the committed prefix.
        with pytest.raises(ValueError, match="committed history"):
            moves.prepare_inputs(batch, stream, destinations)
        cache.index_mapper.gather_k_block_offsets.assert_not_called()
        cache.kv_cache_map[1].history_length = 3
        with pytest.raises(ValueError, match="committed history"):
            paired = batch[0]._replace(draft_cache=SimpleNamespace(history_length=5))
            moves.prepare_inputs([paired], stream, destinations[:1])
        for invalid in (range(-1, 2), range(4, 8), range(9, 12), range(4, 6, 2)):
            with pytest.raises(ValueError):
                moves.prepare_inputs(batch[:1], stream, [invalid])
        moves.prepare_inputs(batch, stream, destinations)
        cache.host_kv_cache_block_offsets.zero_()
        moves.compact(2)
    update_cache_lengths(batch, destinations)
    for i, kept in enumerate(([4, 6, 8], [5, 7])):
        end, page = destinations[i].stop, i + 1
        expected = [0, 1, 2, 3, *kept, 10]
        assert torch.equal(pools[0][page, :, :, : end + 1], before[0][page, :, :, expected])
        for layer, window in enumerate((2, 3), 1):
            assert torch.equal(
                pools[layer][page, :, :, end - window : end + 1],
                before[layer][page, :, :, 10 - window : 11],
            )
        cache.kv_cache_map[i].resize.assert_called_once_with(end + 1, None)
        assert requests[i].py_num_compressed_tokens == 10 - end


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp,pp,adp", [(2, 1, False), (1, 3, False), (2, 2, False), (2, 2, True)])
def test_observation_retry_and_rank_agreement(tp, pp, adp):
    class Observer(_Positions):
        uses_context_for_eviction = True

        def on_context_chunk_end(self, requests):
            return [7] if not requests[0].is_last_context_chunk else None

        def on_context_step_end(self, requests):
            self.completed = requests

        def on_generation_step_end(self, batch):
            self.selected = self.collect_eviction_requests(batch.generation_requests)

    cache = make_fake_v2()
    cache.mapping = Mapping(world_size=tp * pp, tp_size=tp, pp_size=pp, enable_attention_dp=adp)
    requests = [
        make_request(i, is_first_context_chunk=True, is_last_context_chunk=False, is_finished=False)
        for i in range(7, 14)
    ]
    cache.kv_cache_map = {
        i: SimpleNamespace(is_active=True, capacity=8, history_length=0) for i in (7, 8, 9)
    }
    policy = Observer(SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(cache)
    observe = policy.context_chunk_callback
    first = ScheduledRequests()
    first.context_requests_chunking = requests
    policy.prepare_resources(first)
    observe(first, requests)
    for req in requests:
        req.is_first_context_chunk, req.is_last_context_chunk = False, True
    vetoed = ScheduledRequests()
    vetoed.context_requests_last_chunk = requests
    policy.prepare_resources(vetoed)
    observe(vetoed, None)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = requests
    batch.generation_requests = requests[:3]
    policy.prepare_resources(batch)
    observe(batch, requests[:-1])
    released, replayed, finished, skipped = requests[3:]
    policy.free_resources(released)
    finished.is_finished = True
    replayed.is_first_context_chunk = True
    replay = ScheduledRequests()
    replay.context_requests_last_chunk = [replayed]
    policy.prepare_resources(replay)
    observe(replay, [replayed])
    with mock.patch.object(Distributed, "get") as group:
        comm = group.return_value
        comm.tp_allgather.side_effect = lambda ids, **kw: [ids, {8}]
        remote = {8} if adp or tp == 1 else set()
        comm.pp_allgather.side_effect = lambda ids: [ids, remote] + [set()] * (pp - 2)
        comm.tp_allgather_int64.side_effect = lambda rows, **kw: np.stack([rows, rows])
        policy.update_resources(batch)
        assert comm.tp_allgather.call_count == int(tp > 1 and not adp)
        assert comm.pp_allgather.call_count == int(pp > 1)
        assert policy.completed == [requests[2]]
        assert [r.request for r in policy.selected] == [requests[2]]
        assert policy._missing_context_ids == {7, skipped.py_request_id}
        policy.update_resources(replay)
        assert policy.completed == [replayed]


@pytest.mark.cpu_only
def test_shared_scoring_requires_identical_requests():
    policy = make_triattention(
        mapping=Mapping(world_size=2, tp_size=2), eviction_mode="union", budget=4, beta=4
    )
    cache = policy.kv_cache_manager
    cache.kv_cache_map[7] = SimpleNamespace(is_active=True, capacity=10, history_length=2)
    with mock.patch.object(Distributed, "get") as group:
        vote = group.return_value.tp_allgather_int64
        vote.return_value = np.array([[0], [1]])
        with pytest.raises(RuntimeError, match="count"):
            policy.collect_eviction_requests([])
        vote.side_effect = [np.array([[1], [1]]), np.array([[7, 2, 0, 10], [8, 2, 0, 10]])]
        with pytest.raises(RuntimeError, match="lengths"):
            policy.collect_eviction_requests([make_request(7, py_prompt_len=2)])
        cache.kv_cache_map[7].history_length = 11
        vote.side_effect = None
        with pytest.raises(RuntimeError, match="history"):
            policy.collect_eviction_requests([make_request(7)])
        vote.assert_called_with([-1], prefer_cpu=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_cache", [False, True])
@pytest.mark.parametrize("field,value", [("max_beam_width", 2), ("kv_factor", 1)])
def test_reject_unsupported_cache_before_ownership(field, value, draft_cache):
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    setattr(draft if draft_cache else target, field, value)
    with pytest.raises((ValueError, NotImplementedError), match="max_beam_width|mla"):
        make_triattention().bind_kv_cache_managers(target, draft)
    assert not target.kv_compression_manages_history
    assert not draft.kv_compression_manages_history


@pytest.mark.cpu_only
def test_dense_layout_rejects_incompatible_writers():
    cache = make_fake_v2(num_layers=2)
    pool = torch.empty(1, 2, 2, 32, 64, dtype=torch.bfloat16)
    cache.get_buffers = mock.Mock(side_effect=[pool.transpose(2, 3), pool])
    build_dense_kv_layout(cache, writers={0: "NHD", 1: "HND"})
    cache.get_buffers = mock.Mock(return_value=pool.view(1, 2, 32, 2, 64))
    with pytest.raises(ValueError, match="HND"):
        build_dense_kv_layout(cache, writers={0: "NHD", 1: "HND"})
    cache.get_buffers = mock.Mock(side_effect=[pool, torch.empty(1, 2, 4, 32, 64)])
    with pytest.raises(ValueError, match="same number of KV heads"):
        build_dense_kv_layout(cache)
