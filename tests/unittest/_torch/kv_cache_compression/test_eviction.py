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
def test_local_selection_needs_no_rank_agreement():
    class LocalPolicy(_Positions):
        def on_context_chunk_end(self, requests):
            self.seen = {r.py_request_id for r in requests}

        def should_evict(self, request, source_length):
            return request.py_request_id in self.seen and source_length > 4

    cache = make_fake_v2()
    cache.mapping = Mapping(world_size=4, tp_size=2, pp_size=2)
    cache.kv_cache_map = {
        i: SimpleNamespace(is_active=True, capacity=8, history_length=0) for i in (7, 8)
    }
    policy = LocalPolicy(SimpleNamespace(changes_physical_kv_length=False))
    policy.bind_kv_cache_managers(cache)
    requests = [make_request(7), make_request(8)]
    with mock.patch.object(Distributed, "get", side_effect=AssertionError("unexpected collective")):
        policy.on_context_chunk_end(requests[1:])
        assert [r.request for r in policy.collect_eviction_requests(requests)] == requests[1:]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping", [Mapping(), Mapping(world_size=2, tp_size=2, enable_attention_dp=True)]
)
def test_triattention_local_eviction_skips_tp_check(mapping):
    policy = make_triattention(mapping=mapping, eviction_mode="union")
    with mock.patch.object(Distributed, "get", side_effect=AssertionError("unexpected collective")):
        policy.evict([])


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["empty", "collect", "upload", "score", "peer"])
def test_triattention_first_tp_check(case):
    from tensorrt_llm._torch.kv_cache_compression.triattention import triattention

    from .conftest import mocked_eviction_internals

    policy = make_triattention(mapping=Mapping(world_size=2, tp_size=2), budget=4, beta=4)
    cache = SimpleNamespace(is_active=True, capacity=6, history_length=2)
    policy.kv_cache_manager.kv_cache_map[7] = cache
    request = make_request(7, py_prompt_len=2)
    with (
        mock.patch.object(Distributed, "get") as group,
        mock.patch.object(triattention, "allgather") as gather,
        mocked_eviction_internals(policy) as upload,
    ):
        vote = group.return_value.tp_allgather_int64
        vote.return_value = np.zeros((2, 5), dtype=np.int64)
        policy.evict([request])
        vote.assert_called_once()
        np.testing.assert_array_equal(vote.call_args.args[0], [0] * 5)
        vote.reset_mock()
        cache.capacity = 6 if case == "empty" else 10
        vote.return_value = np.array([[1, 7, 2, 10, 0], [1, 8, 2, 10, 0]])
        if case == "collect":
            cache.history_length = 11
        elif case == "upload":
            upload.side_effect = RuntimeError("upload")
        elif case == "score":
            policy._score_requests.side_effect = RuntimeError("score")
        error = {"collect": "history", "upload": "upload", "score": "score"}.get(case, "TP ranks")
        with pytest.raises(RuntimeError, match=error):
            policy.evict([request])
        vote.assert_called_once()
        assert vote.call_args.kwargs["prefer_cpu"]
        expected = {"empty": [0] * 5, "peer": [1, 7, 2, 10, 0]}.get(case, [-1] * 5)
        np.testing.assert_array_equal(vote.call_args.args[0], expected)
        gather.assert_not_called()
        policy.compaction.compact.assert_not_called()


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
