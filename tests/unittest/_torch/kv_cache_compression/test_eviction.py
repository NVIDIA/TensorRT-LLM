# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token eviction contracts independent of TriAttention scoring."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.kv_cache_compression.buffers import KVCCBuffers, use_buffers
from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    DenseKVCompaction,
    build_dense_kv_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_ramp_pools, make_request, make_triattention


class _Positions(TokenEvictionManager):
    capabilities = EvictionCapabilities(
        kv_layouts=("dense_kv",),
        parallelism=("tp", "pp", "attention_dp"),
        supports_independent_draft_kv_cache=True,
    )

    def should_evict(self, request, source_length):
        return source_length > 4


@pytest.mark.cpu_only
def test_empty_views_preserve_shape_without_padding() -> None:
    buffers = KVCCBuffers()
    with pytest.raises(ValueError, match="negative dimension"):
        buffers.reserve("indices", (0, -1), host=True)
    shape = [0, 2]
    buffers.reserve("indices", shape, torch.int64, host=True)
    shape[0] = 1
    buffers.allocate()
    indices = buffers["indices"]
    assert indices.shape == (0, 2) and indices.dtype == torch.int64
    assert indices.device.type == "cpu" and buffers.host_bytes == 0

    buffers = KVCCBuffers()
    buffers.reserve("flag", (), torch.uint8)
    buffers.reserve("empty", (0,), torch.int32, alignment=128)
    buffers.allocate(torch.device("cpu"))
    assert buffers["flag"].shape == ()
    assert buffers["empty"].shape == (0,)
    assert buffers.device_bytes == 1


@pytest.mark.cpu_only
def test_buffer_alignment_and_retry_after_failed_bind() -> None:
    buffers = KVCCBuffers()
    for alignment in (0, 3, 6, 4096):
        with pytest.raises(ValueError, match="power of two"):
            buffers.reserve("ids", (1,), alignment=alignment)

    buffers.reserve("flag", (), torch.uint8)
    buffers.reserve("scores", (3,), torch.float32)
    buffers.reserve("ids", (1,), alignment=16)
    cpu = torch.device("cpu")
    misaligned = torch.empty(21, dtype=torch.uint8, device=cpu)[4:]
    with mock.patch.object(torch, "empty", return_value=misaligned):
        with pytest.raises(RuntimeError, match="16-byte alignment"):
            buffers.allocate(cpu)
    assert buffers.device_bytes == 0 and buffers.get("ids") is None

    buffers.allocate(cpu)
    assert buffers["ids"].data_ptr() % 16 == 0
    assert buffers.device_bytes == 4 + 12 + 1


@pytest.mark.cpu_only
def test_fixed_views_share_storage_only_within_a_binding() -> None:
    policy = KVCacheCompressionManager(SimpleNamespace(changes_physical_kv_length=True))
    cache, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    assert policy.kvcc_buffers is None
    policy.bind_kv_cache_managers(cache, draft)
    buffers = policy.kvcc_buffers
    buffers.reserve("scores", (3, 17), torch.float32)
    buffers.reserve("host_rows", (3, 4), host=True)
    buffers.constant("layer_ids", [2, 0, 1], torch.int32)
    buffers.constant("addresses", [256, 512], torch.int64)
    buffers.allocate(torch.device("cpu"))

    scores, layers = buffers["scores"], buffers["layer_ids"]
    assert buffers["host_rows"].device.type == "cpu"
    assert buffers.device_bytes == scores.nbytes + layers.nbytes + buffers["addresses"].nbytes
    assert buffers.host_bytes == buffers["host_rows"].nbytes
    assert (
        len({v.untyped_storage().data_ptr() for v in (scores, layers, buffers["addresses"])}) == 1
    )
    scores.fill_(1)
    assert layers.tolist() == [2, 0, 1]
    assert buffers["addresses"].tolist() == [256, 512]
    with pytest.raises(RuntimeError, match="already bound"):
        buffers.reserve("late", (1,))
    assert cache.kv_compression_manages_history and draft.kv_compression_manages_history
    serving = make_fake_v2()
    bind_compression_manager(policy, serving.mapping, serving, None)
    assert not cache.kv_compression_manages_history and not draft.kv_compression_manages_history
    assert serving.kv_compression_manages_history
    assert policy.kvcc_buffers is not buffers
    policy.kvcc_buffers.reserve("scores", scores.shape, scores.dtype)
    policy.kvcc_buffers.allocate(scores.device)
    rebound = policy.kvcc_buffers["scores"]
    assert rebound.untyped_storage().data_ptr() != scores.untyped_storage().data_ptr()
    rebound.zero_()
    assert scores.eq(1).all()
    policy.unbind_kv_cache_managers()
    assert policy.kvcc_buffers is None
    assert not serving.kv_compression_manages_history


@pytest.mark.parametrize("device_staging", [False, True])
def test_direct_positions_use_prompt_page_snapshot(device_staging: bool) -> None:
    if not device_staging and not prefer_pinned():
        pytest.skip("host source tensors are not GPU-addressable")

    *pools, draft_pool = make_ramp_pools(4, pages=4, device="cuda")
    cache = make_fake_v2(num_layers=3)
    draft = make_fake_v2(is_draft=True)
    cache.layer_to_pool_mapping_dict = {i: 0 for i in cache.pp_layers}
    cache.max_attention_window_vec = [None, 2, 3]
    cache.max_blocks_per_seq, draft.max_blocks_per_seq = 4, 12
    cache.get_buffers = lambda layer, kv_layout: pools[layer]
    draft.get_buffers = lambda layer, kv_layout: draft_pool
    for manager in (cache, draft):
        manager.num_pools, manager.max_batch_size = 1, 2
        manager.tokens_per_block = manager._ledger_tokens_per_block = 32
        manager._page_table_materializer.uses_device_staging = device_staging
        manager.kv_cache_map = {
            i: SimpleNamespace(
                is_active=True, capacity=11, history_length=4, resize=mock.Mock(return_value=True)
            )
            for i in (0, 1)
        }
    policy = _Positions(SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(cache, draft)
    requests = [make_request(i, py_prompt_len=4) for i in (0, 1)]
    batch = policy.collect_eviction_requests(requests, reserved_ids={0, 1})
    positions = torch.tensor([[4, 6, 8], [5, 7, -1]], dtype=torch.int32, device="cuda")
    caches = [(manager, build_dense_kv_layout(manager)) for manager in (cache, draft)]
    draft.max_seq_len = 160  # The draft snapshot now needs 8 blocks instead of 12.
    buffers = policy.kvcc_buffers
    DenseKVCompaction.reserve(buffers, caches, positions.size(1), 1, cache.max_batch_size)
    buffers.allocate(positions.device)
    with torch.device("cuda"):
        moves = DenseKVCompaction(buffers, caches, positions)
    for table, width in zip(moves.page_tables, (4, 8), strict=True):
        assert table.base_rows.is_cuda is device_staging
        assert table.copy_indices[2].device == table.base_rows.device
        assert table.copy_indices[2].tolist() == [0, 1]
        assert table.base_rows.data_ptr() % 16 == table.block_offsets.data_ptr() % 16 == 0
        assert table.base_rows.shape[-1] == table.block_offsets.shape[-1] == width
    destinations = [range(4, 7), range(4, 6)]
    before = [pool.clone() for pool in pools]
    draft_before = draft_pool.clone()

    def gather(live: torch.Tensor, snapshot: torch.Tensor, ids: list[int], width: int) -> None:
        snapshot[0, :, 0].copy_(live[0, ids, 0, :width])

    target_pages, draft_pages = (1, 2), (3, 1)
    for manager, pages in ((cache, target_pages), (draft, draft_pages)):
        manager.index_mapper.gather_k_block_offsets.side_effect = gather
        manager.host_kv_cache_block_offsets[0, :2, 0, 0] = torch.tensor(pages)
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
        draft.host_kv_cache_block_offsets.zero_()
        moves.compact(2)
    policy.commit_eviction(batch, destinations)
    for i, kept in enumerate(([4, 6, 8], [5, 7])):
        end, page, draft_page = destinations[i].stop, target_pages[i], draft_pages[i]
        expected = [0, 1, 2, 3, *kept, 10]
        assert torch.equal(pools[0][page, :, :, : end + 1], before[0][page, :, :, expected])
        assert torch.equal(
            draft_pool[draft_page, :, :, : end + 1], draft_before[draft_page, :, :, expected]
        )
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
def test_shared_eviction_requires_shared_requests() -> None:
    cache = make_fake_v2()
    cache.mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
    policy = _Positions(SimpleNamespace(changes_physical_kv_length=True))
    policy.cross_rank_stages = ("scoring",)
    with pytest.raises(ValueError, match="share requests"):
        policy.bind_kv_cache_managers(cache)
    assert policy.kvcc_buffers is None and not cache.kv_compression_manages_history


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping", [Mapping(), Mapping(world_size=2, tp_size=2, enable_attention_dp=True)]
)
def test_triattention_local_eviction_skips_tp_check(mapping):
    policy = make_triattention(mapping=mapping, eviction_mode="union")
    with mock.patch.object(Distributed, "get", side_effect=AssertionError("unexpected collective")):
        policy.evict([])


@pytest.mark.cpu_only
def test_no_tp_collective_before_eviction():
    policy = make_triattention(mapping=Mapping(world_size=2, tp_size=2), budget=4, beta=4)
    request = make_request(7, py_prompt_len=2, max_beam_num_tokens=10)
    cache = SimpleNamespace(is_active=True, capacity=9, history_length=2)
    policy.kv_cache_manager.kv_cache_map[7] = cache
    with mock.patch.object(Distributed, "get", side_effect=AssertionError("unexpected collective")):
        policy.on_generation_step_end(SimpleNamespace(generation_requests=[]))
        policy.on_generation_step_end(SimpleNamespace(generation_requests=[request]))
        cache.history_length = 10
        with pytest.raises(RuntimeError, match="history"):
            policy.evict([request])


@pytest.mark.cpu_only
@pytest.mark.parametrize("reset", ["commit", "init"])
def test_eviction_manager_clears_suspended_slots(reset):
    manager = make_fake_v2()
    manager.max_total_draft_tokens = 2
    cache = SimpleNamespace(
        is_active=False, capacity=12, history_length=2, resize=mock.Mock(return_value=True)
    )
    manager.kv_cache_map[7] = cache
    policy = _Positions(SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(manager)
    request = make_request(7, py_prompt_len=2, max_beam_num_tokens=11)
    assert not policy.collect_eviction_requests([request])
    cache.is_active = True
    if reset == "commit":
        batch = policy.collect_eviction_requests([request])
        assert batch[0].source_length == 10
        policy.commit_eviction(batch, [range(2, 8)])
        cache.resize.assert_called_once_with(8, None)
    else:
        policy.on_request_init(request)
    cache.capacity = 9
    (item,) = policy.collect_eviction_requests([request])
    assert item.source_length == 9


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["empty", "collect", "upload", "score", "peer"])
def test_triattention_first_tp_check(case):
    from tensorrt_llm._torch.kv_cache_compression.triattention import triattention

    from .conftest import mocked_eviction_internals

    policy = make_triattention(mapping=Mapping(world_size=2, tp_size=2), budget=4, beta=4)
    cache = SimpleNamespace(is_active=case != "empty", capacity=10, history_length=2)
    policy.kv_cache_manager.kv_cache_map[7] = cache
    request = make_request(7, py_prompt_len=2, max_beam_num_tokens=11)
    with (
        mock.patch.object(Distributed, "get") as group,
        mock.patch.object(triattention, "allgather") as gather,
        mocked_eviction_internals(policy) as upload,
    ):
        vote = group.return_value.tp_allgather_int64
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
@pytest.mark.parametrize("failure", ["select", "compact", "resize", "last"])
def test_tp_union_signals_failure_only_if_another_round_follows(failure):
    from tensorrt_llm._torch.kv_cache_compression.triattention import triattention

    from .conftest import mocked_eviction_internals

    policy = make_triattention(mapping=Mapping(world_size=2, tp_size=2), budget=4, beta=4)
    requests = [make_request(i, py_prompt_len=2, max_beam_num_tokens=11) for i in (7, 8)]
    caches = policy.kv_cache_manager.kv_cache_map
    for req in requests:
        caches[req.py_request_id] = SimpleNamespace(
            is_active=True, capacity=10, history_length=2, resize=mock.Mock(return_value=True)
        )
    with (
        mock.patch.object(Distributed, "get") as group,
        mock.patch.object(policy, "_selection_scores_rows", create=True),
        mock.patch.object(triattention, "allgather"),
        mock.patch.object(triattention, "fold_union_ranks"),
        mocked_eviction_internals(policy),
    ):
        vote = group.return_value.tp_allgather_int64
        vote.side_effect = lambda plan, **kw: np.stack([plan, plan])
        error = RuntimeError("local failure")
        if failure == "select":
            policy._select_kept_ordinals.side_effect = error
        elif failure == "resize":
            caches[7].resize.side_effect = error
        else:
            policy.compaction.compact.side_effect = [None, error] if failure == "last" else error
        with pytest.raises(RuntimeError, match="local failure"):
            policy.evict(requests)
        assert vote.call_count == 2
        expected = [2, 8, 2, 10, 0] if failure == "last" else [-1] * 5
        np.testing.assert_array_equal(vote.call_args.args[0], expected)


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
