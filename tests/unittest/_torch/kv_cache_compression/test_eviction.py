# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the decision boundary, independent of the score implementation."""

from dataclasses import replace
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
    build_mla_layout,
    update_cache_lengths,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.mapping import Mapping

from .conftest import (
    make_fake_v2,
    make_ramp_pools,
    make_request,
    make_triattention,
    mocked_eviction_gpu,
)


class _FixedPositions(TokenEvictionManager):
    capabilities = EvictionCapabilities(kv_layouts=("dense_kv",))
    compaction: DenseKVCompaction
    positions: torch.Tensor
    destinations: dict[int, range]

    def should_evict(self, request, source_length):
        return source_length > self.destinations[request.py_request_id].stop

    def evict(self, requests, *, reserved_ids=()):
        batch = self.collect_eviction_requests(requests, reserved_ids=reserved_ids)
        if not batch:
            return
        moves = self.compaction
        destinations = [self.destinations[item.request.py_request_id] for item in batch]
        with use_buffers(moves.last_use, consumer=self.kv_cache_manager._stream) as stream:
            moves.prepare_inputs(batch, stream, destinations)
            moves.compact(len(batch))
        update_cache_lengths(batch, destinations)

    def on_request_init(self, request, **kwargs):
        self.evict([request])

    def on_request_finish(self, request, **kwargs):
        self.evict([request])


def _fixed_policy(pools, pages, caches, *, window=None, extra_tokens=0):
    cache = make_fake_v2()
    cache.pp_layers = list(range(len(pools)))
    cache.layer_offsets = {i: i for i in cache.pp_layers}
    cache.layer_to_pool_mapping_dict = dict.fromkeys(cache.pp_layers, 0)
    cache.num_pools, cache.max_batch_size, cache.max_blocks_per_seq = 1, len(caches), 4
    cache.tokens_per_block = pools[0].shape[-2]
    cache.num_extra_kv_tokens = extra_tokens
    cache._generation_kv_capacity_headroom = extra_tokens + 1
    cache._page_table_materializer.uses_device_staging = True
    cache.get_buffers = lambda layer, kv_layout: pools[layer]
    cache._stream = torch.cuda.current_stream()
    cache.kv_cache_map = caches
    cache.max_attention_window_vec = [None, window] if window else [None] * len(pools)
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    policy.bind_kv_cache_managers(cache)
    layout = build_dense_kv_layout(cache)
    policy.positions = torch.empty(len(caches), 3, dtype=torch.int32, device=pools[0].device)
    policy.compaction = DenseKVCompaction(cache, None, layout, kept_positions=policy.positions)
    policy.compaction.page_tables[0].host_rows[0, :, 0].copy_(
        torch.tensor(pages, dtype=torch.int32)
    )
    return policy


def test_direct_positions_compact_two_rounds() -> None:
    """Reuse a single set of buffers at request init and finish."""
    (pool,) = make_ramp_pools(1, pages=2, device="cuda")
    cache = SimpleNamespace(
        is_active=True, capacity=42, history_length=4, resize=mock.Mock(return_value=True)
    )
    request = make_request(7, py_prompt_len=4)
    batch = SimpleNamespace(generation_requests=[request], context_requests=[request])
    method = _fixed_policy([pool], [[0, 1, 0, 0]], {7: cache}, extra_tokens=1)
    method.destinations = {7: range(4, 7)}
    address = method.positions.data_ptr()
    for iteration, positions in enumerate(([4, 30, 40], [4, 7, 8])):
        if iteration:
            cache.capacity = 10
        before = pool.permute(1, 2, 0, 3, 4).reshape(2, 2, -1, 64).clone()
        method.positions.copy_(torch.tensor([positions], dtype=torch.int32, device=pool.device))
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
        assert method.positions.data_ptr() == address
        assert request.py_num_compressed_tokens == (34, 36)[iteration]
    assert cache.resize.call_args_list == [mock.call(8, None)] * 2


def test_direct_positions_can_evict_prompt_tokens() -> None:
    (pool,) = make_ramp_pools(1, pages=1, device="cuda")
    cache = SimpleNamespace(
        is_active=True, capacity=7, history_length=0, resize=mock.Mock(return_value=True)
    )
    policy = _fixed_policy([pool], [[0, 0, 0, 0]], {7: cache})
    policy.destinations = {7: range(3)}
    policy.positions.copy_(torch.tensor([[0, 3, 6]], dtype=torch.int32, device=pool.device))
    expected = pool[0, :, :, [0, 3, 6]].clone()
    request = make_request(7, py_prompt_len=7)
    policy.evict([request])
    assert torch.equal(pool[0, :, :, :3], expected)
    assert request.py_num_compressed_tokens == 4
    cache.resize.assert_called_once_with(3, None)


@pytest.mark.parametrize("window", [2, 3])
def test_direct_positions_batch_compacts_sliding_layers_without_scoring(window):
    """A position-only policy can compact two requests and sliding layers in one pass."""
    dense, sliding = make_ramp_pools(2, pages=2, device="cuda")
    before, window_before = dense.clone(), sliding.clone()
    requests = [make_request(i, py_prompt_len=4) for i in (0, 1)]
    caches = {
        i: SimpleNamespace(
            is_active=True, capacity=11, history_length=4, resize=mock.Mock(return_value=True)
        )
        for i in (0, 1)
    }
    policy = _fixed_policy([dense, sliding], [[0, 0, 0, 0], [1, 0, 0, 0]], caches, window=window)
    policy.destinations = {0: range(4, 7), 1: range(4, 6)}
    # The second request must skip the padded column and append its reserved token.
    policy.positions.copy_(
        torch.tensor([[4, 6, 8], [5, 7, -1]], dtype=torch.int32, device=dense.device)
    )
    policy.evict(requests, reserved_ids={0, 1})
    gather = policy.kv_cache_manager.index_mapper.gather_k_block_offsets
    gather.assert_called_once()
    assert gather.call_args.args[2] == [0, 1]
    for i, req in enumerate(requests):
        end = 7 - i
        assert req.py_num_compressed_tokens == 10 - end
        caches[i].resize.assert_called_once_with(end + 1, None)
        expected = [0, 1, 2, 3, 4, 6, 8, 10] if i == 0 else [0, 1, 2, 3, 5, 7, 10]
        assert torch.equal(dense[i, :, :, : end + 1], before[i, :, :, expected])
        # The sliding window ends at the retained length of this request, before its tail.
        assert torch.equal(
            sliding[i, :, :, end - window : end + 1], window_before[i, :, :, 10 - window : 11]
        )


@pytest.mark.cpu_only
def test_explicit_eviction_skips_missing_or_short_caches() -> None:
    method = _FixedPositions(config=SimpleNamespace())
    method.kv_cache_manager = SimpleNamespace(
        num_extra_kv_tokens=1,
        _retained_generation_allocations={},
        kv_cache_map={
            1: SimpleNamespace(is_active=False),
            2: SimpleNamespace(is_active=True, capacity=8, history_length=4),
        },
    )
    method.destinations = {2: range(4, 7)}
    assert not method.collect_eviction_requests(
        [make_request(i, py_prompt_len=4) for i in range(3)]
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [0, 2])
def test_eviction_waits_for_retained_generation_allocation(width):
    """Retire the older batch while a connector keeps the next allocation for retry."""
    from tensorrt_llm.bindings.internal.batch_manager import CacheType

    method = make_triattention(budget=32, beta=8)
    target = method.kv_cache_manager
    target.kv_cache_type = CacheType.SELF
    request = make_request(
        7,
        py_beam_width=1,
        py_num_accepted_draft_tokens=width,
        py_num_accepted_draft_tokens_indices=[],
        py_rewind_len=0,
    )
    other = make_request(8)
    cache = SimpleNamespace(
        is_active=True,
        capacity=39 + 1 + width,
        history_length=0,
        beam_width=1,
        resize=mock.Mock(return_value=True),
    )
    target.kv_cache_map[7] = cache
    target.kv_cache_map[8] = SimpleNamespace(
        is_active=True, capacity=40, history_length=0, resize=mock.Mock(return_value=True)
    )
    target._allocated_draft_lens = {7: width}
    target._inflight_draft_lens[7] = [width]
    target._generation_draft_slots = mock.Mock(return_value=width)
    with mocked_eviction_gpu(method) as stage:
        for batch in ([request, other], [request]):
            target.keep_generation_allocation(request)
            method.evict(batch)
            stage.assert_called_once()
            assert stage.call_args.args[0][0].request is other
            assert request.py_num_compressed_tokens == 0
            assert target.try_allocate_generation(request)
            cache.resize.assert_not_called()
        # The retry wrote the retained slot and accepted every draft token.
        retry = SimpleNamespace(generation_requests=[request])
        target.update_resources(retry)
        cache.resize.assert_called_once_with(40 + width, None)
        cache.resize.reset_mock()
        method.on_generation_step_end(retry)
        (item,) = stage.call_args.args[0]
        assert item.request is request
        assert item.source_length == 40 + width
        cache.resize.assert_called_once_with(32, None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prepared", [False, True])
def test_retry_compacts_before_next_forward_after_control(prepared):
    """Three distinct successful retries used to grow 254 to 257 past width 256."""
    from tensorrt_llm.bindings.internal.batch_manager import CacheType

    mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
    policy = make_triattention(budget=128, beta=127, mapping=mapping)
    target = policy.kv_cache_manager
    target.kv_cache_type = CacheType.SELF
    target.kv_connector_manager = mock.Mock(capacity_only=False)
    busy = target.kv_connector_manager.has_pending_transfers
    target._generation_draft_slots = lambda _: 0
    target._allocated_draft_lens = {7: 0}
    with mock.patch.object(policy, "_initialize_dense_kv"):
        policy.bind_kv_cache_managers(target)
    cache = target.kv_cache_map[7] = SimpleNamespace(
        is_active=True, capacity=254, history_length=0, beam_width=1
    )
    cache.resize = lambda size, history: setattr(cache, "capacity", size) or True
    req = make_request(7, py_beam_width=1, py_rewind_len=0)
    req.request_id = 7
    previous = SimpleNamespace(generation_requests=[req])
    with (
        mocked_eviction_gpu(policy) as stage,
        mock.patch.object(torch.cuda, "current_stream", return_value=target._stream),
    ):
        for _ in range(3):
            retry = SimpleNamespace(generation_requests=[req])
            target._inflight_draft_lens[7] = [0, 0]
            target._allocated_draft_lens[7] = 0
            cache.capacity += 1
            if prepared:
                policy.on_generation_step_begin(retry)
            target.keep_generation_allocation(req)
            target.update_resources(previous)
            policy.on_generation_step_end(previous)
            assert target.try_allocate_generation(req)
            busy.return_value = True
            before = cache.capacity
            policy.on_generation_step_begin(retry)
            assert cache.capacity == before
            assert not policy.collect_eviction_requests([req], reserved_ids={7})
            busy.return_value = False
            policy.on_generation_step_begin(retry)
            previous = retry
        target.update_resources(previous)
        policy.on_generation_step_end(previous)
        stage.assert_called_once()
        (item,) = stage.call_args.args[0]
        assert (item.source_length, item.target_tail_length) == (254, 1)
        assert cache.capacity == 131
        assert cache.capacity + req.py_num_compressed_tokens == 257


@pytest.mark.parametrize("rows,limit,width", [(1, 4095, 128), (4, 4096, 132)])
def test_page_snapshots_follow_round_size_and_final_sequence_limit(rows, limit, width):
    (pool,) = make_ramp_pools(1, pages=4, device="cuda")
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    for cache in (target, draft):
        cache.pp_layers = [0]
        cache.layer_offsets = cache.layer_to_pool_mapping_dict = {0: 0}
        cache.num_pools, cache.max_batch_size, cache.max_blocks_per_seq = 1, 4, 132
        cache.tokens_per_block = cache._ledger_tokens_per_block = 32
        cache.max_seq_len = limit
        cache._page_table_materializer.uses_device_staging = True
        cache.get_buffers = mock.Mock(return_value=pool)
    moves = DenseKVCompaction(
        target,
        draft,
        build_dense_kv_layout(target),
        kept_positions=torch.empty(4, 2, dtype=torch.int32, device="cuda"),
        max_requests_per_round=rows,
    )
    first, second = moves.page_tables
    assert first.base_rows.data_ptr() != second.base_rows.data_ptr()
    for table in moves.page_tables:
        assert table.host_rows.shape == table.base_rows.shape == (1, rows, 2, width)
        assert table.block_offsets.shape == (1, 4, 2, width)
    if rows == 1:
        with pytest.raises(ValueError, match="capacity"):
            moves.prepare_inputs(
                [mock.sentinel.one, mock.sentinel.two], torch.cuda.current_stream(), []
            )


@pytest.mark.cpu_only
def test_position_buffer_contract_before_launch():
    cache = make_fake_v2()
    cache.pp_layers = [0]
    cache.layer_offsets = cache.layer_to_pool_mapping_dict = {0: 0}
    cache.get_buffers = mock.Mock(return_value=torch.empty(1, 2, 1, 32, 64))
    layout = build_dense_kv_layout(cache)
    for positions in (torch.empty(8, 3), torch.empty(3, 8, dtype=torch.int32).T):
        with pytest.raises(ValueError, match="contiguous int32"):
            DenseKVCompaction(cache, None, layout, kept_positions=positions)


@pytest.mark.cpu_only
@pytest.mark.parametrize("shape", [None, (1, 1, 8, 32, 64), (1, 32, 64)])
def test_compaction_rejects_layers_without_paired_kv(shape):
    pool = torch.empty(shape) if shape else None
    target = make_fake_v2()
    target.pp_layers = [0]
    target.layer_offsets = {0: 0}
    target.get_buffers = mock.Mock(return_value=pool)
    with pytest.raises(ValueError, match="paired K/V"):
        build_dense_kv_layout(target)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode, tp_size, attention_dp, expected_stages",
    [
        ("union", 1, False, ()),
        ("union", 2, True, ()),
        ("per_head", 2, False, ()),
        ("per_layer_perhead", 2, False, ()),
    ],
)
def test_triattention_cross_rank_stages(
    mode: str, tp_size: int, attention_dp: bool, expected_stages: tuple[str, ...]
) -> None:
    mapping = Mapping(world_size=tp_size, rank=0, tp_size=tp_size, enable_attention_dp=attention_dp)
    policy = make_triattention(mapping=mapping, eviction_mode=mode)
    assert policy.cross_rank_stages == expected_stages
    if not expected_stages:
        with mock.patch.object(Distributed, "get") as group:
            policy.evict([])
            group.assert_not_called()
    if attention_dp:
        policy.cross_rank_stages = ("input",)
        with pytest.raises(ValueError, match="shared requests"):
            policy.stage_group("input")


@pytest.mark.cpu_only
def test_shared_decision_checks_even_empty_ranks_before_scoring() -> None:
    mapping = Mapping(world_size=2, rank=0, tp_size=2)
    method = make_triattention(budget=4, beta=4, eviction_mode="union", mapping=mapping)
    assert method.cross_rank_stages == ("scoring",)
    requests = [make_request(index, py_prompt_len=2) for index in (7, 8)]
    caches = {
        request.py_request_id: SimpleNamespace(
            is_active=True, capacity=10, history_length=2, resize=mock.Mock(return_value=True)
        )
        for request in requests
    }
    method.kv_cache_manager.kv_cache_map = caches
    method._single_request_scores = torch.empty(4)
    peer = np.array([(index, 2, 0, 10) for index in (7, 8)], dtype=np.int64).reshape(-1)

    with (
        mock.patch.object(Distributed, "get") as group,
        mock.patch.object(Buffers, "_allocate_raw") as allocate,
        mocked_eviction_gpu(method) as stage,
    ):

        def run(batch):
            replies = iter(([2], peer))

            def gather(values, *, prefer_cpu):
                assert prefer_cpu
                return np.stack((values, next(replies)))

            group.return_value.tp_allgather_int64.side_effect = gather
            method.on_generation_step_end(SimpleNamespace(generation_requests=batch))

        for batch, active in (([], True), (requests[::-1], True), (requests, False)):
            caches[8].is_active = active
            with pytest.raises(RuntimeError, match="TP ranks disagree"):
                run(batch)
        stage.assert_not_called()
        caches[8].is_active = True
        group.return_value.tp_allgather_int64.reset_mock()
        run(requests)
        assert [call.args[0][0].request for call in stage.call_args_list] == requests
        assert group.return_value.tp_allgather_int64.call_count == 2
        allocate.assert_not_called()
        caches[8].history_length = 11
        with pytest.raises(RuntimeError, match="finalized history"):
            run(requests)
        group.return_value.tp_allgather_int64.assert_called_with([-1], prefer_cpu=True)
        assert stage.call_count == 2

        caches[8].history_length = 2
        group.reset_mock()
        with mock.patch.object(np, "asarray", side_effect=MemoryError), pytest.raises(MemoryError):
            run(requests)
        group.return_value.tp_allgather_int64.assert_called_once_with([-1], prefer_cpu=True)

        # Declaring an input dependency must not launch a score collective.
        method.cross_rank_stages = ("input",)
        assert method.stage_group("input") is group.return_value
        group.reset_mock()
        requests[0].py_num_compressed_tokens = 0
        run(requests[:1])
        group.assert_not_called()
        assert stage.call_count == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("missing_on", ["local", "peer"])
def test_missing_context_skips_only_that_request_on_every_rank(missing_on):
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType

    class Observer(TokenEvictionManager):
        capabilities = EvictionCapabilities(kv_layouts=("dense_kv",), parallelism=("tp",))

        def on_context_chunk_end(self, requests):
            return [requests[0].py_request_id] if missing_on == "local" else None

        def on_context_step_end(self, requests):
            self.completed = requests

        def should_evict(self, request, source_length):
            assert request.py_request_id not in self._missing_context_ids
            return source_length > 4

    cache = make_fake_v2()
    cache.mapping = Mapping(world_size=2, rank=0, tp_size=2)
    method = Observer(config=SimpleNamespace(changes_physical_kv_length=True))
    method.bind_kv_cache_managers(cache)
    resources = ResourceManager({ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: method})
    observe = resources.context_chunk_callback
    assert observe is not None
    first, second = make_request(2**64 - 1), make_request(8)
    requests = [first, second]
    cache.kv_cache_map = {
        req.py_request_id: SimpleNamespace(is_active=True, capacity=8, history_length=0)
        for req in requests
    }

    with mock.patch.object(Distributed, "get") as group:
        observe(requests)
        group.assert_not_called()
        peer = {first.py_request_id} if missing_on == "peer" else set()
        comm = group.return_value
        comm.tp_allgather.side_effect = lambda ids, **kw: [ids, peer]
        comm.tp_allgather_int64.side_effect = lambda rows, **kw: np.stack((rows, rows))
        method.update_resources(SimpleNamespace(context_requests_last_chunk=requests))
        assert method.completed == [second]
        (item,) = method.collect_eviction_requests(requests)
        assert item.request is second
        assert comm.tp_allgather_int64.call_count == 2
        assert bool(method._missing_context_ids) == (missing_on == "local")
        assert not method.collect_eviction_requests([])
        peer.clear()
        first.is_first_context_chunk = True
        method.prepare_resources(SimpleNamespace(context_requests=[first]))
        assert [r.request for r in method.collect_eviction_requests(requests)] == requests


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


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["MLA", "Sparse MLA"])
def test_unsupported_layout_never_uses_paired_kv_copy(kind):
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

    cache = make_fake_v2()
    cache.kv_factor = 1
    cache.pp_layers = [0]
    cache.layer_offsets = {0: 0}
    if kind == "Sparse MLA":
        cache._buffer_roles = {(0, Role.INDEX_KEY)}
    method = make_triattention()
    with pytest.raises(NotImplementedError, match=kind.lower().replace(" ", "_")):
        method.bind_kv_cache_managers(cache)
    assert not cache.kv_compression_manages_history
    with pytest.raises(NotImplementedError, match=f"^{kind} compaction"):
        build_mla_layout(cache)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["tp", "attention_dp", "pp", "cp"])
def test_parallelism_must_be_declared(mode):
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    target = make_fake_v2()
    target.mapping = Mapping(
        world_size=2,
        rank=0,
        tp_size=2 if mode in ("tp", "attention_dp") else 1,
        pp_size=2 if mode == "pp" else 1,
        cp_size=2 if mode == "cp" else 1,
        enable_attention_dp=mode == "attention_dp",
    )
    with pytest.raises(ValueError, match=mode):
        policy.bind_kv_cache_managers(target)
    assert not target.kv_compression_manages_history
    policy.capabilities = replace(policy.capabilities, parallelism=(mode,))
    policy.bind_kv_cache_managers(target)
    assert target.kv_compression_manages_history


@pytest.mark.cpu_only
def test_disaggregation_and_draft_cache_are_independent():
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    target.is_disagg = True
    policy.capabilities = replace(policy.capabilities, supports_independent_draft_kv_cache=True)
    with pytest.raises(ValueError, match="disaggregated serving"):
        policy.bind_kv_cache_managers(target, draft)
    policy.capabilities = replace(_FixedPositions.capabilities, supports_disaggregated_serving=True)
    with pytest.raises(ValueError, match="independent draft"):
        policy.bind_kv_cache_managers(target, draft)
    assert not target.kv_compression_manages_history
    policy.capabilities = replace(policy.capabilities, supports_independent_draft_kv_cache=True)
    policy.bind_kv_cache_managers(target, draft)
    assert target.kv_compression_manages_history and draft.kv_compression_manages_history


@pytest.mark.cpu_only
def test_eviction_checks_layout_and_stages_before_binding():
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    policy.capabilities = replace(policy.capabilities, supports_independent_draft_kv_cache=True)
    draft.kv_factor = 1
    with pytest.raises(NotImplementedError, match="mla"):
        policy.bind_kv_cache_managers(target, draft)
    assert not target.kv_compression_manages_history
    assert not draft.kv_compression_manages_history
    policy.cross_rank_stages = ("input",)
    with pytest.raises(ValueError, match="shared requests"):
        policy.bind_kv_cache_managers(target)
    assert policy.kv_cache_manager is None

    # A misspelled stage must not silently select a local path.
    with mock.patch.object(policy, "cross_rank_stages", ("scoirng",)):
        with pytest.raises(ValueError, match="Unknown token eviction"):
            policy.bind_kv_cache_managers(target)


@pytest.mark.cpu_only
@pytest.mark.parametrize("role", ["target", "draft"])
def test_dense_eviction_requires_one_beam_before_binding(role: str) -> None:
    policy = _FixedPositions(config=SimpleNamespace(changes_physical_kv_length=True))
    policy.capabilities = replace(policy.capabilities, supports_independent_draft_kv_cache=True)
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    cache = target if role == "target" else draft
    cache.max_beam_width = 2
    with pytest.raises(ValueError, match=f"{role}.*max_beam_width=1"):
        policy.bind_kv_cache_managers(target, draft)
    assert not target.kv_compression_manages_history and not draft.kv_compression_manages_history

    cache.max_beam_width = 1
    policy.bind_kv_cache_managers(target, draft)
    assert target.kv_compression_manages_history and draft.kv_compression_manages_history


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "target_backend,target_heads,draft_backend,draft_heads,error",
    [
        ("VANILLA", (2,), "TRTLLM", (2,), "target.*HND.*NHD"),
        ("TRTLLM", (2,), "VANILLA", (2,), "draft.*HND.*NHD"),
        ("VANILLA", (1,), "TRTLLM", (2,), None),
        ("TRTLLM", (2,), "VANILLA", (1,), None),
        ("TRTLLM", (2, 4), "TRTLLM", (2,), "target.*same number of KV heads"),
        ("TRTLLM", (2,), "TRTLLM", (4, 2), "draft.*same number of KV heads"),
    ],
)
def test_dense_eviction_checks_each_writer_before_binding(
    target_backend: str,
    target_heads: tuple[int, ...],
    draft_backend: str,
    draft_heads: tuple[int, ...],
    error: str | None,
) -> None:
    from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager

    from .conftest import make_test_pretrained_config, make_tri_config

    model = SimpleNamespace(
        model_config=SimpleNamespace(
            attn_backend=target_backend, pretrained_config=make_test_pretrained_config()
        ),
        draft_config=SimpleNamespace(attn_backend=draft_backend),
    )
    engine = SimpleNamespace(model=model, mapping=Mapping(), spec_config=None)
    with mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True):
        policy = create_kv_cache_compression_manager(
            make_tri_config(),
            model_engine=engine,
            kv_cache_config=SimpleNamespace(enable_block_reuse=False),
            has_independent_draft_kv_cache=True,
        )
    assert policy is not None
    target, draft = make_fake_v2(), make_fake_v2(is_draft=True)
    for cache, heads in ((target, target_heads), (draft, draft_heads)):
        cache.pp_layers = list(range(len(heads)))
        cache.layer_offsets = cache.layer_to_pool_mapping_dict = {i: i for i in cache.pp_layers}
        # Like V2, return either contiguous view of the same storage on request.
        pools = [torch.empty(1, 2, h, 32, 64, dtype=torch.bfloat16) for h in heads]
        cache.get_buffers = lambda layer, kv_layout, pools=pools: (
            pools[layer] if kv_layout == "HND" else pools[layer].view(1, 2, 32, -1, 64)
        )

    with mock.patch.object(policy, "_initialize_dense_kv") as initialize:
        if error:
            with pytest.raises(ValueError, match=error):
                policy.bind_kv_cache_managers(target, draft)
            initialize.assert_not_called()
            assert not target.kv_compression_manages_history
            assert not draft.kv_compression_manages_history
        else:
            policy.bind_kv_cache_managers(target, draft)
            initialize.assert_called_once()
            assert target.kv_compression_manages_history and draft.kv_compression_manages_history


@pytest.mark.cpu_only
def test_registered_kv_writer_uses_physical_strides() -> None:
    from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
        _attention_metadata,
    )

    layer = SimpleNamespace(layer_idx=3, attn_backend="VANILLA")
    config = SimpleNamespace(
        attn_backend="TRTLLM", extra_attrs={"attn_layers": {"3": lambda: layer}}
    )
    _, writers, _ = _attention_metadata(SimpleNamespace(model_config=config), None)
    cache = make_fake_v2()
    cache.pp_layers = [3]
    cache.layer_offsets = {3: 0}
    pool = torch.empty(1, 2, 2, 32, 64, dtype=torch.bfloat16)
    # A strided NHD view of head-major storage is compatible even with multiple heads.
    cache.get_buffers = mock.Mock(return_value=pool.transpose(2, 3))
    build_dense_kv_layout(cache, writers=writers)
    cache.get_buffers.assert_called_once_with(3, kv_layout="NHD")
    cache.get_buffers.return_value = pool.view(1, 2, 32, 2, 64)
    with pytest.raises(ValueError, match="target.*HND.*layer 3.*NHD"):
        build_dense_kv_layout(cache, writers=writers)


@pytest.mark.cpu_only
@pytest.mark.parametrize("heads,sliding", [((2, 4), False), ((4, 2), False), ((2, 4), True)])
def test_dense_copy_checks_head_count_before_allocating_indices(
    heads: tuple[int, int], sliding: bool
) -> None:
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import KVLayout
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.dense_kv_kernels import (
        build_dense_kv_copy,
    )

    layout = KVLayout(
        tuple(torch.empty(1, 2, h, 32, 64, dtype=torch.bfloat16) for h in heads),
        (0, 1),
        (0,) if sliding else (0, 1),
        {2: (1,)} if sliding else {},
    )
    row = torch.ones(1, dtype=torch.int32)
    with (
        mock.patch.object(torch, "empty", side_effect=AssertionError("allocated indices")),
        pytest.raises(ValueError, match="same number of KV heads"),
    ):
        build_dense_kv_copy(
            layout,
            block_offsets=torch.zeros(2, 1, 2, 4, dtype=torch.int32),
            kept_positions=row.view(1, 1),
            source_lengths=row,
            dense_destination_starts=row,
            dense_move_offsets=torch.tensor([0, 1], dtype=torch.int32),
            protected_tail_capacity=0,
            selected_counts=row,
        )
