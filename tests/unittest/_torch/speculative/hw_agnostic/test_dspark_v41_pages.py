# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V4.1 retained draft pages and bounded context seed lifecycle."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID
from tensorrt_llm._torch.speculative.dspark_v41 import DSparkCopySite, DSv41DSparkWorker
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, ReusePolicy

pytestmark = pytest.mark.cpu_only


def test_context_worker_rebinds_managed_pages_without_draft_decode():
    spec = SimpleNamespace(
        num_kv_heads=1,
        kv_factor=1,
        head_dim=512,
        sliding_window_size=129,
        reuse_policy=ReusePolicy.PRIVATE,
    )
    manager = SimpleNamespace(
        draft_layer_ids=(2, 3, 4),
        get_layer_cache_spec=lambda _: spec,
        get_buffers=Mock(return_value=object()),
        max_blocks_per_seq=8,
        draft_page_table=lambda: torch.empty((2, 8), dtype=torch.int32),
    )
    manager.get_draft_kv_cache_view = lambda: manager
    worker = SimpleNamespace(
        _lazy_init=Mock(),
        _prewarm_draft_pages=Mock(),
        _draft_kv_manager=object(),
        max_draft_len=5,
        _win=128,
        _batch_to_slot=torch.empty(2),
        _ctx_len=torch.empty(3),
        _draft_page_versions={0: object()},
        _draft_prepared_batch=object(),
        _draft_page_indices={0: (0, (1,))},
        _managed_residency={42: object()},
        _chunking_ids={42},
        _private_context_history={42: (object(), 100)},
        _table_slots=(0,),
        _prepare_page_tables=Mock(),
        get_draft_kv_cache_manager=lambda _: manager,
        return_confidence=True,
    )
    metadata = SimpleNamespace(request_ids=[42], context_chunking_ids=frozenset())
    draft = SimpleNamespace(
        num_stages=3,
        _attn_params={"head_dim": 512},
        context_kv_only=True,
        is_dspark_context_worker=True,
    )

    def initialize(*args):
        assert not worker.return_confidence

    worker._lazy_init.side_effect = initialize
    prepare_args = (
        worker,
        draft,
        metadata,
        SimpleNamespace(num_contexts=1),
        SimpleNamespace(get_resource_manager=lambda _: manager),
    )
    with (
        patch.object(torch, "full", side_effect=torch.OutOfMemoryError("draft page table")),
        pytest.raises(torch.OutOfMemoryError, match="draft page table"),
    ):
        DSv41DSparkWorker.prepare_managed_draft_cache(*prepare_args)
    assert worker._draft_kv_manager is None
    worker._prepare_page_tables.assert_not_called()

    DSv41DSparkWorker.prepare_managed_draft_cache(*prepare_args)
    assert worker._draft_kv_manager is manager
    assert worker._draft_prepared_batch is None
    assert not worker._managed_residency
    assert not worker._private_context_history
    assert torch.all(worker._draft_block_tables == BAD_PAGE_INDEX)
    worker._prepare_page_tables.assert_called_once_with(
        [42], 1, paused_in_place_ids=frozenset(), context_chunking_ids=frozenset()
    )
    for return_tokens in (False, True):
        proposals = DSv41DSparkWorker._draft_gen_block_batched(
            worker,
            draft,
            SimpleNamespace(request_ids=[CUDA_GRAPH_DUMMY_REQUEST_ID]),
            None,
            torch.empty((1, 6), dtype=torch.int32),
            None,
            num_contexts=0,
            batch_size=1,
            total_target_tokens=6,
            position_ids=None,
            return_tokens=return_tokens,
        )
        if return_tokens:
            assert proposals.dtype == torch.int32 and proposals.shape == (1, 5)
        else:
            assert proposals is None


def test_retained_pages_preserve_context_holes_and_reject_missing_generation_kv():
    manager = SimpleNamespace(
        tokens_per_block=128,
        max_blocks_per_seq=16,
        layer_offsets={8: 11, 9: 12},
        layer_to_pool_mapping_dict={11: 3, 12: 3},
        get_layer_page_index_scale=lambda _: 2,
        _get_cache_view_page_stride=lambda scale, factor: 1,
    )
    worker = SimpleNamespace(_draft_kv_manager=manager, _draft_layer_ids=(8, 9), _win=128)
    indices = [BAD_PAGE_INDEX] * 4 + [7, 2]
    cache = SimpleNamespace(
        history_length=640, num_blocks=6, get_base_page_indices=lambda pool: indices
    )
    assert DSv41DSparkWorker._page_indices(worker, cache, False) == (4, (14, 4))
    indices[4] = BAD_PAGE_INDEX
    assert DSv41DSparkWorker._page_indices(worker, cache, True) == (4, (BAD_PAGE_INDEX, 4))
    with pytest.raises(ValueError, match="missing retained draft KV"):
        DSv41DSparkWorker._page_indices(worker, cache, False)


def test_private_page_tables_follow_request_lifetime_and_batch_order(monkeypatch):
    caches = {
        42: SimpleNamespace(
            history_length=140, page_storage_version=1, num_blocks=2, is_active=True
        ),
        43: SimpleNamespace(
            history_length=268, page_storage_version=1, num_blocks=3, is_active=True
        ),
    }
    tables = {id(caches[42]): (0, (7, 8)), id(caches[43]): (1, (9, 10))}
    storage = torch.full((6, 8), BAD_PAGE_INDEX, dtype=torch.int32)
    worker = DSv41DSparkWorker(SimpleNamespace(max_draft_len=5), Mapping())
    worker._draft_kv_manager = SimpleNamespace(
        kv_cache_map=caches,
        tokens_per_block=128,
        enable_block_reuse=True,
        draft_page_table_prepared=lambda _: False,
        overwrite_draft_page_table=Mock(side_effect=lambda _: nullcontext()),
    )
    worker._draft_reuse_policy = ReusePolicy.PRIVATE
    worker._graph_dummy_id_floor = 1 << 60
    worker._req_to_slot = {42: 0, 43: 1}
    worker._managed_residency = dict(caches)
    worker._scratch_slot = 2
    worker._win = 128
    worker._ctx_len = torch.tensor([140, 268, 0])
    worker._valid_len = torch.tensor([128, 128, 0])
    worker._position_initialized = torch.ones(3, dtype=torch.bool)
    worker._draft_capacities = torch.zeros(3, dtype=torch.long)
    worker._batch_to_slot = torch.full((3,), 2, dtype=torch.long)
    worker._draft_table_storage = storage
    worker._draft_slot_block_tables = storage[:3]
    worker._draft_fallback_block_tables = storage[3:]
    worker._draft_block_tables = worker._draft_fallback_block_tables
    worker._draft_managed_block_tables = torch.full((3, 8), BAD_PAGE_INDEX, dtype=torch.int32)
    worker._host_slots = torch.empty(3, dtype=torch.long)
    worker._host_capacities = torch.empty(3, dtype=torch.long)
    worker._page_indices = lambda cache, *_: tables[id(cache)]
    worker._slot_upload = device_copy.DeviceCopyBuffer(
        worker._batch_to_slot, site=DSparkCopySite.REQUEST_SLOTS
    )
    worker._capacity_upload = device_copy.DeviceCopyBuffer(
        worker._draft_capacities, site=DSparkCopySite.ROW_TOKEN_CAPACITIES
    )
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(query=lambda: True, record=lambda: None)
    )
    monkeypatch.setattr("tensorrt_llm._torch.speculative.dspark_v41.prefer_pinned", lambda: False)
    worker._prepare_page_tables([42, 43], 0)
    assert worker._draft_block_tables[0, :2].tolist() == [7, 8]
    assert worker._draft_block_tables[1, 1:3].tolist() == [9, 10]
    worker._prepare_page_tables([43, 42], 0)
    assert worker._draft_block_tables[0, 1:3].tolist() == [9, 10]
    assert worker._draft_block_tables[1, :2].tolist() == [7, 8]
    assert worker._batch_to_slot.tolist() == [1, 0, 2]
    assert worker._draft_capacities.tolist() == [384, 256, 0]
    worker._draft_kv_manager.overwrite_draft_page_table.assert_called_with(3)

    with pytest.raises(ValueError, match="exceeds the allocated page-table rows"):
        worker._prepare_page_tables([42, 0, 0, 0], 0)
    assert worker._batch_to_slot.tolist() == [1, 0, 2]
    assert worker._req_to_slot == {42: 0, 43: 1}

    previous_cache = caches[42]
    caches[42] = SimpleNamespace(
        history_length=141, page_storage_version=2, num_blocks=2, is_active=True
    )
    tables[id(caches[42])] = (0, (7, 11))
    original_copy = device_copy.copy

    def fail_page_upload(site, *args, **kwargs):
        if site is DSparkCopySite.PAGE_TABLE_ENTRIES:
            raise torch.OutOfMemoryError("draft page upload")
        return original_copy(site, *args, **kwargs)

    with (
        monkeypatch.context() as patch,
        pytest.raises(torch.OutOfMemoryError, match="draft page upload"),
    ):
        patch.setattr(device_copy, "copy", fail_page_upload)
        worker._prepare_page_tables([43, 42], 0)
    assert worker._draft_block_tables[1, :2].tolist() == [7, 8]
    assert worker._managed_residency[42] is previous_cache

    caches[42].history_length = 144
    worker._prepare_page_tables([43, 42], 0)
    assert worker._draft_block_tables[1, :2].tolist() == [7, 11]
    assert worker._managed_residency[42] is caches[42]
    assert worker._ctx_len[worker._req_to_slot[42]] == 144

    worker._prepare_page_tables([43], 0, paused_in_place_ids=frozenset({42}))
    assert worker._req_to_slot[42] == 0
    assert worker._batch_to_slot.tolist() == [1, 2, 2]
    assert worker._draft_capacities.tolist() == [384, 0, 0]

    # A narrower window can advance inside one native history block.
    worker._draft_kv_manager.tokens_per_block = 256
    caches[43].history_length = 383
    caches[43].num_blocks = 2
    tables[id(caches[43])] = (0, (9, 10))
    worker._prepare_page_tables([43], 0)
    caches[43].history_length = 384
    tables[id(caches[43])] = (1, (10,))
    worker._prepare_page_tables([43], 0)
    assert worker._draft_block_tables[0, :3].tolist() == [BAD_PAGE_INDEX, 10, BAD_PAGE_INDEX]

    # Once the target publishes a native table, generation reads its addressable extent.
    worker._draft_kv_manager.draft_page_table_prepared = lambda _: True
    native = torch.full((3, 8), BAD_PAGE_INDEX, dtype=torch.int32)
    native[0, 1:3] = torch.tensor([21, 22])
    worker._draft_managed_block_tables.copy_(native)
    worker._draft_kv_manager.page_table_conversion_state = lambda: native
    worker._prepare_page_tables([43], 0)
    torch.testing.assert_close(worker._draft_block_tables, native)
    assert worker._draft_capacities.tolist() == [8 * 256, 0, 0]
    # A discarded metadata copy must be retried even if the target's batch is unchanged.
    with monkeypatch.context() as patch:
        patch.setattr(device_copy, "CHECK_MODE", False)
        worker._slot_upload.invalidate()
        worker._batch_to_slot.fill_(2)
        worker._prepare_page_tables([43], 0)
        assert worker._batch_to_slot.tolist() == [1, 2, 2]
    # A different request still needs its own slot even if it aliases the
    # same cache and the target's physical page conversion can be reused.
    caches[44] = caches[43]
    worker._prepare_page_tables([44], 0)
    assert 43 not in worker._req_to_slot
    assert 44 in worker._req_to_slot

    # A suspended request can resume with host history behind accepted tokens.
    worker._prepare_page_tables([43, 44], 0)
    accepted = torch.tensor([[11, 12, 13]], dtype=torch.int32)
    position = caches[43].history_length + 3
    _, _, start, _, _, frames, valid = worker._advance_ragged_generation_state(
        worker._batch_to_slot[:1],
        accepted,
        torch.tensor([3]),
        torch.arange(position, position + 3),
        torch.tensor([0]),
        num_rows=3,
    )
    assert start.tolist() == [position + 3]
    assert frames[valid].tolist() == [position + 1, position + 2]

    worker._prepare_page_tables([42], 1, context_chunking_ids=frozenset({42}))
    slot = worker._req_to_slot[42]
    worker._valid_len[slot].fill_(48)
    worker._prepare_page_tables([44], 1)
    worker._prepare_page_tables([42], 1)
    assert worker._req_to_slot[42] == slot
    assert worker._valid_len[slot] == 48
    worker._prepare_page_tables([44], 1)
    assert 42 not in worker._req_to_slot

    draft = SimpleNamespace(write_context_pages=Mock())

    def seed_chunk(start, end, capture_len):
        positions = torch.arange(start, end)
        DSv41DSparkWorker._seed_context_windows(
            worker,
            draft,
            SimpleNamespace(
                request_ids=[42],
                context_capture_lens=(capture_len,),
                get_hidden_states=lambda _: positions[:, None].float(),
            ),
            SimpleNamespace(num_contexts=1, _seq_lens=[positions.numel()]),
            positions,
            positions.numel(),
        )

    caches[42].history_length = 0
    worker._prepare_page_tables([42], 1, context_chunking_ids=frozenset({42}))
    seed_chunk(0, 160, 100)
    caches[42].history_length = 160
    caches[42].is_active = False
    worker._prepare_page_tables([44], 1)
    assert 42 not in worker._req_to_slot
    caches[42].is_active = True
    worker._prepare_page_tables([42], 1)
    seed_chunk(160, 200, 40)
    slot = worker._req_to_slot[42]
    assert worker._ctx_len[slot] == 200
    assert worker._valid_len[slot] == 128


@pytest.mark.parametrize(
    "chunks,captures,policy,swa_scratch",
    [
        ([100, 80], [100, 80], ReusePolicy.PRIVATE, False),
        ([40, 140], [0, 140], ReusePolicy.PRIVATE, False),
        ([180], [180], ReusePolicy.REQUIRED, False),
        ([512], [512], ReusePolicy.REQUIRED, True),
    ],
    ids=["chunked", "held-tail", "required-reusable", "required-swa-scratch"],
)
def test_context_seed_preserves_draft_pages_for_their_reuse_policy(
    chunks, captures, policy, swa_scratch
):
    if captures[0] == 0:
        from tensorrt_llm._torch.pyexecutor.scheduler.ctx_decoder_batch import CtxDecoderBatcher
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        scheduler = object.__new__(KVCacheV2Scheduler)
        scheduler.max_num_tokens, scheduler.chunk_unit_size = 180, 1
        scheduler.max_num_requests = 1
        scheduler._context_init_state_value = 0
        scheduler._ctx_demote_uncached_tokens = 0
        scheduler._ctx_decoder_held = False
        scheduler._ctx_pair_deferred = frozenset()
        scheduler.chunking_policy = None
        scheduler._num_ctx_decoder_hold_passes = scheduler._num_ctx_decoder_held_requests = 0
        executor = SimpleNamespace(
            model_engine=SimpleNamespace(replays_final_windows_only=lambda: True),
            dist=SimpleNamespace(tp_allgather_int64=lambda values: torch.tensor([values, values])),
        )
        batcher = CtxDecoderBatcher(executor, scheduler, 140)
        context_fields = dict(
            is_context_only_request=True,
            is_dummy=False,
            is_attention_dp_dummy=False,
            is_first_context_chunk=True,
            state_value=scheduler._context_init_state_value,
            py_uncached_prefill_tokens=None,
            py_ctx_decoder_holds=0,
            py_csa2_remote_tail_mode=None,
            context_current_position=0,
            prompt_len=180,
            context_remaining_length=180,
        )
        request = SimpleNamespace(request_id=42, **context_fields)
        backlog = SimpleNamespace(request_id=43, **context_fields)
        batcher.before_schedule([request, backlog], set())
        assert scheduler._ctx_decoder_hold_window == 140
        first_chunk = scheduler._ctx_decoder_hold_chunk(request, 180)
        assert request.py_ctx_decoder_holds == 1 and scheduler._ctx_decoder_held
        chunks = [first_chunk, 180 - first_chunk]
        assert chunks == [40, 140]
        batcher.after_schedule()
        assert scheduler._ctx_decoder_hold_window == 0
        assert scheduler._num_ctx_decoder_hold_passes == 1
    page_size = 128 if swa_scratch else 256
    first_pages = (BAD_PAGE_INDEX, BAD_PAGE_INDEX, 7, 8) if swa_scratch else (7, BAD_PAGE_INDEX)
    peer_pages = (BAD_PAGE_INDEX, BAD_PAGE_INDEX, 31, BAD_PAGE_INDEX) if swa_scratch else (19, 31)
    block_tables = torch.tensor([first_pages, peer_pages], dtype=torch.int32)
    worker = SimpleNamespace(
        _draft_reuse_policy=policy,
        _draft_kv_manager=SimpleNamespace(
            enable_block_reuse=True,
            enable_swa_scratch_reuse=swa_scratch,
            tokens_per_block=page_size,
        ),
        _win=128,
        _req_to_slot={42: 0, 43: 1},
        _scratch_slot=2,
        _chunking_ids=set(),
        _private_context_history={},
        _ctx_len=torch.zeros(3, dtype=torch.long),
        _valid_len=torch.zeros(3, dtype=torch.long),
        _batch_to_slot=torch.tensor([0, 1]),
        _draft_kv_buffers=(),
        _draft_block_tables=block_tables,
        _draft_page_indices={0: (0, first_pages), 1: (0, peer_pages)},
        _draft_capacities=torch.tensor([len(first_pages), len(peer_pages)]) * page_size,
    )
    written = {}

    def write(hidden, frames, mask, _, tables, capacities):
        for values, frame_row, live, table, capacity in zip(
            hidden, frames, mask, tables, capacities
        ):
            for frame, value in zip(frame_row[live].tolist(), values[live, 0].tolist()):
                token = frame - 1
                assert 0 <= token < capacity
                page, local_token = divmod(token, page_size)
                assert table[page] != BAD_PAGE_INDEX
                written[int(table[page]), local_token] = value

    draft = SimpleNamespace(write_context_pages=Mock(side_effect=write))
    offset = 0
    for chunk, (length, capture_len) in enumerate(zip(chunks, captures)):
        positions = torch.arange(offset, offset + length)
        request_ids, lengths, capture_lens = [42], [length], [capture_len]
        if chunk == len(chunks) - 1:
            # The 80-token tail in the chunked case is sorted behind this peer.
            positions = torch.cat((positions, torch.arange(256, 384)))
            request_ids.append(43)
            lengths.append(128)
            capture_lens.append(128)
        metadata = SimpleNamespace(
            context_capture_lens=tuple(capture_lens),
            request_ids=request_ids,
            host_position_ids=positions,
            get_hidden_states=lambda count: positions[:, None].float(),
        )
        DSv41DSparkWorker._seed_context_windows(
            worker,
            draft,
            metadata,
            SimpleNamespace(num_contexts=len(request_ids), _seq_lens=lengths),
            positions,
            positions.numel(),
        )
        offset += length
        if capture_len == 0:
            assert not written
            assert worker._ctx_len[0] == offset
            assert worker._valid_len[0] == 0
    assert worker._ctx_len.tolist() == [sum(chunks), 384, 0]
    assert worker._valid_len.tolist() == [128, 128, 0]
    if swa_scratch:
        assert [written[7, token] for token in range(128)] == list(range(256, 384))
        assert [written[8, token] for token in range(128)] == list(range(384, 512))
        assert {page for page, _ in written} == {7, 8, 31}
        return
    first = 0 if policy is ReusePolicy.REQUIRED else 52
    assert [written[7, token] for token in range(first, 180)] == list(range(first, 180))
    assert [written[31, token] for token in range(128)] == list(range(256, 384))
    assert {page for page, _ in written} == {7, 31}


def test_prepare_page_tables_uses_deferred_logical_history_on_slot_reentry(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    indices = [7, 8]
    cache = SimpleNamespace(
        history_length=21,
        page_storage_version=1,
        num_blocks=2,
        is_active=True,
        get_base_page_indices=lambda pool: indices,
    )
    manager = object.__new__(CSA2CacheManager)
    manager.kv_cache_map = {42: cache}
    manager._deferred_hist_len = {42: 80}
    manager.tokens_per_block = 128
    manager.max_blocks_per_seq = 8
    manager.layer_offsets = {8: 11}
    manager.layer_to_pool_mapping_dict = {11: 3}
    manager.get_layer_page_index_scale = lambda _: 1
    manager._get_cache_view_page_stride = lambda scale, factor: 1
    manager.draft_page_table_prepared = lambda _: False
    manager.overwrite_draft_page_table = Mock(side_effect=lambda _: nullcontext())

    storage = torch.full((6, 8), BAD_PAGE_INDEX, dtype=torch.int32)
    worker = DSv41DSparkWorker(SimpleNamespace(max_draft_len=5), Mapping())
    worker._draft_kv_manager = manager
    worker._draft_layer_ids = (8,)
    worker._draft_reuse_policy = ReusePolicy.PRIVATE
    worker._graph_dummy_id_floor = 1 << 60
    worker._req_to_slot = {42: 0}
    worker._managed_residency = {42: cache}
    worker._scratch_slot = 2
    worker._win = 128
    worker._ctx_len = torch.tensor([80, 0, 0])
    worker._valid_len = torch.tensor([80, 0, 0])
    worker._position_initialized = torch.ones(3, dtype=torch.bool)
    worker._draft_capacities = torch.zeros(3, dtype=torch.long)
    worker._batch_to_slot = torch.full((3,), 2, dtype=torch.long)
    worker._draft_table_storage = storage
    worker._draft_slot_block_tables = storage[:3]
    worker._draft_fallback_block_tables = storage[3:]
    worker._draft_block_tables = worker._draft_fallback_block_tables
    worker._draft_managed_block_tables = torch.full((3, 8), BAD_PAGE_INDEX, dtype=torch.int32)
    worker._host_slots = torch.empty(3, dtype=torch.long)
    worker._host_capacities = torch.empty(3, dtype=torch.long)
    worker._slot_upload = device_copy.DeviceCopyBuffer(
        worker._batch_to_slot, site=DSparkCopySite.REQUEST_SLOTS
    )
    worker._capacity_upload = device_copy.DeviceCopyBuffer(
        worker._draft_capacities, site=DSparkCopySite.ROW_TOKEN_CAPACITIES
    )
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(query=lambda: True, record=lambda: None)
    )
    monkeypatch.setattr("tensorrt_llm._torch.speculative.dspark_v41.prefer_pinned", lambda: False)

    # Request 42 is absent for an iteration while its cache stays active (not suspended),
    # releasing its slot and residency entry without flushing deferred history.
    worker._prepare_page_tables([], 0)
    assert 42 not in worker._req_to_slot
    assert 42 not in worker._managed_residency

    # On re-entry, _prepare_page_tables must seed _ctx_len/_valid_len from logical history (80),
    # not the stale native cache.history_length (21).
    worker._prepare_page_tables([42], 0)
    slot = worker._req_to_slot[42]
    assert int(worker._ctx_len[slot]) == 80
    assert int(worker._valid_len[slot]) == 80

    # _prepare_page_tables also passes deferred logical history to _page_indices for window start.
    cache.history_length = 200
    cache.num_blocks = 3
    cache.page_storage_version = 2
    indices[:] = [BAD_PAGE_INDEX, 9, 10]
    manager._deferred_hist_len[42] = 260
    worker._prepare_page_tables([42], 0)
    assert worker._draft_page_indices[slot] == (1, (9, 10))
