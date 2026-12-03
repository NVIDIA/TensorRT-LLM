# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash disagg drafter context-window transfer: the context side records one event after the context store; the
generation side seeds received lengths when the request first holds a real slot."""

from collections import deque
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker

pytestmark = pytest.mark.cpu_only

FLOOR = 1 << 40  # request ids from here on are CUDA-graph padding dummies
PAGE = 16


class _StopAfterStore(Exception):
    """Ends the forward right after the context store; drafting is not under test."""


def _ctx_worker(log):
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._ctx_buf_inited = False  # skips the batch-to-slot rebuild after the store
    worker._ctx_block_tables = torch.zeros(2, 4, dtype=torch.int32)
    worker._ctx_len = torch.zeros(3, dtype=torch.long)
    worker._ctx_base_pages = torch.zeros(3, dtype=torch.long)
    worker._ctx_len_host = [0, 0, 0]
    worker._ctx_base_host = [0, 0, 0]
    worker._ctx_unified_cache = False
    worker._req_ctx_pos = {}
    worker._req_to_slot = {}
    worker._accept_stats = None
    for name in (
        "get_draft_kv_cache_manager",
        "_lazy_init_ctx_buffers",
        "_execute_guided_decoder_if_present",
        "_prepare_attn_metadata_for_dflash",
        "_prepare_kv_for_draft_forward",
    ):
        setattr(worker, name, Mock(return_value=None))
    worker._refresh_ctx_block_tables = Mock(return_value=True)
    worker.sample_and_accept_draft_tokens = Mock(return_value=(None, None))
    worker.prepare_1st_drafter_inputs = Mock(side_effect=_StopAfterStore)

    def store(draft_model, spec_metadata, attn_metadata, position_ids, total_target_tokens):
        # What the real store leaves on the host: slots and their stored lengths.
        log.append("store")
        for slot, rid in enumerate(spec_metadata.request_ids[: attn_metadata.num_contexts]):
            worker._req_to_slot[rid] = slot
            worker._ctx_len_host[slot] = 100 + slot
            worker._ctx_base_host[slot] = slot

    worker._store_prefill_context = store
    worker.engage_disagg_draft_kv()
    return worker


def test_event_is_recorded_after_the_context_store(monkeypatch):
    log = []

    class _Event:
        def record(self, stream=None):
            log.append(self)

    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    worker = _ctx_worker(log)
    attn_metadata = SimpleNamespace(num_seqs=3, num_contexts=2, kv_cache_manager=None)
    spec_metadata = SimpleNamespace(
        runtime_draft_len=3, is_cuda_graph=False, request_ids=[11, 12, 13]
    )
    with pytest.raises(_StopAfterStore):
        worker._forward_impl(
            torch.zeros(8, dtype=torch.int32),
            torch.arange(8),
            None,
            torch.zeros(8, 4),
            attn_metadata,
            spec_metadata,
            SimpleNamespace(),
        )
    store, event = log
    assert store == "store" and isinstance(event, _Event)
    assert worker.take_disagg_draft_ctx_ready(11) == (event, 100, 0)
    assert worker.take_disagg_draft_ctx_ready(12) == (event, 101, 1)
    # The generation request in the batch gets nothing; a taken entry is gone.
    assert worker.take_disagg_draft_ctx_ready(13) is None
    assert worker.take_disagg_draft_ctx_ready(11) is None


def _gen_worker(num_slots=2):
    worker = SimpleNamespace(
        _ctx_buf_inited=True,
        _req_to_slot={},
        _req_ctx_pos={},
        _free_slots=deque(range(num_slots)),
        _graph_dummy_id_floor=FLOOR,
        _dummy_slot=num_slots,
        _ctx_block_tables=torch.zeros(1),
        _max_ctx=1 << 20,
        _ctx_unified_cache=False,
        _ctx_reads_rebased_view=True,
        _ctx_page_size=PAGE,
        _ctx_seed_page_aligned=True,
        _disagg_draft_kv_engaged=False,
        _disagg_draft_ctx_seeds={},  # created by engage_disagg_gen_init_window
        _batch_to_slot_buffer=SimpleNamespace(update=lambda mapping: None),
        writes=[],
    )
    worker._write_ctx_len = lambda updates, bases=None: worker.writes.append(
        (dict(updates), dict(bases or {}))
    )
    worker._assign_slot = partial(DFlashWorker._assign_slot, worker)
    worker._seed_generation_slot = partial(DFlashWorker._seed_generation_slot, worker)
    worker._check_disagg_draft_ctx_pool_bound = partial(
        DFlashWorker._check_disagg_draft_ctx_pool_bound, worker
    )
    worker._bound_disagg_draft_ctx_map = DFlashWorker._bound_disagg_draft_ctx_map
    worker.seed = partial(DFlashWorker.seed_disagg_draft_ctx, worker)
    return worker


def _prepare(worker, request_ids, num_generations, positions):
    """One prepare() of a batch whose rows each hold one token at ``positions``."""
    meta = SimpleNamespace(
        request_ids=request_ids,
        num_generations=num_generations,
        _batch_indices_buffer=SimpleNamespace(update=lambda indices: None),
        _dflash_worker=worker,
        host_position_ids=torch.tensor(positions, dtype=torch.int32),
        seq_lens=[1] * len(request_ids),
    )
    DFlashSpecMetadata.prepare(meta)
    return worker.writes[-1]


def test_received_lengths_are_seeded_when_the_request_first_holds_a_slot():
    worker = _gen_worker()
    worker.seed(7, 9000, 3, 9000)
    worker.seed(8, 33, 0, 33)

    lens, bases = _prepare(worker, [7, FLOOR + 1], 2, [9000, 5])
    slot7 = worker._req_to_slot[7]
    # The slot is cleared, then the seed lands in the same batched write.
    assert lens == {slot7: 9000} and bases == {slot7: 3}
    assert worker._req_ctx_pos[7] == 9000
    # A request not in the batch keeps its seed for its own first step.
    assert worker._disagg_draft_ctx_seeds == {8: (33, 0, 33)}
    # The padding dummy never holds a slot, so nothing seeds the dummy slot.
    assert worker._dummy_slot not in lens

    lens, bases = _prepare(worker, [7, 8], 2, [9001, 33])
    slot8 = worker._req_to_slot[8]
    assert lens == {slot8: 33} and bases == {slot8: 0}
    assert worker._disagg_draft_ctx_seeds == {}
    # Seeds apply once: a later step leaves the slots to the drafter.
    assert _prepare(worker, [7, 8], 2, [9002, 34]) == ({}, {})
