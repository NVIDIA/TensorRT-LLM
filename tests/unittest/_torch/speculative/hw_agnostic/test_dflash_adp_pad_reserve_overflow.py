# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DFlash over the shared KV cache when a row's context outgrows its pages.

The attention-DP pad reserve pads every use under one id with one page. DFlash
used to give that id a real drafter slot, which kept its length across
consecutive pads and grew by the accepted count each step: by the fifth pad in
a row the drafter block left the page. With the attention-op tables
(BAD_PAGE_INDEX kept) the device check trapped; with the default table backend
(BAD_PAGE_INDEX mapped to page 0) nothing noticed and the block was written
into page 0, another request's.

Each test runs the built-in step -- prepare, block-table refresh, step store,
commit -- for eight steps in a row on the CPU, over both table backends, and
then writes the drafter's block through the same table, as the MLA drafter
does. Page 0 belongs to a request outside the batch and must stay bit for bit.
"""

import importlib
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import (
    ADP_PAD_RESERVE_REQUEST_ID,
    ATTENTION_DP_DUMMY_REQUEST_ID,
    is_adp_pad_request_id,
)
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker

dflash = importlib.import_module(DFlashWorker.__module__)

# Not hardware-agnostic: DFlashSpecMetadata.prepare polls the refusal count only outside a CUDA graph capture
# (torch.cuda.is_current_stream_capturing), which raises on a CUDA build of torch without a device (CPU-only
# nodes). The tensors stay on the CPU; the test needs a CUDA device present.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="DFlash's prepare asks the CUDA runtime about graph capture",
)

PAGE = 32
BLOCK = 8  # the drafter block
TOKENS_PER_STEP = 8  # 1 + 7 draft tokens: the step store's rows
ACCEPTED = 4  # tokens committed per step
MAX_BATCH = 4
WIDTH = 4  # block-table columns
NUM_PAGES = 8
OWN_PAGE = 5  # the row's single page
VICTIM_PAGE = 0  # another request's page
DIM = 16
STEPS = 8
GRAPH_DUMMY_FLOOR = (1 << 64) - 1 - 7
REAL_ID = 77

#: Unallocated block-table entries: the attention-op tables keep BAD_PAGE_INDEX; the default
#: backend (copyBatchBlockOffsetsToDevice) maps it to page 0.
BACKENDS = {"attention_op_tables": -1, "default_maps_bad_to_page_0": 0}


def _worker(backend, capacity_by_id):
    worker = object.__new__(DFlashWorker)
    num_slots = MAX_BATCH + 1
    worker._ctx_buf_inited = True
    worker._ctx_len = torch.zeros(num_slots, dtype=torch.long)
    worker._ctx_len_host = [0] * num_slots
    worker._ctx_base = None
    worker._ctx_keep = False
    worker._ctx_paged = True
    worker._ctx_unified_cache = True
    worker._max_ctx = 4096
    worker._dummy_slot = MAX_BATCH
    worker._batch_to_slot = torch.zeros(num_slots, dtype=torch.long)
    worker._req_to_slot = {}
    worker._req_ctx_pos = {}
    worker._free_slots = deque(range(MAX_BATCH))
    worker._graph_dummy_id_floor = GRAPH_DUMMY_FLOOR
    worker._ctx_page_size = PAGE
    worker._compute_block_size = BLOCK
    worker._ctx_pool_idx = 0
    worker._ctx_block_offset = 0
    worker._ctx_block_divisor = 1
    worker._ctx_block_tables = torch.zeros(num_slots, WIDTH, dtype=torch.int32)
    worker._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long)
    worker._ctx_block_cols = torch.arange(1, WIDTH + 1, dtype=torch.long)
    worker._ctx_kv_manager = SimpleNamespace(
        kv_cache_map={rid: SimpleNamespace(capacity=c) for rid, c in capacity_by_id.items()}
    )
    # As _init_ctx_block_tables decides: the host capacity bounds the extent only where the
    # table maps BAD_PAGE_INDEX to page 0.
    if BACKENDS[backend] == 0:
        worker._ctx_alloc_pages = torch.full((num_slots,), WIDTH, dtype=torch.long)
    worker._ctx_refused_rows = torch.zeros(1, dtype=torch.long)
    worker._ctx_refused_host = torch.zeros(1, dtype=torch.long)
    worker._ctx_refused_seen = 0
    # One MLA layer: [pages, K/V, heads, page, dim].
    pool = torch.zeros(NUM_PAGES, 1, 1, PAGE, DIM)
    pool[VICTIM_PAGE] = torch.randn(1, 1, PAGE, DIM, generator=torch.Generator().manual_seed(1))
    worker._ctx_kv_buf = [pool]
    return worker


def _metadata(worker, request_id):
    # A generation row of 1 + 7 tokens from position 7, as the pad reserve's generation dummy.
    return SimpleNamespace(
        request_ids=[request_id],
        num_generations=1,
        seq_lens=[TOKENS_PER_STEP],
        host_position_ids=torch.arange(7, 7 + TOKENS_PER_STEP),
        batch_indices_cuda=torch.zeros(MAX_BATCH + 1, dtype=torch.int),
        step_input_stager=None,
        _dflash_worker=worker,
    )


def _block_offsets(bad):
    row = [OWN_PAGE] + [bad] * (WIDTH - 1)
    return torch.tensor([row], dtype=torch.int32)[None, :, None, :].expand(1, 1, 2, WIDTH)


def _run_steps(worker, request_id, backend, steps=STEPS):
    """The built-in DFlash generation step, ``steps`` times in a row for a batch of one row."""
    attn_metadata = SimpleNamespace(kv_cache_block_offsets=_block_offsets(BACKENDS[backend]))
    rows = torch.arange(1)
    advertised = []
    for _ in range(steps):
        DFlashSpecMetadata.prepare(_metadata(worker, request_id))
        assert worker._refresh_ctx_block_tables(attn_metadata, 1)
        slots = worker._batch_to_slot[:1].clone()
        k_new = torch.ones(TOKENS_PER_STEP, 1, 1, DIM)
        worker._store_step_context(
            None,
            torch.zeros(TOKENS_PER_STEP, 1),
            slots,
            rows,
            worker._ctx_len[slots].clone(),
            torch.full((1,), ACCEPTED, dtype=torch.long),
            hoisted=(None, k_new, None),
        )
        num_ctx = worker._commit_context(slots, torch.full((1,), ACCEPTED, dtype=torch.long), rows)
        advertised.append(int(num_ctx[0]))
        # The drafter appends its block after the advertised context through the same table.
        positions = (num_ctx.unsqueeze(1) + torch.arange(BLOCK)).reshape(-1)
        worker._store_context_kv_paged(
            torch.full((BLOCK, 1, 1, DIM), 2.0), None, rows.repeat_interleave(BLOCK), positions
        )
    return advertised


def test_both_padding_ids_are_padding_rows():
    assert is_adp_pad_request_id(ATTENTION_DP_DUMMY_REQUEST_ID)
    assert is_adp_pad_request_id(ADP_PAD_RESERVE_REQUEST_ID)
    assert not is_adp_pad_request_id(REAL_ID)
    assert ADP_PAD_RESERVE_REQUEST_ID < GRAPH_DUMMY_FLOOR  # what used to give it a real slot


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_the_pad_reserve_padding_eight_steps_in_a_row_stays_on_its_page(backend):
    worker = _worker(backend, {ADP_PAD_RESERVE_REQUEST_ID: PAGE})
    victim = worker._ctx_kv_buf[0][VICTIM_PAGE].clone()

    advertised = _run_steps(worker, ADP_PAD_RESERVE_REQUEST_ID, backend)

    # The dummy slot, emptied after every step: the pad attends nothing and writes from column 0.
    assert ADP_PAD_RESERVE_REQUEST_ID not in worker._req_to_slot
    assert int(worker._batch_to_slot[0]) == worker._dummy_slot
    assert advertised == [0] * STEPS
    assert torch.equal(worker._ctx_kv_buf[0][VICTIM_PAGE], victim)
    assert int(worker._ctx_refused_rows[0]) == 0
    assert list(worker._free_slots) == list(range(MAX_BATCH))


def test_assign_slot_refuses_the_pad_reserve():
    worker = _worker("attention_op_tables", {})

    assert worker._assign_slot(ADP_PAD_RESERVE_REQUEST_ID) is None
    assert worker._req_to_slot == {}
    assert worker._assign_slot(REAL_ID) == 0


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_a_row_past_its_allocation_is_refused_and_counted_not_written_to_page_0(backend):
    # A real request that grows as the reserve's slot used to: one page, from position 7, 4 a step.
    worker = _worker(backend, {REAL_ID: PAGE})
    victim = worker._ctx_kv_buf[0][VICTIM_PAGE].clone()

    advertised = _run_steps(worker, REAL_ID, backend)

    limit = PAGE - BLOCK
    lengths = [7 + ACCEPTED * (k + 1) for k in range(STEPS)]
    assert advertised == [min(n, limit) for n in lengths]
    assert int(worker._ctx_block_counts[0]) == 1  # the allocation's extent, on both backends
    assert int(worker._ctx_refused_rows[0]) == sum(n > limit for n in lengths) == 4
    assert torch.equal(worker._ctx_kv_buf[0][VICTIM_PAGE], victim)
    # Everything the row wrote is on its own page.
    touched = (worker._ctx_kv_buf[0].flatten(1) != 0).any(dim=1).nonzero().flatten().tolist()
    assert touched == sorted({VICTIM_PAGE, OWN_PAGE})


def test_the_debug_switch_keeps_the_device_check(monkeypatch):
    monkeypatch.setattr(dflash, "_ALLOC_CHECK_DEBUG", True)
    monkeypatch.setattr(DFlashWorker, "_log_allocation_shortfall", lambda *args: None)
    worker = _worker("attention_op_tables", {REAL_ID: PAGE})

    with pytest.raises(RuntimeError, match="falls outside the pages"):
        _run_steps(worker, REAL_ID, "attention_op_tables")


def test_the_host_extent_is_the_managers_capacity_in_pages():
    worker = _worker("default_maps_bad_to_page_0", {REAL_ID: PAGE + 1, 78: 3 * PAGE})

    worker._stage_alloc_pages([REAL_ID, 78, 79], None)

    # A row without a cache keeps the table width.
    assert worker._ctx_alloc_pages[:3].tolist() == [2, 3, WIDTH]


def test_refusals_are_reported_from_the_lagged_host_copy():
    worker = _worker("attention_op_tables", {})
    worker._ctx_refused_rows.fill_(3)

    worker._poll_alloc_refusals()  # reads the previous copy (0), queues this one
    assert worker._ctx_refused_seen == 0
    worker._poll_alloc_refusals()
    assert worker._ctx_refused_seen == 3
