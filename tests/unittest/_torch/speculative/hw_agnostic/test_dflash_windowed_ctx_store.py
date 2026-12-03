# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Windowed context store: a disagg context worker stores only the prompt rows its windowed drafter can read. Driven
through ``DFlashWorker._store_prefill_context`` over chunked, prefix-reuse and short prompts: every row within reach is
stored identically, nothing below it is stored, and the context lengths / bases match the full store."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.speculative.dflash as dflash
from tensorrt_llm._torch.speculative.dflash import DFlashWorker

HID = 8
WINDOW_LEFT = 63  # window 64
MARGIN = 32
REACH = WINDOW_LEFT + 1 + MARGIN
PAGE = 16


@pytest.fixture(autouse=True)
def _eager_store(monkeypatch):
    """The stores here run eagerly; answer the capture query without a device so they run on CPU."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class _Recorder:
    """The fused prefill-store hook: records (batch row, slot position) -> projected row, takes every chunk."""

    def __init__(self):
        self.cache = {}

    def __call__(self, draft_model, projected, start, end, row, block_table, kv_buf):
        assert projected.shape[0] == end - start
        for j, pos in enumerate(range(start, end)):
            self.cache[(row, pos)] = projected[j].clone()
        return True


def _draft_model():
    # Row-wise and exact: a row's projection never depends on which other rows are projected with it.
    return SimpleNamespace(
        fc=object(),
        hidden_norm=object(),
        project_target_hidden=lambda x: x[:, :HID] * 3.0 + x[:, HID:],
        _resolve_block_attention=lambda layer_idx: (False, (WINDOW_LEFT, WINDOW_LEFT)),
        model=SimpleNamespace(layers=[0, 1, 2]),
    )


def _worker() -> DFlashWorker:
    worker = object.__new__(DFlashWorker)
    recorder = _Recorder()
    worker._fused_prefill_store = recorder
    worker._ctx_paged = True
    worker._ctx_kv_buf = [torch.zeros(1, dtype=torch.float32)]
    worker._req_ctx_pos = {}
    worker._ctx_unified_cache = False
    worker._req_to_slot = {}
    worker._free_slots = deque(range(8))
    worker._ctx_len_host = [0] * 8
    worker._ctx_base_host = [0] * 8
    worker._max_ctx = 1 << 20
    worker._ctx_page_size = PAGE
    worker._ctx_block_tables = torch.zeros(8, 64, dtype=torch.int32)
    worker._ctx_block_counts = torch.full((8,), 64, dtype=torch.int64)
    worker._ctx_reuse_addressable = False
    worker._disagg_draft_kv_engaged = True
    worker.writes = []

    def write_ctx_len(lens, bases=None):
        worker.writes.append((dict(lens), dict(bases or {})))
        for slot, value in lens.items():
            worker._ctx_len_host[slot] = value
        for slot, value in (bases or {}).items():
            worker._ctx_base_host[slot] = value

    worker._write_ctx_len = write_ctx_len
    return worker, recorder


def _step(worker, draft_model, chunks, prompt_lens, hs_by_req):
    """One context step: chunks = [(req_id, first_pos, length)]."""
    rows, positions, ids, lens = [], [], [], []
    for req_id, first, length in chunks:
        rows.append(hs_by_req[req_id][first : first + length])
        positions.extend(range(first, first + length))
        ids.append(req_id)
        lens.append(length)
    hs = torch.cat(rows, dim=0)
    spec_metadata = SimpleNamespace(
        get_hidden_states=lambda n: hs[:n],
        host_position_ids=torch.tensor(positions, dtype=torch.int32),
        request_ids=list(ids),
        ctx_prompt_lens=(tuple(ids), [prompt_lens[r] for r in ids]),
    )
    attn_metadata = SimpleNamespace(
        num_ctx_tokens=hs.shape[0],
        num_contexts=len(chunks),
        _seq_lens=torch.tensor(lens, dtype=torch.int32),
        draft_kv_cache_manager=None,
    )
    worker._store_prefill_context(
        draft_model, spec_metadata, attn_metadata, torch.tensor(positions), hs.shape[0]
    )


def _run(monkeypatch, off: bool):
    monkeypatch.setattr(dflash, "_WINDOWED_CTX_STORE_OFF", off)
    monkeypatch.setattr(dflash, "_WINDOWED_CTX_STORE_MARGIN", MARGIN)
    torch.manual_seed(0)
    prompt_lens = {11: 300, 12: 250, 13: 50}
    hs_by_req = {r: torch.randn(n, 2 * HID, dtype=torch.float64) for r, n in prompt_lens.items()}
    worker, recorder = _worker()
    draft_model = _draft_model()
    # Step 1: A's first chunk, B from a reused prefix (first position 100), C whole. Step 2: A's tail.
    _step(worker, draft_model, [(11, 0, 200), (12, 100, 150), (13, 0, 50)], prompt_lens, hs_by_req)
    cache_1 = dict(recorder.cache)
    recorder.cache.clear()
    _step(worker, draft_model, [(11, 200, 100)], prompt_lens, hs_by_req)
    cache_2 = dict(recorder.cache)
    # Key the stores by (request, slot position).
    by_req = {((11, 12, 13)[row], pos): value for (row, pos), value in cache_1.items()}
    for (row, pos), value in cache_2.items():
        assert row == 0
        by_req[(11, pos)] = value
    return by_req, worker, prompt_lens


@pytest.mark.cpu_only
def test_window_rows_identical_and_nothing_below(monkeypatch):
    on, worker_on, prompt_lens = _run(monkeypatch, False)
    off, worker_off, _ = _run(monkeypatch, True)
    # Same context lengths, bases and per-request positions.
    assert worker_on.writes == worker_off.writes
    assert worker_on._req_ctx_pos == worker_off._req_ctx_pos
    assert worker_on._ctx_len_host == worker_off._ctx_len_host
    # The off path stores every prompt row (B from its reused prefix on).
    assert len(off) == 300 + 150 + 50
    for (req, pos), value in off.items():
        if pos >= prompt_lens[req] - REACH:
            assert (req, pos) in on, (req, pos)
            assert torch.equal(on[(req, pos)], value)
    for req, pos in on:
        assert pos >= prompt_lens[req] - REACH
    # A: 300 - 96 = 204 -> 96 rows; B: 250 - 96 = 154 -> 96 rows; C: all 50.
    assert len(on) == 96 + 96 + 50
