# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for model-directed batched and generic context KV writes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashWorker


def _make_worker(fast_store, block_tables, page_size=4) -> DFlashWorker:
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._ctx_paged = True
    worker._ctx_kv_buf = [torch.empty((1,))]
    worker._ctx_block_tables = block_tables
    worker._ctx_page_table = None
    worker._ctx_page_size = page_size
    worker._ctx_block_counts = None
    worker._ctx_block_counts_host = [8, 8]
    worker._max_ctx = 32
    worker._history_window = 4
    worker._history_retention = 4
    worker._req_ctx_pos = {}
    worker._req_to_slot = {}
    worker._free_slots = [0, 1]
    worker._ctx_len_host = [0, 0]
    worker._dspark_ctx_store = fast_store
    worker._ctx_kv_manager = None
    worker._managed_request_ids = set()
    worker._assign_slot = lambda req_id, reset, updates, bases: (
        worker._req_to_slot.setdefault(req_id, worker._free_slots.pop())
    )
    worker._ctx_store_start = lambda cur, first_pos: cur
    worker._ctx_base_for_store = lambda cur, start: None
    worker._after_context_chunk = lambda req_id, slot, end: None
    worker._write_ctx_len = lambda updates, bases: None
    return worker


@pytest.mark.cpu_only
def test_store_prefill_context_batches_fast_store():
    calls: list[tuple] = []

    def _fast_store(kv_all, pos_dev, pages, offsets, mask):
        calls.append(
            (kv_all.clone(), pos_dev.clone(), pages.clone(), offsets.clone(), mask.clone())
        )

    block_tables = torch.tensor(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
        ],
        dtype=torch.int32,
    )
    worker = _make_worker(_fast_store, block_tables, page_size=4)
    kv_calls: list[torch.Tensor] = []

    class _FakeDraft:
        fc = True
        hidden_norm = True

        def project_target_hidden(self, hs):
            return hs

        def store_projected_context(self, store, proj, positions, pages, offsets, mask):
            kv_calls.append(proj.clone())
            store(proj * 2.0, positions, pages, offsets, mask)

        def precompute_context_kv(self, proj, pos):
            raise AssertionError("eager precompute_context_kv must not run when fast_store active")

    # Request 0 has 6 tokens (retention=4 -> keeps positions 2..5 -> pages [10, 10, 11, 11]),
    # Request 1 has 3 tokens (retention=4 -> keeps positions 0..2 -> pages [20, 20, 20]).
    hs = torch.arange(9 * 4, dtype=torch.float32).view(9, 4)
    spec_md = SimpleNamespace(
        request_ids=[101, 102],
        host_position_ids=[0, 1, 2, 3, 4, 5, 0, 1, 2],
        get_hidden_states=lambda total: hs,
    )
    attn_md = SimpleNamespace(num_contexts=2, num_ctx_tokens=9, _seq_lens=[6, 3])
    position_ids = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2], dtype=torch.long)

    worker._store_prefill_context(_FakeDraft(), spec_md, attn_md, position_ids, 9)
    assert len(kv_calls) == 1
    torch.testing.assert_close(kv_calls[0], hs[2:])
    assert len(calls) == 1
    kv_all, pos_dev, pages, offsets, mask = calls[0]
    torch.testing.assert_close(kv_all, hs[2:] * 2.0)
    assert pos_dev.tolist() == [2, 3, 4, 5, 0, 1, 2]
    assert pages.tolist() == [10, 10, 11, 11, 20, 20, 20]
    assert offsets.tolist() == [2, 3, 0, 1, 0, 1, 2]
    assert mask.tolist() == [1] * 7


@pytest.mark.cpu_only
@pytest.mark.parametrize("store_mode", ["disabled", "no_hook"])
def test_store_prefill_context_generic_store(monkeypatch, store_mode):
    fast_called = []
    eager_called = []
    worker = _make_worker(
        lambda *a: fast_called.append(a),
        torch.tensor([[10, 11]], dtype=torch.int32),
        page_size=4,
    )
    worker._store_context_kv_paged = lambda k, v, rows, pos: eager_called.append((k, v, rows, pos))
    # Keep torch.full on CPU during this CPU-only unit test.
    orig_full = torch.full
    monkeypatch.setattr(
        torch,
        "full",
        lambda size, fill_value, **kw: orig_full(
            size, fill_value, **{**kw, "device": torch.device("cpu")}
        ),
    )

    class _FakeDraft:
        fc = True
        hidden_norm = True

        def project_target_hidden(self, hs):
            return hs

        def precompute_context_kv(self, proj, pos):
            return proj, proj + 1

    class _DisabledDraft(_FakeDraft):
        fast_context_store = False

        def store_projected_context(self, *args):
            raise AssertionError("the model disabled batched storage")

    hs = torch.ones((3, 4), dtype=torch.float32)
    spec_md = SimpleNamespace(
        request_ids=[101],
        host_position_ids=[0, 1, 2],
        get_hidden_states=lambda total: hs,
    )
    attn_md = SimpleNamespace(num_contexts=1, num_ctx_tokens=3, _seq_lens=[3])
    draft = _DisabledDraft() if store_mode == "disabled" else _FakeDraft()
    worker._store_prefill_context(draft, spec_md, attn_md, torch.arange(3), 3)
    assert not fast_called
    assert len(eager_called) == 1
    keys, values, rows, positions = eager_called[0]
    assert rows.tolist() == [0, 0, 0]
    torch.testing.assert_close(keys, hs)
    torch.testing.assert_close(values, hs + 1)
    assert positions.tolist() == [0, 1, 2]


@pytest.mark.cpu_only
def test_prefill_respects_each_host_allocation():
    worker = _make_worker(lambda *args: None, torch.tensor([[10, 11], [20, 21]]))
    worker._ctx_block_counts_host = [1, 1]
    worker._ctx_alloc_tokens = lambda *args: pytest.fail("host counts must avoid device readback")
    writes = []

    class Draft:
        def project_target_hidden(self, hidden):
            return hidden

        def store_projected_context(self, store, proj, positions, pages, offsets, mask):
            writes.append((proj, positions, pages))

    hidden = torch.arange(9, dtype=torch.float32).reshape(9, 1)
    metadata = SimpleNamespace(
        request_ids=[101, 102],
        host_position_ids=list(range(5)) + list(range(4)),
        get_hidden_states=lambda total: hidden,
    )
    attn = SimpleNamespace(num_contexts=2, num_ctx_tokens=9, _seq_lens=[5, 4])
    worker._store_prefill_context(Draft(), metadata, attn, torch.arange(9), 9)
    assert len(writes) == 1
    torch.testing.assert_close(writes[0][0], hidden[5:])
    assert writes[0][1].tolist() == [0, 1, 2, 3]
    assert writes[0][2].tolist() == [20] * 4
