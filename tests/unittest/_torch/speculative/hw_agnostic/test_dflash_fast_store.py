# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for fused and generic context KV writes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashWorker


def _make_worker(block_tables, page_size=4) -> DFlashWorker:
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._ctx_paged = True
    worker._ctx_kv_buf = [torch.empty((1,))]
    worker._ctx_block_tables = block_tables
    worker._ctx_page_table = None
    worker._ctx_page_size = page_size
    worker._ctx_block_counts = torch.tensor([8, 8])
    worker._max_ctx = 32
    worker._req_ctx_pos = {}
    worker._req_to_slot = {}
    worker._free_slots = [1, 0]
    worker._ctx_len_host = [0, 0]
    worker._ctx_kv_manager = SimpleNamespace(draft_retention_window_size=4)
    worker._assign_slot = lambda req_id, reset, updates, bases: (
        worker._req_to_slot.setdefault(req_id, worker._free_slots.pop())
    )
    worker._ctx_store_start = lambda cur, first_pos: cur
    worker._ctx_base_for_store = lambda cur, start: None
    worker._after_context_chunk = lambda req_id, slot, end: None
    worker._write_ctx_len = lambda updates, bases: None
    return worker


@pytest.mark.cpu_only
@pytest.mark.parametrize("fused", [False, True])
def test_retained_prefill_uses_the_same_pages_for_fused_and_generic_stores(fused):
    writes = []
    table = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    worker = _make_worker(table)

    def store(draft, projected, start, end, row, block_table, buffers):
        positions = torch.arange(start, end)
        writes.append((projected, positions, block_table[row, positions // 4]))
        return True

    def write_pages(keys, values, rows, positions):
        writes.append((keys, positions, table[rows, positions // 4]))

    worker._store_context_kv_paged = write_pages
    worker.enable_fused_prefill_store(store if fused else None)

    class _FakeDraft:
        fc = True
        hidden_norm = True

        def project_target_hidden(self, hs):
            return hs

        def precompute_context_kv(self, proj, pos):
            assert not fused
            return proj, proj + 1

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
    assert len(writes) == 2
    torch.testing.assert_close(torch.cat([w[0] for w in writes]), hs[2:])
    assert torch.cat([w[1] for w in writes]).tolist() == [2, 3, 4, 5, 0, 1, 2]
    assert torch.cat([w[2] for w in writes]).tolist() == [10, 10, 11, 11, 20, 20, 20]
