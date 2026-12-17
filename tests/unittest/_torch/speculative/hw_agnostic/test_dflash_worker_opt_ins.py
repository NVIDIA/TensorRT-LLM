# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model's opt-ins on the DFlash worker: an installed op gives the stock step's result, and the window-capped decode
length never drops below what the window reads."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_dflash
from tensorrt_llm._torch.speculative.dflash import DFlashWorker

pytestmark = pytest.mark.cpu_only


def _worker(**attrs) -> DFlashWorker:
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._fused_kv_rewind = None
    for name, value in attrs.items():
        setattr(worker, name, value)
    return worker


def _rewind_metadata(num_seqs):
    calls = []
    return SimpleNamespace(
        kv_lens_cuda=torch.arange(10, 10 + num_seqs, dtype=torch.int32),
        update_for_spec_dec=lambda: calls.append("update"),
        calls=calls,
    )


def test_fused_kv_rewind_matches_the_stock_lines():
    num_accepted = torch.tensor([1, 3, 2], dtype=torch.int32)
    stock = _worker()
    stock_meta = _rewind_metadata(3)
    stock._prepare_kv_for_draft_forward(stock_meta, num_accepted, 1, 3)

    def rewind(counts, kv_lens, nc, bs):
        kv_lens[nc:bs] += 1
        return 1 - counts[nc:bs]

    fused = _worker(_fused_kv_rewind=rewind)
    fused_meta = _rewind_metadata(3)
    fused._prepare_kv_for_draft_forward(fused_meta, num_accepted, 1, 3)
    assert torch.equal(fused_meta.kv_lens_cuda, stock_meta.kv_lens_cuda)
    assert torch.equal(fused._kv_rewind_amount, stock._kv_rewind_amount)
    assert fused_meta.calls == stock_meta.calls == ["update"]


@pytest.mark.parametrize(
    "limit, capacity, window_left, block_size, batch, expected",
    [
        # The window plus 64 rows, rounded up to a page: 1023 + 1 + 64 = 1088 = 34 pages of 32.
        (8, 1 << 17, 1023, 8, 4, 1088),
        (8, 512, 1023, 8, 4, 512),  # never above the slot capacity
        (0, 1 << 17, 1023, 8, 4, 1 << 17),  # the cap is off (the default)
        (8, 1 << 17, 1023, 8, 9, 1 << 17),  # a batch above the cap's batch limit
        (8, 1 << 17, 1023, 65, 4, 1 << 17),  # a block wider than the 64 rows the cap leaves
    ],
)
def test_the_windowed_decode_max_seq_len(limit, capacity, window_left, block_size, batch, expected):
    model = SimpleNamespace(_dflash_window_cap_max_batch=limit)
    assert (
        modeling_dflash.DFlashForCausalLM._decode_max_seq_len(
            model, capacity, window_left, block_size, 32, batch
        )
        == expected
    )
