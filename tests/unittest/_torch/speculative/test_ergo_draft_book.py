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
"""Single-request Ergo draft preparation, including dummy slots and page boundaries."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import ergo_ctxkv, ergo_draft_book
from tensorrt_llm._torch.speculative.dflash import DFlashWorker


def _worker() -> DFlashWorker:
    worker = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(worker)
    return worker


@pytest.mark.cpu_only
def test_next_block_uses_last_accepted_token(monkeypatch):
    # Exercise the device dispatch on CPU with the CuTe launch replaced by its index operation.
    class DeviceMatrix(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def prepare(accepted, draft, rows, counts):
        return torch.cat((accepted[rows[:1], counts - 1].view(-1, 1), draft), dim=1)

    worker = _worker()
    assert not worker.enable_ergo_draft(SimpleNamespace())
    assert not worker.enable_ergo_draft(
        SimpleNamespace(enable_ergo_draft_projections=lambda: False)
    )
    accepted = torch.arange(18, dtype=torch.int32).view(1, -1)[:, ::2].as_subclass(DeviceMatrix)
    draft = torch.arange(8, dtype=torch.int32).view(1, -1) + 30
    rows = torch.tensor([0, 1], dtype=torch.int32)
    counts = torch.tensor([3], dtype=torch.int32)
    expected = worker._prepare_next_new_tokens(accepted, draft, rows, 1, counts)
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.attention.kernels.blackwell.dspark.generation_prepare",
        SimpleNamespace(dspark_next_new_tokens=prepare),
    )
    worker._ergo_draft = True
    assert torch.equal(worker._prepare_next_new_tokens(accepted, draft, rows, 1, counts), expected)
    counts.fill_(9)
    assert worker._prepare_next_new_tokens(accepted, draft, rows, 1, counts).tolist() == [
        [16, 30, 31, 32, 33, 34, 35, 36, 37]
    ]
    # A short block still follows the ordinary gather.
    assert worker._prepare_next_new_tokens(accepted, draft[:, :1], rows, 1, counts).tolist() == [
        [16, 30]
    ]


@pytest.mark.cpu_only
def test_greedy_proposals_replace_only_current_slot():
    probs = torch.full((3, 8, 11), -1.0)
    md = SimpleNamespace(
        draft_probs=probs, batch_slot_ids=torch.tensor([1]), draft_probs_last_dim=0
    )
    tokens = torch.tensor([[1, 2, 5, 8, 0, 4, 6, 7]], dtype=torch.int32)
    for draft in (tokens, tokens + 1):
        ergo_draft_book.write_greedy_proposals(md, draft)
        assert md.draft_probs_last_dim == 11
        assert torch.equal(probs[1], torch.nn.functional.one_hot(draft[0].long(), 11).float())
        assert (probs[[0, 2]] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires Triton on CUDA")
def test_ergo_paged_generation():
    device = torch.device("cuda")
    embedding = SimpleNamespace(
        weight=torch.arange(7 * 8192, dtype=torch.float32, device=device).view(7, -1),
        _dtype=torch.bfloat16,
    )
    slot = torch.tensor([1], device=device)
    rows = torch.tensor([0], device=device)
    lengths = torch.tensor([41, 30, 0], device=device)
    accepted = torch.arange(18, dtype=torch.int32, device=device).view(1, -1)[:, ::2]
    counts = torch.tensor([3], dtype=torch.int32, device=device)
    bonus, query, positions, noise = ergo_draft_book.gen_prepare_a(
        embedding, accepted, counts, slot, lengths, 32, 7, None, 8, 9
    )
    assert bonus.item() == 4
    assert torch.equal(noise[0, 0], embedding.weight[4].bfloat16())
    assert not noise[0, 1:].count_nonzero()
    assert query.tolist() == [list(range(32, 40))]
    assert positions.tolist() == [list(range(30, 39))]

    table = torch.full((3, 3), -1, dtype=torch.int32, device=device)
    capacity = torch.zeros(3, dtype=torch.long, device=device)
    offsets = torch.tensor([[[[8, 2, 6], [9, 3, 7]]]], dtype=torch.int32, device=device)
    assert ergo_draft_book.refresh(offsets, 0, 1, 2, table, capacity)
    assert table[0].tolist() == [4, 1, 3] and capacity.tolist() == [3, 0, 0]

    pools = [
        torch.full((5, 2, 1, 32, 128), -7.0, device=device, dtype=torch.bfloat16) for _ in range(5)
    ]
    kv = torch.randn(9, 5, 2, 1, 128, device=device, dtype=torch.bfloat16)
    draft = SimpleNamespace(precompute_context_kv=lambda *_: (kv[:, :, 0], kv[:, :, 1]))
    assert ergo_ctxkv.store(
        draft,
        kv,
        positions.flatten(),
        counts,
        rows,
        None,
        table,
        pools,
        9,
        capacity_counts=capacity,
    )
    for layer, pool in enumerate(pools):
        written = torch.cat((pool[4, :, :, 30:], pool[1, :, :, :7]), 2).permute(2, 0, 1, 3)
        expected = kv[:, layer] * (torch.arange(9, device=device) < 3).view(9, 1, 1, 1)
        assert torch.equal(written.view(torch.int16), expected.view(torch.int16))

    bases = torch.tensor([0, 1, 0], device=device)
    seq_lens = torch.zeros(1, dtype=torch.int32, device=device)
    read = torch.full_like(table, -1)
    num = ergo_draft_book.gen_prepare_b(
        slot,
        rows,
        counts,
        lengths,
        128,
        2,
        capacity,
        bases,
        table,
        read,
        32,
        8,
        unified=True,
        seq_lens=seq_lens,
        step_width=9,
    )
    assert lengths.tolist() == [41, 33, 0] and seq_lens.item() == 9
    assert num.tolist() == [1] and read.tolist() == [[1, 3, 3], [-1] * 3, [-1] * 3]
    before, idx, after, indptr, last, append, flat = ergo_draft_book.dflash_paged_prelude(
        num, rows, query, 8, 3, 32
    )
    assert (before.item(), idx.item(), after.item(), last.item()) == (1, 0, 9, 9)
    assert indptr.tolist() == [0, 3] and append.tolist() == list(range(1, 9))
    assert torch.equal(flat, query.flatten().int())
    block = kv[:8, 0]
    assert ergo_ctxkv.block_store(
        block[:, 0], block[:, 1], idx.expand(8), append, read[0], indptr, pools[0], 32
    )
    assert torch.equal(pools[0][1, :, :, 1:9].permute(2, 0, 1, 3), block)
