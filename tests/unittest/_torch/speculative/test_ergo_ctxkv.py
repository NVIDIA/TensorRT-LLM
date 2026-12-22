# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the five layer views of one interleaved Ergo GQA page pool."""

from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.fmha import trtllm_gen_prepared_decode as prepared
from tensorrt_llm._torch.attention.backends.fmha import utils
from tensorrt_llm._torch.models.modeling_dflash import _ergo_decode_table
from tensorrt_llm._torch.speculative import ergo_ctxkv
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.ergo_ctxkv import _page_offset


def _pool(device):
    storage = torch.full((15, 2, 1, 32, 128), -7.0, dtype=torch.bfloat16, device=device)
    # The manager subtracts the layer offset from each view's upper bound.
    return storage, [storage[i:] for i in range(5)]


@pytest.mark.cpu_only
def test_ergo_decode_expands_rebased_table_once_per_step(monkeypatch):
    ops = SimpleNamespace(batch_decode_with_kv_cache=prepared.trtllm_gen_batch_decode_with_kv_cache)
    query = torch.empty(8, 4, 128, dtype=torch.bfloat16)
    _, views = _pool("cpu")
    shared = torch.tensor([[10, 0, 5]], dtype=torch.int32)
    lengths = torch.tensor([44], dtype=torch.int32)
    waits = []
    monkeypatch.setattr(utils, "pdl_wait_barrier", waits.append)
    for _ in range(2):
        expanded = _ergo_decode_table(ops, query, views, shared, lengths)
        assert waits[-1] is expanded
        assert expanded.is_contiguous() and expanded.dtype == torch.int32
        for view in views:
            *_, stride, offset = prepared._gqa_pool_layout(query, view)
            ordinary = prepared._expand_shared_gqa_block_table(shared, stride, offset)
            assert torch.equal(expanded, ordinary)
        shared.copy_(shared.roll(1, 1))
    assert len(waits) == 2 and not torch.equal(waits[0], waits[1])


@pytest.mark.cpu_only
def test_ergo_decode_keeps_original_table_for_unsupported_layout(monkeypatch):
    ops = SimpleNamespace(batch_decode_with_kv_cache=prepared.trtllm_gen_batch_decode_with_kv_cache)
    query = torch.empty(8, 4, 128, dtype=torch.bfloat16)
    _, views = _pool("cpu")
    shared = torch.tensor([[0]], dtype=torch.int32)
    lengths = torch.tensor([17], dtype=torch.int32)
    monkeypatch.setattr(utils, "pdl_wait_barrier", lambda _: pytest.fail("unexpected expansion"))
    # A singleton page dimension can have a different physical stride and still be contiguous.
    different = views[-1][:1].as_strided((1, 2, 1, 32, 128), (12288, 4096, 4096, 128, 1))
    mixed = [*views[:-1], different]
    assert _ergo_decode_table(ops, query, mixed, shared, lengths) is shared
    assert _ergo_decode_table(ops, query, views, shared, lengths.long()) is shared
    assert _ergo_decode_table(ops, query[:1], views, shared, lengths) is shared
    ops.batch_decode_with_kv_cache = None
    assert _ergo_decode_table(ops, query, views, shared, lengths) is shared


@triton.jit
def _check_addresses(ids, bounds, offsets, validity):
    i = tl.arange(0, 8)
    offset, valid = _page_offset(tl.load(ids + i), 31, tl.load(bounds + i))
    tl.store(offsets + i, offset)
    tl.store(validity + i, valid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires Triton on CUDA")
def test_ergo_page_limits_and_large_offsets():
    # Check invalid addresses without dereferencing them or poisoning the CUDA context.
    ids = torch.tensor([-1, 0, 10, 11, 11, 14, 532475, 532476], dtype=torch.int32, device="cuda")
    bounds = torch.tensor(
        [11, 11, 11, 11, 15, 15, 532476, 532476], dtype=torch.int32, device="cuda"
    )
    offsets = torch.empty_like(ids, dtype=torch.int64)
    valid = torch.empty_like(ids, dtype=torch.bool)
    _check_addresses[(1,)](ids, bounds, offsets, valid, num_warps=1)
    assert torch.equal(valid, (ids >= 0) & (ids < bounds))
    assert torch.equal(offsets, ids.long() * 8192 + 31 * 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires FlashInfer and Triton on CUDA")
def test_ergo_context_store_matches_layer_appends():
    actual, views = _pool("cuda")
    expected, ordinary = _pool("cuda")
    worker = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(worker)
    worker._ctx_kv_buf = ordinary
    worker._ctx_paged_append = None
    worker._ctx_block_indptr = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    worker._ctx_kv_last_page_len = torch.tensor([32], device="cuda", dtype=torch.int32)
    table = torch.tensor([[10, 0, 5]], device="cuda", dtype=torch.int32)
    worker._ctx_block_tables = table
    capacity = torch.tensor([3], device="cuda")
    rows = torch.zeros(1, device="cuda", dtype=torch.long)
    kv = torch.randn(9, 5, 2, 1, 128, device="cuda", dtype=torch.bfloat16)
    draft = SimpleNamespace(precompute_context_kv=lambda *_: (kv[:, :, 0], kv[:, :, 1]))
    for start, count in ((30, 9), (63, 3)):
        positions = torch.arange(start, start + 9, device="cuda")
        accepted = torch.tensor([count], device="cuda", dtype=torch.int32)
        mask = (torch.arange(9, device="cuda") < count).view(9, 1, 1, 1)
        worker._store_context_kv_paged(
            kv[:, :, 0] * mask, kv[:, :, 1] * mask, rows.expand(9), positions
        )
        assert ergo_ctxkv.store(
            draft, kv, positions, accepted, rows, None, table, views, 9, capacity_counts=capacity
        )
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
