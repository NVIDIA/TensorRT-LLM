# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import decode_select
from tensorrt_llm._torch.attention.backends.sparse.csa2.decode_select import fused_decode_select_
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    pack_index_queries_split,
    pack_rows,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
    DISABLE_SM103_INDEXER_ENV,
    sm103_indexer_supported,
)
from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits import (
    cand_bucketed_topk,
    fp4_paged_sparse_mqa_logits,
)


@pytest.fixture
def sm103(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    assert sm103_indexer_supported()


@torch.inference_mode()
def test_candidate_bucketed_topk_graph(sm103, monkeypatch):
    device = "cuda"
    torch.manual_seed(45)
    rows, width, k = 8, 4096, 512
    logits = torch.randn((rows, width), device=device)
    logits[1].fill_(1)  # Overflow the boundary bucket and resolve every tie by column.
    logits[2].fill_(float("-inf"))
    valid = torch.ones((rows, width // 64), device=device, dtype=torch.bool)
    valid[:, 1::7] = False
    visible = torch.tensor(
        [width, width, width, 0, 1, 64, 65, 513], device=device, dtype=torch.int32
    )
    out = torch.empty((rows, k), device=device, dtype=torch.int32)
    calls = []
    original = cand_bucketed_topk.try_cand_bucketed_topk_

    def dispatch(*args):
        ran = original(*args)
        calls.append(ran)
        return ran

    monkeypatch.setattr(cand_bucketed_topk, "try_cand_bucketed_topk_", dispatch)
    # The CuTe selector only needs flags for the visible prefix.
    short_visible = torch.full_like(visible[:1], 64)
    fused_decode_select_(logits[:1], valid[:1, :1], short_visible, out[:1], 64)
    assert calls.pop() is False
    torch.testing.assert_close(out[0, :64], torch.arange(64, device=device, dtype=torch.int32))
    assert (out[0, 64:] == -1).all()
    # Wide rows dispatch to the CuTe cluster selector even with a complete page mask.
    fused_decode_select_(
        logits[:1].repeat(1, 2), valid[:1].repeat(1, 2), short_visible, out[:1], 64
    )
    assert calls.pop() is False
    fused_decode_select_(logits, valid, visible, out, 64)
    assert calls == [True]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_decode_select_(logits, valid, visible, out, 64)
    assert calls == [True, True]

    for replay in range(2):
        if replay:
            logits[0].neg_()
            visible[1] = 63
            valid[0, :32] = False
        graph.replay()
        expected = torch.full_like(out, -1)
        cols = torch.arange(width, device=device)
        for row in range(rows):
            backed = cols[(cols < visible[row]) & valid[row, cols // 64]]
            indices = torch.argsort(logits[row, backed], descending=True, stable=True)[:k]
            expected[row, : indices.numel()] = backed[indices].sort().values.to(torch.int32)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("enable_pdl", ["0", "1"])
@torch.inference_mode()
def test_fp4_paged_sparse_mqa_logits_graph(sm103, monkeypatch, enable_pdl):
    from tensorrt_llm.deep_gemm import get_num_sms, get_paged_sparse_mqa_logits_metadata

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", enable_pdl)
    num_sms = get_num_sms()
    assert num_sms in (148, 152)
    torch.manual_seed(103)
    device = "cuda"
    rows, blocks, page_rows, sparse_block = 1025, 2048, 64, 8
    pages_count = 2 * blocks * sparse_block // page_rows
    packed = pack_rows(
        torch.randn((pages_count, page_rows, 128), device=device, dtype=torch.bfloat16), "index"
    )
    pages = torch.cat(
        (packed[..., :64].reshape(pages_count, -1), packed[..., 64:].reshape(pages_count, -1)),
        dim=1,
    ).reshape(pages_count, page_rows, 1, 68)
    q, scales = pack_index_queries_split(
        torch.randn((rows, 32, 128), device=device, dtype=torch.bfloat16)
    )
    scales = scales.view(torch.int32).reshape(rows, 32)
    weights = torch.randn((rows, 32), device=device, dtype=torch.bfloat16)
    requests = torch.arange(rows, device=device, dtype=torch.int32) // 3
    # DeepGEMM requires increasing block IDs and matching tables within a request.
    ids = 2 * torch.arange(blocks, device=device, dtype=torch.int32) + requests[:, None] % 2
    physical_pages = torch.randperm(pages_count, device=device, dtype=torch.int32)
    table = physical_pages[
        (torch.arange(pages_count, device=device) + requests[:, None]) % pages_count
    ]
    counts = torch.full((rows,), blocks * sparse_block, device=device, dtype=torch.int32)
    counts[:7] = torch.tensor([0, 1, 7, 64, 639, 640, 641], device=device, dtype=torch.int32)
    cols = torch.arange(blocks * sparse_block, device=device)
    positions = (ids[..., None] * sparse_block + cols[:sparse_block].to(torch.int32)).flatten(1)
    layout = CSA2Layout((1, 1), (0,), (0, 1), 0, candidate_topk_blocks=blocks)
    indexer = CSA2Indexer(layout, 1, 32, 128)
    native_calls = []
    mapped_calls = []
    native_score = fp4_paged_sparse_mqa_logits.try_fp4_paged_sparse_mqa_logits
    native_mapped_topk = decode_select.sm103_sparse_topk_blocks_

    def dispatch(*args):
        out = native_score(*args)
        native_calls.append(out is not None)
        return out

    monkeypatch.setattr(fp4_paged_sparse_mqa_logits, "try_fp4_paged_sparse_mqa_logits", dispatch)

    def mapped_topk(*args, **kwargs):
        mapped_calls.append(True)
        return native_mapped_topk(*args, **kwargs)

    monkeypatch.setattr(decode_select, "sm103_sparse_topk_blocks_", mapped_topk)

    def score():
        schedule = get_paged_sparse_mqa_logits_metadata(
            counts, table, requests, page_rows, ids, q.dtype, sparse_block
        )
        logits = indexer._sparse_candidate_logits(
            q, scales, weights, ids, paged=(pages, table, counts, requests, schedule)
        )
        output = torch.empty((rows, layout.index_topk), device=device, dtype=torch.int32)
        return logits, indexer._select_mapped_logits(
            logits, positions, output, counts, False, sparse_blocks=ids
        )

    def check(actual, selected):
        with monkeypatch.context() as disabled:
            disabled.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            expected, expected_selected = score()
        mask = cols[None, :] < counts[:, None]
        assert torch.equal(actual[mask].view(torch.int16), expected[mask].view(torch.int16))
        assert torch.equal(selected, expected_selected)

    check(*score())
    assert native_calls == [True, False]
    assert mapped_calls == [True]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights.neg_()
        actual, selected = score()
    assert native_calls[-1] is True
    assert mapped_calls == [True, True]
    for replay in range(2):
        if replay:
            table.copy_(table.roll(1, 1))
            counts[::3] = 129
        graph.replay()
        check(actual, selected)
    assert mapped_calls == [True, True]
