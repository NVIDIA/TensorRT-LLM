# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2.decode_select import fused_decode_select_
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    pack_index_queries_split,
    pack_rows,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import sm103_indexer_supported
from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits import (
    cand_bucketed_topk,
    fp4_paged_sparse_mqa_logits,
)


@pytest.fixture
def sm103():
    if not sm103_indexer_supported():
        pytest.skip("Requires GB300 and the SM103 CSA2 kernels")


@torch.inference_mode()
def test_candidate_bucketed_topk_graph(sm103, monkeypatch):
    device = "cuda"
    torch.manual_seed(45)
    rows, width, k = 8, 8192, 512
    logits = torch.randn((rows, width), device=device)
    logits[1].fill_(1)  # Overflow the boundary bucket and resolve every tie by column.
    logits[2].fill_(float("-inf"))
    valid = torch.ones((rows, width // 64), device=device, dtype=torch.bool)
    valid[:, 1::7] = False
    visible = torch.tensor([8192, 8192, 8192, 0, 1, 64, 65, 513], device=device, dtype=torch.int32)
    out = torch.empty((rows, k), device=device, dtype=torch.int32)
    calls = []
    original = cand_bucketed_topk.try_cand_bucketed_topk_

    def dispatch(*args):
        ran = original(*args)
        calls.append(ran)
        return ran

    monkeypatch.setattr(cand_bucketed_topk, "try_cand_bucketed_topk_", dispatch)
    fused_decode_select_(logits, valid, visible, out, 64)
    assert calls == [True]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_decode_select_(logits, valid, visible, out, 64)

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


@torch.inference_mode()
def test_fp4_paged_sparse_mqa_logits_graph(sm103):
    from tensorrt_llm.deep_gemm import (
        fp8_fp4_paged_sparse_mqa_logits,
        get_num_sms,
        get_paged_sparse_mqa_logits_metadata,
    )

    if get_num_sms() != 152:
        pytest.skip("Requires the full SM103 sparse schedule")
    torch.manual_seed(103)
    device = "cuda"
    rows, blocks, page_rows, sparse_block = 1025, 256, 64, 8
    pages_count = blocks * sparse_block // page_rows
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
    ids = torch.arange(blocks, device=device, dtype=torch.int32).expand(rows, -1).contiguous()
    requests = torch.arange(rows, device=device, dtype=torch.int32) // 3
    table = torch.arange(pages_count, device=device, dtype=torch.int32).expand(rows, -1).clone()
    counts = torch.full((rows,), blocks * sparse_block, device=device, dtype=torch.int32)
    counts[:7] = torch.tensor([0, 1, 7, 64, 639, 640, 641], device=device, dtype=torch.int32)
    cols = torch.arange(blocks * sparse_block, device=device)

    def score(native):
        schedule = get_paged_sparse_mqa_logits_metadata(
            counts, table, requests, page_rows, ids, q.dtype, sparse_block
        )
        if native:
            out = fp4_paged_sparse_mqa_logits.try_fp4_paged_sparse_mqa_logits(
                q, scales, pages, weights, schedule, blocks, sparse_block
            )
            assert out is not None
            return out
        return fp8_fp4_paged_sparse_mqa_logits(
            (q.unsqueeze(1), scales.unsqueeze(1)), pages, weights, schedule, blocks, sparse_block
        )

    expected, actual = score(False), score(True)
    mask = cols[None, :] < counts[:, None]
    assert torch.equal(actual[mask].view(torch.int16), expected[mask].view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = score(True)
    for replay in range(2):
        if replay:
            table.copy_(table.roll(1, 1))
            counts[::3] = 129
        graph.replay()
        expected = score(False)
        mask = cols[None, :] < counts[:, None]
        assert torch.equal(actual[mask].view(torch.int16), expected[mask].view(torch.int16))
