# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import decode_select
from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as csa2_indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2 import metadata as csa2_metadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.decode_select import fused_decode_select_
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    pack_index_queries_split,
    pack_rows,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
    DISABLE_SM103_INDEXER_ENV,
    sm103_indexer_supported,
)


@pytest.fixture
def sm103(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    monkeypatch.delenv(DISABLE_SM103_INDEXER_ENV, raising=False)
    assert sm103_indexer_supported()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rows,blocks,block_size,sms,native",
    [
        (1024, 2048, 8, 148, True),
        (4096, 2048, 8, 152, True),
        (1023, 2048, 8, 152, False),
        (4097, 2048, 8, 152, False),
        (1024, 1024, 8, 152, False),
        (1024, 2048, 16, 152, False),
        (1024, 2048, 8, 100, False),
    ],
)
def test_sparse_mqa_dispatch_guard(
    monkeypatch: pytest.MonkeyPatch, rows: int, blocks: int, block_size: int, sms: int, native: bool
) -> None:
    q = torch.empty((rows, 32, 64), dtype=torch.int8, device="meta")
    pages = torch.empty((1, 64, 1, 68), dtype=torch.uint8, device="meta")
    op = Mock(return_value=q)
    monkeypatch.setattr(
        torch.ops.trtllm, "csa2_fp4_paged_sparse_mqa_logits_sm103", op, raising=False
    )
    monkeypatch.setattr(csa2_indexer, "sm103_indexer_supported", lambda device: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm.deep_gemm", SimpleNamespace(get_num_sms=lambda: sms)
    )
    schedule_bytes = Mock(return_value=q.numel() if sms in (148, 152) else 0)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "csa2_fp4_paged_sparse_mqa_schedule_bytes",
        schedule_bytes,
        raising=False,
    )

    def score(q: torch.Tensor) -> torch.Tensor:
        result = csa2_indexer.try_fp4_paged_sparse_mqa_logits(q, q, pages, q, q, blocks, block_size)
        return pages if result is None else result

    assert score(q) is (q if native else pages)
    if native and rows == 1024:
        assert torch.compile(score, backend="eager", fullgraph=True)(q) is pages
        schedule_bytes.return_value += 1
        assert score(q) is pages
    assert op.call_count == int(native)


@pytest.mark.parametrize("width,k", [(1024, 512), (1028, 512), (4096, 512), (4096, 2048)])
@torch.inference_mode()
def test_candidate_bucketed_topk_graph(
    sm103: None, monkeypatch: pytest.MonkeyPatch, width: int, k: int
) -> None:
    device = "cuda"
    torch.manual_seed(45)
    rows = 8
    logits = torch.randn((rows, width), device=device)
    logits[1].fill_(1)  # Overflow the boundary bucket and resolve every tie by column.
    logits[2].fill_(float("-inf"))
    valid = torch.ones((rows, (width + 63) // 64), device=device, dtype=torch.bool)
    valid[:, 1::7] = False
    visible = torch.tensor(
        [width, width, width, 0, 1, 64, 65, 513], device=device, dtype=torch.int32
    )
    out = torch.empty((rows, k), device=device, dtype=torch.int32)
    calls = []
    original = decode_select.try_cand_bucketed_topk_

    def dispatch(*args: Any) -> bool:
        ran = original(*args)
        calls.append(ran)
        return ran

    monkeypatch.setattr(decode_select, "try_cand_bucketed_topk_", dispatch)
    if (width, k) == (4096, 512):
        short_visible = torch.full_like(visible[:1], 64)
        for scores, backed in (
            (logits[:1], valid[:1, :1]),
            (logits[:1].repeat(1, 2), valid[:1].repeat(1, 2)),
        ):
            out[:1].fill_(-2)
            fused_decode_select_(scores, backed, short_visible, out[:1], 64)
            assert calls.pop() is False
            assert out[0, :64].tolist() == list(range(64))
            assert (out[0, 64:] == -1).all()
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
def test_fp4_paged_sparse_mqa_logits_graph(
    sm103: None, monkeypatch: pytest.MonkeyPatch, enable_pdl: str
) -> None:
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", enable_pdl)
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
    indexer = csa2_indexer.CSA2Indexer(layout, 1, 32, 128)
    metadata = object.__new__(csa2_metadata.CSA2TrtllmMetadata)
    metadata.kv_cache_manager = None
    metadata.is_cuda_graph = enable_pdl == "1"
    metadata.csa2_kv_sources = {1: 0}
    metadata.csa2_indexer_k_cache = pages
    metadata.csa2_indexer_block_table = table
    metadata.csa2_decode_row_requests = requests
    metadata.csa2_candidate_blocks = {0: ids}
    metadata.csa2_candidate_counts = {0: counts}
    csa2_metadata.csa2_side_stream(q.device)
    native_calls = []
    mapped_calls = []
    native_score = csa2_indexer.try_fp4_paged_sparse_mqa_logits
    native_mapped_topk = decode_select.sm103_sparse_topk_blocks_

    def dispatch(*args: Any) -> torch.Tensor | None:
        out = native_score(*args)
        native_calls.append(out is not None)
        return out

    monkeypatch.setattr(csa2_indexer, "try_fp4_paged_sparse_mqa_logits", dispatch)

    def mapped_topk(*args: Any, **kwargs: Any) -> torch.Tensor:
        mapped_calls.append(True)
        return native_mapped_topk(*args, **kwargs)

    monkeypatch.setattr(decode_select, "sm103_sparse_topk_blocks_", mapped_topk)

    def score() -> tuple[torch.Tensor, torch.Tensor]:
        metadata.__dict__["_csa2_sparse_schedules"] = {}
        prebuilt = enable_pdl == "1" and torch.cuda.is_current_stream_capturing()
        if prebuilt:
            metadata.prebuild_sparse_schedule(0, sparse_block)
        paged = metadata.prepare_sparse_indexer(1, sparse_block)
        assert paged is not None
        assert not prebuilt or metadata.__dict__["_csa2_sparse_schedules"][0][2] is not None
        logits = indexer._sparse_candidate_logits(q, scales, weights, ids, paged=paged)
        output = torch.empty((rows, layout.index_topk), device=device, dtype=torch.int32)
        return logits, indexer._select_mapped_logits(
            logits, positions, output, counts, False, sparse_blocks=ids
        )

    def check(actual: torch.Tensor, selected: torch.Tensor) -> None:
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
