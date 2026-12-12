# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 dsa_topk_order_remap entry: integer output, compared exactly.

The top-k rows are built as a top-k kernel hands them over: distinct request-local key positions
in any order with the unused (-1) slots anywhere in the row. The entry must equal its reference
(a torch sort, then the pool rows) bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_topk_order_remap import (  # noqa: E501
    dsa_topk_order_remap as op,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_topk_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key="rows")[:2]


#: Context requests ahead of the generation rows in the "gen_rows" table layout.
_NUM_CONTEXTS = 3


def _rows(spec, gen) -> torch.Tensor:
    rows, topk, kv_len, invalid = spec["rows"], spec["topk"], spec["kv_len"], spec["invalid"]
    picks = topk - invalid
    if spec["order"] == "clustered":
        # A few dense runs of consecutive positions.
        starts = torch.randint(0, kv_len - picks, (rows, 1), generator=gen, device="cuda")
        keys = (starts + torch.arange(picks, device="cuda")).int()
    else:
        keys = torch.rand(rows, kv_len, generator=gen, device="cuda").argsort(dim=1)[:, :picks]
        keys = keys.int()
    pad = torch.full((rows, invalid), -1, dtype=torch.int32, device="cuda")
    full = torch.cat([keys, pad], dim=1)
    if spec["order"] == "ascending":
        keyed = torch.where(full < 0, torch.iinfo(torch.int32).max, full).sort(dim=1).values
        return torch.where(keyed == torch.iinfo(torch.int32).max, -1, keyed)
    perm = torch.rand(rows, topk, generator=gen, device="cuda").argsort(dim=1)
    return full.gather(1, perm).contiguous()


def _build(spec, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, requests, tpb = spec["rows"], spec["requests"], spec["tokens_per_block"]
    lead = _NUM_CONTEXTS if spec["table_layout"] == "gen_rows" else 0
    shape = (lead + requests, spec["table_width"])
    table = torch.randint(
        0, spec["pool_pages"], shape, generator=gen, dtype=torch.int32, device="cuda"
    )
    if spec.get("holes"):
        table.masked_fill_(torch.rand(shape, generator=gen, device="cuda") < 0.05, -1)
    req_id = (torch.arange(rows) * requests // rows).int().cuda()
    return dict(
        req_id=req_id,
        block_table=table[lead:],
        token_indices=_rows(spec, gen),
        block_size=tpb,
        num_topk_tokens=spec["topk"],
        stride_factor=spec["page_index_scale"] * tpb,
        layer_id=spec["layer"],
    )


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    out = op(**args)
    ref = op.reference(**args)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_fp8_prefill_sort_with_padding_and_missing_pages(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        dsa_topk_order_remap as kernel,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    rows, top_k, width, block_size = 12_288, 2048, 12_288, 64
    columns = torch.arange(top_k, device="cuda", dtype=torch.int32)
    templates = torch.stack((columns, columns.flip(0) * 383, torch.full_like(columns, -1)))
    templates[1, ::13] = -7
    templates[1, 1] = width * block_size
    requests = (torch.arange(rows + 1, device="cuda", dtype=torch.int32) % 3)[1:]
    tokens = torch.empty((rows, top_k + 4), device="cuda", dtype=torch.int32)[:, :top_k]
    tokens.copy_(templates[requests.long()])
    table = torch.arange(3 * (width + 3), dtype=torch.int32, device="cuda").view(3, -1)[
        :, 1 : width + 1
    ]
    table[:, ::17] = -1
    metadata = SimpleNamespace(
        _k31_perf=True,
        num_contexts=3,
        num_ctx_cached_tokens=3 * (width * block_size - rows),
        max_ctx_kv_len=width * block_size,
        _ensure_pool_view_cached=lambda: None,
        _cached_tokens_per_block=block_size,
        _cached_block_table_ctx=table,
        _cached_req_idx_ctx=requests,
        _cached_pool_view=object(),
        kv_cache_manager=SimpleNamespace(get_primary_pool_page_index_params=lambda _: (7, 3)),
    )
    monkeypatch.setattr(
        dsa_indexer, "dsa_topk_order_remap", lambda *args: pytest.fail("unexpected bitmap remap")
    )
    kernel.prewarm_prefill_topk_sort(tokens.device)
    compiled = kernel._sort_prefill_topk.device_caches[tokens.get_device()][0]
    num_compiled = len(compiled)
    with torch.cuda.device((torch.cuda.current_device() + 1) % torch.cuda.device_count()):
        got, pool = dsa_indexer.transform_local_topk_and_prepare_pool_view(
            tokens, metadata, 0, sort_prefill=True
        )
    template_requests = torch.arange(3, device="cuda", dtype=torch.int32)

    def reference():
        return op.reference(
            template_requests, table, templates, block_size, top_k, 7 * block_size, 3
        )

    assert pool is metadata._cached_pool_view
    assert torch.equal(got, reference()[requests.long()])
    assert len(compiled) == num_compiled

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed, _ = dsa_indexer.transform_local_topk_and_prepare_pool_view(
            tokens, metadata, 0, sort_prefill=True
        )
    table[:, 1::17] = -1
    graph.replay()
    assert torch.equal(replayed[:3], reference()[requests[:3].long()])
    assert not torch.equal(replayed[:3], got[:3])

    # A 196K prefix uses the vectorized bitmap. Some supplied positions span several segments.
    metadata.num_ctx_cached_tokens = (metadata.num_contexts - 1) * metadata.max_ctx_kv_len + 196608
    bitmap_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bitmap_graph):
        bitmap_result, _ = dsa_indexer.transform_local_topk_and_prepare_pool_view(
            tokens, metadata, 0, sort_prefill=True
        )
    bitmap_graph.replay()
    assert torch.equal(bitmap_result, replayed)

    # A single long request does not qualify the short requests packed beside it.
    metadata.num_ctx_cached_tokens = width * block_size
    monkeypatch.setattr(dsa_indexer, "dsa_topk_order_remap", lambda *args: tokens)
    fallback, _ = dsa_indexer.transform_local_topk_and_prepare_pool_view(
        tokens, metadata, 0, sort_prefill=True
    )
    assert fallback is tokens
