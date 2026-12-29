# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 DEP ModelCore's decode-indexer schedule and block select on one sm_103 GPU, against host references.

* The cost-aware plan kernel (`cost_plan`) writes the page prefix, the worker boundaries
  `cost_partition.share_starts` gives on the host, each worker's first request, logical page and segment, and every
  row's valid page count; with short requests, an empty request between non-empty ones, and fewer virtual units than
  workers.
* The select (`select.select_token_major`) writes each (row, head)'s forced-tail top-16, sorted ascending with -1
  last, token-major, on both launch paths (rows of at most 257 columns and wider rows), with short rows padded with -1
  and a long row's top score at column 8192; and on a cutoff tie after its 16-bit score quantization, where the lower
  id wins even though a higher FP32 score sits just past it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

__extra_import_path__ = [".."]
from _m31_dep_fmha import check_default_fmha  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        backend,
        cost_partition,
        cost_plan,
        indexer,
        select,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

PAGE = cost_partition.PAGE_TOKENS
MAX_PAGES = 16384


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")


@needs_sm103
def test_dep_default_fmha(monkeypatch: pytest.MonkeyPatch) -> None:
    check_default_fmha(monkeypatch, backend.DepMsaSparseAttention, decode=backend.DepMsaDecodeFmha)


def _expected_scheduler(lengths, workers, cost, query_length, heads):
    counts = cost_partition.page_counts(lengths, MAX_PAGES)
    prefix = [0]
    for count in counts:
        prefix.append(prefix[-1] + count)
    batch = len(lengths)
    starts = cost_partition.share_starts(lengths, workers=workers, cost=cost, max_pages=MAX_PAGES)
    first_request, logical_page, segment = [], [], []
    for begin, end in zip(starts, starts[1:]):
        request = sum(1 for r in range(batch) if prefix[r + 1] <= begin)
        request_end = prefix[request + 1] if request < batch else begin
        first_request.append(request)
        logical_page.append(begin - prefix[request])
        span = request_end - begin if request_end < end else end - begin
        segment.append(min(span, 16))
    valid = [
        min(max((length - query_length + token) // PAGE + 1, 1), MAX_PAGES)
        for length in lengths
        for token in range(query_length)
    ]
    return prefix + starts + first_request + logical_page + segment, valid * heads


@needs_sm103
@pytest.mark.parametrize(
    "lengths",
    [
        # Fewer virtual units than workers, an empty request between non-empty ones.
        [PAGE * 3 + 1, 1, PAGE * 2 + 5, PAGE + 1, 9],
        # More units than workers, boundaries inside shares.
        [PAGE * 900 + 1, PAGE * 3, 1, PAGE * 2000 + 64, PAGE * 17],
        # No pages at all.
        [8] * 8,
    ],
    ids=["few_units", "mixed", "empty"],
)
def test_cost_plan_writes_the_host_schedule(lengths):
    from msa_v1_q8kv4.indexer.decode import BatchDecodeIndexerPlan

    query_length, heads = 2, 2
    plan_cls = cost_plan.plan_class(BatchDecodeIndexerPlan, indexer.COST_PARTITION_PAGES)
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    plan = plan_cls(seq_lens, max_pages=MAX_PAGES, num_index_heads=heads, query_length=query_length)
    assert plan.cost_pages == indexer.COST_PARTITION_PAGES
    plan._scheduler.fill_(-7)
    plan._num_valid_pages.fill_(-7)
    plan.update()
    torch.cuda.synchronize()
    scheduler, valid = _expected_scheduler(
        lengths, plan.num_workers, plan.cost_pages, query_length, heads
    )
    assert plan._scheduler.tolist() == scheduler
    assert plan._num_valid_pages.reshape(-1).tolist() == valid
    assert plan._seq_lens.tolist() == lengths


def _expected_select(scores: torch.Tensor, row_n: torch.Tensor):
    """Forced-tail top-16 of each row: ids 0..n-1 then -1 for n <= 16, else the 15 highest of the first n - 1 columns
    and column n - 1, ascending. The scores are distinct integers, so the select's 16-bit ranking is exact."""
    rows = []
    for row, n in zip(scores.tolist(), row_n.tolist()):
        if n <= 16:
            rows.append(list(range(n)) + [-1] * (16 - n))
            continue
        ranked = sorted(range(n - 1), key=lambda i: (-row[i], i))[:15]
        rows.append(sorted(ranked + [n - 1]))
    return rows


@needs_sm103
@pytest.mark.parametrize("columns", [200, 8200], ids=["warp_path", "block_path"])
def test_select_token_major_ids(columns):
    heads, rows = 2, 4
    gen = torch.Generator(device="cuda").manual_seed(7)
    # Distinct integer scores per row; the row stride is padded past the columns.
    scores = torch.stack(
        [torch.randperm(columns, generator=gen, device="cuda").float() for _ in range(heads * rows)]
    )
    padded = torch.full((heads, rows, columns + 8), float("nan"), device="cuda")
    padded[..., :columns] = scores.view(heads, rows, columns)
    view = padded[..., :columns]
    row_n = torch.tensor(
        [[5, 16, columns, columns // 2 + 3], [columns, 1, 17, columns - 1]],
        dtype=torch.int32,
        device="cuda",
    )
    if columns > 8192:
        # The long rows' top score at column 8192.
        view[0, 2, 8192] = float(columns)
        view[1, 0, 8192] = float(columns)
    out = torch.full((rows, heads, 16), -9, dtype=torch.int32, device="cuda")
    select.select_token_major(view, row_n, out, rows=rows, heads=heads)
    torch.cuda.synchronize()
    expected = _expected_select(view.reshape(heads * rows, columns).cpu(), row_n.reshape(-1).cpu())
    head_major = out.permute(1, 0, 2).reshape(heads * rows, 16).tolist()
    assert head_major == expected
    if columns > 8192:
        assert 8192 in head_major[2] and 8192 in head_major[rows]


@needs_sm103
@pytest.mark.parametrize("columns", [200, 8200], ids=["warp_path", "block_path"])
def test_select_token_major_quantized_tie(columns):
    # Row range [0, 65534] quantizes with unit scale: ids 14 (1.0) and 15 (1.1) both rank as 2, so the lower id takes
    # the last ranked slot; an FP32 ranking would take id 15. Id 19 is the forced tail.
    heads, rows, n = 2, 1, 20
    row = torch.zeros(n)
    row[:14] = torch.tensor([65534.0 - 1000.0 * i for i in range(14)])
    row[14], row[15] = 1.0, 1.1
    scores = torch.full((heads, rows, columns), float("nan"), device="cuda")
    scores[..., :n] = row.cuda()
    row_n = torch.full((heads, rows), n, dtype=torch.int32, device="cuda")
    out = torch.full((rows, heads, 16), -9, dtype=torch.int32, device="cuda")
    select.select_token_major(scores, row_n, out, rows=rows, heads=heads)
    torch.cuda.synchronize()
    expected = list(range(15)) + [n - 1]
    assert out.permute(1, 0, 2).reshape(heads * rows, 16).tolist() == [expected] * heads
