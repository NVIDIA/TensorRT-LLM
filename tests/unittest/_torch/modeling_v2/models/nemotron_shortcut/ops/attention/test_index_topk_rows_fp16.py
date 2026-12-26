# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify IndexTopkRowsFp16 against its PyTorch reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_fp16 import (
    index_topk_rows_fp16,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="IndexTopkRowsFp16 requires Blackwell SM100/SM103",
)


@pytest.mark.parametrize("cell", index_topk_rows_fp16.CELLS, ids=lambda cell: cell.why)
def test_index_topk_rows_fp16_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    width = cell.spec["width"]
    topk = cell.spec["topk"]
    lengths_list = cell.spec["lengths"]
    starts_list = cell.spec.get("row_starts")
    sorting = cell.spec["sorting"]
    rows = len(lengths_list)
    padded_width = ((width + 7) // 8) * 8
    gen = torch.Generator(device="cuda").manual_seed(101 + width)
    logits = torch.randn((rows, padded_width), device="cuda", dtype=torch.float16, generator=gen)
    # Give every active token a unique score so tie-breaking does not introduce ambiguity.
    ramp = torch.arange(padded_width, device="cuda", dtype=torch.float32) * 1e-4
    logits = (logits.float() + ramp).to(torch.float16)
    lengths = torch.tensor(lengths_list, device="cuda", dtype=torch.int32)
    row_starts = (
        None if starts_list is None else torch.tensor(starts_list, device="cuda", dtype=torch.int32)
    )
    actual_out = torch.full((rows, topk), -2, device="cuda", dtype=torch.int32)
    ref_out = torch.full((rows, topk), -2, device="cuda", dtype=torch.int32)
    certifying(index_topk_rows_fp16)
    actual = index_topk_rows_fp16(
        logits, lengths, actual_out, row_starts=row_starts, sorting=sorting
    )
    assert actual.data_ptr() == actual_out.data_ptr()
    expected = index_topk_rows_fp16.reference(
        logits, lengths, ref_out, row_starts=row_starts, sorting=sorting
    )
    for r, length in enumerate(lengths_list):
        start = 0 if starts_list is None else starts_list[r]
        count = max(0, length - start)
        k = min(count, topk)
        got = actual_out[r, :k]
        want = expected[r, :k]
        assert got.unique().numel() == k
        assert bool(((got >= 0) & (got < count)).all())
        torch.testing.assert_close(
            logits[r, start + got].sort(descending=True).values,
            logits[r, start + want].sort(descending=True).values,
            rtol=0,
            atol=0,
        )
        if sorting == "ascending" and k > 1:
            assert bool((got[1:] > got[:-1]).all())
        if k < topk:
            assert (actual_out[r, k:] == -1).all()
