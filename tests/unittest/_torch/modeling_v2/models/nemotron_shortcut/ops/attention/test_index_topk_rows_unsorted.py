# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify IndexTopkRowsUnsorted against its PyTorch reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_unsorted import (
    index_topk_rows_unsorted,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not archs.is_sm10x(),
    reason=f"IndexTopkRowsUnsorted requires {archs.sm10x_names()}",
)


@pytest.mark.parametrize("cell", index_topk_rows_unsorted.CELLS, ids=lambda cell: cell.why)
def test_index_topk_rows_unsorted_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    width = cell.spec["width"]
    topk = cell.spec["topk"]
    lengths_list = cell.spec["lengths"]
    starts_list = cell.spec.get("row_starts")
    rows = len(lengths_list)
    padded_width = ((width + 3) // 4) * 4
    gen = torch.Generator(device="cuda").manual_seed(202 + width)
    logits = torch.randn((rows, padded_width), device="cuda", dtype=torch.float32, generator=gen)
    if topk == 2048 and starts_list is None and lengths_list[0] > topk:
        # Plant an exact tie across the rank-2048 cutoff to certify deterministic tie-breaking.
        order = logits[0, : lengths_list[0]].argsort(descending=True, stable=True)
        cutoff = logits[0, order[topk - 1]].clone()
        logits[0, order[topk - 1]] = cutoff
        logits[0, order[topk]] = cutoff
    lengths = torch.tensor(lengths_list, device="cuda", dtype=torch.int32)
    row_starts = (
        None if starts_list is None else torch.tensor(starts_list, device="cuda", dtype=torch.int32)
    )
    actual_out = torch.full((rows, topk), -2, device="cuda", dtype=torch.int32)
    ref_out = torch.full((rows, topk), -2, device="cuda", dtype=torch.int32)
    certifying(index_topk_rows_unsorted)
    actual = index_topk_rows_unsorted(logits, lengths, actual_out, row_starts=row_starts)
    assert actual.data_ptr() == actual_out.data_ptr()
    expected = index_topk_rows_unsorted.reference(logits, lengths, ref_out, row_starts=row_starts)
    for r, length in enumerate(lengths_list):
        start = 0 if starts_list is None else starts_list[r]
        count = max(0, length - start)
        k = min(count, topk)
        assert set(actual_out[r, :k].tolist()) == set(expected[r, :k].tolist())
        if k < topk:
            assert (actual_out[r, k:] == -1).all()
