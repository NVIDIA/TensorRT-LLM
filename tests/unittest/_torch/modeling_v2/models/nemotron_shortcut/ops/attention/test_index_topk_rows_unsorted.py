# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify IndexTopkRowsUnsorted against its PyTorch reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_unsorted import (
    index_topk_rows_unsorted,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="IndexTopkRowsUnsorted requires Blackwell SM100/SM103",
)


@pytest.mark.parametrize("cell", index_topk_rows_unsorted.CELLS, ids=lambda cell: cell.why)
def test_index_topk_rows_unsorted_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    width = cell.spec["width"]
    topk = cell.spec["topk"]
    lengths_list = cell.spec["lengths"]
    rows = len(lengths_list)
    padded_width = ((width + 3) // 4) * 4
    gen = torch.Generator(device="cuda").manual_seed(202 + width)
    logits = torch.randn((rows, padded_width), device="cuda", dtype=torch.float32, generator=gen)
    lengths = torch.tensor(lengths_list, device="cuda", dtype=torch.int32)
    actual_out = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
    ref_out = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
    certifying(index_topk_rows_unsorted)
    actual = index_topk_rows_unsorted(logits, lengths, actual_out)
    expected = index_topk_rows_unsorted.reference(logits, lengths, ref_out)
    for r, length in enumerate(lengths_list):
        k = min(length, topk)
        assert set(actual[r, :k].tolist()) == set(expected[r, :k].tolist())
        if k < topk:
            assert (actual[r, k:] == -1).all()
