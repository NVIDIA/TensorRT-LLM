# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for SelectionLamportAllgather OpWrapper."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_split_lamport import (
    SelectionLamport,
    selection_lamport_allgather_op,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", selection_lamport_allgather_op.CELLS, ids=lambda c: c.why)
def test_selection_lamport_allgather_cells_reference(cell):
    world, rows, width = cell.spec["world"], cell.spec["rows"], cell.spec["width"]
    dummy_lam = SelectionLamport(
        rank=0,
        world=world,
        max_words=world * rows * width,
        buffers=None,  # type: ignore[arg-type]
        state=torch.zeros(4, dtype=torch.int32),
        args=torch.zeros(8, dtype=torch.int64),
        use_pdl=False,
    )
    src = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
    dst_rows = torch.arange(world * rows - 1, -1, -1, dtype=torch.int32)
    out = torch.empty((world * rows, width), dtype=torch.int32)
    selection_lamport_allgather_op.is_valid(src, dummy_lam, dst_rows=dst_rows, out=out)
    ref = selection_lamport_allgather_op.reference(src, dummy_lam, dst_rows=dst_rows, out=out)
    assert ref.shape == (world * rows, width)
    assert torch.equal(ref[dst_rows[0]], src[0])
