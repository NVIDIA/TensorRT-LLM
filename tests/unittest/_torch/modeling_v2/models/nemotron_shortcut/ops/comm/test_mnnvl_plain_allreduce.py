# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify MnnvlPlainAllreduce reference and input contract."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.comm.mnnvl_plain_allreduce import (
    mnnvl_plain_allreduce,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", mnnvl_plain_allreduce.CELLS, ids=lambda cell: cell.why)
def test_mnnvl_plain_allreduce_reference_cells(cell: Cell) -> None:
    tokens, hidden, world = cell.spec["tokens"], cell.spec["hidden"], cell.spec["world"]
    gen = torch.Generator().manual_seed(303 + tokens)
    parts = [
        torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen) for _ in range(world)
    ]
    actual = mnnvl_plain_allreduce.reference(parts)
    expected = sum(p.float() for p in parts).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="MnnvlPlainAllreduce requires multi-GPU Blackwell NVLink",
)
def test_mnnvl_plain_allreduce_is_valid_contract(certifying: Callable[..., None]) -> None:  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import workspace_bytes

    tokens, hidden, world = 64, 512, 2
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    need_elems = workspace_bytes(tokens, hidden, world, torch.bfloat16) // 2
    comm_buf = torch.empty((3, need_elems), device="cuda", dtype=torch.bfloat16)
    flags = torch.zeros((4,), device="cuda", dtype=torch.uint32)
    mnnvl_plain_allreduce.is_valid(x, comm_buf, flags, world)
    with pytest.raises(AssertionError):
        mnnvl_plain_allreduce.is_valid(x, comm_buf[:, :1], flags, world)
