# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the table guard of the ops that look up the clamped relu2 table."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    mlp,
    relu2,
)

pytestmark = pytest.mark.cpu_only

_CLAMP = 16.0
_CPU = torch.device("cpu")


def _relu2_args(table: torch.Tensor) -> tuple:
    return torch.zeros((7, 32), dtype=torch.bfloat16), _CLAMP, table


def _mlp_args(table: torch.Tensor) -> tuple:
    """A 32-wide up projection of K = 64 and a 48-wide down projection, both rowwise E4M3."""
    up, k, down = 32, 64, 48
    up_w = torch.zeros((up, k), dtype=torch.float8_e4m3fn)
    down_w = torch.zeros((down, up), dtype=torch.float8_e4m3fn)
    x = torch.zeros((7, k), dtype=torch.bfloat16)
    return x, up_w, torch.ones((1, up)), up, down_w, torch.ones((1, down)), down, _CLAMP, table


#: Each op that reads the table, with the arguments of one call around a given table.
_OPS: dict[str, tuple] = {
    "relu2_table": (relu2.clamped_relu2_table, _relu2_args),
    "fused_mlp": (mlp.fp8_rowwise_relu2_mlp, _mlp_args),
}


@pytest.mark.parametrize("name", sorted(_OPS))
def test_guard_admits_the_table_of_the_clamp(name: str) -> None:
    op, args = _OPS[name]
    op.is_valid(*args(relu2.relu2_table(_CPU, _CLAMP)))


@pytest.mark.parametrize(
    "table,reason",
    [
        # The lookup kernels read the entry of code i at offset i of the table.
        (lambda: torch.stack((relu2.relu2_table(_CPU, _CLAMP),) * 2, dim=1)[:, 0], "at offset i"),
        # A table of another clamp gives plausible activations of the wrong function.
        (lambda: relu2.relu2_table(_CPU, 7.0), "under this clamp"),
    ],
    ids=["strided", "other_clamp"],
)
@pytest.mark.parametrize("name", sorted(_OPS))
def test_guard_refuses_tables_it_would_read_wrongly(
    name: str, table: Callable[[], torch.Tensor], reason: str
) -> None:
    op, args = _OPS[name]
    with pytest.raises(AssertionError, match=reason):
        op.is_valid(*args(table()))
