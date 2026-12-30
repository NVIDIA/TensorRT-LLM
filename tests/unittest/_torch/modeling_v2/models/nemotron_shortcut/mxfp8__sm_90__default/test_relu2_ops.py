# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The clamped relu2 table of the SM90 MXFP8 ModelCore gives the family's bits.

The op is checked against its plain PyTorch reference and against the family function that
the decoder runs without it. Every comparison is on bit patterns (`_same_bits`), so NaN
outputs compare too.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import clamped_relu2
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.relu2 import (
    CODES,
    bf16_codes,
    clamped_relu2_table,
    relu2_table,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the table op targets SM90",
)

_INT = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    view = _INT[actual.dtype]
    return torch.equal(actual.contiguous().view(view), expected.contiguous().view(view))


def _gen(cell: Cell) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(cell.seed_base())


@pytest.mark.parametrize("cell", clamped_relu2_table.CELLS, ids=lambda c: c.why)
def test_clamped_relu2_table_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    clamp = s["clamp"]
    table = relu2_table(torch.device("cuda"), clamp)
    if s.get("codes"):
        x = bf16_codes("cuda").reshape(64, 1024)
    else:
        x = torch.randn((s["rows"], s["cols"]), generator=_gen(cell), device="cuda") * 8
        x = x.to(getattr(torch, s.get("dtype", "bfloat16")))
        if s.get("transposed"):
            x = x.t().contiguous().t()
    certifying(clamped_relu2_table)
    actual = clamped_relu2_table(x, clamp, table)
    # A lookup returns the rounded activation of each element, so the plain expression gives
    # the same bits.
    assert _same_bits(actual, clamped_relu2_table.reference(x, clamp, table))
    assert _same_bits(actual, clamped_relu2(x, clamp)), "the bits of the family function"


def test_table_entry_i_holds_the_activation_of_code_i() -> None:
    codes = bf16_codes("cuda")
    # The kernel indexes the table by the 16 bits of x, so entry i must be BF16 code i.
    bits = codes.view(torch.int16).to(torch.int32) & 0xFFFF
    assert torch.equal(bits, torch.arange(CODES, dtype=torch.int32, device="cuda"))
    x = torch.tensor([-3.5, -0.0, 0.0, 0.75, 9.0, float("inf")], device="cuda").bfloat16()
    table = relu2_table(x.device, 16.0)
    looked_up = table[x.view(torch.int16).to(torch.int32) & 0xFFFF]
    assert _same_bits(looked_up, clamped_relu2(x, 16.0))
