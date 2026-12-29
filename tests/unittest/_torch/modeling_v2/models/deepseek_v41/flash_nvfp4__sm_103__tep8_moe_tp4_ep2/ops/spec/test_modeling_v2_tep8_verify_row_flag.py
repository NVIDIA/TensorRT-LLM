# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 low-latency head's non-finite flag of the verify rows against its reference: finite rows (the largest
finite values included), then a NaN, +inf or -inf planted in a random row and channel."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.ops.spec.verify_row_flag import (  # noqa: E402,E501
    verify_row_flag,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize(
    "cell", verify_row_flag.CELLS, ids=[c.why[:44] for c in verify_row_flag.CELLS]
)
@pytest.mark.parametrize("planted", [None, float("nan"), float("inf"), float("-inf")])
@torch.inference_mode()
def test_cells(cell, planted, certifying):  # noqa: F811
    certifying(verify_row_flag)
    gen = gen_for(cell)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    x = torch.randn(rows, hidden, generator=gen, device=DEV).bfloat16()
    x[0, :2] = torch.finfo(torch.bfloat16).max * torch.tensor([1.0, -1.0], device=DEV)
    if planted is not None:
        at = int(torch.randint(0, rows * hidden, (1,), generator=gen, device=DEV))
        x.view(-1)[at] = planted
    out = torch.full((1,), -1, dtype=torch.int32, device=DEV)
    with validating(verify_row_flag):
        verify_row_flag(x, out)
    want = verify_row_flag.reference(x, torch.empty_like(out))
    assert torch.equal(out, want)
    assert out.item() == int(planted is not None)
