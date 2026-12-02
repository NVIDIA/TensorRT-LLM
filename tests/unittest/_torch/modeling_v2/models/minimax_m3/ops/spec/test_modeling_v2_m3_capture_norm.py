# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_capture_norm (Eagle3 capture with fc_norm folded in) on the shapes of the
MiniMax-M3 sm_107 tp2, tp4 and tp8 targets (``CELLS_BY_TP``; the TP4 and TP8 cells are also TP2 cells, so each
distinct cell runs once).

Tolerance: kernel and reference compute the same fp32 statistic (block sum, rsqrtf) after the bf16 sum h + r and
round once to bf16; a different summation order moves an element by at most one bf16 ulp, on at most 0.1% of them.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_capture_norm import (  # noqa: E501
    m3_capture_norm as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_test_inputs import assert_bf16_close, gen, randn, seed_of  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_capture_norm requires a CUDA device", allow_module_level=True)

#: MiniMax-M3 hidden size, RMSNorm epsilon, and the capture buffer's layer slots.
HIDDEN, EPS, LAYERS = 6144, 1e-6, 3
# The union over the targets' TPs; a cell two TPs share runs once.
CELLS = list({repr(c): c for cells in op.CELLS_BY_TP.values() for c in cells}.values())


def _case(spec, seed):
    g = gen(seed)
    m, slot = spec["m"], spec["slot"]
    h = randn((m, HIDDEN), g, 2.0)
    r = randn((m, HIDDEN), g, 2.0) if spec["residual"] else None
    w = (1.0 + randn((HIDDEN,), g, 0.1).float()).to(torch.bfloat16)
    buf = torch.full((m, LAYERS * HIDDEN), 7.0, dtype=torch.bfloat16, device="cuda")
    dst = buf[:, slot * HIDDEN : (slot + 1) * HIDDEN]
    return (h, r, w, EPS, dst), buf


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Within one bf16 ulp per element on at most 0.1% of the elements; the other layer slots of the buffer
    untouched."""
    args, buf = _case(cell.spec, seed_of(cell.why))
    certifying(op)
    out = op(*args)
    assert_bf16_close(out, op.reference(*args))
    slot = cell.spec["slot"]
    others = torch.cat([buf[:, : slot * HIDDEN], buf[:, (slot + 1) * HIDDEN :]], dim=1)
    assert bool((others == 7.0).all())


def test_guard_refuses_a_strided_weight() -> None:
    """The kernel reads the norm weight as H dense bf16 values: a strided view would be read past its elements."""
    (h, r, w, eps, dst), _ = _case(CELLS[0].spec, 1)
    w2 = torch.stack([w, w], dim=1)[:, 0]
    with pytest.raises(AssertionError, match="dense"):
        with validating(op):
            op(h, r, w2, eps, dst)
