# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family op spec/m3_chunk_norm (the Eagle3 fc_norm over the captured layers) on the shapes of the
MiniMax-M3 sm_107 tp2, tp4 and tp8 targets (``CELLS_BY_TP``; the TP4 and TP8 cells are also TP2 cells, so each
distinct cell runs once).

Tolerance: an fp32 statistic per chunk (block sum, rsqrtf) and one bf16 rounding on both sides; a different summation
order moves an element by at most one bf16 ulp, on at most 0.1% of them.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.m3_chunk_norm import (  # noqa: E501
    m3_chunk_norm as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_test_inputs import assert_bf16_close, gen, randn, seed_of  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_chunk_norm requires a CUDA device", allow_module_level=True)

#: MiniMax-M3 RMSNorm epsilon.
EPS = 1e-6
# The union over the targets' TPs; a cell two TPs share runs once.
CELLS = list({repr(c): c for cells in op.CELLS_BY_TP.values() for c in cells}.values())


def _case(spec, seed):
    g = gen(seed)
    m, c, h = spec["m"], spec["c"], spec["h"]
    buf = randn((m, c * h + spec["extra_cols"]), g, 2.0)
    src = buf[:, : c * h + spec["extra_cols"]]
    w = (1.0 + randn((c, h), g, 0.1).float()).to(torch.bfloat16)
    dst = torch.full((m, c * h), 7.0, dtype=torch.bfloat16, device="cuda")
    return (src, w, EPS, dst, True)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Within one bf16 ulp per element on at most 0.1% of the elements (fp32 statistic, rsqrtf)."""
    args = _case(cell.spec, seed_of(cell.why))
    certifying(op)
    out = op(*args)
    assert_bf16_close(out, op.reference(*args))


def test_guard_refuses_a_strided_weight() -> None:
    """The kernel reads chunk c of the weight at c * H: a transposed (strided) weight would be read wrong."""
    src, w, eps, dst, pdl = _case(CELLS[0].spec, 1)
    wt = torch.empty((w.shape[1], w.shape[0]), dtype=w.dtype, device="cuda").t()
    wt.copy_(w)
    with pytest.raises(AssertionError, match="dense"):
        with validating(op):
            op(src, wt, eps, dst, pdl)
