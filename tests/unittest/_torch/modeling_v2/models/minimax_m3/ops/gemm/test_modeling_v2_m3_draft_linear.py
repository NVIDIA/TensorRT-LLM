# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_draft_linear entry (the Eagle3 drafter's BF16 projections of the MiniMax-M3 sm_107 tp2 /
tp4 targets: the low-M kernel at the table's shapes, cuBLAS otherwise): every cell of ``CELLS_BY_TP`` against the
entry's reference, on the table each target builds at load (its ``ops/gemm/m3_draft_lowm`` entry and tactics, the rows
its ``DRAFT_LOWM`` certifies)."""

import importlib
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_draft_linear import (
    DraftLinearTable,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_draft_linear import (
    m3_draft_linear as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_draft_linear requires a CUDA device", allow_module_level=True)

# The targets' DRAFT_LOWM_MAX_ROWS: the low-M rows each target certifies (its tactic table's rows up to 4).
LOWM_MAX_ROWS = 4

# Element band in BF16 ulps of the row scale, and the relative RMS (``assert_within_ulp``). Both kernels multiply the
# same BF16 operands (every product exact in fp32) and round once to BF16; the reference sums in fp64. The low-M
# kernels sum in fp32 (one dot product in K order, or tensor-core blocks and their split partials): an fp32 order
# difference of a few 1e-6 at K = 18432, far under half a BF16 ulp, so the roundings disagree by at most one ulp of an
# element (two units of the row scale in its maximum's binade), a few in ten thousand elements: 0.1 RMS (the low-M
# entry's band). cuBLAS adds its split-K reduction order: the m3_bf16_linear entry's band, 0.25 RMS.
ELEMENT_ULP = 2.0
RMS_ULP = {"lowm": 0.1, "cublas": 0.25}


def _table(tp: int) -> DraftLinearTable:
    """The table target tp builds at load (``M3Eagle3Draft.prebuild_linears``)."""
    lowm = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3."
        f"minimax_m3_nvfp4__sm_107__tp{tp}.ops.gemm.m3_draft_lowm"
    )
    keys = frozenset((nk, m) for nk, rows in lowm.ROWS.items() for m in rows if m <= LOWM_MAX_ROWS)
    # Pushes need the boundary's exchange; no cell passes ``push``.
    return DraftLinearTable(
        lowm=lowm.m3_draft_lowm,
        tactic_for=lowm.tactic_for,
        keys=keys,
        pushes=lambda kind, tactic: False,
        pdl=True,
    )


CELLS = [(tp, c) for tp, cells in op.CELLS_BY_TP.items() for c in cells]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[4:52]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    spec = cell.spec
    (n, k), m = spec["nk"], spec["m"]
    table = _table(tp)
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    if spec["strided"]:
        # A column window of a wider capture buffer (row stride 4 x 6144 > K), as the fc may read it.
        wide = torch.randn(m, k + 6144, generator=g, device="cuda").to(torch.bfloat16)
        x = wide[:, :k]
    else:
        x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    path = "lowm" if ((n, k), m) in table.keys and x.is_contiguous() else "cublas"
    with validating(op):
        out, pushed = op(x, w, table)
    assert out.shape == (m, n) and out.dtype is torch.bfloat16 and not pushed
    ref, _ = op.reference(x, w, table)
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP[path])
