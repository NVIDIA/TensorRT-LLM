# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_draft_linear entry of the sm_103 tp8 ModelCore: the TP8 Eagle3 drafter's BF16 linears,
on FlashInfer's fixed-tactic low-M kernel where its table serves the rows and on the BF16 GEMM elsewhere, every cell
against the entry's fp64 reference."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.gemm.m3_draft_linear import (  # noqa: E501
    m3_draft_linear as op,
)

__extra_import_path__ = ["../../../..", "../../ops/gemm"]
from _m3_draft_lowm_cases import (  # noqa: E402 — needs the path declared above
    ELEMENT_ULP,
    RMS_ULP,
    build,
)
from _validating import assert_within_ulp, certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Each path against the fp64 reference, within ``_m3_draft_lowm_cases``' band (both paths sum the same exact
    products in fp32 and round once to BF16: at most one ulp of an element, ``ELEMENT_ULP`` = 2 units of its row
    scale, and a few flips in ten thousand, ``RMS_ULP``)."""
    spec = cell.spec
    n, k, m = spec["n"], spec["k"], spec["m"]
    x, w = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    if spec["strided"]:
        wide = torch.zeros(m, 2 * k, dtype=torch.bfloat16, device="cuda")
        wide[:, :k] = x
        x = wide[:, :k]
        assert not x.is_contiguous()
    certifying(op)
    out = op(x, w, True)
    ref = op.reference(x, w, True)
    torch.cuda.synchronize()
    assert out.shape == (m, n) and out.dtype is torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
