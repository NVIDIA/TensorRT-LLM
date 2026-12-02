# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the target's copy of FlashInfer's split-K low-M GEMM (ops/m3_lowm_splitk), the path gemm/m3_draft_lowm
takes with ``own_splitk`` (the modeling runs it at every split-K tactic): every split-K cell of the entry, with and
without PDL, held to the entry's fp64 reference within the family's derived band (``_m3_draft_lowm_cases``)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_draft_lowm import (  # noqa: E501
    m3_draft_lowm as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_draft_lowm import (  # noqa: E501
    tactic_for,
)

__extra_import_path__ = ["../../../..", "../../ops/gemm"]
from _m3_draft_lowm_cases import (  # noqa: E402 — needs the path declared above
    ELEMENT_ULP,
    RMS_ULP,
    build,
)
from _validating import assert_within_ulp  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_lowm_splitk requires a CUDA device", allow_module_level=True)

# The entry's cells that run a split-K ('s') tactic: the ones own_splitk sends to this target's copy.
SPLITK_CELLS = [c for c in op.CELLS if tactic_for(*c.spec["nk"], c.spec["m"])[0] == "s"]


@pytest.mark.parametrize("use_pdl", [False, True], ids=["plain", "pdl"])
@pytest.mark.parametrize("cell", SPLITK_CELLS, ids=[c.why[:44] for c in SPLITK_CELLS])
def test_own_splitk_cells(cell, use_pdl) -> None:
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    x, w = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    kind, tactic = tactic_for(n, k, m)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    args = (x, w, out, kind, tactic, use_pdl, True)
    assert op(*args) is out
    torch.cuda.synchronize()
    # Band: ELEMENT_ULP / RMS_ULP of _m3_draft_lowm_cases (2 BF16 ulps of the row scale per element, 0.1 ulp RMS):
    # the same BF16 operands, exact fp32 products summed in fp32 (tensor-core blocks, then the split partials) against
    # fp64, both rounded once to BF16; the order difference is far below half an ulp, so the roundings disagree by at
    # most one ulp of the element. A dropped split or a wrong tile is many ulps.
    assert_within_ulp(out, op.reference(*args), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
