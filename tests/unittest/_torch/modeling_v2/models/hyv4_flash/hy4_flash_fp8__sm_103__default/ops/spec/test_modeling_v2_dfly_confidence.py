# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's DFly2 confidence head.

Inputs use the element scales of the checkpoint's `model.dfly_layers.*` tensors.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.ops.spec.dfly_confidence import (  # noqa: E501
    dfly_confidence as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import (  # noqa: E402,F401 — needs the path declared above
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "dfly_confidence requires a CUDA device"

CELLS = op.CELLS

HIDDEN = 3072
# Checkpoint tensor rms and bias, and the draft's post-correction hidden rms.
CKPT_CONF_PROJ_RMS = 0.007263
CKPT_CONF_BIAS = 0.008423
CKPT_DRAFT_HIDDEN_RMS = 1.11868


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    corrected = (
        torch.randn(spec["rows"], HIDDEN, generator=g, device="cuda") * CKPT_DRAFT_HIDDEN_RMS
    ).to(spec["dtype"])
    proj = (torch.randn(1, HIDDEN, generator=g, device="cuda") * CKPT_CONF_PROJ_RMS).to(
        spec["dtype"]
    )
    bias = torch.full((1,), CKPT_CONF_BIAS, device="cuda", dtype=spec["dtype"])
    out = op(corrected, proj, bias)
    assert out.shape == (spec["rows"],) and out.dtype is corrected.dtype
    # A 3072->1 dot product: scored as one row, so near-zero logits are held to the batch's scale.
    assert_within_ulp(
        out.reshape(1, -1),
        op.reference(corrected, proj, bias).reshape(1, -1),
        element_ulp=4.0,
        rms_ulp=2.0,
        ulp=ULP[torch.bfloat16],
    )
