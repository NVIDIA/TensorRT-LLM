# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/moe/m3_router_fp4_sm103, the fused router of the MiniMax-M3 sm_103 tp4 and tp8 targets (the same
``CELLS`` at both widths): the fp32 GEMV at one row, the tensor-core router at 2..48 rows, each with the routed
experts' NVFP4 activation."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_fp4_sm103 import (  # noqa: E501
    m3_router_fp4 as op,
)

__extra_import_path__ = ["../../../..", "."]
from _m3_router_fp4_checks import check_nvfp4  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the sm_103 targets run on SM103 only", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Logits within the summation-order band of the reference at the op's precision (64 ulps of each row's largest
    logit element-wise, 8 in relative RMS: GB300 measures 1.6 / 1.4 for the GEMV and 3.8 / 2.0 for the tensor-core
    router against their own references, the family's router test); the NVFP4 activation as
    ``_m3_router_fp4_checks.check_nvfp4`` derives."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 2.0).to(torch.bfloat16)
    w = torch.randn(spec["e"], spec["k"], generator=g, device="cuda") * 0.02
    sf_scale = torch.tensor(spec["sf_scale"], dtype=torch.float32, device="cuda")
    with validating(op):
        logits, q, sf = op(x, w, sf_scale, False)
    ref_logits, ref_q, ref_sf = op.reference(x, w, sf_scale, False)
    assert logits.dtype == torch.float32 and logits.shape == ref_logits.shape
    assert_within_ulp(logits, ref_logits, element_ulp=64.0, rms_ulp=8.0)
    # Tolerances: derived in _m3_router_fp4_checks.py (the same m3_router_gemv_fp4 / m3_router_tc kernels).
    check_nvfp4(x, sf_scale, q, sf, ref_q, ref_sf)
