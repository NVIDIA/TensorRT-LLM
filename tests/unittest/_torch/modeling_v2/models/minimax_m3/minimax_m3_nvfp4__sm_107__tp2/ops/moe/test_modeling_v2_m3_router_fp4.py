# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's router entry (m3_router_fp4): the tensor-core router with the fused NVFP4 activation up
to 48 rows (with 16-CTA clusters), else the fp32 linear with the bf16 input handed on to the experts."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.moe.m3_router_fp4 import (  # noqa: E501
    TC_MAX_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.moe.m3_router_fp4 import (  # noqa: E501
    m3_router_fp4 as op,
)

__extra_import_path__ = [
    "../../../../..",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3/ops/moe",
]
from _m3_router_fp4_checks import check_nvfp4  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Tensor-core rows: logits within 64 ulps of each row's largest logit element-wise and 8 in relative RMS of the
    TF32-rounded reference (the family's router test band); block scales exact except at an E4M3 midpoint (one code
    there); e2m1 codes, on blocks whose scales agree, exact away from a rounding tie and one code at most at one; on a
    block whose scale is the adjacent code, the dequantized values within one e2m1 step at that block's scale. Linear
    rows: logits within 8192 / 2048 ulps of a true fp32 product (``m3_fp32_linear``'s band: torch's default matmul
    precision on this hardware may be TF32), the input handed on."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 2.0).to(torch.bfloat16)
    w = torch.randn(spec["e"], spec["k"], generator=g, device="cuda") * 0.02
    sf_scale = torch.tensor(spec["sf_scale"], dtype=torch.float32, device="cuda")
    args = (x, w, sf_scale, False, spec["tc"])
    with validating(op):
        logits, q, sf = op(*args)
    ref_logits, ref_q, ref_sf = op.reference(*args)
    assert logits.dtype == torch.float32 and logits.shape == ref_logits.shape
    if not (spec["tc"] and spec["m"] <= TC_MAX_ROWS):
        assert_within_ulp(logits, ref_logits, element_ulp=8192.0, rms_ulp=2048.0)
        assert q is x and sf is None and ref_sf is None
        return
    assert_within_ulp(logits, ref_logits, element_ulp=64.0, rms_ulp=8.0)
    # Tolerances: derived in ops/moe/_m3_router_fp4_checks.py.
    check_nvfp4(x, sf_scale, q, sf, ref_q, ref_sf)
