# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the M3 sm_107 TP4 / TP8 generation router entry (ops/moe/m3_router_logits): the TF32 tensor-core router
on 9..16 rows (with 16-CTA clusters), the fp32 linear on every other row count and without clusters."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_logits import (  # noqa: E501
    TC_MAX_ROWS,
    TC_MIN_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_logits import (  # noqa: E501
    m3_router_logits as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Tensor-core rows: logits within 64 ulps of each row's largest logit element-wise and 8 in relative RMS of the
    TF32-rounded reference (the family's router test band). Linear rows: within 8192 / 2048 ulps of a true fp32 product
    (``m3_fp32_linear``'s band: torch's default matmul precision on this hardware may be TF32)."""
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 2.0).to(torch.bfloat16)
    w = torch.randn(spec["e"], spec["k"], generator=g, device="cuda") * 0.02
    args = (x, w, False, spec["tc"])
    with validating(op):
        logits = op(*args)
    ref = op.reference(*args)
    assert logits.dtype == torch.float32 and logits.shape == (spec["m"], spec["e"])
    if spec["tc"] and TC_MIN_ROWS <= spec["m"] <= TC_MAX_ROWS:
        assert_within_ulp(logits, ref, element_ulp=64.0, rms_ulp=8.0)
    else:
        assert_within_ulp(logits, ref, element_ulp=8192.0, rms_ulp=2048.0)
