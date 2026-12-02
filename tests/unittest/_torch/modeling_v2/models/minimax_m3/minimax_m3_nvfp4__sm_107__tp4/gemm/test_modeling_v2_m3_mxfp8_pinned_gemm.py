# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mxfp8_pinned_gemm entry: the decode-graph MXFP8 GEMM at the target's pinned tactic.

Its cells, then the TP4 projections at the other rows the GEMVs do not serve (SHARED_DOWN 17..32, over 48) and the
bf16 activations past the GEMVs' bf16 bounds, at activation scales 1e-3 .. 1e3 with one outlier per 32-element block on
the first row, all against the entry's dequantized reference.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_mxfp8_pinned_gemm import (  # noqa: E501
    m3_mxfp8_pinned_gemm as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_projection import (  # noqa: E501
    MXFP8_DECODE_GEMM_TACTIC,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _m3_mxfp8_operands import mxfp8  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_mxfp8_pinned_gemm requires a CUDA device", allow_module_level=True)

TACTIC = MXFP8_DECODE_GEMM_TACTIC

# (N, K), M of the TP4 projections at rows the GEMVs do not serve, beyond the cells.
_TP4_SHAPES = [
    ((6144, 768), 17),
    ((6144, 768), 32),
    ((2560, 6144), 24),
    ((2304, 6144), 64),
    ((6144, 2048), 49),
    ((1536, 6144), 20),
    ((6144, 6144), 12),
    ((6144, 3072), 56),
]
# (id, m, n, k, activation scale or None for the cell's operands).
CASES = [(c.why, c.spec["m"], c.spec["n"], c.spec["k"], None) for c in op.CELLS] + [
    (f"{n}x{k}-m{m}-scale{scale}", m, n, k, scale)
    for (n, k), m in _TP4_SHAPES
    for scale in (1e-3, 1.0, 1e3)
]


def _operands(m: int, n: int, k: int, scale, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if scale is None:
        act, act_sf = mxfp8(m, k, g)
        w, w_sf = mxfp8(n, k, g)
        return act, act_sf, w, w_sf
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = (torch.randn(m, k, generator=g, device="cuda") * scale).to(torch.bfloat16)
    x[0, ::32] *= 1e3  # one outlier per 32-element block on the first row
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    return xq.view(m, k), xsf, wq.view(n, k), wsf


@pytest.mark.parametrize("why, m, n, k, scale", CASES, ids=[c[0][:48] for c in CASES])
def test_certified_cells(why, m, n, k, scale) -> None:
    seed = zlib.crc32(why.encode()) % 2**31 if scale is None else n + k + m
    act, act_sf, w, w_sf = _operands(m, n, k, scale, seed)
    with validating(op):
        out = op(act, act_sf, w, w_sf, torch.bfloat16, TACTIC)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    # MXFP8 GEMM accumulation-order band against the dequantized fp32 reference.
    assert_within_ulp(
        out,
        op.reference(act, act_sf, w, w_sf, torch.bfloat16, TACTIC),
        element_ulp=2.0,
        rms_ulp=0.25,
    )
