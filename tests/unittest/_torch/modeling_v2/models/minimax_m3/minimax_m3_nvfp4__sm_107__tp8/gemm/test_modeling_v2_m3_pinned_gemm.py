# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pinned decode-graph MXFP8 quantize + GEMM (MX-TAC) at this ModelCore's tactics and per-rank shapes: the
quantize equals its reference (the stock quantize) exactly, the GEMM is within the certified MXFP8 band of the
dequantized reference on every call (tolerances derived in the family-level ``_m3_pinned_gemm_cases``), on the pinned
ops this ModelCore's projection (``ops/gemm/m3_projection``) calls at its tactics."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_projection import (  # noqa: E501
    MXFP8_DECODE_GEMM_TACTIC,
    MXFP8_DECODE_QUANT_TACTIC,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_pinned_gemm import (
    m3_mxfp8_pinned_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_pinned_quantize import (
    m3_mxfp8_pinned_quantize,
)

__extra_import_path__ = ["../../ops/gemm"]
from _m3_pinned_gemm_cases import (
    check_pinned_gemm_within_band,  # noqa: E402 — needs the path declared above
)

if not torch.cuda.is_available():
    pytest.skip("MX-TAC requires a CUDA device", allow_module_level=True)

# The TP8 per-rank projections (ops/gemm/m3_mx_gemv) at decode rows the GEMVs do not serve (9..16) and a few beyond.
CASES = [
    ((1536, 6144), 16),
    ((1280, 6144), 12),
    ((6144, 1024), 9),
    ((768, 6144), 16),
    ((6144, 384), 12),
    ((3072, 6144), 24),
    ((6144, 1536), 32),
    ((1536, 6144), 48),
]


# MV2-EXCEPTION(unit-test): ModelCore configuration test: the family ops m3_mxfp8_pinned_quantize / _gemm at the
# tactics this ModelCore pins (MXFP8_DECODE_QUANT_TACTIC, MXFP8_DECODE_GEMM_TACTIC) and its per-rank projection
# shapes at the decode rows the GEMVs do not serve; the family tests drive the ops' own CELLS
@pytest.mark.parametrize("nk,m", CASES, ids=[f"{n}x{k}-m{m}" for (n, k), m in CASES])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_pinned_gemm_within_band(nk, m, scale) -> None:
    check_pinned_gemm_within_band(
        lambda x: m3_mxfp8_pinned_quantize(x, MXFP8_DECODE_QUANT_TACTIC),
        lambda act, act_scale, w, w_scale, out_dtype: m3_mxfp8_pinned_gemm(
            act, act_scale, w, w_scale, out_dtype, MXFP8_DECODE_GEMM_TACTIC
        ),
        nk,
        m,
        scale,
    )
