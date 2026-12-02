# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pinned decode-graph MXFP8 quantize + GEMM (MX-TAC) at this ModelCore's tactics and TP2 projection shapes: the
quantize equals the stock quantize exactly (a power-of-two scale from the exact amax and one E4M3 rounding), the GEMM is
within the certified MXFP8 band of the dequantized reference on every call (tolerances derived in the family-level
``_m3_pinned_gemm_cases``), on this ModelCore's own ``_pinned_mxfp8_quantize`` / ``_pinned_mxfp8_gemm``."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.modeling import (  # noqa: E501
    _pinned_mxfp8_gemm,
    _pinned_mxfp8_quantize,
)

__extra_import_path__ = ["../../ops/gemm"]
from _m3_pinned_gemm_cases import (
    check_pinned_gemm_within_band,  # noqa: E402 — needs the path declared above
)

if not torch.cuda.is_available():
    pytest.skip("MX-TAC requires a CUDA device", allow_module_level=True)

# The TP2 projections at decode rows the GEMVs do not serve (12, 16) and a few beyond.
CASES = [
    ((4992, 6144), 16),
    ((6144, 4096), 12),
    ((3072, 6144), 24),
    ((12288, 6144), 32),
    ((6144, 1536), 48),
]


# MV2-EXCEPTION(unit-test): ModelCore configuration test: the pinned MXFP8 quantize / GEMM at the tactics this
# ModelCore fixes (MXFP8_DECODE_QUANT_TACTIC, MXFP8_DECODE_GEMM_TACTIC, through its modeling support state) and its
# TP2 projection shapes at the decode rows the GEMVs do not serve (not the family ops' own CELLS)
@pytest.mark.parametrize("nk,m", CASES, ids=[f"{n}x{k}-m{m}" for (n, k), m in CASES])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_pinned_gemm_within_band(nk, m, scale) -> None:
    check_pinned_gemm_within_band(_pinned_mxfp8_quantize, _pinned_mxfp8_gemm, nk, m, scale)
